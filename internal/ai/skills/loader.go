package skills

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"

	"gopkg.in/yaml.v3"

	"github.com/hornwind/tg-harness/pkg/logging"
)

const (
	maxDescriptionLength = 2048 // must be <= 4096
)

var (
	log = logging.GetLogger()

	defaultLoader *SkillLoader
	loaderOnce    sync.Once

	// frontmatterRegex extracts YAML frontmatter between --- markers
	frontmatterRegex = regexp.MustCompile(`(?s)^---\n(.*?)\n---`)
)

// SkillLoader handles skill discovery and retrieval.
// It maintains an in-memory registry of skill metadata (Layer 1) and
// reads full skill content from disk on-demand (Layer 2).
type SkillLoader struct {
	registry  *SkillRegistry
	SkillsDir string
}

// GetLoader returns the singleton SkillLoader instance.
// Creates the instance on first call using sync.Once.
// Note: Scan() must be called separately to populate the registry.
func GetLoader() *SkillLoader {
	loaderOnce.Do(func() {
		defaultLoader = &SkillLoader{
			registry:  &SkillRegistry{}, // atomic.Pointer initializes to nil
			SkillsDir: "./skills",
		}
	})
	return defaultLoader
}

// Scan discovers all SKILL.md files and loads METADATA only (name, description).
// Uses Copy-on-Write: builds new map, then atomically swaps pointer.
// Can be called multiple times to reload from disk (e.g., during context compaction).
func (l *SkillLoader) Scan() error {
	newSkills := make(map[string]*SkillMeta)

	// 1. Check if skills directory exists
	skillsDir := l.SkillsDir
	entries, err := os.ReadDir(skillsDir)
	if err != nil {
		if os.IsNotExist(err) {
			// Directory doesn't exist - not an error, just empty registry
			log.WithString("path", skillsDir).
				Info("skills directory does not exist, using empty registry")
			l.registry.ReplaceAll(newSkills)
			return nil
		}
		return fmt.Errorf("failed to read skills directory: %w", err)
	}

	// 2. Process each subdirectory
	skillsLoaded := 0
	errorsEncountered := 0

	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}

		skillPath := filepath.Join(skillsDir, entry.Name(), "SKILL.md")
		meta, err := l.parseSkillFile(skillPath)
		if err != nil {
			log.WithString("path", skillPath).
				WithError(err).
				Warn("failed to parse skill file")
			errorsEncountered++
			continue
		}

		// Check for duplicate name
		if existing, exists := newSkills[meta.Name]; exists {
			log.WithString("skillName", meta.Name).
				WithString("existingPath", existing.FilePath).
				WithString("newPath", skillPath).
				Warn("duplicate skill name, later file overwrites earlier")
		}

		// Store metadata with file path for reference
		meta.FilePath = skillPath
		newSkills[meta.Name] = meta
		skillsLoaded++
	}

	// 3. Log summary
	log.WithInt("skillsLoaded", skillsLoaded).
		WithInt("errorsEncountered", errorsEncountered).
		WithString("skillsDir", skillsDir).
		Info("skill scan complete")

	// 4. Atomically replace registry
	l.registry.ReplaceAll(newSkills)
	return nil
}

// parseSkillFile reads and parses a SKILL.md file, extracting metadata.
func (l *SkillLoader) parseSkillFile(path string) (*SkillMeta, error) {
	// Read file content
	content, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("failed to read file: %w", err)
	}

	// Extract frontmatter
	matches := frontmatterRegex.FindSubmatch(content)
	if len(matches) < 2 {
		return nil, fmt.Errorf("no YAML frontmatter found (must start with ---)")
	}

	// Parse YAML using yaml.Node for lenient parsing
	// This ignores any unknown/extended fields in the frontmatter
	var node yaml.Node
	if err := yaml.Unmarshal(matches[1], &node); err != nil {
		return nil, fmt.Errorf("failed to parse YAML frontmatter: %w", err)
	}

	// Decode only name and description, ignoring all other fields
	var meta SkillMeta
	if err := node.Decode(&meta); err != nil {
		return nil, fmt.Errorf("failed to decode skill metadata: %w", err)
	}

	// Validate required fields
	if meta.Name == "" {
		return nil, fmt.Errorf("missing required field 'name'")
	}
	if meta.Description == "" {
		return nil, fmt.Errorf("missing required field 'description'")
	}

	// Name must satisfy the load_skill tool's grammar: a skill that is listed
	// but whose name the tool would reject can never be loaded.
	if !isValidSkillName(meta.Name) {
		return nil, fmt.Errorf(
			"invalid skill name %q: must match ^[a-zA-Z0-9_-]+$ and be at most 64 characters",
			meta.Name,
		)
	}

	// Truncate description if too long
	if len(meta.Description) > maxDescriptionLength {
		log.WithString("skillName", meta.Name).
			WithInt("originalLength", len(meta.Description)).
			WithInt("maxLength", maxDescriptionLength).
			Warn("skill description too long, truncating")
		meta.Description = meta.Description[:maxDescriptionLength]
	}

	return &meta, nil
}

// GetMeta returns lightweight metadata for all skills from in-memory cache.
// Lock-free: loads atomic pointer once, iterates over snapshot.
func (l *SkillLoader) GetMeta() []SkillMeta {
	return l.registry.GetAll()
}

// SkillNotFoundError is returned when a requested skill doesn't exist.
type SkillNotFoundError struct {
	Name            string
	AvailableSkills []string
}

func (e *SkillNotFoundError) Error() string {
	if len(e.AvailableSkills) == 0 {
		return fmt.Sprintf("skill '%s' not found. No skills available.", e.Name)
	}
	return fmt.Sprintf("skill '%s' not found. Available skills: %v", e.Name, e.AvailableSkills)
}

// GetSkill reads full skill content from disk on-demand (NOT cached in singleton).
// First validates name exists in registry (atomic lookup), then reads file.
// Returns the complete SKILL.md content including frontmatter.
func (l *SkillLoader) GetSkill(name string) (*Skill, error) {
	// 1. Look up in registry (atomic read)
	meta, found := l.registry.Get(name)
	if !found {
		// Build list of available skills for helpful error
		allMeta := l.registry.GetAll()
		available := make([]string, 0, len(allMeta))
		for _, m := range allMeta {
			available = append(available, m.Name)
		}
		return nil, &SkillNotFoundError{
			Name:            name,
			AvailableSkills: available,
		}
	}

	// 2. Read full content from disk
	content, err := os.ReadFile(meta.FilePath)
	if err != nil {
		return nil, fmt.Errorf("failed to read skill file '%s': %w", meta.FilePath, err)
	}

	// 3. Return Skill with metadata and content
	return &Skill{
		SkillMeta: *meta,
		Content:   string(content),
	}, nil
}

// GetSkillMeta retrieves skill metadata by name.
// Returns nil if skill not found. This is a convenience method
// for checking if a skill exists without reading content.
func (l *SkillLoader) GetSkillMeta(name string) *SkillMeta {
	meta, _ := l.registry.Get(name)
	return meta
}

// extractContent removes YAML frontmatter and returns just the body content.
// This is useful when you want only the skill instructions without metadata.
// Mirrors the Scan-time frontmatterRegex so frontmatter values containing
// "---" cannot trick the strip into serving metadata as body.
func extractContent(fullContent string) string {
	match := frontmatterRegex.FindStringIndex(fullContent)
	if match == nil {
		return strings.TrimSpace(fullContent)
	}
	return strings.TrimSpace(fullContent[match[1]:])
}

// ListAvailable returns skill metadata for skills not in the loaded list.
// Used to show AI what skills can still be loaded.
func (l *SkillLoader) ListAvailable(loaded []string) []SkillMeta {
	// Build set of loaded skills for O(1) lookup
	loadedSet := make(map[string]bool, len(loaded))
	for _, name := range loaded {
		loadedSet[name] = true
	}

	// Filter out loaded skills
	allSkills := l.registry.GetAll()
	available := make([]SkillMeta, 0, len(allSkills))
	for _, meta := range allSkills {
		if !loadedSet[meta.Name] {
			available = append(available, meta)
		}
	}
	return available
}
