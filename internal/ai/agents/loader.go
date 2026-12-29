package agents

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"

	"gopkg.in/yaml.v3"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
)

const (
	maxDescriptionLength = 500
)

var (
	log = logging.GetLogger()

	defaultLoader *AgentLoader
	loaderOnce    sync.Once

	// frontmatterRegex extracts YAML frontmatter between --- markers
	frontmatterRegex = regexp.MustCompile(`(?s)^---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)`)

	// agentNameRegex validates agent names (FR-12)
	agentNameRegex = regexp.MustCompile(`^[a-z][a-z0-9-]*$`)
)

// AgentLoader handles agent discovery and retrieval.
// It maintains an in-memory registry of agent metadata (Layer 1) and
// reads full agent content from disk on-demand (Layer 2).
type AgentLoader struct {
	registry  *AgentRegistry
	agentsDir string
}

// NewAgentLoader creates an AgentLoader bound to an explicit agents directory.
// An empty dir falls back to "./agents". The returned loader is independent of
// the process-global singleton, so callers (notably tests) can point it at an
// isolated directory without touching shared state.
// Note: Scan() must be called separately to populate the registry.
func NewAgentLoader(agentsDir string) *AgentLoader {
	if agentsDir == "" {
		agentsDir = "./agents"
	}
	return &AgentLoader{
		registry:  &AgentRegistry{},
		agentsDir: agentsDir,
	}
}

// GetLoader returns the singleton AgentLoader instance.
// Creates the instance on first call using sync.Once.
// Reads agents directory from config.AgentsDir (FR-1).
// Note: Scan() must be called separately to populate the registry.
func GetLoader() *AgentLoader {
	loaderOnce.Do(func() {
		agentsDir := ""
		if cfg := config.GetConfig(); cfg != nil {
			agentsDir = cfg.AgentsDir
		}
		defaultLoader = NewAgentLoader(agentsDir)
	})
	return defaultLoader
}

// Scan discovers all .md files and caches their frontmatter metadata.
// Uses Copy-on-Write: builds new map, then atomically swaps pointer.
// Can be called multiple times to reload from disk (e.g., during context compaction).
func (l *AgentLoader) Scan() error {
	newAgents := make(map[string]*AgentMeta)

	// 1. Check if agents directory exists
	agentsDir := l.agentsDir
	entries, err := os.ReadDir(agentsDir)
	if err != nil {
		if os.IsNotExist(err) {
			// Create directory if missing
			if mkdirErr := os.MkdirAll(agentsDir, 0755); mkdirErr != nil {
				log.WithString("path", agentsDir).
					WithError(mkdirErr).
					Warn("failed to create agents directory")
			} else {
				log.WithString("path", agentsDir).
					Info("created agents directory")
			}
			l.registry.ReplaceAll(newAgents)
			return nil
		}
		return fmt.Errorf("failed to read agents directory: %w", err)
	}

	// 2. Process each .md file
	agentsLoaded := 0
	errorsEncountered := 0

	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".md") {
			continue
		}

		agentPath := filepath.Join(agentsDir, entry.Name())
		meta, err := l.parseAgentFile(agentPath)
		if err != nil {
			log.WithString("path", agentPath).
				WithError(err).
				Warn("failed to parse agent file")
			errorsEncountered++
			continue
		}

		// Validate agent name format (FR-12)
		if !isValidAgentName(meta.Name) {
			log.WithString("path", agentPath).
				WithString("name", meta.Name).
				Warn("agent name invalid, must match ^[a-z][a-z0-9-]*$, skipping")
			errorsEncountered++
			continue
		}

		// Check for duplicate name
		if existing, exists := newAgents[meta.Name]; exists {
			log.WithString("agentName", meta.Name).
				WithString("existingPath", existing.FilePath).
				WithString("newPath", agentPath).
				Warn("duplicate agent name, later file overwrites earlier")
		}

		meta.FilePath = agentPath
		newAgents[meta.Name] = meta
		agentsLoaded++
	}

	// 3. Log summary
	log.WithInt("agentsLoaded", agentsLoaded).
		WithInt("errorsEncountered", errorsEncountered).
		WithString("agentsDir", agentsDir).
		Info("agent scan complete")

	// 4. Atomically replace registry
	l.registry.ReplaceAll(newAgents)
	return nil
}

// parseAgentFile reads and parses an agent .md file, extracting metadata.
func (l *AgentLoader) parseAgentFile(path string) (*AgentMeta, error) {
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

	// Parse YAML using yaml.Node for lenient parsing (FR-14)
	var node yaml.Node
	if err := yaml.Unmarshal(matches[1], &node); err != nil {
		return nil, fmt.Errorf("failed to parse YAML frontmatter: %w", err)
	}

	// Decode only known fields, ignoring all other fields
	var meta AgentMeta
	if err := node.Decode(&meta); err != nil {
		return nil, fmt.Errorf("failed to decode agent metadata: %w", err)
	}

	// Validate required fields
	if meta.Name == "" {
		return nil, fmt.Errorf("missing required field 'name'")
	}
	if meta.Description == "" {
		return nil, fmt.Errorf("missing required field 'description'")
	}

	// Truncate description if too long
	if len(meta.Description) > maxDescriptionLength {
		log.WithString("agentName", meta.Name).
			WithInt("originalLength", len(meta.Description)).
			WithInt("maxLength", maxDescriptionLength).
			Warn("agent description too long, truncating")
		meta.Description = meta.Description[:maxDescriptionLength]
	}

	// CRITICAL (FR-3): YAML does NOT automatically parse comma-separated strings into arrays.
	// We must re-check the "skills" field and parse it if it's a string.
	// The yaml.Node.Decode() will NOT properly handle comma-separated strings.
	// Use parseSkillsFieldFromNode() to handle both formats.
	meta.Skills = parseSkillsFieldFromNode(&node)

	return &meta, nil
}

// isValidAgentName checks if the agent name matches the required pattern (FR-12)
func isValidAgentName(name string) bool {
	return agentNameRegex.MatchString(name)
}

// parseSkillsFieldFromNode extracts the skills field from a yaml.Node.
// CRITICAL (FR-3): Handles both YAML list and comma-separated string formats.
// YAML does NOT automatically convert "skill1, skill2" into an array.
func parseSkillsFieldFromNode(node *yaml.Node) []string {
	if node.Kind == yaml.DocumentNode && len(node.Content) > 0 {
		node = node.Content[0]
	}
	if node.Kind != yaml.MappingNode {
		return nil
	}

	// Find the "skills" key in the mapping
	for i := 0; i < len(node.Content); i += 2 {
		keyNode := node.Content[i]
		valueNode := node.Content[i+1]

		if keyNode.Value == "skills" {
			return parseSkillsValue(valueNode)
		}
	}
	return nil
}

// parseSkillsValue converts a skills field value to []string.
// Supports: YAML list, comma-separated string, or nil.
func parseSkillsValue(node *yaml.Node) []string {
	if node == nil {
		return nil
	}

	switch node.Kind {
	case yaml.SequenceNode:
		// YAML list format: [skill1, skill2]
		skills := make([]string, 0, len(node.Content))
		for _, item := range node.Content {
			if item.Kind == yaml.ScalarNode {
				skills = append(skills, strings.TrimSpace(item.Value))
			}
		}
		return skills

	case yaml.ScalarNode:
		// Comma-separated string format: "skill1, skill2, skill3"
		if node.Value == "" {
			return nil
		}
		parts := strings.Split(node.Value, ",")
		skills := make([]string, 0, len(parts))
		for _, part := range parts {
			if trimmed := strings.TrimSpace(part); trimmed != "" {
				skills = append(skills, trimmed)
			}
		}
		return skills

	default:
		return nil
	}
}

// GetMeta returns lightweight metadata for all agents from in-memory cache.
// Lock-free: loads atomic pointer once, iterates over snapshot.
func (l *AgentLoader) GetMeta() []AgentMeta {
	return l.registry.GetAll()
}

// GetAgent reads full agent content from disk on-demand (NOT cached in singleton).
// First validates name exists in registry (atomic lookup), then reads file.
// Returns the agent content WITHOUT frontmatter.
func (l *AgentLoader) GetAgent(name string) (*Agent, error) {
	// 1. Look up in registry (atomic read)
	meta, found := l.registry.Get(name)
	if !found {
		return nil, &AgentNotFoundError{Name: name}
	}

	// 2. Read full content from disk
	content, err := os.ReadFile(meta.FilePath)
	if err != nil {
		return nil, fmt.Errorf("failed to read agent file '%s': %w", meta.FilePath, err)
	}

	// 3. Strip frontmatter, keep only markdown body
	body, err := extractContent(string(content))
	if err != nil {
		return nil, fmt.Errorf("failed to read agent file %q: %w", meta.FilePath, err)
	}

	// 4. Return Agent with metadata and content
	return &Agent{
		AgentMeta: *meta,
		Content:   body,
	}, nil
}

// extractContent removes YAML frontmatter and returns just the body content.
func extractContent(fullContent string) (string, error) {
	if frontmatter := frontmatterRegex.FindStringIndex(fullContent); frontmatter != nil {
		return strings.TrimSpace(fullContent[frontmatter[1]:]), nil
	}
	firstLine, _, _ := strings.Cut(fullContent, "\n")
	if strings.TrimRight(strings.TrimSuffix(firstLine, "\r"), " \t") == "---" {
		return "", errors.New("missing closing YAML frontmatter delimiter")
	}
	return strings.TrimSpace(fullContent), nil
}
