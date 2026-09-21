package linter

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/tmc/langchaingo/llms"
	"gopkg.in/yaml.v3"
)

// IndexEntry represents a single row in the wiki index.md table.
type IndexEntry struct {
	Page    string // page path from wikilink (e.g., "concepts/my-topic")
	Summary string // one-line summary text
	Updated string // YYYY-MM-DD date
}

// Index represents the parsed wiki index.md table.
type Index []IndexEntry

// Meta represents the _meta.json file tracking compiled files.
type Meta struct {
	CompiledFiles []string `json:"compiled_files"`
}

// WikiPage represents a parsed wiki page with its frontmatter and content.
type WikiPage struct {
	Path      string   // relative path from wiki dir (e.g., "concepts/my-topic.md")
	Title     string   // from frontmatter
	Tags      []string // from frontmatter
	Sources   []string // from frontmatter
	Created   string   // YYYY-MM-DD
	Updated   string   // YYYY-MM-DD
	Body      string   // raw body text (after frontmatter)
	Wikilinks []string // extracted [[wikilinks]] from body
	WordCount int      // word count of body
}

// frontmatter holds the YAML fields we parse from a wiki page.
type frontmatter struct {
	Title   string   `yaml:"title"`
	Tags    []string `yaml:"tags"`
	Sources []string `yaml:"sources"`
	Created string   `yaml:"created"`
	Updated string   `yaml:"updated"`
}

var wikilinkRe = regexp.MustCompile(`\[\[([^\]]+)\]\]`)

// defaultSubdirs is the ordered list of wiki subdirectories used as fallback and priority prefix.
var defaultSubdirs = []string{"concepts", "personas", "memories", "connections"}

// discoverSubdirs returns the list of wiki subdirectories under wikiDir.
// It prepends defaultSubdirs first (for priority ordering), then appends any
// additional discovered subdirs not already in the defaults, deduplicated.
// On any os.ReadDir error, it logs a warning and returns defaultSubdirs.
func discoverSubdirs(wikiDir string) []string {
	entries, err := os.ReadDir(wikiDir)
	if err != nil {
		logging.GetLogger().
			WithError(err).
			WithString("wikiDir", wikiDir).
			Warn("discoverSubdirs: failed to read wiki directory, using defaults")
		return defaultSubdirs
	}

	seen := make(map[string]bool, len(defaultSubdirs))
	for _, d := range defaultSubdirs {
		seen[d] = true
	}

	result := slices.Clone(defaultSubdirs)
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		name := entry.Name()
		if len(name) > 0 && (name[0] == '_' || name[0] == '.') {
			continue
		}
		if !seen[name] {
			seen[name] = true
			result = append(result, name)
		}
	}
	return result
}

// RunStructuralChecks parses wiki data from disk and runs all 8 structural checks.
func RunStructuralChecks(wikiDir string) []LintFinding {
	pages := ParseWikiPages(wikiDir)
	index := ParseIndex(wikiDir)
	meta := ParseMeta(wikiDir)
	chatID := extractChatID(wikiDir)

	var findings []LintFinding
	findings = append(findings, checkBrokenWikilinks(wikiDir, pages)...)
	findings = append(findings, checkMissingFrontmatter(pages)...)
	findings = append(findings, checkPageNotInIndex(pages, index)...)
	findings = append(findings, checkOrphanPages(wikiDir, pages)...)
	findings = append(findings, checkOrphanArchives(chatID, meta)...)
	findings = append(findings, checkStaleSources(chatID, pages)...)
	findings = append(findings, checkMissingBacklinks(wikiDir, pages)...)
	findings = append(findings, checkSparsePages(pages)...)

	return findings
}

// RunSemanticCheck performs contradiction detection via the "agent" backend.
// Skips gracefully if the backend is unavailable.
func RunSemanticCheck(ctx context.Context, wikiDir string) []LintFinding {
	pages := ParseWikiPages(wikiDir)

	var sb strings.Builder
	for _, p := range pages {
		sb.WriteString(fmt.Sprintf("## %s\n\n%s\n\n---\n\n", p.Path, p.Body))
	}
	if sb.Len() == 0 {
		return nil
	}

	registry := core.GetBackendRegistry()
	backend, err := registry.GetBackendByPurpose("agent")
	if err != nil || !backend.IsAvailable() {
		logging.GetLogger().
			WithError(err).
			Info("Semantic check skipped: agent backend unavailable")
		return []LintFinding{{
			Severity: SeverityWarning,
			Code:     "W04",
			File:     "",
			Message:  "Semantic contradiction check skipped: agent backend not available. Structural checks still ran.",
		}}
	}

	history := []llms.MessageContent{
		{Role: llms.ChatMessageTypeSystem, Parts: []llms.ContentPart{
			llms.TextContent{Text: "You are a wiki consistency checker. Review these pages for factual contradictions. For each contradiction found, specify the two pages and the conflicting claims. If no contradictions exist, respond with 'No contradictions found.'"},
		}},
		{Role: llms.ChatMessageTypeHuman, Parts: []llms.ContentPart{
			llms.TextContent{Text: sb.String()},
		}},
	}

	llmBackend := backend.GetLLM()
	resp, err := llmBackend.GenerateContent(ctx, history)
	if err != nil {
		logging.GetLogger().WithError(err).Warn("Semantic check LLM call failed")
		return nil
	}

	if len(resp.Choices) == 0 {
		return nil
	}

	text := strings.TrimSpace(resp.Choices[0].Content)
	if text == "" || strings.EqualFold(text, "No contradictions found.") {
		return nil
	}

	var findings []LintFinding
	for line := range strings.SplitSeq(text, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		findings = append(findings, LintFinding{
			Severity: SeverityWarning,
			Code:     "W04",
			File:     "",
			Message:  line,
		})
	}
	return findings
}

// --- Helpers ---

// ParseWikiPages lists all .md files in wiki subdirectories and parses frontmatter, wikilinks, word count.
func ParseWikiPages(wikiDir string) []WikiPage {
	subdirs := discoverSubdirs(wikiDir)
	var pages []WikiPage
	for _, subdir := range subdirs {
		dir := filepath.Join(wikiDir, subdir)
		entries, err := os.ReadDir(dir)
		if err != nil {
			continue
		}
		for _, entry := range entries {
			if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".md") {
				continue
			}
			relPath := filepath.Join(subdir, entry.Name())
			fullPath := filepath.Join(dir, entry.Name())
			pages = append(pages, parseSinglePage(fullPath, relPath))
		}
	}
	return pages
}

// parseSinglePage reads a single wiki page file and extracts metadata.
func parseSinglePage(fullPath, relPath string) WikiPage {
	data, err := os.ReadFile(fullPath)
	if err != nil {
		return WikiPage{Path: relPath}
	}
	content := string(data)

	var fm frontmatter
	body := content

	// Parse YAML frontmatter between --- delimiters
	if strings.HasPrefix(content, "---\n") {
		idx := strings.Index(content[4:], "\n---\n")
		if idx >= 0 {
			yamlContent := content[4 : 4+idx]
			body = content[4+idx+5:] // skip opening ---\n, content, \n---\n
			_ = yaml.Unmarshal([]byte(yamlContent), &fm)
		}
	}

	return WikiPage{
		Path:      relPath,
		Title:     fm.Title,
		Tags:      fm.Tags,
		Sources:   fm.Sources,
		Created:   fm.Created,
		Updated:   fm.Updated,
		Body:      body,
		Wikilinks: extractWikilinks(body),
		WordCount: countWords(body),
	}
}

// extractWikilinks finds all [[wikilinks]] in the text.
func extractWikilinks(text string) []string {
	matches := wikilinkRe.FindAllStringSubmatch(text, -1)
	links := make([]string, 0, len(matches))
	for _, m := range matches {
		if len(m) > 1 {
			links = append(links, m[1])
		}
	}
	return links
}

// countWords counts words in text by splitting on whitespace.
func countWords(text string) int {
	count := 0
	for range strings.FieldsSeq(text) {
		count++
	}
	return count
}

// ParseIndex reads index.md and extracts table rows.
func ParseIndex(wikiDir string) Index {
	data, err := os.ReadFile(filepath.Join(wikiDir, "index.md"))
	if err != nil {
		return nil
	}

	var index Index
	skipNext := true
	for line := range strings.SplitSeq(string(data), "\n") {
		line = strings.TrimSpace(line)

		// Skip header row
		if strings.Contains(line, "| Page") {
			skipNext = true
			continue
		}
		// Skip separator row
		if skipNext && strings.HasPrefix(line, "|-") {
			skipNext = false
			continue
		}
		skipNext = false

		if !strings.HasPrefix(line, "|") {
			continue
		}
		entry := parseIndexRow(line)
		if entry.Page != "" {
			index = append(index, entry)
		}
	}
	return index
}

// parseIndexRow parses a single index table row into an IndexEntry.
func parseIndexRow(row string) IndexEntry {
	// Extract wikilink from first column: | [[path/to/page]] | summary | date |
	start := strings.Index(row, "[[")
	end := strings.Index(row, "]]")
	if start == -1 || end == -1 || end <= start {
		return IndexEntry{}
	}
	page := row[start+2 : end]

	// Split into columns
	cols := strings.Split(row, "|")
	var clean []string
	for _, c := range cols {
		c = strings.TrimSpace(c)
		if c != "" {
			clean = append(clean, c)
		}
	}

	entry := IndexEntry{Page: page}
	if len(clean) > 1 {
		entry.Summary = clean[1]
	}
	if len(clean) > 2 {
		entry.Updated = clean[2]
	}
	return entry
}

// ParseMeta reads _meta.json from the wiki directory.
// Returns an empty Meta if file does not exist or is corrupted.
func ParseMeta(wikiDir string) *Meta {
	path := filepath.Join(wikiDir, "_meta.json")
	data, err := os.ReadFile(path)
	if err != nil {
		return &Meta{CompiledFiles: []string{}}
	}
	var meta Meta
	if err := json.Unmarshal(data, &meta); err != nil {
		return &Meta{CompiledFiles: []string{}}
	}
	if meta.CompiledFiles == nil {
		meta.CompiledFiles = []string{}
	}
	return &meta
}

// extractChatID extracts the chat ID from the wiki directory path (last segment).
func extractChatID(wikiDir string) int64 {
	base := filepath.Base(wikiDir)
	id, err := parseID(base)
	if err != nil {
		return 0
	}
	return id
}

func parseID(s string) (int64, error) {
	var id int64
	var neg bool
	if s != "" && s[0] == '-' {
		neg = true
		s = s[1:]
	}
	for _, c := range s {
		if c < '0' || c > '9' {
			return 0, fmt.Errorf("invalid chat ID: %s", s)
		}
		id = id*10 + int64(c-'0')
	}
	if neg {
		id = -id
	}
	return id, nil
}

// normalizeLinkTarget strips Obsidian alias (|alias), anchor (#heading),
// and block-ref (^id) suffixes from a wikilink, returning the page target.
// The target is always the prefix before any delimiter, so the first of
// |, #, or ^ marks where the target ends.
//
//	[[target]]         -> target
//	[[target|alias]]   -> target
//	[[target#heading]] -> target
//	[[target^id]]      -> target
//	[[target#h|alias]] -> target
func normalizeLinkTarget(link string) string {
	if i := strings.IndexAny(link, "|#^"); i >= 0 {
		link = link[:i]
	}
	return strings.TrimSpace(link)
}

// resolveWikilink resolves a wikilink string to an existing .md file relative path.
// Order: exact path match, then subdirectory search in priority order.
// Returns empty string if not found. Obsidian suffixes (alias/anchor/block-ref)
// are stripped before resolution.
func resolveWikilink(wikiDir, link string, subdirs []string) string {
	// Strip Obsidian alias/anchor/block-ref suffixes
	link = normalizeLinkTarget(link)

	// Exact path match
	candidate := filepath.Join(wikiDir, fmt.Sprintf("%s.md", link))
	if fileExists(candidate) {
		return fmt.Sprintf("%s.md", link)
	}

	// If link already contains path separator, don't search subdirs
	if strings.Contains(link, string(filepath.Separator)) {
		return ""
	}

	// Search subdirectories in priority order
	for _, subdir := range subdirs {
		candidate = filepath.Join(wikiDir, subdir, fmt.Sprintf("%s.md", link))
		if fileExists(candidate) {
			return filepath.Join(subdir, fmt.Sprintf("%s.md", link))
		}
	}
	return ""
}

// fileExists returns true if the path points to an existing regular file.
func fileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}

// --- Structural checks ---

// E01: Broken wikilinks
func checkBrokenWikilinks(wikiDir string, pages []WikiPage) []LintFinding {
	subdirs := discoverSubdirs(wikiDir)
	var findings []LintFinding
	for _, page := range pages {
		for _, link := range page.Wikilinks {
			resolved := resolveWikilink(wikiDir, link, subdirs)
			if resolved == "" {
				findings = append(findings, LintFinding{
					Severity: SeverityError,
					Code:     "E01",
					File:     page.Path,
					Message:  fmt.Sprintf("Broken wikilink [[%s]]: no matching file found", link),
				})
			}
		}
	}
	return findings
}

// E02: Missing frontmatter
func checkMissingFrontmatter(pages []WikiPage) []LintFinding {
	var findings []LintFinding
	for _, page := range pages {
		if page.Title == "" {
			findings = append(findings, LintFinding{
				Severity: SeverityError, Code: "E02", File: page.Path,
				Message: "Missing required frontmatter field: title",
			})
		}
		if len(page.Tags) == 0 {
			findings = append(findings, LintFinding{
				Severity: SeverityError, Code: "E02", File: page.Path,
				Message: "Missing required frontmatter field: tags",
			})
		}
		if len(page.Sources) == 0 {
			findings = append(findings, LintFinding{
				Severity: SeverityError, Code: "E02", File: page.Path,
				Message: "Missing required frontmatter field: sources",
			})
		}
		if page.Created == "" {
			findings = append(findings, LintFinding{
				Severity: SeverityError, Code: "E02", File: page.Path,
				Message: "Missing required frontmatter field: created",
			})
		}
		if page.Updated == "" {
			findings = append(findings, LintFinding{
				Severity: SeverityError, Code: "E02", File: page.Path,
				Message: "Missing required frontmatter field: updated",
			})
		}
	}
	return findings
}

// E03: Page not in index
func checkPageNotInIndex(pages []WikiPage, index Index) []LintFinding {
	indexed := make(map[string]bool, len(index))
	for _, entry := range index {
		indexed[entry.Page] = true
	}

	var findings []LintFinding
	for _, page := range pages {
		pageKey := strings.TrimSuffix(page.Path, ".md")
		if !indexed[pageKey] {
			findings = append(findings, LintFinding{
				Severity: SeverityError, Code: "E03", File: page.Path,
				Message: "Page exists on disk but is not listed in index.md",
			})
		}
	}
	return findings
}

// W01: Orphan pages (zero inbound links)
func checkOrphanPages(wikiDir string, pages []WikiPage) []LintFinding {
	subdirs := discoverSubdirs(wikiDir)
	// Set of page file paths (e.g., "concepts/hub.md") for fast lookup
	pageSet := make(map[string]bool, len(pages))
	for _, p := range pages {
		pageSet[p.Path] = true
	}

	// Count inbound links per page
	inbound := make(map[string]int, len(pages))
	for _, page := range pages {
		for _, link := range page.Wikilinks {
			resolved := resolveWikilink(wikiDir, link, subdirs)
			if resolved != "" && pageSet[resolved] {
				inbound[resolved]++
			}
		}
	}

	var findings []LintFinding
	for _, page := range pages {
		if inbound[page.Path] == 0 {
			findings = append(findings, LintFinding{
				Severity: SeverityWarning, Code: "W01", File: page.Path,
				Message: "Orphan page: no other pages link to this page",
			})
		}
	}
	return findings
}

// W02: Orphan archives (.jsonl files not in _meta.json)
func checkOrphanArchives(chatID int64, meta *Meta) []LintFinding {
	archiveDir := filepath.Join(".", "archive", fmt.Sprintf("context_%d", chatID))

	entries, err := os.ReadDir(archiveDir)
	if err != nil {
		return nil
	}

	compiled := make(map[string]bool, len(meta.CompiledFiles))
	for _, f := range meta.CompiledFiles {
		compiled[f] = true
	}

	var findings []LintFinding
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".jsonl") {
			continue
		}
		if !compiled[entry.Name()] {
			findings = append(findings, LintFinding{
				Severity: SeverityWarning, Code: "W02", File: entry.Name(),
				Message: "Archive file not tracked in _meta.json (not yet compiled)",
			})
		}
	}
	return findings
}

// W03: Stale sources (frontmatter sources that don't exist on disk)
func checkStaleSources(chatID int64, pages []WikiPage) []LintFinding {
	archiveDir := filepath.Join(".", "archive", fmt.Sprintf("context_%d", chatID))

	var findings []LintFinding
	for _, page := range pages {
		for _, source := range page.Sources {
			sourcePath := filepath.Join(archiveDir, source)
			if !fileExists(sourcePath) {
				findings = append(findings, LintFinding{
					Severity: SeverityWarning, Code: "W03", File: page.Path,
					Message: fmt.Sprintf("Source file %q referenced in frontmatter does not exist on disk", source),
				})
			}
		}
	}
	return findings
}

// S01: Missing backlinks (asymmetric linking)
func checkMissingBacklinks(wikiDir string, pages []WikiPage) []LintFinding {
	subdirs := discoverSubdirs(wikiDir)
	// Build map of page key (without .md) -> set of resolved outbound link keys
	outbound := make(map[string]map[string]bool, len(pages))
	for _, page := range pages {
		key := strings.TrimSuffix(page.Path, ".md")
		links := make(map[string]bool)
		for _, link := range page.Wikilinks {
			resolved := resolveWikilink(wikiDir, link, subdirs)
			if resolved != "" {
				links[strings.TrimSuffix(resolved, ".md")] = true
			}
		}
		outbound[key] = links
	}

	seen := make(map[string]bool)
	var findings []LintFinding
	for _, pageA := range pages {
		keyA := strings.TrimSuffix(pageA.Path, ".md")
		for _, link := range pageA.Wikilinks {
			resolved := resolveWikilink(wikiDir, link, subdirs)
			if resolved == "" {
				continue
			}
			keyB := strings.TrimSuffix(resolved, ".md")
			if keyB == keyA {
				continue
			}
			bOut, exists := outbound[keyB]
			if !exists {
				continue
			}
			if !bOut[keyA] {
				findingKey := fmt.Sprintf("%s->%s", keyA, keyB)
				if !seen[findingKey] {
					seen[findingKey] = true
					findings = append(findings, LintFinding{
						Severity: SeveritySuggestion, Code: "S01", File: fmt.Sprintf("%s.md", keyA),
						Message: fmt.Sprintf("Missing backlink: %s links to %s, but %s does not link back", keyA, keyB, keyB),
					})
				}
			}
		}
	}
	return findings
}

// S02: Sparse pages (word count below threshold)
func checkSparsePages(pages []WikiPage) []LintFinding {
	threshold := 50
	if cfg := config.GetConfig(); cfg != nil && cfg.ChatWiki.SparseThreshold > 0 {
		threshold = cfg.ChatWiki.SparseThreshold
	}

	var findings []LintFinding
	for _, page := range pages {
		if page.WordCount < threshold {
			findings = append(findings, LintFinding{
				Severity: SeveritySuggestion, Code: "S02", File: page.Path,
				Message: fmt.Sprintf("Sparse page: %d words (threshold: %d). Consider expanding content.", page.WordCount, threshold),
			})
		}
	}
	return findings
}
