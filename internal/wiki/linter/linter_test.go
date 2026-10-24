package linter

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// --- Helpers for setting up test wiki directories ---

// setupWikiDir creates a temp directory with wiki structure.
func setupWikiDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	for _, subdir := range []string{"concepts", "personas", "memories", "connections"} {
		if err := os.MkdirAll(filepath.Join(dir, subdir), 0755); err != nil {
			t.Fatalf("failed to create wiki directory: %v", err)
		}
	}
	return dir
}

// writePage writes a wiki page with the given frontmatter and body.
func writePage(t *testing.T, wikiDir, relPath, frontmatter, body string) {
	t.Helper()
	fullPath := filepath.Join(wikiDir, relPath)
	if err := os.MkdirAll(filepath.Dir(fullPath), 0755); err != nil {
		t.Fatalf("failed to create page directory: %v", err)
	}
	var content string
	if frontmatter != "" {
		content = fmt.Sprintf("---\n%s\n---\n%s", frontmatter, body)
	} else {
		content = body
	}
	if err := os.WriteFile(fullPath, []byte(content), 0644); err != nil {
		t.Fatalf("failed to write page %s: %v", relPath, err)
	}
}

// writeIndex writes an index.md with the given rows.
func writeIndex(t *testing.T, wikiDir string, rows []string) {
	t.Helper()
	var sb strings.Builder
	sb.WriteString("| Page | Summary | Updated |\n")
	sb.WriteString("|------|---------|--------|\n")
	for _, row := range rows {
		sb.WriteString(row)
		sb.WriteString("\n")
	}
	if err := os.WriteFile(filepath.Join(wikiDir, "index.md"), []byte(sb.String()), 0644); err != nil {
		t.Fatalf("failed to write index.md: %v", err)
	}
}

// writeMeta writes a _meta.json file.
func writeMeta(t *testing.T, wikiDir string, compiled []string) {
	t.Helper()
	meta := &Meta{CompiledFiles: compiled}
	data, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		t.Fatalf("failed to marshal meta: %v", err)
	}
	if err := os.WriteFile(filepath.Join(wikiDir, "_meta.json"), data, 0644); err != nil {
		t.Fatalf("failed to write _meta.json: %v", err)
	}
}

// --- Tests ---

func TestBrokenWikilinks(t *testing.T) {
	dir := setupWikiDir(t)

	writePage(t, dir, "concepts/go.md",
		`title: Go
sources:
  - a.jsonl
created: 2026-01-01
updated: 2026-01-01`,
		"Go is a language. See [[nonexistent]] for more.",
	)
	writeIndex(t, dir, []string{"| [[concepts/go]] | Go language | 2026-01-01 |"})

	pages := ParseWikiPages(dir)
	findings := checkBrokenWikilinks(dir, pages)

	if len(findings) == 0 {
		t.Fatal("expected E01 finding for broken wikilink")
	}
	if findings[0].Code != "E01" {
		t.Fatalf("expected code E01, got %s", findings[0].Code)
	}
	if !strings.Contains(findings[0].Message, "nonexistent") {
		t.Fatalf("expected message to mention 'nonexistent', got: %s", findings[0].Message)
	}
}

func TestBrokenWikilinks_ValidLink(t *testing.T) {
	dir := setupWikiDir(t)

	writePage(t, dir, "concepts/go.md", "title: Go", "See [[rust]] for comparison.")
	writePage(t, dir, "concepts/rust.md", "title: Rust", "Rust is another language.")

	pages := ParseWikiPages(dir)
	findings := checkBrokenWikilinks(dir, pages)

	if len(findings) != 0 {
		t.Fatalf("expected no findings for valid wikilinks, got %d: %v", len(findings), findings)
	}
}

func TestBrokenWikilinks_SubdirResolution(t *testing.T) {
	dir := setupWikiDir(t)

	// Link without subdir prefix should resolve via search
	writePage(t, dir, "concepts/go.md", "title: Go", "See [[patterns]] for design patterns.")
	writePage(t, dir, "memories/patterns.md", "title: Patterns", "Design patterns content.")

	pages := ParseWikiPages(dir)
	findings := checkBrokenWikilinks(dir, pages)

	if len(findings) != 0 {
		t.Fatalf("expected wikilink to resolve via subdir search, got findings: %v", findings)
	}
}

func TestBrokenWikilinks_Alias(t *testing.T) {
	dir := setupWikiDir(t)

	writePage(t, dir, "concepts/go.md", "title: Go", "See [[concepts/rust|Rust]] for comparison.")
	writePage(t, dir, "concepts/rust.md", "title: Rust", "Rust is another language.")

	pages := ParseWikiPages(dir)
	findings := checkBrokenWikilinks(dir, pages)

	if len(findings) != 0 {
		t.Fatalf("expected aliased wikilink to resolve, got: %v", findings)
	}
}

func TestBrokenWikilinks_BareAlias(t *testing.T) {
	dir := setupWikiDir(t)

	// Alias + bare name (no subdir prefix) must resolve via subdir search.
	writePage(t, dir, "concepts/go.md", "title: Go", "See [[rust|Rust]] for comparison.")
	writePage(t, dir, "concepts/rust.md", "title: Rust", "Rust content.")

	pages := ParseWikiPages(dir)
	findings := checkBrokenWikilinks(dir, pages)

	if len(findings) != 0 {
		t.Fatalf("expected bare aliased wikilink to resolve, got: %v", findings)
	}
}

func TestBrokenWikilinks_Anchor(t *testing.T) {
	dir := setupWikiDir(t)

	writePage(t, dir, "concepts/go.md", "title: Go", "See [[concepts/rust#Syntax]] for details.")
	writePage(t, dir, "concepts/rust.md", "title: Rust", "Rust content.")

	pages := ParseWikiPages(dir)
	findings := checkBrokenWikilinks(dir, pages)

	if len(findings) != 0 {
		t.Fatalf("expected anchored wikilink to resolve, got: %v", findings)
	}
}

func TestBrokenWikilinks_BlockRef(t *testing.T) {
	dir := setupWikiDir(t)

	writePage(t, dir, "concepts/go.md", "title: Go", "See [[concepts/rust^abc123]] for the block.")
	writePage(t, dir, "concepts/rust.md", "title: Rust", "Rust content.")

	pages := ParseWikiPages(dir)
	findings := checkBrokenWikilinks(dir, pages)

	if len(findings) != 0 {
		t.Fatalf("expected block-ref wikilink to resolve, got: %v", findings)
	}
}

func TestMissingFrontmatter(t *testing.T) {
	dir := setupWikiDir(t)

	writePage(t, dir, "concepts/bare.md", "", "Just body text, no frontmatter.")

	pages := ParseWikiPages(dir)
	findings := checkMissingFrontmatter(pages)

	if len(findings) == 0 {
		t.Fatal("expected E02 findings for missing frontmatter")
	}

	// Should find: title, tags, sources, created, updated
	codes := make(map[string]bool)
	for _, f := range findings {
		if f.Code != "E02" {
			t.Fatalf("expected code E02, got %s", f.Code)
		}
		codes[f.Message] = true
	}
	for _, field := range []string{"title", "tags", "sources", "created", "updated"} {
		found := false
		for msg := range codes {
			if strings.Contains(msg, field) {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("expected finding for missing field %q", field)
		}
	}
}

func TestMissingFrontmatter_CompletePage(t *testing.T) {
	dir := setupWikiDir(t)

	writePage(t, dir, "concepts/full.md",
		`title: Full
tags:
  - go
sources:
  - a.jsonl
created: 2026-01-01
updated: 2026-01-02`,
		"Some body text.",
	)

	pages := ParseWikiPages(dir)
	findings := checkMissingFrontmatter(pages)

	if len(findings) != 0 {
		t.Fatalf("expected no findings for complete page, got %d", len(findings))
	}
}

func TestPageNotInIndex(t *testing.T) {
	dir := setupWikiDir(t)

	writePage(t, dir, "concepts/orphan.md", "title: Orphan", "Not in index.")
	writeIndex(t, dir, nil) // empty index (no rows)

	pages := ParseWikiPages(dir)
	index := ParseIndex(dir)
	findings := checkPageNotInIndex(pages, index)

	if len(findings) == 0 {
		t.Fatal("expected E03 finding for page not in index")
	}
	if findings[0].Code != "E03" {
		t.Fatalf("expected code E03, got %s", findings[0].Code)
	}
}

func TestPageNotInIndex_PageIsIndexed(t *testing.T) {
	dir := setupWikiDir(t)

	writePage(t, dir, "concepts/go.md", "title: Go", "Go content.")
	writeIndex(t, dir, []string{"| [[concepts/go]] | Go language | 2026-01-01 |"})

	pages := ParseWikiPages(dir)
	index := ParseIndex(dir)
	findings := checkPageNotInIndex(pages, index)

	if len(findings) != 0 {
		t.Fatalf("expected no findings for indexed page, got %d", len(findings))
	}
}

func TestOrphanPages(t *testing.T) {
	dir := setupWikiDir(t)

	// hub and external link to each other, orphan has no inbound links at all
	writePage(t, dir, "concepts/hub.md", "title: Hub", "See [[concepts/external]].")
	writePage(t, dir, "concepts/external.md", "title: External", "See [[concepts/hub]].")
	writePage(t, dir, "concepts/orphan.md", "title: Orphan", "Nobody links here.")

	pages := ParseWikiPages(dir)
	findings := checkOrphanPages(dir, pages)

	if len(findings) == 0 {
		t.Fatal("expected W01 finding for orphan page")
	}

	orphanFound := false
	for _, f := range findings {
		if f.Code == "W01" && strings.Contains(f.File, "orphan") {
			orphanFound = true
		}
	}
	if !orphanFound {
		t.Error("expected W01 finding for orphan page specifically")
	}
}

func TestOrphanPages_BareWikilink(t *testing.T) {
	dir := setupWikiDir(t)

	// hub links to external using bare wikilink (no subdir prefix)
	writePage(t, dir, "concepts/hub.md", "title: Hub", "See [[external]].")
	writePage(t, dir, "concepts/external.md", "title: External", "See [[hub]].")
	writePage(t, dir, "concepts/orphan.md", "title: Orphan", "Nobody links here.")

	pages := ParseWikiPages(dir)
	findings := checkOrphanPages(dir, pages)

	// hub and external link to each other, only orphan should be flagged
	for _, f := range findings {
		if f.Code == "W01" && (strings.Contains(f.File, "hub") || strings.Contains(f.File, "external")) {
			t.Errorf("bare wikilink not resolved: unexpected W01 for %s", f.File)
		}
	}

	orphanFound := false
	for _, f := range findings {
		if f.Code == "W01" && strings.Contains(f.File, "orphan") {
			orphanFound = true
		}
	}
	if !orphanFound {
		t.Error("expected W01 finding for orphan page")
	}
}

func TestOrphanPages_AliasLink(t *testing.T) {
	dir := setupWikiDir(t)

	// hub and external link to each other via aliased wikilinks
	writePage(t, dir, "concepts/hub.md", "title: Hub", "See [[concepts/external|External]].")
	writePage(t, dir, "concepts/external.md", "title: External", "See [[concepts/hub|Hub]].")
	writePage(t, dir, "concepts/orphan.md", "title: Orphan", "Nobody links here.")

	pages := ParseWikiPages(dir)
	findings := checkOrphanPages(dir, pages)

	for _, f := range findings {
		if f.Code == "W01" && (strings.Contains(f.File, "hub") || strings.Contains(f.File, "external")) {
			t.Errorf("aliased wikilink not resolved: unexpected W01 for %s", f.File)
		}
	}

	orphanFound := false
	for _, f := range findings {
		if f.Code == "W01" && strings.Contains(f.File, "orphan") {
			orphanFound = true
		}
	}
	if !orphanFound {
		t.Error("expected W01 finding for orphan page")
	}
}

func TestOrphanArchives(t *testing.T) {
	_ = setupWikiDir(t)
	chatID := int64(999999)

	// Create archive directory with a file not in meta
	archiveDir := filepath.Join(".", "archive", "context_999999")
	if err := os.MkdirAll(archiveDir, 0755); err != nil {
		t.Fatalf("failed to create archive directory: %v", err)
	}
	if err := os.WriteFile(filepath.Join(archiveDir, "untracked.jsonl"), []byte(""), 0644); err != nil {
		t.Fatalf("failed to write untracked archive: %v", err)
	}
	defer func() { _ = os.RemoveAll(filepath.Join(".", "archive", "context_999999")) }()

	meta := &Meta{CompiledFiles: []string{}}
	findings := checkOrphanArchives(chatID, meta)

	if len(findings) == 0 {
		t.Fatal("expected W02 finding for untracked archive file")
	}
	if findings[0].Code != "W02" {
		t.Fatalf("expected code W02, got %s", findings[0].Code)
	}
	if !strings.Contains(findings[0].File, "untracked.jsonl") {
		t.Fatalf("expected finding for untracked.jsonl, got: %s", findings[0].File)
	}
}

func TestOrphanArchives_AllCompiled(t *testing.T) {
	_ = setupWikiDir(t)
	chatID := int64(999998)

	archiveDir := filepath.Join(".", "archive", "context_999998")
	_ = os.MkdirAll(archiveDir, 0755)
	if err := os.WriteFile(filepath.Join(archiveDir, "tracked.jsonl"), []byte(""), 0644); err != nil {
		t.Fatalf("failed to write tracked archive: %v", err)
	}
	defer func() { _ = os.RemoveAll(filepath.Join(".", "archive", "context_999998")) }()

	meta := &Meta{CompiledFiles: []string{"tracked.jsonl"}}
	findings := checkOrphanArchives(chatID, meta)

	if len(findings) != 0 {
		t.Fatalf("expected no findings when all files compiled, got %d", len(findings))
	}
}

func TestStaleSources(t *testing.T) {
	dir := setupWikiDir(t)
	chatID := int64(999997)

	writePage(t, dir, "concepts/stale.md",
		`title: Stale
sources:
  - nonexistent.jsonl`,
		"Content.",
	)

	findings := checkStaleSources(chatID, ParseWikiPages(dir))

	if len(findings) == 0 {
		t.Fatal("expected W03 finding for stale source")
	}
	if findings[0].Code != "W03" {
		t.Fatalf("expected code W03, got %s", findings[0].Code)
	}
}

func TestMissingBacklinks(t *testing.T) {
	dir := setupWikiDir(t)

	// A links to B, but B does not link to A
	writePage(t, dir, "concepts/a.md", "title: A", "See [[concepts/b]].")
	writePage(t, dir, "concepts/b.md", "title: B", "B does not link back.")

	pages := ParseWikiPages(dir)
	findings := checkMissingBacklinks(dir, pages)

	if len(findings) == 0 {
		t.Fatal("expected S01 finding for missing backlink")
	}
	if findings[0].Code != "S01" {
		t.Fatalf("expected code S01, got %s", findings[0].Code)
	}
	if !strings.Contains(findings[0].Message, "does not link back") {
		t.Fatalf("expected backlink message, got: %s", findings[0].Message)
	}
}

func TestMissingBacklinks_MutualLinking(t *testing.T) {
	dir := setupWikiDir(t)

	writePage(t, dir, "concepts/a.md", "title: A", "See [[concepts/b]].")
	writePage(t, dir, "concepts/b.md", "title: B", "See [[concepts/a]].")

	pages := ParseWikiPages(dir)
	findings := checkMissingBacklinks(dir, pages)

	if len(findings) != 0 {
		t.Fatalf("expected no findings for mutual links, got %d: %v", len(findings), findings)
	}
}

func TestMissingBacklinks_BareWikilink(t *testing.T) {
	dir := setupWikiDir(t)

	// A links to B using bare wikilink (no subdir prefix), B does not link back
	writePage(t, dir, "concepts/a.md", "title: A", "See [[b]].")
	writePage(t, dir, "concepts/b.md", "title: B", "B does not link back.")

	pages := ParseWikiPages(dir)
	findings := checkMissingBacklinks(dir, pages)

	if len(findings) == 0 {
		t.Fatal("expected S01 finding for bare wikilink missing backlink")
	}
	if findings[0].Code != "S01" {
		t.Fatalf("expected code S01, got %s", findings[0].Code)
	}
	if !strings.Contains(findings[0].Message, "concepts/a") {
		t.Fatalf("expected finding to reference concepts/a, got: %s", findings[0].Message)
	}
	if !strings.Contains(findings[0].Message, "concepts/b") {
		t.Fatalf("expected finding to reference concepts/b, got: %s", findings[0].Message)
	}
}

func TestMissingBacklinks_BareWikilinkMutual(t *testing.T) {
	dir := setupWikiDir(t)

	// A and B link to each other using bare wikilinks
	writePage(t, dir, "concepts/a.md", "title: A", "See [[b]].")
	writePage(t, dir, "concepts/b.md", "title: B", "See [[a]].")

	pages := ParseWikiPages(dir)
	findings := checkMissingBacklinks(dir, pages)

	if len(findings) != 0 {
		t.Fatalf("expected no findings for mutual bare wikilinks, got %d: %v", len(findings), findings)
	}
}

func TestSparsePages(t *testing.T) {
	dir := setupWikiDir(t)

	// Write a page with very few words (below default threshold of 50)
	writePage(t, dir, "concepts/tiny.md", "title: Tiny", "One two three.")

	pages := ParseWikiPages(dir)
	findings := checkSparsePages(pages)

	if len(findings) == 0 {
		t.Fatal("expected S02 finding for sparse page")
	}
	if findings[0].Code != "S02" {
		t.Fatalf("expected code S02, got %s", findings[0].Code)
	}
	if !strings.Contains(findings[0].Message, "Sparse page") {
		t.Fatalf("expected sparse page message, got: %s", findings[0].Message)
	}
}

func TestReportFormat(t *testing.T) {
	findings := []LintFinding{
		{Severity: SeveritySuggestion, Code: "S01", File: "a.md", Message: "missing backlink"},
		{Severity: SeverityError, Code: "E01", File: "b.md", Message: "broken link"},
		{Severity: SeverityWarning, Code: "W01", File: "c.md", Message: "orphan"},
		{Severity: SeverityError, Code: "E02", File: "d.md", Message: "no frontmatter"},
	}

	report := FormatReport(findings)

	for _, section := range []string{"## Errors (2)", "## Warnings (1)", "## Suggestions (1)"} {
		if !strings.Contains(report, section) {
			t.Errorf("report missing section %q", section)
		}
	}

	if !strings.Contains(report, "Total issues: 4") {
		t.Errorf("report missing total count, got:\n%s", report)
	}

	// Check ordering within groups: E01 before E02
	e01Idx := strings.Index(report, "[E01]")
	e02Idx := strings.Index(report, "[E02]")
	if e01Idx == -1 || e02Idx == -1 || e01Idx > e02Idx {
		t.Errorf("expected E01 before E02 in report")
	}
}

func TestReportWrittenToFile(t *testing.T) {
	dir := setupWikiDir(t)

	findings := []LintFinding{
		{Severity: SeverityError, Code: "E01", File: "test.md", Message: "test finding"},
	}
	report := FormatReport(findings)

	if err := WriteReport(dir, report); err != nil {
		t.Fatalf("WriteReport failed: %v", err)
	}

	data, err := os.ReadFile(filepath.Join(dir, "_lint-report.md"))
	if err != nil {
		t.Fatalf("failed to read report file: %v", err)
	}

	if !strings.Contains(string(data), "Wiki Lint Report") {
		t.Errorf("report file content unexpected:\n%s", string(data))
	}
}

func TestEmptyWiki(t *testing.T) {
	dir := setupWikiDir(t)
	writeIndex(t, dir, nil)

	findings := RunStructuralChecks(dir)

	if len(findings) != 0 {
		t.Fatalf("expected no findings for empty wiki, got %d: %v", len(findings), findings)
	}
}

func TestIndexMissing(t *testing.T) {
	dir := setupWikiDir(t)
	// No index.md written
	writePage(t, dir, "concepts/go.md", "title: Go", "Content.")

	pages := ParseWikiPages(dir)
	index := ParseIndex(dir)
	findings := checkPageNotInIndex(pages, index)

	if len(findings) == 0 {
		t.Fatal("expected E03 for page when index.md is missing")
	}
}

func TestMetaMissing(t *testing.T) {
	dir := setupWikiDir(t)
	meta := ParseMeta(dir)

	if meta == nil {
		t.Fatal("ParseMeta should return non-nil for missing file")
	}
	if len(meta.CompiledFiles) != 0 {
		t.Fatalf("expected empty CompiledFiles, got %v", meta.CompiledFiles)
	}
}

func TestExtractChatID(t *testing.T) {
	tests := []struct {
		path string
		want int64
	}{
		{"/opt/wiki/12345", 12345},
		{"/opt/wiki/0", 0},
		{"/opt/wiki/-42", -42},
		{"/opt/wiki/notanid", 0},
	}
	for _, tt := range tests {
		got := extractChatID(tt.path)
		if got != tt.want {
			t.Errorf("extractChatID(%q) = %d, want %d", tt.path, got, tt.want)
		}
	}
}

func TestParseIndexRow(t *testing.T) {
	row := "| [[concepts/go]] | Go language | 2026-01-01 |"
	entry := parseIndexRow(row)
	if entry.Page != "concepts/go" {
		t.Fatalf("expected page 'concepts/go', got %q", entry.Page)
	}
}

func TestParseWikiPages_Frontmatter(t *testing.T) {
	dir := setupWikiDir(t)

	writePage(t, dir, "concepts/go.md",
		`title: Go
tags:
  - language
  - compiled
sources:
  - a.jsonl
created: 2026-01-01
updated: 2026-01-02`,
		"Go is a statically typed language. [[rust]] is another.",
	)

	pages := ParseWikiPages(dir)
	if len(pages) != 1 {
		t.Fatalf("expected 1 page, got %d", len(pages))
	}

	p := pages[0]
	if p.Title != "Go" {
		t.Errorf("expected title 'Go', got %q", p.Title)
	}
	if len(p.Tags) != 2 {
		t.Errorf("expected 2 tags, got %d", len(p.Tags))
	}
	if len(p.Wikilinks) != 1 || p.Wikilinks[0] != "rust" {
		t.Errorf("expected wikilink 'rust', got %v", p.Wikilinks)
	}
	if p.WordCount < 5 {
		t.Errorf("expected reasonable word count, got %d", p.WordCount)
	}
}

func TestFormatReport_Empty(t *testing.T) {
	report := FormatReport(nil)

	if !strings.Contains(report, "## Errors (0)") {
		t.Error("expected Errors (0) section")
	}
	if !strings.Contains(report, "Total issues: 0") {
		t.Error("expected total 0")
	}
}

func TestNewLinter_Interface(t *testing.T) {
	l := NewLinter()

	if l.Name() != "wiki_linter" {
		t.Errorf("expected name 'wiki_linter', got %q", l.Name())
	}
	if l.HasRequestScopedState() {
		t.Error("expected HasRequestScopedState to return false")
	}
	if l.ValidateParameters(nil) != nil {
		t.Error("expected ValidateParameters to return nil")
	}
	schema := l.GetOpenAISchema()
	if schema.Function == nil {
		t.Error("expected non-nil Function in schema")
	}
	if schema.Function.Name != "wiki_linter" {
		t.Errorf("expected schema name 'wiki_linter', got %q", schema.Function.Name)
	}
}
