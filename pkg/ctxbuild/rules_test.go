package ctxbuild

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
)

// TestLoadRulesIndex_EmptyDirString: Cycle 1 -- dir == "" returns empty index,
// no error.
func TestLoadRulesIndex_EmptyDirString(t *testing.T) {
	idx, err := loadRulesIndex("", nil)
	if err != nil {
		t.Fatalf("expected nil error for empty dir, got %v", err)
	}
	if idx == nil {
		t.Fatal("expected non-nil index for empty dir")
	}
	if len(idx.Rules) != 0 {
		t.Fatalf("expected 0 rules, got %d", len(idx.Rules))
	}
}

// TestLoadRulesIndex_MissingDir: Cycle 2 -- nonexistent dir warns and returns
// empty index, no error.
func TestLoadRulesIndex_MissingDir(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "does-not-exist")
	idx, err := loadRulesIndex(dir, nil)
	if err != nil {
		t.Fatalf("expected nil error for missing dir, got %v", err)
	}
	if idx == nil {
		t.Fatal("expected non-nil index for missing dir")
	}
	if len(idx.Rules) != 0 {
		t.Fatalf("expected 0 rules, got %d", len(idx.Rules))
	}
}

// TestLoadRulesIndex_NoMarkdownFiles: Cycle 3 -- dir with no .md files returns
// empty index, no error.
func TestLoadRulesIndex_NoMarkdownFiles(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "notes.txt"), []byte("hi"), 0o644); err != nil {
		t.Fatal(err)
	}
	idx, err := loadRulesIndex(dir, nil)
	if err != nil {
		t.Fatalf("expected nil error, got %v", err)
	}
	if idx == nil {
		t.Fatal("expected non-nil index")
	}
	if len(idx.Rules) != 0 {
		t.Fatalf("expected 0 rules, got %d", len(idx.Rules))
	}
}

// TestLoadRulesIndex_SingleRule: Cycle 4 -- single rule loaded with name from
// filename stem and content read.
func TestLoadRulesIndex_SingleRule(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "alpha.md"), []byte("body-A"), 0o644); err != nil {
		t.Fatal(err)
	}
	idx, err := loadRulesIndex(dir, nil)
	if err != nil {
		t.Fatalf("expected nil error, got %v", err)
	}
	if len(idx.Rules) != 1 {
		t.Fatalf("expected 1 rule, got %d", len(idx.Rules))
	}
	if idx.Rules[0].Name != "alpha" {
		t.Errorf("expected name %q, got %q", "alpha", idx.Rules[0].Name)
	}
	if idx.Rules[0].Content != "body-A" {
		t.Errorf("expected content %q, got %q", "body-A", idx.Rules[0].Content)
	}
}

// TestLoadRulesIndex_LexicalOrdering: Cycle 5 -- rules sorted lexically by
// byte order (rule10 before rule2, NOT natural order).
func TestLoadRulesIndex_LexicalOrdering(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"rule1.md", "rule2.md", "rule10.md"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(name), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	idx, err := loadRulesIndex(dir, nil)
	if err != nil {
		t.Fatalf("expected nil error, got %v", err)
	}
	got := make([]string, len(idx.Rules))
	for i, r := range idx.Rules {
		got[i] = r.Name
	}
	want := []string{"rule1", "rule10", "rule2"}
	if !slices.Equal(got, want) {
		t.Fatalf("expected lexical order %v, got %v", want, got)
	}
}

// TestLoadRulesIndex_NonRecursive: Cycle 6 -- nested *.md files in
// subdirectories are ignored.
func TestLoadRulesIndex_NonRecursive(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "top.md"), []byte("top"), 0o644); err != nil {
		t.Fatal(err)
	}
	subdir := filepath.Join(dir, "subdir")
	if err := os.Mkdir(subdir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(subdir, "nested.md"), []byte("nested"), 0o644); err != nil {
		t.Fatal(err)
	}
	idx, err := loadRulesIndex(dir, nil)
	if err != nil {
		t.Fatalf("expected nil error, got %v", err)
	}
	if len(idx.Rules) != 1 {
		t.Fatalf("expected exactly 1 rule, got %d", len(idx.Rules))
	}
	if idx.Rules[0].Name != "top" {
		t.Errorf("expected single rule named %q, got %q", "top", idx.Rules[0].Name)
	}
}

// TestRulesToMessages_InjectionFormat: Cycle 10 -- injection format
// <rule name="NAME">\nCONTENT\n</rule> with system role; nil/empty returns nil.
func TestRulesToMessages_InjectionFormat(t *testing.T) {
	// nil or empty index returns nil.
	if msgs := rulesToMessages(nil); msgs != nil {
		t.Fatalf("expected nil for nil index, got %v", msgs)
	}
	if msgs := rulesToMessages(&RulesIndex{Rules: nil}); msgs != nil {
		t.Fatalf("expected nil for empty rules, got %v", msgs)
	}

	idx := &RulesIndex{
		Rules: []Rule{
			{Name: "a", Content: "AA"},
			{Name: "b", Content: "BB"},
		},
	}
	msgs := rulesToMessages(idx)
	if len(msgs) != 2 {
		t.Fatalf("expected 2 messages, got %d", len(msgs))
	}
	for i, tc := range []struct {
		name, content string
	}{
		{"a", "AA"},
		{"b", "BB"},
	} {
		if msgs[i] == nil {
			t.Fatalf("message %d is nil", i)
		}
		if msgs[i].Role != "system" {
			t.Errorf("msg %d: expected role %q, got %q", i, "system", msgs[i].Role)
		}
		want := fmt.Sprintf("<rule name=\"%s\">\n%s\n</rule>", tc.name, tc.content)
		if msgs[i].Text != want {
			t.Errorf("msg %d: expected text %q, got %q", i, want, msgs[i].Text)
		}
	}
}

// TestRulesToMessages_ProducesModelsMessages confirms the returned slice type
// is []*models.Message, guarding against accidental type drift.
func TestRulesToMessages_ProducesModelsMessages(t *testing.T) {
	idx := &RulesIndex{Rules: []Rule{{Name: "x", Content: "y"}}}
	got := rulesToMessages(idx)
	var _ []*models.Message = got //nolint:staticcheck // the explicit type is the assertion under test
	if len(got) != 1 {
		t.Fatalf("expected 1 message, got %d", len(got))
	}
}

// TestLoadRulesIndex_UnreadableFile_Error: Regression Lock 11 -- unreadable
// rule file returns a hard actionable error (fail-closed, does NOT skip).
func TestLoadRulesIndex_UnreadableFile_Error(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("file permission bits are not enforced on Windows")
	}

	dir := t.TempDir()
	badPath := filepath.Join(dir, "bad.md")
	if err := os.WriteFile(badPath, []byte("unreadable"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(badPath, 0o000); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(badPath, 0o644) })

	_, err := loadRulesIndex(dir, nil)
	if err == nil {
		t.Fatal("expected non-nil error for unreadable rule file")
	}
	msg := err.Error()
	if !strings.Contains(msg, "bad.md") {
		t.Errorf("error message must contain the filename %q; got: %s", "bad.md", msg)
	}
	if !strings.Contains(msg, dir) {
		t.Errorf("error message must contain the directory path %q; got: %s", dir, msg)
	}
}
