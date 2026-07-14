package ctxbuild

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
)

// emptyRulesSHA is the SHA-256 of zero input bytes (the constant baseline
// returned by computeRulesSHA(nil) and by every empty-index path).
func emptyRulesSHA() string {
	h := sha256.New()
	return hex.EncodeToString(h.Sum(nil))
}

// TestLoadRulesIndex_EmptyDirString: Cycle 1 -- dir == "" returns empty index,
// constant SHA, no error.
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
	want := emptyRulesSHA()
	if idx.SHA != want {
		t.Fatalf("expected constant SHA %q, got %q", want, idx.SHA)
	}
}

// TestLoadRulesIndex_MissingDir: Cycle 2 -- nonexistent dir warns and returns
// empty index with constant SHA, no error.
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
	want := emptyRulesSHA()
	if idx.SHA != want {
		t.Fatalf("expected constant SHA %q, got %q", want, idx.SHA)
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
	want := emptyRulesSHA()
	if idx.SHA != want {
		t.Fatalf("expected constant SHA %q, got %q", want, idx.SHA)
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
	if idx.SHA == "" {
		t.Error("expected non-empty SHA")
	}
	if idx.SHA == emptyRulesSHA() {
		t.Error("expected SHA to differ from constant empty SHA")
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

// TestComputeRulesSHA_Stable: Regression Lock 7 -- SHA is deterministic across
// calls with the same input.
func TestComputeRulesSHA_Stable(t *testing.T) {
	rules := []Rule{
		{Name: "a", Content: "AA"},
		{Name: "b", Content: "BB"},
	}
	sha1 := computeRulesSHA(rules)
	sha2 := computeRulesSHA(rules)
	if sha1 != sha2 {
		t.Fatalf("expected stable SHA, got %q then %q", sha1, sha2)
	}

	// Loading the same directory twice should produce the same SHA.
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "a.md"), []byte("AA"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "b.md"), []byte("BB"), 0o644); err != nil {
		t.Fatal(err)
	}
	idx1, err := loadRulesIndex(dir, nil)
	if err != nil {
		t.Fatalf("first load: %v", err)
	}
	idx2, err := loadRulesIndex(dir, nil)
	if err != nil {
		t.Fatalf("second load: %v", err)
	}
	if idx1.SHA != idx2.SHA {
		t.Fatalf("expected same SHA on repeated loads, got %q then %q", idx1.SHA, idx2.SHA)
	}
}

// TestComputeRulesSHA_ChangesOnMutation: Regression Lock 8 -- SHA differs on
// content edit, file add, and file remove.
func TestComputeRulesSHA_ChangesOnMutation(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "r1.md"), []byte("one"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "r2.md"), []byte("two"), 0o644); err != nil {
		t.Fatal(err)
	}

	baseline, err := loadRulesIndex(dir, nil)
	if err != nil {
		t.Fatalf("baseline load: %v", err)
	}

	// (a) edit one file's body.
	if err := os.WriteFile(filepath.Join(dir, "r1.md"), []byte("ONE-EDITED"), 0o644); err != nil {
		t.Fatal(err)
	}
	afterEdit, err := loadRulesIndex(dir, nil)
	if err != nil {
		t.Fatalf("after edit: %v", err)
	}
	if afterEdit.SHA == baseline.SHA {
		t.Error("expected SHA to change after editing a file body")
	}

	// Reset r1 and add a new .md file.
	if err := os.WriteFile(filepath.Join(dir, "r1.md"), []byte("one"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "r3.md"), []byte("three"), 0o644); err != nil {
		t.Fatal(err)
	}
	afterAdd, err := loadRulesIndex(dir, nil)
	if err != nil {
		t.Fatalf("after add: %v", err)
	}
	if afterAdd.SHA == baseline.SHA {
		t.Error("expected SHA to change after adding a file")
	}

	// Remove r3 and one of the original files.
	if err := os.Remove(filepath.Join(dir, "r3.md")); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(dir, "r2.md")); err != nil {
		t.Fatal(err)
	}
	afterRemove, err := loadRulesIndex(dir, nil)
	if err != nil {
		t.Fatalf("after remove: %v", err)
	}
	if afterRemove.SHA == baseline.SHA {
		t.Error("expected SHA to change after removing files")
	}
}

// TestComputeRulesSHA_PreImageFormat: Cycle 9 -- pins the exact pre-image
// separator format "<name>\n---\n<content>\n===\n" per spec lines 447-448.
func TestComputeRulesSHA_PreImageFormat(t *testing.T) {
	// Single rule: pre-image is "alpha\n---\nbody-A\n===\n".
	h := sha256.New()
	h.Write([]byte("alpha\n---\nbody-A\n===\n"))
	wantSingle := hex.EncodeToString(h.Sum(nil))

	gotSingle := computeRulesSHA([]Rule{{Name: "alpha", Content: "body-A"}})
	if gotSingle != wantSingle {
		t.Fatalf("single-rule pre-image mismatch:\n  want %q (sha of \"alpha\\n---\\nbody-A\\n===\\n\")\n  got  %q", wantSingle, gotSingle)
	}

	// Two-rule case: concatenation order is alpha then beta.
	h2 := sha256.New()
	h2.Write([]byte("alpha\n---\nbody-A\n===\n"))
	h2.Write([]byte("beta\n---\nbody-B\n===\n"))
	wantTwo := hex.EncodeToString(h2.Sum(nil))

	gotTwo := computeRulesSHA([]Rule{
		{Name: "alpha", Content: "body-A"},
		{Name: "beta", Content: "body-B"},
	})
	if gotTwo != wantTwo {
		t.Fatalf("two-rule pre-image mismatch:\n  want %q\n  got  %q", wantTwo, gotTwo)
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
	var got []*models.Message = rulesToMessages(idx)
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
