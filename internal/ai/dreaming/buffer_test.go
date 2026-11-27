package dreaming

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// frozenClock pins the buffer clock so file-name generation, collision
// bumps, and tie-breaking are deterministic.
func frozenClock() time.Time {
	return time.Unix(0, 1700000000000000000)
}

func entryNames(entries []os.DirEntry) []string {
	names := make([]string, 0, len(entries))
	for _, e := range entries {
		names = append(names, e.Name())
	}
	return names
}

func fileNames(files []File) []string {
	names := make([]string, 0, len(files))
	for _, f := range files {
		names = append(names, f.Name)
	}
	return names
}

func TestBufferPublishAtomicImmutableUnique(t *testing.T) {
	root := t.TempDir()
	b := NewBuffer(root)
	b.now = frozenClock
	chat := int64(123456789)

	first, err := b.Publish(chat, KindCompaction, "first summary")
	require.NoError(t, err)
	second, err := b.Publish(chat, KindCompaction, "second summary")
	require.NoError(t, err)

	assert.True(t, finalNameRe.MatchString(first), "final name must follow the final grammar: %s", first)
	assert.True(t, finalNameRe.MatchString(second), "final name must follow the final grammar: %s", second)
	assert.NotEqual(t, first, second, "repeated publishes under one clock must yield unique names")

	// Each final file holds exactly its complete content; the earlier file
	// is immutable after the later publish.
	dir := b.chatDir(chat)
	for name, want := range map[string]string{first: "first summary", second: "second summary"} {
		data, err := os.ReadFile(filepath.Join(dir, name))
		require.NoError(t, err)
		assert.Equal(t, want, string(data))
	}

	files, err := b.ListFinal(chat)
	require.NoError(t, err)
	assert.Equal(t, []string{first, second}, fileNames(files), "equal timestamps keep publish order via the bumped names")

	// The chat folder is named by the exact canonical Telegram ID, never
	// prefixed.
	entries, err := os.ReadDir(root)
	require.NoError(t, err)
	assert.Equal(t, []string{strconv.FormatInt(chat, 10)}, entryNames(entries))
}

func TestBufferTempNeverInSnapshot(t *testing.T) {
	b := NewBuffer(t.TempDir())
	chat := int64(42)

	published, err := b.Publish(chat, KindTail, "tail summary")
	require.NoError(t, err)

	dir := b.chatDir(chat)
	// A crashed publication leaves a temporary; unrecognized files may also
	// appear in the folder. None of them may enter a snapshot.
	require.NoError(t, os.WriteFile(filepath.Join(dir, ".tmp-1700000000000000000-123.md"), []byte("partial"), 0o644))
	require.NoError(t, os.WriteFile(filepath.Join(dir, "notes.txt"), []byte("junk"), 0o644))
	require.NoError(t, os.WriteFile(filepath.Join(dir, "1700000000000000001-other.md"), []byte("unknown kind"), 0o644))
	require.NoError(t, os.WriteFile(filepath.Join(dir, "99999999999999999999999999-compaction.md"), []byte("oversized digits"), 0o644))

	files, err := b.ListFinal(chat)
	require.NoError(t, err)
	assert.Equal(t, []string{published}, fileNames(files), "only the published final file is listed")
}

func TestBufferNoOverwriteFinalName(t *testing.T) {
	root := t.TempDir()
	b := NewBuffer(root)
	b.now = frozenClock
	chat := int64(7)
	dir := filepath.Join(root, strconv.FormatInt(chat, 10))
	require.NoError(t, os.MkdirAll(dir, 0o755))

	// Occupy the exact final name the frozen clock would choose.
	hijacked := fmt.Sprintf("%d-compaction.md", frozenClock().UnixNano())
	require.NoError(t, os.WriteFile(filepath.Join(dir, hijacked), []byte("PRECIOUS"), 0o644))

	name, err := b.Publish(chat, KindCompaction, "new content")
	require.NoError(t, err)
	assert.NotEqual(t, hijacked, name, "the colliding name must be bumped, not reused")

	hijackedData, err := os.ReadFile(filepath.Join(dir, hijacked))
	require.NoError(t, err)
	assert.Equal(t, "PRECIOUS", string(hijackedData), "an existing final name must never be overwritten")

	newData, err := os.ReadFile(filepath.Join(dir, name))
	require.NoError(t, err)
	assert.Equal(t, "new content", string(newData))
}

func TestBufferTimestampOrderFullFilenameTiebreak(t *testing.T) {
	root := t.TempDir()
	chat := int64(9)
	dir := filepath.Join(root, strconv.FormatInt(chat, 10))
	require.NoError(t, os.MkdirAll(dir, 0o755))
	for _, name := range []string{
		"200-tail.md",
		"100-tail.md",
		"100-compaction.md",
		"50-compaction.md",
		".tmp-100-late.md",
	} {
		require.NoError(t, os.WriteFile(filepath.Join(dir, name), []byte("x"), 0o644))
	}

	b := NewBuffer(root)
	files, err := b.ListFinal(chat)
	require.NoError(t, err)
	assert.Equal(t, []string{
		"50-compaction.md",
		"100-compaction.md",
		"100-tail.md",
		"200-tail.md",
	}, fileNames(files), "timestamp order with the full filename breaking ties")

	assert.Equal(t, KindCompaction, files[1].Kind)
	assert.Equal(t, KindTail, files[2].Kind)
	assert.Equal(t, int64(100), files[1].CapturedAt)
}

func TestBufferValidityClassificationAllDefectClasses(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("chmod-based unreadability cannot be produced when running as root")
	}
	root := t.TempDir()
	chat := int64(11)
	dir := filepath.Join(root, strconv.FormatInt(chat, 10))
	require.NoError(t, os.MkdirAll(dir, 0o755))
	write := func(name string, data []byte, mode os.FileMode) {
		require.NoError(t, os.WriteFile(filepath.Join(dir, name), data, mode))
	}

	write("100-compaction.md", []byte("hello world"), 0o644)        // valid
	write("200-compaction.md", nil, 0o644)                          // empty (zero bytes)
	write("300-compaction.md", []byte(" \n\t "), 0o644)             // empty (whitespace only)
	write("400-compaction.md", []byte("text \xff\xfe more"), 0o644) // invalid UTF-8
	write("500-compaction.md", []byte("locked"), 0o000)             // unreadable (permissions)

	b := NewBuffer(root)
	results := b.Classify(chat, []string{
		"100-compaction.md",
		"600-compaction.md", // missing at read
		"200-compaction.md",
		"300-compaction.md",
		"400-compaction.md",
		"500-compaction.md",
	})
	require.Len(t, results, 6, "one result per input, order preserved")

	byName := make(map[string]Validity, len(results))
	for _, r := range results {
		byName[r.Filename] = r
	}

	assert.True(t, byName["100-compaction.md"].Valid)
	assert.Equal(t, "hello world", byName["100-compaction.md"].Content)

	assert.False(t, byName["600-compaction.md"].Valid)
	assert.Equal(t, DefectMissing, byName["600-compaction.md"].Reason)

	assert.False(t, byName["200-compaction.md"].Valid)
	assert.Equal(t, DefectEmpty, byName["200-compaction.md"].Reason)

	assert.False(t, byName["300-compaction.md"].Valid)
	assert.Equal(t, DefectEmpty, byName["300-compaction.md"].Reason, "whitespace-only content is an empty defect")

	assert.False(t, byName["400-compaction.md"].Valid)
	assert.Equal(t, DefectInvalidUTF8, byName["400-compaction.md"].Reason)

	assert.False(t, byName["500-compaction.md"].Valid)
	assert.Equal(t, DefectUnreadable, byName["500-compaction.md"].Reason)
}

func TestBufferWordCount(t *testing.T) {
	assert.Equal(t, 0, WordCount(""))
	assert.Equal(t, 0, WordCount("  \n\t "))
	assert.Equal(t, 3, WordCount(" one  two\nthree "))
}

func TestBufferDeletePerFileResults(t *testing.T) {
	b := NewBuffer(t.TempDir())
	chat := int64(13)

	keep, err := b.Publish(chat, KindCompaction, "keep")
	require.NoError(t, err)
	gone, err := b.Publish(chat, KindCompaction, "gone")
	require.NoError(t, err)
	tail, err := b.Publish(chat, KindTail, "tail content")
	require.NoError(t, err)

	outcomes := b.Delete(chat, []string{gone, "9999999999999999999-compaction.md"})
	require.Len(t, outcomes, 2)
	assert.Equal(t, gone, outcomes[0].Filename)
	assert.NoError(t, outcomes[0].Err)
	assert.NoError(t, outcomes[1].Err, "deleting an already-missing file is a successful no-op")

	files, err := b.ListFinal(chat)
	require.NoError(t, err)
	assert.Equal(t, []string{keep, tail}, fileNames(files))
}

func TestBufferPublishRejectsUnknownKind(t *testing.T) {
	b := NewBuffer(t.TempDir())
	_, err := b.Publish(21, Kind("other"), "content")
	require.Error(t, err)
	files, err := b.ListFinal(21)
	require.NoError(t, err)
	assert.Empty(t, files)
}
