package filesystem

import (
	"fmt"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSplitDiffLinesPreservesFinalNewlineState(t *testing.T) {
	tests := []struct {
		name  string
		input string
		want  []string
	}{
		{name: "empty", input: "", want: nil},
		{name: "single unterminated", input: "a", want: []string{"a"}},
		{name: "single terminated", input: "a\n", want: []string{"a\n"}},
		{name: "mixed final newline", input: "a\nb", want: []string{"a\n", "b"}},
		{name: "blank terminated line", input: "a\n\n", want: []string{"a\n", "\n"}},
		{name: "only newline", input: "\n", want: []string{"\n"}},
		{name: "crlf preserved", input: "a\r\nb\r\n", want: []string{"a\r\n", "b\r\n"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, splitDiffLines(tc.input))
		})
	}
}

func TestUnifiedDiffFormatting(t *testing.T) {
	t.Run("simple replace", func(t *testing.T) {
		patch := unifiedDiff("dir/file.txt", "hello world\n", "hello universe\n")
		want := "--- dir/file.txt\toriginal\n+++ dir/file.txt\tmodified\n@@ -1 +1 @@\n-hello world\n+hello universe\n"
		assert.Equal(t, want, patch)
		diffTestValidatePatch(t, "dir/file.txt", "hello world\n", "hello universe\n", patch)
	})

	t.Run("no change", func(t *testing.T) {
		assert.Empty(t, unifiedDiff("dir/file.txt", "same\n", "same\n"))
		assert.Empty(t, unifiedDiff("dir/file.txt", "", ""))
	})

	t.Run("identical repetitive content returns empty", func(t *testing.T) {
		content := strings.Repeat("repeat line\n", 4000)
		var patch string
		err := fsTestRunWithTimeout(t, 10*time.Second, func() error {
			patch = unifiedDiff("dir/file.txt", content, content)
			return nil
		})
		require.NoError(t, err)
		assert.Empty(t, patch)
		output := formatFencedDiff("dir/file.txt", content, content)
		assert.Contains(t, output, "Index: dir/file.txt\n")
		assert.NotContains(t, output, "@@")
		assert.NotContains(t, output, "--- ")
	})

	t.Run("insert into empty file", func(t *testing.T) {
		patch := unifiedDiff("d", "", "new\n")
		assert.Contains(t, patch, "@@ -0,0 +1 @@\n+new\n")
		diffTestValidatePatch(t, "d", "", "new\n", patch)
	})

	t.Run("delete all lines", func(t *testing.T) {
		patch := unifiedDiff("d", "old\n", "")
		assert.Contains(t, patch, "@@ -1 +0,0 @@\n-old\n")
		diffTestValidatePatch(t, "d", "old\n", "", patch)
	})

	t.Run("context radius four", func(t *testing.T) {
		originalLines := make([]string, 12)
		modifiedLines := make([]string, 12)
		for i := range originalLines {
			originalLines[i] = fmt.Sprintf("line%d\n", i+1)
			modifiedLines[i] = originalLines[i]
		}
		modifiedLines[5] = "changed\n"
		original := strings.Join(originalLines, "")
		modified := strings.Join(modifiedLines, "")
		patch := unifiedDiff("d", original, modified)
		assert.Contains(t, patch, "@@ -2,9 +2,9 @@\n")
		assert.Contains(t, patch, "\n line2\n")
		assert.Contains(t, patch, "\n line10\n")
		assert.NotContains(t, patch, "\n line1\n")
		assert.NotContains(t, patch, "\n line11\n")
		diffTestValidatePatch(t, "d", original, modified, patch)
	})

	t.Run("two hunks share one header block", func(t *testing.T) {
		originalLines := make([]string, 30)
		modifiedLines := make([]string, 30)
		for i := range originalLines {
			originalLines[i] = fmt.Sprintf("line%d\n", i+1)
			modifiedLines[i] = originalLines[i]
		}
		modifiedLines[2] = "changed-a\n"
		modifiedLines[24] = "changed-b\n"
		original := strings.Join(originalLines, "")
		modified := strings.Join(modifiedLines, "")
		patch := unifiedDiff("d", original, modified)
		assert.Equal(t, 1, strings.Count(patch, "--- d\toriginal\n"))
		assert.Equal(t, 1, strings.Count(patch, "+++ d\tmodified\n"))
		assert.Equal(t, 2, strings.Count(patch, "@@ -"))
		diffTestValidatePatch(t, "d", original, modified, patch)
	})

	t.Run("newline-only changes", func(t *testing.T) {
		removeNewline := unifiedDiff("d", "a\n", "a")
		assert.Contains(t, removeNewline, "-a\n+a\n\\ No newline at end of file\n")
		diffTestValidatePatch(t, "d", "a\n", "a", removeNewline)

		addNewline := unifiedDiff("d", "a", "a\n")
		assert.Contains(t, addNewline, "-a\n\\ No newline at end of file\n+a\n")
		diffTestValidatePatch(t, "d", "a", "a\n", addNewline)
	})

	t.Run("repeated lines remain valid", func(t *testing.T) {
		original := "a\na\na\nb\nb\n"
		modified := "a\nb\nb\nb\na\n"
		patch := unifiedDiff("d", original, modified)
		require.NotEmpty(t, patch)
		diffTestValidatePatch(t, "d", original, modified, patch)
	})

	t.Run("unterminated context line marker", func(t *testing.T) {
		original := "line1\nline2\nline3"
		modified := "line1\nline4\nline3"
		patch := unifiedDiff("d", original, modified)
		assert.Contains(t, patch, " line3\n\\ No newline at end of file\n")
		diffTestValidatePatch(t, "d", original, modified, patch)
	})
}

func TestFormatFencedDiff(t *testing.T) {
	separator := strings.Repeat("=", 68)

	t.Run("empty diff has index block without headers", func(t *testing.T) {
		output := formatFencedDiff("dir/file.txt", "enabled = true\n", "enabled = true\n")
		want := fmt.Sprintf("```diff\nIndex: dir/file.txt\n%s\n```\n\n", separator)
		assert.Equal(t, want, output)
		assert.NotContains(t, output, "--- ")
		assert.NotContains(t, output, "@@")
	})

	t.Run("simple diff output", func(t *testing.T) {
		output := formatFencedDiff("dir/file.txt", "hello world\n", "hello universe\n")
		want := fmt.Sprintf(
			"```diff\nIndex: dir/file.txt\n%s\n--- dir/file.txt\toriginal\n+++ dir/file.txt\tmodified\n@@ -1 +1 @@\n-hello world\n+hello universe\n```\n\n",
			separator,
		)
		assert.Equal(t, want, output)
	})

	t.Run("fence grows past longest backtick run in patch", func(t *testing.T) {
		output := formatFencedDiff("dir/file.txt", "```\n", "````\n")
		assert.True(t, strings.HasPrefix(output, "`````diff\n"))
		assert.True(t, strings.HasSuffix(output, "`````\n\n"))
		assert.NotContains(t, output, "`````\n`````")
	})

	t.Run("fence grows past backtick run in index path", func(t *testing.T) {
		output := formatFencedDiff("dir/`````file.txt", "same\n", "same\n")
		assert.True(t, strings.HasPrefix(output, "``````diff\n"))
		assert.True(t, strings.HasSuffix(output, "``````\n\n"))
	})
}

func diffTestValidatePatch(t *testing.T, displayPath, original, modified, patch string) {
	t.Helper()
	require.NotEmpty(t, patch)
	lines := splitDiffLines(patch)
	require.GreaterOrEqual(t, len(lines), 3)
	require.Equal(t, fmt.Sprintf("--- %s\toriginal\n", displayPath), lines[0])
	require.Equal(t, fmt.Sprintf("+++ %s\tmodified\n", displayPath), lines[1])

	oldLines := splitDiffLines(original)
	newLines := splitDiffLines(modified)

	for i := 2; i < len(lines); {
		header := lines[i]
		require.True(t, strings.HasPrefix(header, "@@ "), "expected hunk header, got %q", header)
		fields := strings.Fields(header)
		require.Len(t, fields, 4, "malformed hunk header %q", header)
		oldSpec := strings.TrimPrefix(fields[1], "-")
		newSpec := strings.TrimPrefix(fields[2], "+")
		require.NotEqual(t, fields[1], oldSpec, "malformed old range in %q", header)
		require.NotEqual(t, fields[2], newSpec, "malformed new range in %q", header)
		oldStart, oldCount := diffTestParseRange(t, oldSpec)
		newStart, newCount := diffTestParseRange(t, newSpec)
		i++

		var hunkOld []string
		var hunkNew []string
		lastPrefix := byte(0)
		for i < len(lines) && !strings.HasPrefix(lines[i], "@@ ") {
			line := lines[i]
			require.NotEmpty(t, line, "unexpected empty patch line")
			switch {
			case line == "\\ No newline at end of file\n":
				require.NotZero(t, lastPrefix, "no-newline marker must follow a diff line")
				if lastPrefix == ' ' || lastPrefix == '-' {
					hunkOld[len(hunkOld)-1] = strings.TrimSuffix(hunkOld[len(hunkOld)-1], "\n")
				}
				if lastPrefix == ' ' || lastPrefix == '+' {
					hunkNew[len(hunkNew)-1] = strings.TrimSuffix(hunkNew[len(hunkNew)-1], "\n")
				}
			case line[0] == ' ':
				lastPrefix = ' '
				hunkOld = append(hunkOld, line[1:])
				hunkNew = append(hunkNew, line[1:])
			case line[0] == '-':
				lastPrefix = '-'
				hunkOld = append(hunkOld, line[1:])
			case line[0] == '+':
				lastPrefix = '+'
				hunkNew = append(hunkNew, line[1:])
			default:
				t.Fatalf("unexpected diff line prefix in %q", line)
			}
			i++
		}

		require.Len(t, hunkOld, oldCount, "old line count mismatch for hunk %q", header)
		require.Len(t, hunkNew, newCount, "new line count mismatch for hunk %q", header)
		require.GreaterOrEqual(t, oldStart, 0)
		require.LessOrEqual(t, oldStart+oldCount, len(oldLines))
		require.GreaterOrEqual(t, newStart, 0)
		require.LessOrEqual(t, newStart+newCount, len(newLines))
		require.Equal(t, oldLines[oldStart:oldStart+oldCount], hunkOld, "old hunk content mismatch")
		require.Equal(t, newLines[newStart:newStart+newCount], hunkNew, "new hunk content mismatch")
	}
}

func diffTestParseRange(t *testing.T, spec string) (startIndex, count int) {
	t.Helper()
	startText, countText, hasCount := strings.Cut(spec, ",")
	start, err := strconv.Atoi(startText)
	require.NoError(t, err)
	if !hasCount {
		require.GreaterOrEqual(t, start, 1)
		return start - 1, 1
	}
	count, err = strconv.Atoi(countText)
	require.NoError(t, err)
	require.GreaterOrEqual(t, count, 0)
	if count == 0 {
		return start, 0
	}
	require.GreaterOrEqual(t, start, 1)
	return start - 1, count
}
