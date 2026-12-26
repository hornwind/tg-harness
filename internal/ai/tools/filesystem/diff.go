package filesystem

import (
	"fmt"
	"strings"

	"github.com/pmezard/go-difflib/difflib"
)

const diffContextLines = 4

// splitDiffLines splits text into lines that keep their trailing "\n"; only an
// unterminated final line lacks one, so newline-only changes stay visible.
func splitDiffLines(text string) []string {
	if text == "" {
		return nil
	}
	lines := make([]string, 0, strings.Count(text, "\n")+1)
	for len(text) > 0 {
		idx := strings.IndexByte(text, '\n')
		if idx < 0 {
			lines = append(lines, text)
			break
		}
		lines = append(lines, text[:idx+1])
		text = text[idx+1:]
	}
	return lines
}

// unifiedDiff formats a unified diff with headers emitted once before the
// first hunk, four lines of context, standard 1-based ranges, and no-newline
// markers for unterminated final lines. It returns an empty string when the
// content has no line changes.
func unifiedDiff(displayPath, original, modified string) string {
	if original == modified {
		return ""
	}
	oldLines := splitDiffLines(original)
	newLines := splitDiffLines(modified)
	matcher := difflib.NewMatcherWithJunk(oldLines, newLines, false, nil)
	groups := matcher.GetGroupedOpCodes(diffContextLines)
	if len(groups) == 0 {
		return ""
	}

	var builder strings.Builder
	fmt.Fprintf(&builder, "--- %s\toriginal\n+++ %s\tmodified\n", displayPath, displayPath)
	for _, group := range groups {
		first := group[0]
		last := group[len(group)-1]
		fmt.Fprintf(
			&builder,
			"@@ -%s +%s @@\n",
			formatDiffRange(first.I1, last.I2),
			formatDiffRange(first.J1, last.J2),
		)
		for _, op := range group {
			switch op.Tag {
			case 'e':
				for _, line := range oldLines[op.I1:op.I2] {
					writeDiffLine(&builder, ' ', line)
				}
			case 'd':
				for _, line := range oldLines[op.I1:op.I2] {
					writeDiffLine(&builder, '-', line)
				}
			case 'i':
				for _, line := range newLines[op.J1:op.J2] {
					writeDiffLine(&builder, '+', line)
				}
			case 'r':
				for _, line := range oldLines[op.I1:op.I2] {
					writeDiffLine(&builder, '-', line)
				}
				for _, line := range newLines[op.J1:op.J2] {
					writeDiffLine(&builder, '+', line)
				}
			}
		}
	}
	return builder.String()
}

func formatDiffRange(start, stop int) string {
	length := stop - start
	if length == 0 {
		return fmt.Sprintf("%d,0", start)
	}
	if length == 1 {
		return fmt.Sprintf("%d", start+1)
	}
	return fmt.Sprintf("%d,%d", start+1, length)
}

func writeDiffLine(builder *strings.Builder, prefix byte, line string) {
	builder.WriteByte(prefix)
	builder.WriteString(line)
	if !strings.HasSuffix(line, "\n") {
		builder.WriteString("\n\\ No newline at end of file\n")
	}
}

// formatFencedDiff wraps the Index header, 68 "=" separator, and unified diff
// in an adaptive backtick diff fence that grows past the longest backtick run
// in the wrapped content and ends with a blank line.
func formatFencedDiff(displayPath, original, modified string) string {
	patch := unifiedDiff(displayPath, original, modified)
	indexBlock := fmt.Sprintf(
		"Index: %s\n%s\n%s",
		displayPath,
		strings.Repeat("=", 68),
		patch,
	)
	fence := strings.Repeat("`", max(3, longestBacktickRun(indexBlock)+1))
	return fmt.Sprintf("%sdiff\n%s%s\n\n", fence, indexBlock, fence)
}

func longestBacktickRun(text string) int {
	longest := 0
	current := 0
	for i := 0; i < len(text); i++ {
		if text[i] == '`' {
			current++
			if current > longest {
				longest = current
			}
			continue
		}
		current = 0
	}
	return longest
}
