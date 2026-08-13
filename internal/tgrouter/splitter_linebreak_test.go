package tgrouter

import (
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tmc/langchaingo/textsplitter"
)

// newRouterSplitter creates the exact same splitter configuration used in
// internal/tgrouter/router.go:888-893.
func newRouterSplitter() textsplitter.TextSplitter {
	return textsplitter.NewMarkdownTextSplitter(
		textsplitter.WithChunkSize(3800),
		textsplitter.WithKeepSeparator(true),
		textsplitter.WithCodeBlocks(true),
	)
}

func TestSplitterLineBreak_SoftBreakShortText(t *testing.T) {
	splitter := newRouterSplitter()

	// Single \n within one paragraph (soft linebreak).
	// The markdown parser stores this in inline.Content, so it should survive.
	input := "Line1\nLine2"

	chunks, err := splitter.SplitText(input)
	require.NoError(t, err)
	require.Len(t, chunks, 1, "short text must produce exactly one chunk")

	assert.Contains(t, chunks[0], "Line1\nLine2",
		"soft line break (\\n) must be preserved in the single chunk")
}

func TestSplitterLineBreak_ParagraphBreakShortText(t *testing.T) {
	splitter := newRouterSplitter()

	// \n\n between two paragraphs.
	// BUG: joinSnippet (markdown_splitter.go:632) joins paragraphs with a
	// single \n, silently reducing \n\n to \n.
	input := "Para1\n\nPara2"

	chunks, err := splitter.SplitText(input)
	require.NoError(t, err)
	require.Len(t, chunks, 1, "short text must produce exactly one chunk")

	assert.Contains(t, chunks[0], "Para1\n\nPara2",
		"paragraph break (\\n\\n) must be preserved in the single chunk")
}

func TestSplitterLineBreak_LongTextMultipleParagraphs(t *testing.T) {
	splitter := newRouterSplitter()

	// Build text with multiple paragraphs separated by \n\n.
	// Each paragraph is ~500 chars; 9 paragraphs ~= 4500+ chars total,
	// which exceeds chunkSize(3800) + chunkOverlap(100) = 3900.
	var parts []string
	for i := 1; i <= 9; i++ {
		parts = append(parts, fmt.Sprintf(
			"Paragraph %d: %s", i, strings.Repeat("abcdefghij", 50),
		))
	}
	input := strings.Join(parts, "\n\n")

	chunks, err := splitter.SplitText(input)
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(chunks), 2,
		"long text must be split into multiple chunks")

	// Count how many \n\n survive across all chunks.
	totalOutput := strings.Join(chunks, "\n<CHUNK_BOUNDARY>\n")
	paraBreaks := strings.Count(totalOutput, "\n\n")

	assert.Greater(t, paraBreaks, 0,
		"at least some \\n\\n paragraph breaks should survive in the chunks; "+
			"got 0 double-newlines in output:\n%s", totalOutput)
}

func TestSplitterLineBreak_LongTextSoftBreaks(t *testing.T) {
	splitter := newRouterSplitter()

	// Single long paragraph with soft \n breaks that exceeds 3900 chars.
	// This triggers the RecursiveCharacter secondSplitter.
	// The \n separators should survive within chunks.
	var lines []string
	for i := 1; i <= 8; i++ {
		lines = append(lines, fmt.Sprintf(
			"Line %d: %s", i, strings.Repeat("abcdefghij", 50),
		))
	}
	input := strings.Join(lines, "\n")

	chunks, err := splitter.SplitText(input)
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(chunks), 2,
		"long text must be split into multiple chunks")

	// Check that soft \n breaks are preserved within chunks (not just at boundaries).
	totalNewlines := 0
	for _, chunk := range chunks {
		totalNewlines += strings.Count(chunk, "\n")
	}

	assert.Greater(t, totalNewlines, 0,
		"soft line breaks (\\n) should be preserved within chunks; "+
			"got %d newlines across %d chunks", totalNewlines, len(chunks))
}

func TestSplitterLineBreak_LongTextCodeBlocks(t *testing.T) {
	splitter := newRouterSplitter()

	// Long text with a fenced code block containing \n.
	// onMDFence (markdown_splitter.go:599) preserves \n inside code:
	//   fmt.Sprintf("\n```%s\n%s```\n", fence.Params, fence.Content)
	prefix := strings.Repeat("Intro text here. ", 240) // ~3840 chars
	codeBlock := "```go\nfunc main() {\n\tfmt.Println(\"hello\")\n}\n```"
	input := prefix + "\n\n" + codeBlock

	chunks, err := splitter.SplitText(input)
	require.NoError(t, err)
	require.NotEmpty(t, chunks)

	// The code block content should contain internal \n characters.
	foundCodeNewlines := false
	for _, chunk := range chunks {
		if strings.Contains(chunk, "```") && strings.Contains(chunk, "func main()") {
			if strings.Contains(chunk, "fmt.Println") && strings.Contains(chunk, "\n") {
				foundCodeNewlines = true
			}
		}
	}

	assert.True(t, foundCodeNewlines,
		"code block internal line breaks must be preserved in the chunk")
}

func TestSplitterLineBreak_ParagraphBreakCount(t *testing.T) {
	splitter := newRouterSplitter()

	// Three paragraphs separated by \n\n.
	// Verify exactly how many \n\n survive.
	input := "First paragraph here.\n\nSecond paragraph here.\n\nThird paragraph here."

	chunks, err := splitter.SplitText(input)
	require.NoError(t, err)
	require.Len(t, chunks, 1, "text under 3800 chars must produce one chunk")

	output := chunks[0]
	inputBreaks := strings.Count(input, "\n\n")
	outputBreaks := strings.Count(output, "\n\n")

	t.Logf("input \\n\\n count:  %d", inputBreaks)
	t.Logf("output \\n\\n count: %d", outputBreaks)
	t.Logf("output \\n count:   %d", strings.Count(output, "\n"))
	t.Logf("output text: %q", output)

	assert.Equal(t, inputBreaks, outputBreaks,
		"number of paragraph breaks (\\n\\n) must be preserved")
}
