package tgrouter

import (
	"bytes"
	"fmt"
	"strings"
	"testing"

	tgmd "github.com/hornwind/tg-harness/pkg/goldmark-tgmd"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
)

// splitLikeRouter runs the same two stages handleQueueResponse applies in
// markup modes: TGMD rendering, then mode-aware transport splitting.
func splitLikeRouter(t *testing.T, raw string) []transportChunk {
	t.Helper()
	var buf bytes.Buffer
	if err := tgmd.TGMD().Convert([]byte(raw), &buf); err != nil {
		t.Fatalf("tgmd convert: %v", err)
	}
	chunks, err := splitForTransport(buf.String(), tele.ModeMarkdownV2, transportChunkLimit)
	if err != nil {
		t.Fatalf("split: %v", err)
	}
	return chunks
}

func TestSplitterLineBreak_SoftBreakShortText(t *testing.T) {
	// Single \n within one paragraph (soft linebreak).
	// The markdown parser stores this in inline.Content, so it should survive.
	input := "Line1\nLine2"

	chunks := splitLikeRouter(t, input)
	require.Len(t, chunks, 1, "short text must produce exactly one chunk")

	assert.Contains(t, chunks[0].Text, "Line1\nLine2",
		"soft line break (\\n) must be preserved in the single chunk")
}

func TestSplitterLineBreak_ParagraphBreakShortText(t *testing.T) {
	// \n\n between two paragraphs must survive rendering and splitting.
	input := "Para1\n\nPara2"

	chunks := splitLikeRouter(t, input)
	require.Len(t, chunks, 1, "short text must produce exactly one chunk")

	assert.Contains(t, chunks[0].Text, "Para1\n\nPara2",
		"paragraph break (\\n\\n) must be preserved in the single chunk")
}

func TestSplitterLineBreak_LongTextMultipleParagraphs(t *testing.T) {
	// Build text with multiple paragraphs separated by \n\n.
	// Each paragraph is ~500 chars; 9 paragraphs ~= 4500+ chars total,
	// past the transport chunk limit.
	var parts []string
	for i := 1; i <= 9; i++ {
		parts = append(parts, fmt.Sprintf(
			"Paragraph %d: %s", i, strings.Repeat("abcdefghij", 50),
		))
	}
	input := strings.Join(parts, "\n\n")

	chunks := splitLikeRouter(t, input)
	require.GreaterOrEqual(t, len(chunks), 2,
		"long text must be split into multiple chunks")

	// Count how many \n\n survive across all chunks.
	totalOutput := strings.Join(chunkTexts(chunks), "\n<CHUNK_BOUNDARY>\n")
	paraBreaks := strings.Count(totalOutput, "\n\n")

	assert.Greater(t, paraBreaks, 0,
		"at least some \\n\\n paragraph breaks should survive in the chunks; "+
			"got 0 double-newlines in output:\n%s", totalOutput)
}

func TestSplitterLineBreak_LongTextSoftBreaks(t *testing.T) {
	// A single long stretch of lines joined by soft \n breaks that exceeds
	// the chunk limit; the \n separators must survive within chunks.
	var lines []string
	for i := 1; i <= 8; i++ {
		lines = append(lines, fmt.Sprintf(
			"Line %d: %s", i, strings.Repeat("abcdefghij", 50),
		))
	}
	input := strings.Join(lines, "\n")

	chunks := splitLikeRouter(t, input)
	require.GreaterOrEqual(t, len(chunks), 2,
		"long text must be split into multiple chunks")

	// Check that soft \n breaks are preserved within chunks (not just at boundaries).
	totalNewlines := 0
	for _, chunk := range chunks {
		totalNewlines += strings.Count(chunk.Text, "\n")
	}

	assert.Greater(t, totalNewlines, 0,
		"soft line breaks (\\n) should be preserved within chunks; "+
			"got %d newlines across %d chunks", totalNewlines, len(chunks))
}

func TestSplitterLineBreak_LongTextCodeBlocks(t *testing.T) {
	// Long text with a fenced code block containing \n: the fence stays
	// balanced per chunk and the code keeps its internal line breaks.
	prefix := strings.Repeat("Intro text here. ", 240) // ~4080 chars
	codeBlock := "```go\nfunc main() {\n\tfmt.Println(\"hello\")\n}\n```"
	input := prefix + "\n\n" + codeBlock

	chunks := splitLikeRouter(t, input)
	require.NotEmpty(t, chunks)

	// The code block content should contain internal \n characters.
	foundCodeNewlines := false
	for _, chunk := range chunks {
		if strings.Contains(chunk.Text, "```") && strings.Contains(chunk.Text, "func main()") {
			if strings.Contains(chunk.Text, "fmt.Println") && strings.Contains(chunk.Text, "\n") {
				foundCodeNewlines = true
			}
		}
	}

	assert.True(t, foundCodeNewlines,
		"code block internal line breaks must be preserved in the chunk")
}

func TestSplitterLineBreak_ParagraphBreakCount(t *testing.T) {
	// Three paragraphs separated by \n\n: the number of paragraph breaks
	// must survive rendering and splitting unchanged.
	input := "First paragraph here.\n\nSecond paragraph here.\n\nThird paragraph here."

	chunks := splitLikeRouter(t, input)
	require.Len(t, chunks, 1, "text under the chunk limit must produce one chunk")

	output := chunks[0].Text
	inputBreaks := strings.Count(input, "\n\n")
	outputBreaks := strings.Count(output, "\n\n")

	t.Logf("input \\n\\n count:  %d", inputBreaks)
	t.Logf("output \\n\\n count: %d", outputBreaks)
	t.Logf("output \\n count:   %d", strings.Count(output, "\n"))
	t.Logf("output text: %q", output)

	assert.Equal(t, inputBreaks, outputBreaks,
		"number of paragraph breaks (\\n\\n) must be preserved")
}
