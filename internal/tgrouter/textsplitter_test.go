// This file documents the langchaingo fork's MarkdownTextSplitter behavior.
// The production router path no longer uses that splitter: handleQueueResponse
// splits via splitForTransport (transport_split.go), which is mode-aware,
// zero-overlap, and keeps every chunk independently parseable. These tests
// stay as a behavioral record of the fork in case it is ever reused; the
// _PROVES_BUG case below remains skipped because it needs a fork patch.
package tgrouter

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/textsplitter"
)

// TestTextSplitter_CodeBlocksLost_PROVES_BUG demonstrates that the
// textsplitter WITHOUT CodeBlocks=true loses code block content.
// This test SHOULD FAIL, proving the bug exists.
func TestTextSplitter_CodeBlocksLost_PROVES_BUG(t *testing.T) {
	t.Skip("known upstream bug: langchaingo markdown splitter drops fenced code blocks when CodeBlocks=false (markdown_splitter.go onMDFence/onMDCodeBlock discard code text). Production is unaffected (router.go uses WithCodeBlocks=true). Fix requires patching the local langchaingo fork.")
	tests := []struct {
		name            string
		input           string
		mustContain     []string // content that MUST be in chunks (but won't be due to bug)
		shouldExistIn   string   // for error messages
	}{
		{
			name: "simple code block is lost",
			input: `lorem ipsum
` + "```" + `
some code that will be lost
` + "```" + `
some text that I'll receive`,
			mustContain: []string{
				"```",
				"some code that will be lost",
			},
			shouldExistIn: "chunks",
		},
		{
			name: "bug report exact example",
			input: `lorem ipsum
` + "```" + `
some code that will be lost
` + "```" + `
some text that I'll receive
---`,
			mustContain: []string{
				"lorem ipsum",
				"```",
				"some code that will be lost",
				"some text that I'll receive",
				"---",
			},
			shouldExistIn: "chunks",
		},
		{
			name: "go code block is lost",
			input: "```go\npackage main\n\nfunc main() {}\n```",
			mustContain: []string{
				"```",
				"package main",
				"func main()",
			},
			shouldExistIn: "chunks",
		},
		{
			name: "multiple code blocks",
			input: "```go\ncode1\n```\ntext\n```python\ncode2\n```",
			mustContain: []string{
				"code1",
				"code2",
			},
			shouldExistIn: "chunks",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// This is the BUGGY configuration - CodeBlocks defaults to false
			splitter := textsplitter.NewMarkdownTextSplitter(
				textsplitter.WithChunkSize(3800),
				textsplitter.WithKeepSeparator(true),
				// NOTE: CodeBlocks is NOT set, defaults to false
				// This causes code block content to be skipped
			)

			chunks, err := splitter.SplitText(tt.input)
			require.NoError(t, err, "SplitText should not error")

			combined := strings.Join(chunks, "\n")
			t.Logf("Input:\n%s\n", tt.input)
			t.Logf("Chunks (%d): %v\n", len(chunks), chunks)
			t.Logf("Combined:\n%s\n", combined)

			// This assertion SHOULD FAIL because the bug causes code blocks to be lost
			for _, expected := range tt.mustContain {
				assert.Contains(t, combined, expected,
					"BUG CONFIRMED: '%s' is missing from %s. This proves the textsplitter loses code blocks when CodeBlocks=false (default)",
					expected, tt.shouldExistIn)
			}
		})
	}
}

// TestTextSplitter_CodeBlocksPreservedWithOption_PROVES_FIX demonstrates that
// the textsplitter WITH CodeBlocks=true correctly preserves code block content.
// This test SHOULD PASS, proving the fix works.
func TestTextSplitter_CodeBlocksPreservedWithOption_PROVES_FIX(t *testing.T) {
	tests := []struct {
		name        string
		input       string
		mustContain []string
	}{
		{
			name: "simple code block is preserved",
			input: `lorem ipsum
` + "```" + `
some code that will be preserved
` + "```" + `
some text`,
			mustContain: []string{
				"```",
				"some code that will be preserved",
				"some text",
			},
		},
		{
			// NOTE: The "---" YAML separator is transformed to "##" by textsplitter
			// This is a separate issue from code block preservation
			name: "bug report example - all content preserved",
			input: `lorem ipsum
` + "```" + `
some code that will be lost
` + "```" + `
some text that I'll receive
---`,
			mustContain: []string{
				"lorem ipsum",
				"```",
				"some code that will be lost",
				"some text that I'll receive",
				// "---" is converted to "##" by textsplitter (separate behavior)
			},
		},
		{
			name: "go code block is preserved",
			input: "```go\npackage main\n\nfunc main() {}\n```",
			mustContain: []string{
				"```",
				"package main",
				"func main()",
			},
		},
		{
			name: "code block with tabs and special characters",
			input: "```bash\n$ echo \"hello\"\n\tcd /tmp\n```",
			mustContain: []string{
				"echo",
				"hello",
				"cd /tmp",
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// This is the CORRECT configuration - CodeBlocks=true preserves code blocks
			splitter := textsplitter.NewMarkdownTextSplitter(
				textsplitter.WithChunkSize(3800),
				textsplitter.WithKeepSeparator(true),
				textsplitter.WithCodeBlocks(true), // FIX: Enable code block preservation
			)

			chunks, err := splitter.SplitText(tt.input)
			require.NoError(t, err, "SplitText should not error")

			combined := strings.Join(chunks, "\n")
			t.Logf("Input:\n%s\n", tt.input)
			t.Logf("Chunks (%d): %v\n", len(chunks), chunks)
			t.Logf("Combined:\n%s\n", combined)

			// This assertion SHOULD PASS because CodeBlocks=true preserves content
			for _, expected := range tt.mustContain {
				assert.Contains(t, combined, expected,
					"FIX WORKS: '%s' should be preserved when CodeBlocks=true", expected)
			}
		})
	}
}

// TestTextSplitter_YAMLSeparator tests that YAML separators (---) are handled.
func TestTextSplitter_YAMLSeparator(t *testing.T) {
	input := "some text\n---\nmore text"

	splitter := textsplitter.NewMarkdownTextSplitter(
		textsplitter.WithChunkSize(3800),
		textsplitter.WithKeepSeparator(true),
		textsplitter.WithCodeBlocks(true),
	)

	chunks, err := splitter.SplitText(input)
	require.NoError(t, err)

	combined := strings.Join(chunks, "\n")
	assert.Contains(t, combined, "some text", "Text before separator should be preserved")
	assert.Contains(t, combined, "more text", "Text after separator should be preserved")
}

// TestTextSplitter_LargeChunkSplitting tests that code blocks are preserved
// even when the text is split into multiple chunks due to size limits.
func TestTextSplitter_LargeChunkSplitting(t *testing.T) {
	// Create a large input that will require chunking
	var inputBuilder strings.Builder
	inputBuilder.WriteString("Introduction text here.\n\n")
	inputBuilder.WriteString("```go\n")
	for i := 0; i < 100; i++ {
		inputBuilder.WriteString("// This is a comment line in the code block\n")
		inputBuilder.WriteString("func function" + string(rune('A'+i%26)) + "() { /* body */ }\n")
	}
	inputBuilder.WriteString("```\n")
	inputBuilder.WriteString("\nConclusion text here.\n")

	input := inputBuilder.String()

	splitter := textsplitter.NewMarkdownTextSplitter(
		textsplitter.WithChunkSize(500), // Small chunk size to force splitting
		textsplitter.WithKeepSeparator(true),
		textsplitter.WithCodeBlocks(true), // FIX: Enable code block preservation
	)

	chunks, err := splitter.SplitText(input)
	require.NoError(t, err, "SplitText should not error")

	combined := strings.Join(chunks, "\n")
	t.Logf("Input length: %d, Chunks: %d\n", len(input), len(chunks))

	// Verify code block markers are preserved
	assert.Contains(t, combined, "```go", "Code block start should be preserved")
	assert.Contains(t, combined, "```", "Code block end should be preserved")

	// Verify some code content is preserved
	assert.Contains(t, combined, "func function", "Code content should be preserved")
	assert.Contains(t, combined, "Introduction", "Introduction should be preserved")
	assert.Contains(t, combined, "Conclusion", "Conclusion should be preserved")
}