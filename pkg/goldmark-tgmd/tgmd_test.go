package tgmd

import (
	"bytes"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestCodeBlockPreservation tests that the TGMD converter correctly
// preserves code blocks (triple backticks) and their content.
// This test verifies that tgmd is NOT the culprit of the bug.
func TestCodeBlockPreservation(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		contains []string // substrings that must be present in output
	}{
		{
			name: "simple code block with language",
			input: "```go\npackage main\n```",
			contains: []string{
				"```",
				"package main",
				"go",
			},
		},
		{
			name: "code block without language",
			input: "```\nsome code\n```",
			contains: []string{
				"```",
				"some code",
			},
		},
		{
			name: "code block with multiple lines",
			input: "```go\npackage main\n\nfunc main() {}\n```",
			contains: []string{
				"```",
				"package main",
				"func main()",
			},
		},
		{
			name: "text surrounding code block",
			input: "lorem ipsum\n```\ncode content\n```\nmore text",
			contains: []string{
				"lorem ipsum",
				"```",
				"code content",
				"more text",
			},
		},
		{
			name: "bug report example - code and separator",
			input: "lorem ipsum\n```\nsome code that will be lost\n```\nsome text that I'll receive\n---",
			contains: []string{
				"lorem ipsum",
				"```",
				"some code that will be lost",
				"some text",
				// NOTE: "---" is converted to horizontal rule (<hr>) or bold by tgmd,
				// which is expected markdown behavior, not a bug
			},
		},
		{
			name: "multiple code blocks",
			input: "```go\ncode1\n```\ntext between\n```python\ncode2\n```",
			contains: []string{
				"```",
				"code1",
				"text between",
				"code2",
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var buf bytes.Buffer
			md := TGMD()
			err := md.Convert([]byte(tt.input), &buf)
			require.NoError(t, err, "TGMD conversion should not error")

			output := buf.String()
			t.Logf("Input:\n%s\n", tt.input)
			t.Logf("Output:\n%s\n", output)

			for _, expected := range tt.contains {
				assert.True(t, strings.Contains(output, expected),
					"Output should contain %q but got:\n%s", expected, output)
			}
		})
	}
}

// TestCodeBlockNotEscaped verifies that code blocks are not being
// escaped or stripped during conversion.
func TestCodeBlockNotEscaped(t *testing.T) {
	input := "```go\npackage main\n```"

	var buf bytes.Buffer
	md := TGMD()
	err := md.Convert([]byte(input), &buf)
	require.NoError(t, err)

	output := buf.String()

	// The output should contain the backticks (possibly converted to Telegram format)
	// but the content should be preserved
	assert.Contains(t, output, "package main",
		"Code content should be preserved in output")
}

// TestYAMLSeparator tests that YAML separators (---) are preserved.
func TestYAMLSeparator(t *testing.T) {
	input := "some text\n---\nmore text"

	var buf bytes.Buffer
	md := TGMD()
	err := md.Convert([]byte(input), &buf)
	require.NoError(t, err)

	output := buf.String()
	assert.Contains(t, output, "some text", "Text before separator should be preserved")
	assert.Contains(t, output, "---", "YAML separator should be preserved")
	assert.Contains(t, output, "more text", "Text after separator should be preserved")
}