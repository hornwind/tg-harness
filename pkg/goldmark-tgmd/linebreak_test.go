package tgmd

import (
	"bytes"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestLineBreak verifies that the TGMD converter preserves \n line breaks
// across various markdown constructs. Each subtest converts an input
// containing \n and asserts the newline is not silently dropped.
func TestLineBreak(t *testing.T) {
	tests := []struct {
		name      string
		input     string
		assertion func(t *testing.T, output string)
	}{
		{
			name:  "two paragraphs separated by blank line",
			input: "Line1\n\nLine2",
			assertion: func(t *testing.T, output string) {
				assert.Contains(t, output, "Line1", "output must contain Line1")
				assert.Contains(t, output, "Line2", "output must contain Line2")
				assert.NotContains(t, output, "Line1Line2",
					"two paragraphs must be separated by at least one \\n, got: %q", output)
			},
		},
		{
			name:  "soft line break within paragraph (single newline)",
			input: "Line1\nLine2",
			assertion: func(t *testing.T, output string) {
				assert.NotContains(t, output, "Line1Line2",
					"soft line break (single \\n within a paragraph) must not be dropped; "+
						"expected a \\n between Line1 and Line2, got: %q", output)
			},
		},
		{
			name:  "multiple consecutive newlines between paragraphs",
			input: "Line1\n\n\nLine2",
			assertion: func(t *testing.T, output string) {
				assert.NotContains(t, output, "Line1Line2",
					"paragraphs separated by multiple \\n must not be concatenated, got: %q", output)
			},
		},
		{
			name:  "trailing newline at end of input",
			input: "Line1\n",
			assertion: func(t *testing.T, output string) {
				assert.True(t, strings.HasSuffix(output, "\n"),
					"input ending with \\n should produce output ending with \\n, got: %q", output)
			},
		},
		{
			name:  "list items separated by newlines",
			input: "- item1\n- item2\n- item3",
			assertion: func(t *testing.T, output string) {
				for _, item := range []string{"item1", "item2", "item3"} {
					assert.Contains(t, output, item, "output must contain %s", item)
				}
				assert.NotContains(t, output, "item1item2",
					"list items must be separated by \\n, got: %q", output)
				assert.NotContains(t, output, "item2item3",
					"list items must be separated by \\n, got: %q", output)
			},
		},
		{
			name:  "code block preserves internal newlines",
			input: "```go\nline1\nline2\n```",
			assertion: func(t *testing.T, output string) {
				assert.Contains(t, output, "line1", "output must contain line1")
				assert.Contains(t, output, "line2", "output must contain line2")
				assert.NotContains(t, output, "line1line2",
					"code block lines must not be concatenated, got: %q", output)
			},
		},
		{
			name:  "multi-line paragraph with three soft breaks",
			input: "First line\nSecond line\nThird line",
			assertion: func(t *testing.T, output string) {
				assert.NotContains(t, output, "First lineSecond line",
					"soft line break between first and second line must be preserved, got: %q", output)
				assert.NotContains(t, output, "Second lineThird line",
					"soft line break between second and third line must be preserved, got: %q", output)
			},
		},
		{
			name:  "hard line break (two trailing spaces) is preserved",
			input: "Line1  \nLine2",
			assertion: func(t *testing.T, output string) {
				assert.NotContains(t, output, "Line1Line2",
					"hard line break must be preserved, got: %q", output)
			},
		},
		{
			name:  "double newline produces literal \\n\\n in output",
			input: "Line1\n\nLine2",
			assertion: func(t *testing.T, output string) {
				assert.Contains(t, output, "Line1\n\nLine2",
					"double \\n must be preserved as literal \\n\\n in output, got: %q", output)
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
			t.Logf("Input:  %q", tt.input)
			t.Logf("Output: %q", output)
			tt.assertion(t, output)
		})
	}
}
