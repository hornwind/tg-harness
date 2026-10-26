package toolsearch

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// The canonical tool-description document, relative to this package's
// directory: go test runs with the package dir as working directory.
const docPath = "../../../../features/tool-search/tool-description.md"

// docFence returns the body of the first fenced block under the given
// section, or subsection when nonempty, of the canonical document. The
// body is the block content verbatim: fence lines stripped, no leading
// or trailing newline, nothing trimmed inside, so any doc drift that
// changes the text fails the pin loudly.
func docFence(t *testing.T, section, subsection string) string {
	t.Helper()

	data, err := os.ReadFile(docPath)
	if err != nil {
		t.Fatalf("read canonical document %s: %v", docPath, err)
	}
	lines := strings.Split(string(data), "\n")

	sectionIdx := findLine(lines, fmt.Sprintf("## %s", section), 0, len(lines))
	if sectionIdx < 0 {
		t.Fatalf("canonical document has no section %q", section)
	}
	sectionEnd := sectionEndIdx(lines, sectionIdx+1)
	if subsection != "" {
		subIdx := findLine(lines, fmt.Sprintf("### %s", subsection), sectionIdx+1, sectionEnd)
		if subIdx < 0 {
			t.Fatalf("canonical document has no subsection %q in section %q", subsection, section)
		}
		sectionIdx = subIdx
	}
	body, ok := firstFenceBody(lines, sectionIdx+1, sectionEnd)
	if !ok {
		t.Fatalf("canonical document has no fenced block in section %q subsection %q", section, subsection)
	}
	return body
}

func findLine(lines []string, want string, from, to int) int {
	for i := from; i < to; i++ {
		if lines[i] == want {
			return i
		}
	}
	return -1
}

// sectionEndIdx returns the index of the next top-level section heading
// after from, or len(lines) when the section runs to the end of the file.
// Subsection headings ("### ") do not end a section.
func sectionEndIdx(lines []string, from int) int {
	for i := from; i < len(lines); i++ {
		if strings.HasPrefix(lines[i], "## ") {
			return i
		}
	}
	return len(lines)
}

// firstFenceBody returns the joined body lines of the first fenced block
// between from and to. Any fence language tag (text, json, bare) opens
// and closes the block.
func firstFenceBody(lines []string, from, to int) (string, bool) {
	for i := from; i < to; i++ {
		if !strings.HasPrefix(lines[i], "```") {
			continue
		}
		for j := i + 1; j < to; j++ {
			if strings.HasPrefix(lines[j], "```") {
				return strings.Join(lines[i+1:j], "\n"), true
			}
		}
		return "", false
	}
	return "", false
}

// assertJSONEqual decodes both JSON strings to any and compares the
// decoded values, so key order and whitespace differences do not matter.
func assertJSONEqual(t *testing.T, docJSON, codeJSON string) {
	t.Helper()
	var docVal, codeVal any
	require.NoError(t, json.Unmarshal([]byte(docJSON), &docVal))
	require.NoError(t, json.Unmarshal([]byte(codeJSON), &codeVal))
	assert.Equal(t, docVal, codeVal)
}

func TestSearchToolsDescriptionEqualsDoc(t *testing.T) {
	assert.Equal(t, docFence(t, "search_tools", "Description"), searchToolsDescription)
}

func TestSearchToolsParametersEqualsDoc(t *testing.T) {
	assertJSONEqual(t, docFence(t, "search_tools", "Parameters"), searchToolsParametersJSON)
}

func TestCallToolDescriptionEqualsDoc(t *testing.T) {
	assert.Equal(t, docFence(t, "call_tool", "Description"), callToolDescription)
}

func TestCallToolParametersEqualsDoc(t *testing.T) {
	assertJSONEqual(t, docFence(t, "call_tool", "Parameters"), callToolParametersJSON)
}

func TestCatalogGuardEqualsDoc(t *testing.T) {
	doc := docFence(t, "Catalog system message", "")
	// ENTRIES is a documentation placeholder for the rendered entries,
	// standing alone on its own line; the guard wraps around it.
	require.Contains(t, doc, "ENTRIES\n")
	remainder := strings.Replace(doc, "ENTRIES\n", "", 1)
	assert.Equal(t, remainder, fmt.Sprintf("%s%s", catalogGuardHeader, catalogGuardFooter))
}

func TestSummaryGenerationPromptEqualsDoc(t *testing.T) {
	assert.Equal(t, docFence(t, "Summary generation prompt", ""), summaryGenerationPrompt)
}

func TestSchemasDeclarationsUseCanonicalText(t *testing.T) {
	declarations := []struct {
		name        string
		tool        llms.Tool
		description string
		paramsJSON  string
		required    []any
	}{
		{
			name:        "search_tools",
			tool:        SearchToolsDeclaration(),
			description: searchToolsDescription,
			paramsJSON:  searchToolsParametersJSON,
			required:    []any{"query"},
		},
		{
			name:        "call_tool",
			tool:        CallToolDeclaration(),
			description: callToolDescription,
			paramsJSON:  callToolParametersJSON,
			required:    []any{"name", "arguments_json"},
		},
	}
	for _, d := range declarations {
		t.Run(d.name, func(t *testing.T) {
			assert.Equal(t, "function", d.tool.Type)
			require.NotNil(t, d.tool.Function)
			assert.Equal(t, d.name, d.tool.Function.Name)
			assert.Equal(t, d.description, d.tool.Function.Description)

			var wantParams map[string]any
			require.NoError(t, json.Unmarshal([]byte(d.paramsJSON), &wantParams))
			assert.Equal(t, wantParams, d.tool.Function.Parameters)
			assert.Equal(t, false, wantParams["additionalProperties"])
			assert.Equal(t, d.required, wantParams["required"])
		})
	}
}
