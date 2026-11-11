package embedder

import "strings"

// PrepareSingle mirrors upstream single-item preparation: newlines become
// spaces. Entity descriptions use it for both stored vectors and resolution
// queries. Edge facts, community names and search queries also use it.
func PrepareSingle(text string) string {
	return strings.ReplaceAll(text, "\n", " ")
}

// PrepareBatchItem preserves the supplied text without newline replacement.
func PrepareBatchItem(text string) string { return text }
