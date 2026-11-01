package embedder

import "strings"

// PrepareSingle mirrors upstream single-item preparation: newlines become
// spaces. Used for EVERY single-create input: entity names, edge facts,
// community names and search queries. Batch paths never replace.
func PrepareSingle(text string) string {
	return strings.ReplaceAll(text, "\n", " ")
}

// PrepareBatchItem applies NO newline replacement: batch entity-name
// embedding preserves text as supplied.
func PrepareBatchItem(text string) string { return text }
