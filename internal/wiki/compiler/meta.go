package compiler

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"

	"github.com/hornwind/tg-harness/pkg/logging"
)

// Meta tracks compilation state for a chat's wiki.
// Stored as _meta.json in the wiki directory.
type Meta struct {
	CompiledFiles []string `json:"compiled_files"`
}

// ReadMeta reads _meta.json from the wiki directory.
// Returns an empty Meta if the file does not exist.
// Returns an empty Meta with a warning if JSON is corrupted.
func ReadMeta(wikiDir string) (*Meta, error) {
	path := filepath.Join(wikiDir, "_meta.json")

	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return &Meta{CompiledFiles: []string{}}, nil
		}
		return nil, err
	}

	var meta Meta
	if err := json.Unmarshal(data, &meta); err != nil {
		logging.GetLogger().
			WithError(err).
			WithString("file", path).
			Warn("Corrupted _meta.json, treating as first run")
		return &Meta{CompiledFiles: []string{}}, nil
	}

	if meta.CompiledFiles == nil {
		meta.CompiledFiles = []string{}
	}

	return &meta, nil
}

// WriteMeta writes Meta to _meta.json in the wiki directory.
func WriteMeta(wikiDir string, meta *Meta) error {
	data, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		return err
	}

	path := filepath.Join(wikiDir, "_meta.json")
	return os.WriteFile(path, data, 0644)
}

// IsCompiled checks if a filename has already been compiled.
func IsCompiled(meta *Meta, filename string) bool {
	return slices.Contains(meta.CompiledFiles, filename)
}

// AddCompiled appends filenames to CompiledFiles, deduplicating.
func AddCompiled(meta *Meta, filenames []string) {
	seen := make(map[string]bool, len(meta.CompiledFiles))
	for _, f := range meta.CompiledFiles {
		seen[f] = true
	}
	for _, f := range filenames {
		if !seen[f] {
			meta.CompiledFiles = append(meta.CompiledFiles, f)
			seen[f] = true
		}
	}
}
