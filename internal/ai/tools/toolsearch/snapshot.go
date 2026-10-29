package toolsearch

import (
	"slices"
)

// ToolMeta is the frozen disclosure metadata of one deferred tool: its exact
// registry name, complete original description, and complete original
// parameter schema as an owned deep copy that shares no map or slice with
// the live registry.
type ToolMeta struct {
	Name        string
	Description string
	Parameters  map[string]any
}

// Snapshot holds the owned metadata copies of the FINAL deferred set. Every
// copy is made once at finalization and re-copied on read, so neither
// registry mutations nor mutations of a previously returned value can change
// what the snapshot serves. It contains no executable tool objects:
// executions keep resolving through the live registry.
type Snapshot struct {
	entries map[string]ToolMeta
}

// newSnapshot stores owned copies of metas. Callers must hand over values
// that share nothing with the registry (values built through deepCopyParams
// qualify); the extra copy here keeps that invariant true regardless.
func newSnapshot(metas []ToolMeta) *Snapshot {
	entries := make(map[string]ToolMeta, len(metas))
	for _, meta := range metas {
		meta.Parameters = deepCopyParams(meta.Parameters)
		entries[meta.Name] = meta
	}
	return &Snapshot{entries: entries}
}

// Get returns an owned copy of one entry's metadata. The returned copy may
// be mutated freely; the snapshot is unaffected.
func (s *Snapshot) Get(name string) (ToolMeta, bool) {
	meta, ok := s.entries[name]
	if !ok {
		return ToolMeta{}, false
	}
	meta.Parameters = deepCopyParams(meta.Parameters)
	return meta, true
}

// Names returns the snapshotted names sorted by exact name.
func (s *Snapshot) Names() []string {
	names := make([]string, 0, len(s.entries))
	for name := range s.entries {
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}

// deepCopyParams returns a recursively copied parameter schema; a nil map
// stays nil so an absent original stays absent.
func deepCopyParams(params map[string]any) map[string]any {
	if params == nil {
		return nil
	}
	copied := make(map[string]any, len(params))
	for key, value := range params {
		copied[key] = deepCopyValue(value)
	}
	return copied
}

// deepCopyValue copies one JSON-shaped value with no shared maps or slices:
// nested map[string]any, []any, and []string are copied recursively, while
// immutable scalars are returned unchanged. Schemas reach here from JSON
// decoding or hand-built literals, so no other container shapes occur.
func deepCopyValue(value any) any {
	switch typed := value.(type) {
	case map[string]any:
		copied := make(map[string]any, len(typed))
		for key, item := range typed {
			copied[key] = deepCopyValue(item)
		}
		return copied
	case []any:
		copied := make([]any, len(typed))
		for i, item := range typed {
			copied[i] = deepCopyValue(item)
		}
		return copied
	case []string:
		return slices.Clone(typed)
	default:
		return value
	}
}
