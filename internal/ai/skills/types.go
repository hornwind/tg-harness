package skills

import (
	"sync/atomic"
)

// SkillMeta only extracts name and description from YAML frontmatter.
// All other fields (version, metadata.*, etc.) are silently ignored during parsing.
// SkillMeta represents lightweight skill metadata for Layer 1.
// This is the only data cached in the singleton registry.
// FilePath is stored in memory for duplicate detection but NOT serialized.
type SkillMeta struct {
	Name        string `json:"name" yaml:"name"`
	Description string `json:"description" yaml:"description"`
	Ephemeral   bool   `json:"ephemeral" yaml:"ephemeral"` // Skip persistence if true
	FilePath    string `json:"-" yaml:"-"`                // Source file path (memory only, not serialized)
}

// Skill represents a complete skill with content for Layer 2.
// Full content is read from disk on-demand, NOT cached in singleton.
// FilePath is inherited from embedded SkillMeta.
type Skill struct {
	SkillMeta `yaml:",inline"`
	Content   string `json:"content"` // Full markdown content
}

// LoadedSkills represents the persisted list of loaded skill names.
// Stored in chat's ContextBucket KV storage with key "loaded_skills".
type LoadedSkills struct {
	Skills []string `json:"skills"`
}

// SkillRegistry is the in-memory cache of discovered skill METADATA only.
// Full content is read from disk on-demand via load_skill tool.
// Uses atomic.Pointer for lock-free reads with Copy-on-Write updates.
type SkillRegistry struct {
	data atomic.Pointer[map[string]*SkillMeta] // key: skill name, stores ONLY name + description
}

// Get retrieves a skill metadata by name (lock-free read).
// Returns a snapshot - safe to read without holding any lock.
func (r *SkillRegistry) Get(name string) (*SkillMeta, bool) {
	m := r.data.Load() // Single atomic load, guaranteed consistent snapshot
	if m == nil {
		return nil, false
	}
	meta, ok := (*m)[name]
	return meta, ok
}

// GetAll returns all skill metadata (lock-free read).
// Returns a copy of all metadata in the registry.
func (r *SkillRegistry) GetAll() []SkillMeta {
	m := r.data.Load()
	if m == nil {
		return nil
	}
	result := make([]SkillMeta, 0, len(*m))
	for _, meta := range *m {
		result = append(result, *meta)
	}
	return result
}

// ReplaceAll atomically replaces the entire registry (Copy-on-Write).
// Used during Scan() to update all skills at once.
// The map passed in becomes the new registry state.
func (r *SkillRegistry) ReplaceAll(newMap map[string]*SkillMeta) {
	r.data.Store(&newMap) // Store with release semantics
}
