package agents

import (
	"fmt"
	"sync/atomic"

	"github.com/hornwind/tg-harness/internal/models"
)

// AgentMeta represents lightweight agent metadata for Layer 1.
// This is the only data cached in the singleton registry.
// Only extracts known fields from YAML frontmatter - all other fields are silently ignored.
type AgentMeta struct {
	// Name is the agent identifier (required)
	// Must match pattern ^[a-z][a-z0-9-]*$ (FR-12)
	Name string `yaml:"name"`

	// Description is a brief description for discovery (required)
	Description string `yaml:"description"`

	// Model is the preferred backend purpose for this agent.
	Model models.ModelPurpose `yaml:"model,omitempty"`

	// Skills is the list of skills to auto-load for this agent (optional)
	Skills []string `yaml:"skills"`

	// FilePath is the source file path (internal use only, not serialized)
	FilePath string `yaml:"-"`
}

// Agent represents a complete agent with content for Layer 2.
// Full content is read from disk on-demand, NOT cached in singleton.
type Agent struct {
	AgentMeta `yaml:",inline"`

	// Content is the full markdown body without frontmatter
	Content string `yaml:"-"`
}

// AgentRegistry is the in-memory cache of discovered agent METADATA only.
// Uses atomic.Pointer for lock-free reads with Copy-on-Write updates.
type AgentRegistry struct {
	data atomic.Pointer[map[string]*AgentMeta]
}

// Get retrieves agent metadata by name (lock-free read).
// Returns a snapshot - safe to read without holding any lock.
func (r *AgentRegistry) Get(name string) (*AgentMeta, bool) {
	m := r.data.Load()
	if m == nil {
		return nil, false
	}
	meta, ok := (*m)[name]
	return meta, ok
}

// GetAll returns all agent metadata (lock-free read).
// Returns a copy of all metadata in the registry.
func (r *AgentRegistry) GetAll() []AgentMeta {
	m := r.data.Load()
	if m == nil {
		return nil
	}
	result := make([]AgentMeta, 0, len(*m))
	for _, meta := range *m {
		result = append(result, *meta)
	}
	return result
}

// ReplaceAll atomically replaces the entire registry (Copy-on-Write).
// Used during Scan() to update all agents at once.
func (r *AgentRegistry) ReplaceAll(newMap map[string]*AgentMeta) {
	r.data.Store(&newMap)
}

// AgentNotFoundError is returned when GetAgent() cannot find the requested agent.
type AgentNotFoundError struct {
	Name string
}

func (e *AgentNotFoundError) Error() string {
	return fmt.Sprintf("agent not found: %s", e.Name)
}

func (e *AgentNotFoundError) Unwrap() error {
	return nil
}
