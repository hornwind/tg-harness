// Package agents provides agent definition loading from markdown files.
//
// Agents are loaded from .md files with YAML frontmatter, similar to skills.
// Each agent defines a specialized subagent behavior with optional skill context.
//
// # Agent File Format
//
// Agent files are markdown files with YAML frontmatter:
//
//	---
//	name: agent-critic
//	description: Evaluates quality of solutions
//	skills:
//	  - go-development
//	  - triz
//	---
//
//	# Agent Critic
//
//	You are an expert evaluator...
//
// Required frontmatter fields:
//   - name: Agent identifier (must match ^[a-z][a-z0-9-]*$)
//   - description: Brief description for discovery
//
// Optional frontmatter fields:
//   - skills: List of skills to auto-load (YAML list or comma-separated string)
//
// Unknown fields in frontmatter are silently ignored for forward compatibility.
//
// # Two-Layer Loading System
//
// The package uses a two-layer loading system for efficiency:
//   - Layer 1: Metadata (name, description, skills) cached in memory for discovery
//   - Layer 2: Full content loaded on-demand from disk
//
// # Usage
//
//	loader := agents.GetLoader()
//
//	// Scan agents directory
//	if err := loader.Scan(); err != nil {
//	    log.WithError(err).Warn("failed to scan agents")
//	}
//
//	// Get all metadata for discovery
//	meta := loader.GetMeta()
//	for _, m := range meta {
//	    fmt.Printf("- %s: %s\n", m.Name, m.Description)
//	}
//
//	// Load full agent with content
//	agent, err := loader.GetAgent("agent-critic")
//	if err != nil {
//	    // Handle AgentNotFoundError
//	}
//	fmt.Println(agent.Content)
//
// # Integration Points
//
// The agents package integrates with:
//   - internal/ai/tools/delegatetask - delegate_task tool uses GetAgent() for subagent behavior
//   - internal/ai/core/fillregistry - Calls Scan() at startup
//   - internal/ai/msghandler - Calls Scan() during context compaction
//
// # Thread Safety
//
// AgentLoader uses sync.Once for singleton initialization and atomic.Pointer
// for the registry, providing lock-free reads after initialization.
package agents
