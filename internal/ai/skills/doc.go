// Package skills provides a two-layer skill loading system for token-efficient
// knowledge injection into AI conversations.
//
// # Overview
//
// Skills are discovered from the filesystem (./skills/*/SKILL.md), with lightweight
// descriptions available in system prompts (Layer 1) and full content loaded on
// demand via tool calls (Layer 2).
//
// # Two-Layer Architecture
//
// The package implements a two-layer loading strategy to optimize token usage:
//
// **Layer 1: Metadata Injection**
//
// At startup, the SkillLoader scans all SKILL.md files and caches metadata
// (name, description) in memory. This metadata is injected into the system prompt
// BEFORE the <pinned_memory> block, allowing the AI to discover available skills
// without consuming context with full skill content. The full Build order is:
// rules, agents, skills reminder, loaded-skill envelopes, tool catalog, pinned
// memory, summary, examples, history.
//
// Example metadata format injected into the system prompt:
//
//	<system-reminder>
//	- example-skill: Brief description of what this skill does
//	- another-skill: Description of another available skill
//	</system-reminder>
//
// **Layer 2: On-Demand Content Loading**
//
// When the AI determines it needs detailed skill instructions, it calls the
// load_skill tool. The skill body is read from disk and returned without the
// frontmatter block. The skill name is persisted in the chat's ContextBucket
// KV storage.
//
// There is no end-of-history re-injection: the tool response (with the skill
// content) is stored in history and replayed until compaction removes it. The
// loaded_skills KV stores names only, is written by the tool, and is cleared
// by compaction; after compaction the model re-loads the skill from disk via
// the reminder's guidance.
//
// # Skill File Format
//
// Skills use YAML frontmatter followed by Markdown content:
//
//	---
//	name: example-skill
//	description: Brief description of what this skill does
//	---
//
//	## Usage
//
//	Detailed skill instructions in Markdown...
//
// The frontmatter must contain:
//   - name: Unique identifier for the skill (lowercase, hyphens allowed)
//   - description: Brief description for Layer 1 discovery (1-2 sentences recommended)
//
// The content section contains detailed instructions that the AI will follow
// when the skill is loaded.
//
// # Example Usage
//
// Basic usage with the singleton loader:
//
//	// Get the singleton loader
//	loader := skills.GetLoader()
//
//	// Scan for skills at startup
//	if err := loader.Scan(); err != nil {
//	    log.WithError(err).Warn("failed to scan skills")
//	}
//
//	// Get all available skill metadata (Layer 1)
//	allSkills := loader.GetMeta()
//	for name, meta := range allSkills {
//	    fmt.Printf("- %s: %s\n", name, meta.Description)
//	}
//
//	// Load full skill content on-demand (Layer 2)
//	skill, err := loader.GetSkill("example-skill")
//	if err != nil {
//	    // Skill not found
//	    log.WithError(err).Warn("skill not found")
//	}
//	fmt.Println(skill.Content)
//
// # Persistence and Context Rotation
//
// When a skill is loaded via the load_skill tool, its name is stored in the
// chat's ContextBucket KV storage under the "loaded_skills" key.
//
// The actual write path is the tool's own read-modify-write of the names
// array (persistLoadedSkill); the KV is write-only in production. A repeat
// load serves a pointer stub; the consecutive load returns the full body
// (self-heal).
//
// During context compaction (summarizeMessages), loaded skills are cleared from
// KV storage and Scan() is called to reload skills from disk. This allows the
// system to pick up any file changes since startup and ensures the AI has access
// to the most current skill definitions.
//
// The skills reminder stays a merkle detection leaf by design: Scan runs only
// at startup and post-compaction, so a listing change forcing PendingCompaction
// is the correct rebuild case. This only applies in gated deployments
// (enableMerkleCompaction defaults to false, pkg/config/config.go:344-346;
// the gate is pkg/ctxbuild/manager.go:158).
//
// # Concurrency Model
//
// The SkillRegistry uses atomic.Pointer with Copy-on-Write pattern for lock-free
// reads. Multiple goroutines can read simultaneously without contention.
//
// Write operations (during Scan) build a new map and atomically swap the pointer,
// ensuring readers always see a consistent state without requiring locks.
//
// Thread safety guarantees:
//   - GetMeta(): Safe for concurrent use
//   - GetSkill(name): Safe for concurrent use
//   - Scan(): Safe for concurrent use (atomic swap)
//
// # Integration with AI Pipeline
//
// The skills package integrates with the existing AI processing pipeline:
//
//  1. System Prompt Construction - Metadata injected before <pinned_memory>
//  2. Tool Registration - load_skill tool registered with LangChainToolRegistry
//  3. Tool Execution - Handled via ToolExecutor with repository access
//  4. Context Injection - Skill content stored in history via the tool response
//  5. Context Rotation - Skills cleared and re-scanned during compaction
//
// # Key Types
//
// The package defines several key types:
//
//   - SkillMeta: Lightweight metadata (name, description) for Layer 1
//   - Skill: Complete skill with metadata and content for Layer 2
//   - LoadedSkills: Tracks which skills are active for a chat
//   - Loader: Singleton that manages skill discovery and loading
//
// # Error Handling
//
// The package returns specific errors for common scenarios:
//
//	var err error
//	_, err = loader.GetSkill("nonexistent")
//	if errors.Is(err, skills.ErrSkillNotFound) {
//	    // Handle missing skill
//	}
//
//	err = loader.Scan()
//	if errors.Is(err, skills.ErrScanFailed) {
//	    // Handle scan failure (e.g., invalid skill file)
//	}
package skills
