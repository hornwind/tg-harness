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
// AFTER the </pinned_memory> block, allowing the AI to discover available skills
// without consuming context with full skill content.
//
// Example metadata format injected into system prompt:
//
//	<available_skills>
//	- example-skill: Brief description of what this skill does
//	- another-skill: Description of another available skill
//	</available_skills>
//
// **Layer 2: On-Demand Content Loading**
//
// When the AI determines it needs detailed skill instructions, it calls the
// load_skill tool. The full skill content is read from disk and returned.
// The skill name is persisted in the chat's ContextBucket KV storage.
//
// On subsequent requests within the same chat, loaded skills are injected as
// separate system messages at the END of context history, ensuring the AI
// maintains access to relevant skill instructions throughout the conversation.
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
// Example of persistence with models.Repository:
//
//	// Get loaded skills for a chat
//	loaded := skills.GetLoadedSkills(ctx, repo, chatID)
//	fmt.Printf("Loaded skills: %v\n", loaded.Skills)
//
//	// Add a newly loaded skill
//	loaded.Skills = append(loaded.Skills, "example-skill")
//	skills.SaveLoadedSkills(ctx, repo, chatID, loaded)
//
// During context compaction (summarizeMessages), loaded skills are cleared from
// KV storage and Scan() is called to reload skills from disk. This allows the
// system to pick up any file changes since startup and ensures the AI has access
// to the most current skill definitions.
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
//  1. System Prompt Construction - Metadata injected after </pinned_memory>
//  2. Tool Registration - load_skill tool registered with LangChainToolRegistry
//  3. Tool Execution - Handled via ToolExecutor with repository access
//  4. Context Injection - Loaded skills appended as system messages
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
