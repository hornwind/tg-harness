// Package ctxwiring is the single construction site for fully-optioned
// ctxbuild Managers. Both msghandler (main conversation path) and delegatetask
// (subagent fork/isolated paths) obtain their Manager here so the assembled
// context is identical by construction. The only behavioral parameter is
// merkle change detection: enabled on the main path, disabled for subagent
// forks (read-only, always ready, cache-identical prefix). Identity inputs
// (system prompt file, rules directory) come from the main-bot config on the
// main path and from explicit parameters on the orchestrator path.
package ctxwiring

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/skills"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// persistedSkills lists skills whose full content is injected into every
// built context as <loaded_skill> messages. Relocated from msghandler; the
// content is actually loaded here (the old call site shadowed this list with
// an empty map, so nothing was ever injected).
var persistedSkills = []string{
	"improved-thinking",
}

// DefaultOrchestratorPrompt is the built-in orchestrator identity used when
// the configured prompt file is unreadable or empty. It is the single
// source of the default: identity must always resolve, so a broken prompt
// file degrades to this text rather than failing the session at build time.
const DefaultOrchestratorPrompt = `You are an autonomous orchestration agent.
Your job is to plan multi-step work, fan subtasks out to specialized subagents, and track their completion until the overall goal is met.
Work from the instructions in your task message; consult the conversation history you were given when present.
Keep a clear picture of what is dispatched, what is pending, and what failed, and finish by delivering a complete final answer.`

// NewManager constructs a ctxbuild.Manager with the exact option set the main
// conversation path uses, parameterized only by merkle change detection.
//
// Parameters:
//   - repo: storage handle (models.Repository, read usage only here)
//   - enableMerkleCompaction: true for the main path (compaction trigger),
//     false for subagent forks (Build is then read-only and always ready)
//
// Returns:
//   - ctxbuild.Manager ready for Build / BuildMinimal
func NewManager(repo models.Repository, enableMerkleCompaction bool) ctxbuild.Manager {
	return newManager(repo, enableMerkleCompaction,
		config.GetConfig().MainSystemPromptFilePath,
		"./rules", // hardcode. TODO: move to config
	)
}

// NewParameterizedManager constructs a ctxbuild.Manager whose identity inputs
// (system prompt file and rules directory) come from the caller instead of
// the main-bot config. Everything else - available-agents block, skills
// reminder from the shared skills directory, persisted skills, archive
// directory, character name - matches NewManager, so BuildMinimal output is
// assembled with the same wiring discipline as the main path.
//
// The orchestrator session path uses isolated BuildMinimal contexts only; a
// nil repo is acceptable there because BuildMinimal never touches storage
// (manager construction does not dereference the repo).
func NewParameterizedManager(repo models.Repository, enableMerkleCompaction bool, systemPromptPath, rulesDir string) ctxbuild.Manager {
	return newManager(repo, enableMerkleCompaction, systemPromptPath, rulesDir)
}

// newManager is the shared construction site: the three context blocks
// (available agents, skills reminder, persisted skills) plus the ctxbuild
// option set; only the identity inputs vary between callers.
func newManager(repo models.Repository, enableMerkleCompaction bool, systemPromptPath, rulesDir string) ctxbuild.Manager {
	log := logging.GetLogger().WithString("component", "ctxwiring")

	// Step 1: available-agents block. On loader failure behavior matches the
	// old inline wiring: GetMeta simply returns what is cached;
	// FormatAgentsMetadata handles empty.
	agentMeta := agents.GetLoader().GetMeta()
	availableAgents := agents.FormatAgentsMetadata(agentMeta)

	// Step 2: skills reminder. On render error: warn and use empty string,
	// exactly matching the previous inline behavior.
	skillMeta := skills.GetLoader().GetMeta()
	skillsList := skills.FormatSkillsMetadata(skillMeta)
	skillReminderMsg, err := skills.RenderSkillsReminder(skills.GetLoader().SkillsDir, skillsList)
	if err != nil {
		log.WithError(err).Warn("failed to render skills system_reminder, skipping")
	}

	// Step 3: persisted-skills content. Load each listed skill; skip with a
	// warning on failure. Never aborts Manager construction.
	loader := skills.GetLoader()
	persistedContent := make(map[string]string, len(persistedSkills))
	for _, skillName := range persistedSkills {
		skill, err := loader.GetSkill(skillName)
		if err != nil {
			log.WithError(err).
				WithString("skillName", skillName).
				Warn("failed to load persisted skill for context injection, skipping")
			continue
		}
		persistedContent[skillName] = skill.Content
	}

	// Step 4: construct with the option set identical to the main path.
	return ctxbuild.New(
		repo,
		ctxbuild.WithArchiveDir("./archive"),
		ctxbuild.WithSystemPromptPath(systemPromptPath),
		ctxbuild.WithCharacterName(config.GetConfig().CharacterName),
		ctxbuild.WithRulesDir(rulesDir),
		ctxbuild.WithAvailableAgents(availableAgents),
		ctxbuild.WithSkillsReminder(skillReminderMsg),
		ctxbuild.WithPersistedSkillsContent(persistedContent),
		ctxbuild.WithEnableMerkleCompaction(enableMerkleCompaction),
	)
}

// AssembleSystemPrompt builds the orchestrator's identity string for
// BuildMinimal: the prompt file content followed by each rule file's
// content in sorted filename order. An unreadable or empty prompt file
// degrades to DefaultOrchestratorPrompt with a warning (the session's
// identity must always resolve); a missing rules directory is not an error
// and yields a prompt-only result.
func AssembleSystemPrompt(promptPath, rulesDir string) string {
	log := logging.GetLogger().WithString("component", "ctxwiring")

	prompt := DefaultOrchestratorPrompt
	if promptPath != "" {
		data, err := os.ReadFile(promptPath)
		if err != nil || len(strings.TrimSpace(string(data))) == 0 {
			if err == nil {
				err = errors.New("file is empty")
			}
			log.WithError(err).
				WithString("promptPath", promptPath).
				Warn("orchestrator prompt file unreadable or empty; using the built-in default identity")
		} else {
			prompt = string(data)
		}
	}

	var sb strings.Builder
	sb.WriteString(prompt)

	if rulesDir != "" {
		// ReadDir returns entries sorted by filename, so rule order is
		// deterministic regardless of creation order.
		entries, err := os.ReadDir(rulesDir)
		if err != nil {
			// A missing rules directory carries no rules: not an error.
			return sb.String()
		}
		for _, entry := range entries {
			if entry.IsDir() {
				continue
			}
			data, err := os.ReadFile(filepath.Join(rulesDir, entry.Name()))
			if err != nil {
				log.WithError(err).
					WithString("ruleFile", entry.Name()).
					Warn("rule file unreadable, skipping")
				continue
			}
			fmt.Fprintf(&sb, "\n\n%s", string(data))
		}
	}

	return sb.String()
}
