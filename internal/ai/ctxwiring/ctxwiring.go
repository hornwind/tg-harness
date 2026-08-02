// Package ctxwiring is the single construction site for fully-optioned
// ctxbuild Managers. Both msghandler (main conversation path) and agenttool
// (subagent fork/isolated paths) obtain their Manager here so the assembled
// context is identical by construction. The only behavioral parameter is
// merkle change detection: enabled on the main path, disabled for subagent
// forks (read-only, always ready, cache-identical prefix).
package ctxwiring

import (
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
		ctxbuild.WithSystemPromptPath(config.GetConfig().MainSystemPromptFilePath),
		ctxbuild.WithCharacterName(config.GetConfig().CharacterName),
		ctxbuild.WithRulesDir("./rules"), // hardcode. TODO: move to config
		ctxbuild.WithAvailableAgents(availableAgents),
		ctxbuild.WithSkillsReminder(skillReminderMsg),
		ctxbuild.WithPersistedSkillsContent(persistedContent),
		ctxbuild.WithEnableMerkleCompaction(enableMerkleCompaction),
	)
}
