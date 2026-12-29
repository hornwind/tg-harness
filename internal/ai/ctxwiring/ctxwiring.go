// Package ctxwiring is the single construction site for fully-optioned
// ctxbuild Managers. Both msghandler (main conversation path) and delegatetask
// (subagent fork/isolated paths) obtain their Manager here so the assembled
// context is identical by construction. The only behavioral parameter is
// merkle change detection: enabled on the main path, disabled for subagent
// forks (read-only, always ready, cache-identical prefix). The orchestrator
// also uses this wiring to build isolated context around its own identity.
package ctxwiring

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/skills"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// captureMu guards captureFn. NewManager has no option parameter, yet the
// static-context compaction path commits on a manager built here, so the
// capture callback reaches that path through this package-level seam
// populated at router wiring. An unset callback leaves every constructed
// manager unchanged.
var (
	captureMu sync.RWMutex
	captureFn ctxbuild.CaptureFunc
)

// SetCaptureFunc publishes the compaction capture callback applied by
// every manager this package constructs. Call it once at router wiring
// with the same closure handed to the MessageHandler setter, so both
// manager construction paths that commit compactions capture through one
// buffer.
func SetCaptureFunc(fn ctxbuild.CaptureFunc) {
	captureMu.Lock()
	defer captureMu.Unlock()
	captureFn = fn
}

// currentCaptureFunc returns the published callback, or nil when none is
// set.
func currentCaptureFunc() ctxbuild.CaptureFunc {
	captureMu.RLock()
	defer captureMu.RUnlock()
	return captureFn
}

// DefaultOrchestratorPrompt is the built-in identity for sessions without a usable agent body.
const DefaultOrchestratorPrompt = `You are an autonomous orchestration agent.
Your job is to plan multi-step work, fan subtasks out to specialized subagents, and track their completion until the overall goal is met.
Work from the instructions in your task message; consult the conversation history you were given when present.
Keep a clear picture of what is dispatched, what is pending, and what failed, and finish by delivering a complete final answer.`

// NewManager constructs a ctxbuild.Manager with the exact option set the main
// conversation path uses, parameterized only by merkle change detection and
// the caller's execution scope.
//
// Parameters:
//   - repo: storage handle (models.Repository, read usage only here)
//   - enableMerkleCompaction: true for the main path (compaction trigger),
//     false for subagent forks (Build is then read-only and always ready)
//   - scope: the caller's isolated-surface scope (main, leaf, cron); it
//     selects the catalog eligibility BuildMinimal serves, while Build's
//     fork prefix always renders the main-scope catalog
//
// Returns:
//   - ctxbuild.Manager ready for Build / BuildMinimal
func NewManager(repo models.Repository, enableMerkleCompaction bool, scope requeststate.ToolScope, extraOpts ...ctxbuild.Option) ctxbuild.Manager {
	return newManager(repo, enableMerkleCompaction,
		config.GetConfig().MainSystemPromptFilePath,
		"./rules", // hardcode. TODO: move to config
		scope, extraOpts...,
	)
}

// NewParameterizedManager constructs a ctxbuild.Manager whose identity inputs
// (system prompt file and rules directory) come from the caller instead of
// the main-bot config. Everything else - available-agents block, skills
// reminder from the shared skills directory, persisted skills, archive
// directory, character name, and the scope-selected catalog - matches
// NewManager, so BuildMinimal output is assembled with the same wiring
// discipline as the main path.
//
// The orchestrator session path uses isolated BuildMinimal contexts only; a
// nil repo is acceptable there because BuildMinimal never touches storage
// (manager construction does not dereference the repo).
func NewParameterizedManager(repo models.Repository, enableMerkleCompaction bool, systemPromptPath, rulesDir string, scope requeststate.ToolScope) ctxbuild.Manager {
	return newManager(repo, enableMerkleCompaction, systemPromptPath, rulesDir, scope)
}

// newManager is the shared construction site: the three context blocks
// (available agents, skills reminder, persisted skills) plus the ctxbuild
// option set; only the identity inputs and the caller's scope vary between
// callers.
func newManager(repo models.Repository, enableMerkleCompaction bool, systemPromptPath, rulesDir string, scope requeststate.ToolScope, extraOpts ...ctxbuild.Option) ctxbuild.Manager {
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

	// Step 3: persisted-skills content. The skill names come from the
	// alwaysLoadedSkills config key, read at construction time under the
	// constructor's existing non-nil config contract; each name is resolved
	// through the skills loader, and a name that fails to resolve is skipped
	// with a warning. Construction never aborts on a bad entry.
	loader := skills.GetLoader()
	alwaysLoaded := config.GetConfig().AlwaysLoadedSkills
	persistedContent := make(map[string]string, len(alwaysLoaded))
	for _, skillName := range alwaysLoaded {
		skill, err := loader.GetSkill(skillName)
		if err != nil {
			log.WithError(err).
				WithString("skillName", skillName).
				Warn("failed to load persisted skill for context injection, skipping")
			continue
		}
		persistedContent[skillName] = skill.Content
	}

	// Step 4: resolve the deferred-tool catalogs once, here at construction.
	// A manager built before startup finalization never gains a catalog
	// later, and one built after keeps that frozen view for its lifetime
	// (feature views never refresh mid-process). The fork catalog is always
	// the main-scope rendering so every Build prefix - main, delegate fork,
	// cron fork - emits a byte-identical catalog; isolated surfaces use
	// their own scope's eligibility. A nil active set renders both empty,
	// and empty options leave the output byte-identical to the legacy one.
	set := toolsearch.ActiveSet()
	forkCatalog := set.Catalog(requeststate.ScopeMain)
	isolatedCatalog := set.Catalog(scope)

	// Step 5: construct with the option set identical to the main path,
	// plus the published capture callback when one is set.
	opts := []ctxbuild.Option{
		ctxbuild.WithArchiveDir("./archive"),
		ctxbuild.WithSystemPromptPath(systemPromptPath),
		ctxbuild.WithCharacterName(config.GetConfig().CharacterName),
		ctxbuild.WithRulesDir(rulesDir),
		ctxbuild.WithAvailableAgents(availableAgents),
		ctxbuild.WithSkillsReminder(skillReminderMsg),
		ctxbuild.WithPersistedSkillsContent(persistedContent),
		ctxbuild.WithEnableMerkleCompaction(enableMerkleCompaction),
		ctxbuild.WithForkToolCatalog(forkCatalog),
		ctxbuild.WithIsolatedToolCatalog(isolatedCatalog),
	}
	if capture := currentCaptureFunc(); capture != nil {
		opts = append(opts, ctxbuild.WithCompactionCapture(capture))
	}
	opts = append(opts, extraOpts...)
	return ctxbuild.New(repo, opts...)
}

// AssembleSystemPrompt builds the orchestrator's identity for BuildMinimal.
// The agent body (or built-in default) precedes sorted rules and declared skills.
func AssembleSystemPrompt(prompt, rulesDir string, skillNames []string) string {
	log := logging.GetLogger().WithString("component", "ctxwiring")
	if strings.TrimSpace(prompt) == "" {
		prompt = DefaultOrchestratorPrompt
	}

	var sb strings.Builder
	sb.WriteString(prompt)

	if rulesDir != "" {
		// ReadDir returns entries sorted by filename, so rule order is
		// deterministic regardless of creation order.
		entries, err := os.ReadDir(rulesDir)
		if err != nil {
			entries = nil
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
	for _, skillName := range skillNames {
		skill, err := skills.GetLoader().GetSkill(skillName)
		if err != nil {
			log.WithString("skill", skillName).
				WithString("error_category", lightweight.SafeErrorCategory(err)).
				Warn("skill not found for agent, skipping")
			continue
		}
		fmt.Fprintf(&sb, "\n\n<loaded_skill name=\"%s\">\n%s\n</loaded_skill>", skillName, skill.Content)
	}

	return sb.String()
}
