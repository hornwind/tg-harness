package skills

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"strconv"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

var (
	// skillNameRegex validates skill name format
	skillNameRegex = regexp.MustCompile(`^[a-zA-Z0-9_-]+$`)
)

const (
	maxSkillNameLength = 64
)

// load_skill result vocabulary for metrics.ToolCallsTotal. The universal
// error value comes from metrics; the three success values are local to
// this package.
const (
	resultLoaded        metrics.ToolResult = "loaded"
	resultAlreadyLoaded metrics.ToolResult = "already_loaded"
	resultEphemeral     metrics.ToolResult = "ephemeral"
)

// Repository interface for dependency injection.
// This is a local interface that matches models.Repository.GetCtxBucket.
// Using a local interface allows decoupling from the full models.Repository
// and makes testing easier (only need to mock GetCtxBucket, not all methods).
type Repository interface {
	GetCtxBucket(name string) (models.ContextBucket, error)
}

// skillGetter interface for dependency injection.
// Allows mocking the loader in tests.
type skillGetter interface {
	GetSkill(name string) (*Skill, error)
}

// loadSkillTool implements the load_skill LangChain tool.
type loadSkillTool struct {
	loader skillGetter
	repo   Repository
}

// NewLoadSkillTool creates a new load_skill tool instance.
func NewLoadSkillTool(loader skillGetter, repo Repository) *loadSkillTool {
	return &loadSkillTool{
		loader: loader,
		repo:   repo,
	}
}

// Name returns the tool name.
func (t *loadSkillTool) Name() string {
	return "load_skill"
}

// Description returns the tool description for AI understanding.
func (t *loadSkillTool) Description() string {
	return `Load a skill by name to get its full instructions.

A skill is a reusable knowledge module for a specific kind of task. The skills available in this
conversation are listed in the skills system-reminder, one name and description per line.

Call this tool when the current task matches a listed skill's description, or when the user names
a skill, before taking task actions. Do not call it for a skill whose content is already in the
conversation.

Parameters:
- skill_name: the exact skill name from the skills list`
}

// HasRequestScopedState indicates this tool does not maintain request-scoped state.
func (t *loadSkillTool) HasRequestScopedState() bool {
	return false
}

// ValidateParameters validates the input parameters.
func (t *loadSkillTool) ValidateParameters(params map[string]any) error {
	nameRaw, ok := params["skill_name"]
	if !ok {
		return ErrMissingSkillName
	}

	name, ok := nameRaw.(string)
	if !ok {
		return ErrInvalidSkillName
	}

	if !isValidSkillName(name) {
		return fmt.Errorf("%w: must match ^[a-zA-Z0-9_-]+$ and be <= 64 chars", ErrInvalidSkillName)
	}

	return nil
}

// GetOpenAISchema returns the OpenAI function calling schema.
func (t *loadSkillTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.Name(),
			Description: t.Description(),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"skill_name": map[string]any{
						"type":        "string",
						"description": "The exact skill name from the skills list.",
					},
				},
				"required": []string{"skill_name"},
			},
			Strict: true,
		},
	}
}

// Call executes the tool with JSON input.
func (t *loadSkillTool) Call(ctx context.Context, input string) (string, error) {
	result := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), result)
	}()

	// 1. Parse JSON input
	var params map[string]any
	if input != "" && input != "{}" {
		if err := json.Unmarshal([]byte(input), &params); err != nil {
			return "", &ToolExecutionError{
				ToolName: t.Name(),
				Err:      fmt.Errorf("failed to parse input: %w", err),
			}
		}
	}

	// 2. Validate parameters
	if err := t.ValidateParameters(params); err != nil {
		return "", &ToolExecutionError{ToolName: t.Name(), Err: err}
	}
	skillName := params["skill_name"].(string)

	// 3. Check context cancellation
	if ctx.Err() != nil {
		return "", &ToolExecutionError{ToolName: t.Name(), Err: ctx.Err()}
	}

	// 4. Get skill (validates existence, reads from disk)
	skill, err := t.loader.GetSkill(skillName)
	if err != nil {
		return "", &ToolExecutionError{ToolName: t.Name(), Err: err}
	}

	// 5. Get chatID from context
	chatID, exists := requeststate.GetChatIDFromContext(ctx)
	if !exists {
		return "", &ToolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("chat ID not found in context"),
		}
	}

	// 6. Persist to KV storage (skip if ephemeral)
	if skill.Ephemeral {
		log.WithInt64("chatID", chatID).
			WithString("skillName", skillName).
			Info("ephemeral skill loaded (not persisted)")

		result = resultEphemeral
		return fmt.Sprintf("Skill '%s' loaded (ephemeral - not persisted). Content:\n\n%s", skillName, skill.Content), nil
	}

	alreadyLoaded, err := t.persistLoadedSkill(chatID, skillName)
	if err != nil {
		log.WithError(err).
			WithInt64("chatID", chatID).
			WithString("skillName", skillName).
			Warn("failed to persist loaded skill")
		// Non-fatal: still return content
	}

	// 7. Return skill content
	if alreadyLoaded {
		result = resultAlreadyLoaded
		return fmt.Sprintf("Skill '%s' was already loaded. Content:\n\n%s", skillName, skill.Content), nil
	}

	log.WithInt64("chatID", chatID).
		WithString("skillName", skillName).
		Info("skill loaded successfully")

	result = resultLoaded
	return fmt.Sprintf("Skill '%s' loaded successfully. Content:\n\n%s", skillName, skill.Content), nil
}

// persistLoadedSkill saves the skill name to the chat's KV storage.
// Returns true if the skill was already loaded.
func (t *loadSkillTool) persistLoadedSkill(chatID int64, skillName string) (bool, error) {
	// Get ContextBucket
	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := t.repo.GetCtxBucket(bucketName)
	if err != nil {
		return false, fmt.Errorf("failed to get context bucket: %w", err)
	}

	// Read current loaded skills
	data, err := ctxBkt.Get("loaded_skills")
	if err != nil {
		return false, fmt.Errorf("failed to get loaded_skills: %w", err)
	}

	// Handle nil/empty (key not exists)
	if len(data) == 0 {
		data = []byte("[]")
	}

	// Unmarshal
	var loaded LoadedSkills
	if err := json.Unmarshal(data, &loaded); err != nil {
		// Corrupted JSON - treat as empty, will be overwritten
		log.WithError(err).
			WithInt64("chatID", chatID).
			Warn("corrupted loaded_skills JSON, treating as empty")
		loaded = LoadedSkills{Skills: []string{}}
	}

	// Check if already loaded
	for _, name := range loaded.Skills {
		if name == skillName {
			return true, nil // Already loaded
		}
	}

	// Append and save
	loaded.Skills = append(loaded.Skills, skillName)
	newData, err := json.Marshal(loaded)
	if err != nil {
		return false, fmt.Errorf("failed to marshal loaded_skills: %w", err)
	}

	if err := ctxBkt.Set("loaded_skills", newData); err != nil {
		return false, fmt.Errorf("failed to save loaded_skills: %w", err)
	}

	return false, nil
}

// isValidSkillName validates skill name format.
func isValidSkillName(name string) bool {
	if len(name) == 0 || len(name) > maxSkillNameLength {
		return false
	}
	return skillNameRegex.MatchString(name)
}
