package tasktool

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// langchainTool mirrors the registry's tool interface. This local
// definition avoids an import cycle: the tools package imports tasktool
// for registration, so tasktool cannot import tools.
type langchainTool interface {
	Name() string
	Description() string
	Call(ctx context.Context, input string) (string, error)
	GetOpenAISchema() llms.Tool
	ValidateParameters(params map[string]any) error
	HasRequestScopedState() bool
}

// Compile-time interface conformance.
var (
	_ langchainTool = (*taskCreateTool)(nil)
	_ langchainTool = (*taskGetTool)(nil)
	_ langchainTool = (*taskListTool)(nil)
	_ langchainTool = (*taskUpdateTool)(nil)
)

// ToolNames is the canonical ordering used for registration and for the
// cron/wiki exclusion filters, so the four names cannot drift apart
// across surfaces.
var ToolNames = []string{"TaskCreate", "TaskGet", "TaskList", "TaskUpdate"}

// NewTools returns the four tools sharing one Store, in ToolNames order.
func NewTools(repo Repository) []langchainTool {
	store := NewStore(repo)
	return []langchainTool{
		&taskCreateTool{store: store},
		&taskGetTool{store: store},
		&taskListTool{store: store},
		&taskUpdateTool{store: store},
	}
}

// errNoChatContext is returned when a tool call arrives without the
// chat-scoped request context every task tool needs.
var errNoChatContext = errors.New("task tools require a chat context; this tool must be called from a chat-scoped request")

// resolveChatID extracts the chat identity from the request context; it
// is the only channel into the global tools (never a tool parameter).
func resolveChatID(ctx context.Context, toolName string) (int64, error) {
	chatID, ok := requeststate.GetChatIDFromContext(ctx)
	if !ok {
		logging.GetLogger().
			WithString("component", "tasktool").
			WithString("tool", toolName).
			Warn("tool call without chat context")
		return 0, errNoChatContext
	}
	return chatID, nil
}

// parseToolInput decodes the tool-call JSON arguments; empty input is an
// empty object.
func parseToolInput(toolName, input string) (map[string]any, error) {
	params := map[string]any{}
	if input == "" {
		return params, nil
	}
	if err := json.Unmarshal([]byte(input), &params); err != nil {
		logging.GetLogger().
			WithString("component", "tasktool").
			WithString("tool", toolName).
			Warn("tool input is not valid JSON")
		return nil, fmt.Errorf(
			"%s failed: the input is not valid JSON (cause: %s). Resend the call with a well-formed JSON object",
			toolName, err,
		)
	}
	return params, nil
}

// marshalTask renders a task record; the Task JSON tags are the output
// contract shared with persistence.
func marshalTask(task *Task) (string, error) {
	data, err := json.Marshal(task)
	if err != nil {
		return "", fmt.Errorf(
			"failed to encode the task record as JSON (cause: %s). The operation succeeded; call TaskGet to view the task",
			err,
		)
	}
	return string(data), nil
}

// taskSummary is the five-key TaskList element; description and metadata
// never leak into summaries.
type taskSummary struct {
	ID        string   `json:"id"`
	Subject   string   `json:"subject"`
	Status    string   `json:"status"`
	Owner     string   `json:"owner,omitempty"`
	BlockedBy []string `json:"blockedBy,omitempty"`
}

type taskListOutput struct {
	Tasks []taskSummary `json:"tasks"`
}

// taskDeleteConfirmation is the rendered result of status "deleted"; the
// store returns no task for a deletion.
type taskDeleteConfirmation struct {
	TaskID string `json:"taskId"`
	Status string `json:"status"`
}

// Result vocabularies for tool_calls_total. Every non-nil-error exit keeps
// the universal error value; these refine the nil-error exits only.
const (
	resultCreated  metrics.ToolResult = "created"
	resultReturned metrics.ToolResult = "returned"
	resultListed   metrics.ToolResult = "listed"
	resultUpdated  metrics.ToolResult = "updated"
	resultDeleted  metrics.ToolResult = "deleted"
)

type taskCreateTool struct {
	store *Store
}

func (t *taskCreateTool) Name() string                { return "TaskCreate" }
func (t *taskCreateTool) Description() string         { return taskCreateDescription }
func (t *taskCreateTool) HasRequestScopedState() bool { return false }

func (t *taskCreateTool) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	params, err := parseToolInput(t.Name(), input)
	if err != nil {
		return "", err
	}
	if err := t.ValidateParameters(params); err != nil {
		return "", err
	}
	chatID, err := resolveChatID(ctx, t.Name())
	if err != nil {
		return "", err
	}
	var metadata map[string]string
	if raw, ok := params["metadata"]; ok {
		anyMap := raw.(map[string]any)
		metadata = make(map[string]string, len(anyMap))
		for k, v := range anyMap {
			metadata[k] = v.(string)
		}
	}
	task, err := t.store.Create(chatID, actorFromCtx(ctx), params["subject"].(string), params["description"].(string), metadata)
	if err != nil {
		return "", err
	}
	out, err := marshalTask(task)
	if err != nil {
		return "", err
	}
	callResult = resultCreated
	return out, nil
}

type taskGetTool struct {
	store *Store
}

func (t *taskGetTool) Name() string                { return "TaskGet" }
func (t *taskGetTool) Description() string         { return taskGetDescription }
func (t *taskGetTool) HasRequestScopedState() bool { return false }

func (t *taskGetTool) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	params, err := parseToolInput(t.Name(), input)
	if err != nil {
		return "", err
	}
	if err := t.ValidateParameters(params); err != nil {
		return "", err
	}
	chatID, err := resolveChatID(ctx, t.Name())
	if err != nil {
		return "", err
	}
	task, err := t.store.Get(chatID, actorFromCtx(ctx), params["taskId"].(string))
	if err != nil {
		return "", err
	}
	out, err := marshalTask(task)
	if err != nil {
		return "", err
	}
	callResult = resultReturned
	return out, nil
}

type taskListTool struct {
	store *Store
}

func (t *taskListTool) Name() string                { return "TaskList" }
func (t *taskListTool) Description() string         { return taskListDescription }
func (t *taskListTool) HasRequestScopedState() bool { return false }

func (t *taskListTool) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	params, err := parseToolInput(t.Name(), input)
	if err != nil {
		return "", err
	}
	if err := t.ValidateParameters(params); err != nil {
		return "", err
	}
	chatID, err := resolveChatID(ctx, t.Name())
	if err != nil {
		return "", err
	}
	tasks, err := t.store.List(chatID, actorFromCtx(ctx))
	if err != nil {
		return "", err
	}
	summaries := make([]taskSummary, 0, len(tasks))
	for _, task := range tasks {
		summaries = append(summaries, taskSummary{
			ID:        task.ID,
			Subject:   task.Subject,
			Status:    task.Status,
			Owner:     task.Owner,
			BlockedBy: task.BlockedBy,
		})
	}
	data, err := json.Marshal(taskListOutput{Tasks: summaries})
	if err != nil {
		return "", fmt.Errorf(
			"TaskList failed: could not encode the task list as JSON (cause: %s). Retry the call",
			err,
		)
	}
	callResult = resultListed
	return string(data), nil
}

type taskUpdateTool struct {
	store *Store
}

func (t *taskUpdateTool) Name() string                { return "TaskUpdate" }
func (t *taskUpdateTool) Description() string         { return taskUpdateDescription }
func (t *taskUpdateTool) HasRequestScopedState() bool { return false }

// taskUpdateParams captures presence per field: a pointer non-nil means
// the key was present in the request JSON, so an explicit empty string or
// null metadata entry is distinguishable from an omitted field.
type taskUpdateParams struct {
	TaskID       *string            `json:"taskId"`
	Subject      *string            `json:"subject"`
	Description  *string            `json:"description"`
	Status       *string            `json:"status"`
	Owner        *string            `json:"owner"`
	Metadata     map[string]*string `json:"metadata"`
	AddBlocks    []string           `json:"addBlocks"`
	AddBlockedBy []string           `json:"addBlockedBy"`
}

func (t *taskUpdateTool) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	params, err := parseToolInput(t.Name(), input)
	if err != nil {
		return "", err
	}
	if err := t.ValidateParameters(params); err != nil {
		return "", err
	}
	var p taskUpdateParams
	if input != "" {
		if err := json.Unmarshal([]byte(input), &p); err != nil {
			return "", fmt.Errorf(
				"TaskUpdate failed: the input could not be read as an update request (cause: %s). Resend the call with a well-formed JSON object",
				err,
			)
		}
	}
	chatID, err := resolveChatID(ctx, t.Name())
	if err != nil {
		return "", err
	}
	task, err := t.store.Update(chatID, actorFromCtx(ctx), *p.TaskID, UpdateInput{
		Subject:      p.Subject,
		Description:  p.Description,
		Status:       p.Status,
		Owner:        p.Owner,
		Metadata:     p.Metadata,
		AddBlocks:    p.AddBlocks,
		AddBlockedBy: p.AddBlockedBy,
	})
	if err != nil {
		return "", err
	}
	if task == nil {
		confirmation, err := json.Marshal(taskDeleteConfirmation{TaskID: *p.TaskID, Status: statusDeleted})
		if err != nil {
			return "", fmt.Errorf(
				"TaskUpdate failed: the task was deleted but the confirmation could not be encoded (cause: %s). Call TaskList to verify the task is gone",
				err,
			)
		}
		callResult = resultDeleted
		return string(confirmation), nil
	}
	out, err := marshalTask(task)
	if err != nil {
		return "", err
	}
	callResult = resultUpdated
	return out, nil
}
