package shell

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"slices"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

const (
	executeCommandToolName = "execute_command"
	shellInfoToolName      = "shell_info"

	toolResultSuccess metrics.ToolResult = "success"
)

// Tool mirrors internal/ai/tools.LangChainTool locally to avoid an import
// cycle (the parent tools package imports this package for registration).
type Tool interface {
	Name() string
	Description() string
	Call(ctx context.Context, input string) (string, error)
	GetOpenAISchema() llms.Tool
	ValidateParameters(params map[string]any) error
	HasRequestScopedState() bool
}

// NewTools returns exactly two stateless adapters in deterministic order:
// execute_command, shell_info.
func NewTools(service *Service) []Tool {
	return []Tool{
		&executeCommandTool{service: service},
		&shellInfoTool{service: service},
	}
}

const executeCommandToolDescription = `Run a shell command in the configured execution environment. Use shell_info to inspect the shell, working directory, mounts, and execution limits.

Each call starts a fresh shell. Changes to the working directory and shell variables do not persist across calls. Files and processes may be shared with other chats. Avoid interfering with unrelated work.

Completed foreground commands return an exit code, stdout, and stderr. A nonzero exit code still indicates that the command finished. Large output is truncated. Redirect it to a file when you need the full output.

A timeout does not guarantee that the command stopped. Check for running processes and existing side effects before retrying.

Use background: true instead of a trailing & for asynchronous execution. The result contains a PID and the path to a temporary combined log file. Check progress manually. There are no completion notifications or automatic cleanup. The foreground timeout does not apply to background commands.`

const shellInfoToolDescription = `Inspect the shell execution environment without running commands or changing its state. This tool takes no arguments.

Reports the configured shell, working directory, foreground timeout, and output size limit. Container environments also report their image, lifetime, current status, and configured mounts.

Use mountPath for shell commands and the corresponding hostPath, when present, for filesystem tools. filesystemAccessible indicates whether filesystem tools allow access to the host mount root. File permissions may still restrict access.

If recreation_pending is true, the next execute_command may create or replace the container. Replacement interrupts running processes. Container-local files and emptyDir contents do not carry over. Files on hostPath mounts persist across replacements.

An expired container may still be running. An unavailable status means the current state is unknown.`

type executeCommandTool struct {
	service *Service
}

func (t *executeCommandTool) Name() string { return executeCommandToolName }

func (t *executeCommandTool) Description() string { return executeCommandToolDescription }

func (t *executeCommandTool) Call(ctx context.Context, input string) (string, error) {
	if ctx == nil {
		ctx = context.TODO()
	}
	callResult := metrics.ToolResultError
	defer func() {
		chatID, ok := requeststate.GetChatIDFromContext(ctx)
		if !ok {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	output, err := t.service.ExecuteCommand(ctx, input)
	if err != nil {
		return "", err
	}
	callResult = toolResultSuccess
	return output, nil
}

func (t *executeCommandTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        executeCommandToolName,
			Description: executeCommandToolDescription,
			Parameters:  executeCommandParameters(),
		},
	}
}

func (t *executeCommandTool) ValidateParameters(params map[string]any) error {
	if params == nil {
		params = map[string]any{}
	}
	data, err := json.Marshal(params)
	if err != nil {
		return fmt.Errorf(
			"execute_command could not encode its parameters for validation: %v; pass one JSON object with the required \"command\" string and optional directory, timeout, and background fields and retry",
			err,
		)
	}
	_, err = ValidateExecuteCommand(context.Background(), string(data), CommandConfig{
		Shell:          t.service.effective.Shell,
		DefaultTimeout: t.service.effective.Timeout,
	})
	return err
}

func (t *executeCommandTool) HasRequestScopedState() bool { return false }

func executeCommandParameters() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"command": map[string]any{
				"type":        "string",
				"description": "Required non-empty shell command text. It is parsed once in the configured shell dialect for syntax and trailing-& validation; the original text is never rewritten.",
			},
			"directory": map[string]any{
				"type":        "string",
				"description": "Optional non-empty working-directory override for this call. Relative paths resolve from the runtime working directory; omit to use the default. Does not persist across calls.",
			},
			"timeout": map[string]any{
				"type":        "string",
				"description": "Optional foreground timeout as a positive Go duration string (for example \"30s\"), not greater than the configured default; shorter or equal is accepted. Valid only when background is false.",
			},
			"background": map[string]any{
				"type":        "boolean",
				"description": "Optional; default false. Set true to start the command asynchronously and return only the runtime-local PID and combined log path. No foreground timeout applies; use this instead of a trailing top-level &.",
				"default":     false,
			},
		},
		"required": []string{"command"},
	}
}

type shellInfoTool struct {
	service *Service
}

func (t *shellInfoTool) Name() string { return shellInfoToolName }

func (t *shellInfoTool) Description() string { return shellInfoToolDescription }

func (t *shellInfoTool) Call(ctx context.Context, input string) (string, error) {
	if ctx == nil {
		ctx = context.TODO()
	}
	callResult := metrics.ToolResultError
	defer func() {
		chatID, ok := requeststate.GetChatIDFromContext(ctx)
		if !ok {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	output, err := t.service.ShellInfo(ctx, input)
	if err != nil {
		return "", err
	}
	callResult = toolResultSuccess
	return output, nil
}

func (t *shellInfoTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        shellInfoToolName,
			Description: shellInfoToolDescription,
			Parameters:  shellInfoParameters(),
		},
	}
}

func (t *shellInfoTool) ValidateParameters(params map[string]any) error {
	if len(params) == 0 {
		return nil
	}
	keys := slices.Sorted(maps.Keys(params))
	return fmt.Errorf(
		"shell_info takes no parameters, but got %q; remove all parameters and pass an empty JSON object {} and retry",
		keys,
	)
}

func (t *shellInfoTool) HasRequestScopedState() bool { return false }

func shellInfoParameters() map[string]any {
	return map[string]any{
		"type":       "object",
		"properties": map[string]any{},
	}
}
