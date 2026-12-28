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

const executeCommandToolDescription = `Run a shell command and return a JSON result object. The runtime, shell, image, mounts, instance identity, environment, and resource limits are operator-selected and fixed; model arguments cannot select or change them, and there is no host fallback when CRI is configured. In CRI mode one long-lived workload container is shared by all admitted chats and groups, so files, processes, logs, network access, and resource capacity are shared. Each call runs in a fresh shell started in the runtime working directory (or the directory argument override); shell variables and cd do not persist across calls. The command text is parsed once in the configured shell dialect and is never rewritten.

Arguments: required non-empty "command" string; optional "directory" string (non-empty, no NUL) overriding the working directory for this call; optional "timeout" Go duration string (positive, not greater than the configured foreground maximum; shorter or equal values are accepted; the timeout applies only to foreground commands and is rejected when background is true); optional "background" boolean (default false). A trailing top-level shell & operator is rejected syntactically regardless of the background flag; remove it and use background: true for asynchronous execution. Quoted or escaped ampersands, &&, redirections such as 2>&1, heredoc data, and an earlier backgrounded command followed by a foreground final statement remain valid, but the syntactic check cannot prevent deliberate detachment or nested interpreters.

Foreground calls wait synchronously and capture stdout and stderr separately under one shared max_output_bytes budget. A stream shortened by the budget keeps its beginning and end separated by an inline omission marker with the omitted byte count and advice to redirect output to a file for complete output; truncated is true only for budget omission. On timeout, host mode terminates the command's process group with SIGKILL, while CRI mode only stops the bot from waiting and the process may still be running and writing files. A timeout result includes an explanatory message and no exit code. A command that exits naturally with code 124 or 127, or any other nonzero exit code, is a completed result with that exit_code, not a tool error. The result JSON object has status completed with exit_code, stdout, stderr, duration_ms, truncated, and an optional message (only when a host descendant kept output pipes open after the shell exited), status timeout with stdout, stderr, duration_ms, truncated, and message, or status started with pid and log_file.

With background: true the command starts in the background and returns immediately with status "started", the runtime-local PID, and a temporary combined log path. There is no job manager, status query, completion notification, cleanup, log rotation, or retention guarantee; the PID may refer to a shell running a pipeline and can be reused, an immediately exiting child still reports started, and background logs and workspace files can grow without bound. No foreground timeout applies to background processes.`

const shellInfoToolDescription = `Report read-only information about the bot instance's operator-selected shell runtime and, in CRI mode, current workload state. shell_info takes no arguments: pass an empty JSON object {} and no parameters; any supplied parameter is rejected. The runtime, shell, image, mounts, instance identity, environment, and resource limits are fixed by the operator and cannot be changed through this tool.

Strictly read-only: shell_info never executes a command, runs a readiness probe, pulls an image, provisions host directories, creates, updates, repairs, recreates, stops, or removes workloads, and never renews an expired container. In host mode it returns runtime "host", shell, timeout, max_output_bytes, and working_dir (the effective absolute host working directory). In CRI mode it returns runtime "cri", shell, timeout, max_output_bytes, image, working_dir (the configured container working directory; empty when the image default applies), lifetime, container_status (running, expired, outdated, stopped, unready, missing, conflict, or unavailable), recreation_pending (true when the next authorized valid execute_command would create or replace the workload before running; false for running, conflict under Error, and unavailable), and mounts in configuration order with name, hostPath (omitted for emptyDir mounts), emptyDir (true for emptyDir mounts), mountPath, readOnly, and filesystemAccessible; an implicit emptyDir mount named tg-harness-tmp appears last at /tmp when readOnlyRootFilesystem and shell.cri.emptyDirRoot are configured without an explicit /tmp mount. filesystemAccessible is true only when the active filesystem tool allowed roots permit the host mount root itself; it is false for emptyDir mounts and when filesystem tools are disabled and cannot prove OS access, namespace identity, or descendant permissions. expired may still be running; unavailable means the state is unknown and is not reported as stopped; conflict is reported without deleting anything.

The response omits environment variable names and values, secrets, runtime endpoint and connection details, instance identity, image environment contents, and Python inventory.`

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
