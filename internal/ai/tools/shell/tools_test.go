package shell

import (
	"context"
	"encoding/json"
	"errors"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/parallel"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func shellTestChatContext(t *testing.T, chatID int64) context.Context {
	t.Helper()
	return requeststate.SetRequestIDInContext(
		t.Context(),
		requeststate.GenerateRequestID(chatID),
	)
}

func shellTestChatLabel(chatID int64) string {
	return strconv.FormatInt(chatID, 10)
}

func shellTestMetricCount(chatLabel, tool, result string) float64 {
	return testutil.ToFloat64(
		metrics.ToolCallsTotal.WithLabelValues(chatLabel, tool, result),
	)
}

func TestShellToolsNamesOrderAndStateless(t *testing.T) {
	service := serviceTestService(
		serviceTestHostEffective(t, nil),
		&serviceTestRuntime{},
		nil,
		nil,
	)
	tools := NewTools(service)
	require.Len(t, tools, 2)
	assert.Equal(t, "execute_command", tools[0].Name())
	assert.Equal(t, "shell_info", tools[1].Name())

	for _, tool := range tools {
		assert.False(t, tool.HasRequestScopedState())
		assert.NotEmpty(t, tool.Description())

		schema := tool.GetOpenAISchema()
		assert.Equal(t, "function", schema.Type)
		require.NotNil(t, schema.Function)
		assert.Equal(t, tool.Name(), schema.Function.Name)
		assert.Equal(t, tool.Description(), schema.Function.Description)
	}
}

func TestExecuteCommandToolDescriptionAndSchema(t *testing.T) {
	service := serviceTestService(
		serviceTestHostEffective(t, nil),
		&serviceTestRuntime{},
		nil,
		nil,
	)
	tool := NewTools(service)[0]
	description := tool.Description()
	for _, fact := range []string{
		"operator-selected",
		"host",
		"CRI",
		"cannot select or change them",
		"shared",
		"all admitted chats and groups",
		"fresh shell",
		"cd do not persist across calls",
		"trailing top-level shell &",
		"background: true",
		"shorter or equal",
		"SIGKILL",
		"may still be running",
		"explanatory message and no exit code",
		"code 124 or 127",
		"completed result",
		"max_output_bytes",
		"omitted byte count",
		"redirect output to a file",
		`status "started"`,
		"runtime-local PID",
		"combined log path",
		"job manager",
		"status query",
		"completion notification",
		"cleanup",
		"log rotation",
		"retention guarantee",
		"immediately exiting child still reports started",
		"grow without bound",
		"image",
		"mounts",
		"instance identity",
		"environment",
		"resource limits",
	} {
		assert.Contains(t, description, fact)
	}

	schema := tool.GetOpenAISchema()
	require.NotNil(t, schema.Function)
	params, ok := schema.Function.Parameters.(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "object", params["type"])
	properties, ok := params["properties"].(map[string]any)
	require.True(t, ok)
	require.Len(t, properties, 4)

	commandProp, ok := properties["command"].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "string", commandProp["type"])
	assert.NotEmpty(t, commandProp["description"])
	assert.Len(t, commandProp, 2)

	directoryProp, ok := properties["directory"].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "string", directoryProp["type"])
	assert.NotEmpty(t, directoryProp["description"])
	assert.Len(t, directoryProp, 2)

	timeoutProp, ok := properties["timeout"].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "string", timeoutProp["type"])
	timeoutDescription, ok := timeoutProp["description"].(string)
	require.True(t, ok)
	assert.Contains(t, timeoutDescription, "Go duration")
	assert.Contains(t, timeoutDescription, "background")
	assert.Len(t, timeoutProp, 2)

	backgroundProp, ok := properties["background"].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "boolean", backgroundProp["type"])
	assert.Equal(t, false, backgroundProp["default"])
	backgroundDescription, ok := backgroundProp["description"].(string)
	require.True(t, ok)
	assert.Contains(t, backgroundDescription, "default false")
	assert.Len(t, backgroundProp, 3)

	assert.Equal(t, []string{"command"}, params["required"])
}

func TestShellInfoToolDescriptionAndSchema(t *testing.T) {
	service := serviceTestService(
		serviceTestHostEffective(t, nil),
		&serviceTestRuntime{},
		nil,
		nil,
	)
	tool := NewTools(service)[1]
	description := tool.Description()
	for _, fact := range []string{
		"takes no arguments",
		"empty JSON object {}",
		"no parameters",
		"read-only",
		"never executes a command",
		"readiness probe",
		"provisions host directories",
		"never renews",
		`runtime "host"`,
		"working_dir",
		`runtime "cri"`,
		"container_status",
		"recreation_pending",
		"mounts",
		"filesystemAccessible",
		"environment variable names and values",
		"secrets",
		"runtime endpoint and connection details",
		"instance identity",
		"image environment contents",
		"Python inventory",
	} {
		assert.Contains(t, description, fact)
	}

	schema := tool.GetOpenAISchema()
	require.NotNil(t, schema.Function)
	params, ok := schema.Function.Parameters.(map[string]any)
	require.True(t, ok)
	assert.Len(t, params, 2)
	assert.Equal(t, "object", params["type"])
	properties, ok := params["properties"].(map[string]any)
	require.True(t, ok)
	assert.Empty(t, properties)
	_, hasRequired := params["required"]
	assert.False(t, hasRequired)
}

func TestExecuteCommandToolValidateParameters(t *testing.T) {
	effective := serviceTestHostEffective(t, func(effective *config.ShellEffective) {
		effective.Timeout = 45 * time.Second
		effective.TimeoutText = "45s"
	})
	runtime := &serviceTestRuntime{
		result: CompletedResult(0, "ok", "", 0, false, ""),
	}
	service := serviceTestService(effective, runtime, nil, nil)
	tool := NewTools(service)[0]

	for _, params := range []map[string]any{
		{"command": "echo hi"},
		{"command": "echo hi", "timeout": "5s"},
		{"command": "echo hi", "directory": "sub"},
		{"command": "echo hi", "background": true},
	} {
		require.NoError(t, tool.ValidateParameters(params))
	}
	assert.Equal(t, 0, runtime.callCount(), "ValidateParameters must not dispatch")

	nilErr := tool.ValidateParameters(nil)
	_, callErr := tool.Call(t.Context(), "{}")
	require.Error(t, nilErr)
	require.Error(t, callErr)
	assert.Equal(t, callErr.Error(), nilErr.Error())

	for _, params := range []map[string]any{
		{},
		{"command": 123},
		{"command": "sleep 5 &"},
		{"command": "echo hi", "timeout": "46s"},
		{"command": "echo hi", "timeout": "5s", "background": true},
		{"command": "echo hi", "extra": true},
	} {
		data, err := json.Marshal(params)
		require.NoError(t, err)
		validateErr := tool.ValidateParameters(params)
		_, callErr := tool.Call(t.Context(), string(data))
		require.Error(t, validateErr)
		require.Error(t, callErr)
		assert.Equal(t, callErr.Error(), validateErr.Error())
	}
	assert.Equal(t, 0, runtime.callCount(), "invalid ValidateParameters must not dispatch")
}

func TestShellInfoToolValidateParameters(t *testing.T) {
	criFake := &serviceTestCRI{discovery: criDiscovery{Status: criStatusRunning}}
	service := serviceTestService(serviceTestCRIEffective(t, nil), criFake, criFake, nil)
	tool := NewTools(service)[1]

	require.NoError(t, tool.ValidateParameters(nil))
	require.NoError(t, tool.ValidateParameters(map[string]any{}))
	assert.Zero(t, criFake.discoverCalls.Load())

	validateErr := tool.ValidateParameters(map[string]any{"b": 2, "a": 1})
	_, serviceErr := service.ShellInfo(t.Context(), `{"a":1,"b":2}`)
	require.Error(t, validateErr)
	require.Error(t, serviceErr)
	assert.Equal(t, serviceErr.Error(), validateErr.Error())
	assert.Contains(t, validateErr.Error(), "takes no parameters")
	assert.Contains(t, validateErr.Error(), "{}")
	assert.Contains(t, validateErr.Error(), "retry")
	assert.Zero(t, criFake.discoverCalls.Load())
}

func TestShellToolParallelNotMatched(t *testing.T) {
	for _, name := range []string{"execute_command", "shell_info"} {
		assert.False(t, parallel.Matches(name), "shell tool %q must stay sequential", name)
		assert.NotContains(t, parallel.Substrings, name)
	}
}

func TestExecuteCommandToolMetrics(t *testing.T) {
	t.Run("success increments success once", func(t *testing.T) {
		const chatID int64 = 9000000001
		chatLabel := shellTestChatLabel(chatID)
		runtime := &serviceTestRuntime{
			result: CompletedResult(0, "ok", "", 0, false, ""),
		}
		service := serviceTestService(serviceTestHostEffective(t, nil), runtime, nil, nil)
		tool := NewTools(service)[0]

		beforeSuccess := shellTestMetricCount(chatLabel, executeCommandToolName, "success")
		beforeError := shellTestMetricCount(chatLabel, executeCommandToolName, "error")
		output, err := tool.Call(
			shellTestChatContext(t, chatID),
			`{"command":"echo hi"}`,
		)
		require.NoError(t, err)
		assert.NotEmpty(t, output)
		assert.Equal(t, beforeSuccess+1, shellTestMetricCount(chatLabel, executeCommandToolName, "success"))
		assert.Equal(t, beforeError, shellTestMetricCount(chatLabel, executeCommandToolName, "error"))
	})

	t.Run("validation failure increments error once", func(t *testing.T) {
		const chatID int64 = 9000000002
		chatLabel := shellTestChatLabel(chatID)
		runtime := &serviceTestRuntime{}
		service := serviceTestService(serviceTestHostEffective(t, nil), runtime, nil, nil)
		tool := NewTools(service)[0]

		beforeSuccess := shellTestMetricCount(chatLabel, executeCommandToolName, "success")
		beforeError := shellTestMetricCount(chatLabel, executeCommandToolName, "error")
		_, err := tool.Call(shellTestChatContext(t, chatID), "{not-json")
		require.Error(t, err)
		assert.Equal(t, beforeSuccess, shellTestMetricCount(chatLabel, executeCommandToolName, "success"))
		assert.Equal(t, beforeError+1, shellTestMetricCount(chatLabel, executeCommandToolName, "error"))
		assert.Equal(t, 0, runtime.callCount())
	})

	t.Run("authorization failure increments error once", func(t *testing.T) {
		const chatID int64 = 9000000003
		chatLabel := shellTestChatLabel(chatID)
		runtime := &serviceTestRuntime{}
		service := serviceTestService(serviceTestHostEffective(t, nil), runtime, nil, nil)
		tool := NewTools(service)[0]
		ctx := requeststate.WithToolScope(
			shellTestChatContext(t, chatID),
			requeststate.ScopeWiki,
		)

		beforeSuccess := shellTestMetricCount(chatLabel, executeCommandToolName, "success")
		beforeError := shellTestMetricCount(chatLabel, executeCommandToolName, "error")
		_, err := tool.Call(ctx, `{"command":"echo hi"}`)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "not available on this execution surface")
		assert.Equal(t, beforeSuccess, shellTestMetricCount(chatLabel, executeCommandToolName, "success"))
		assert.Equal(t, beforeError+1, shellTestMetricCount(chatLabel, executeCommandToolName, "error"))
		assert.Equal(t, 0, runtime.callCount())
	})

	t.Run("runtime failure increments error once", func(t *testing.T) {
		const chatID int64 = 9000000004
		chatLabel := shellTestChatLabel(chatID)
		runtime := &serviceTestRuntime{err: errors.New("runtime launch failed")}
		service := serviceTestService(serviceTestHostEffective(t, nil), runtime, nil, nil)
		tool := NewTools(service)[0]

		beforeSuccess := shellTestMetricCount(chatLabel, executeCommandToolName, "success")
		beforeError := shellTestMetricCount(chatLabel, executeCommandToolName, "error")
		_, err := tool.Call(shellTestChatContext(t, chatID), `{"command":"echo hi"}`)
		require.Error(t, err)
		assert.Equal(t, beforeSuccess, shellTestMetricCount(chatLabel, executeCommandToolName, "success"))
		assert.Equal(t, beforeError+1, shellTestMetricCount(chatLabel, executeCommandToolName, "error"))
	})

	t.Run("missing chat id labels unknown", func(t *testing.T) {
		runtime := &serviceTestRuntime{
			result: CompletedResult(0, "ok", "", 0, false, ""),
		}
		service := serviceTestService(serviceTestHostEffective(t, nil), runtime, nil, nil)
		tool := NewTools(service)[0]

		beforeSuccess := shellTestMetricCount("unknown", executeCommandToolName, "success")
		_, err := tool.Call(t.Context(), `{"command":"echo hi"}`)
		require.NoError(t, err)
		assert.Equal(t, beforeSuccess+1, shellTestMetricCount("unknown", executeCommandToolName, "success"))
	})
}

func TestShellInfoToolMetrics(t *testing.T) {
	t.Run("success increments success once", func(t *testing.T) {
		const chatID int64 = 9100000001
		chatLabel := shellTestChatLabel(chatID)
		criFake := &serviceTestCRI{discovery: criDiscovery{Status: criStatusRunning}}
		service := serviceTestService(serviceTestCRIEffective(t, nil), criFake, criFake, nil)
		tool := NewTools(service)[1]

		beforeSuccess := shellTestMetricCount(chatLabel, shellInfoToolName, "success")
		beforeError := shellTestMetricCount(chatLabel, shellInfoToolName, "error")
		output, err := tool.Call(shellTestChatContext(t, chatID), "{}")
		require.NoError(t, err)
		assert.Contains(t, output, `"container_status":"running"`)
		assert.Equal(t, beforeSuccess+1, shellTestMetricCount(chatLabel, shellInfoToolName, "success"))
		assert.Equal(t, beforeError, shellTestMetricCount(chatLabel, shellInfoToolName, "error"))
	})

	t.Run("argument failure increments error once", func(t *testing.T) {
		const chatID int64 = 9100000002
		chatLabel := shellTestChatLabel(chatID)
		criFake := &serviceTestCRI{discovery: criDiscovery{Status: criStatusRunning}}
		service := serviceTestService(serviceTestCRIEffective(t, nil), criFake, criFake, nil)
		tool := NewTools(service)[1]

		beforeSuccess := shellTestMetricCount(chatLabel, shellInfoToolName, "success")
		beforeError := shellTestMetricCount(chatLabel, shellInfoToolName, "error")
		_, err := tool.Call(shellTestChatContext(t, chatID), `{"extra":1}`)
		require.Error(t, err)
		assert.Equal(t, beforeSuccess, shellTestMetricCount(chatLabel, shellInfoToolName, "success"))
		assert.Equal(t, beforeError+1, shellTestMetricCount(chatLabel, shellInfoToolName, "error"))
		assert.Zero(t, criFake.discoverCalls.Load())
	})

	t.Run("authorization failure increments error once", func(t *testing.T) {
		const chatID int64 = 9100000003
		chatLabel := shellTestChatLabel(chatID)
		criFake := &serviceTestCRI{discovery: criDiscovery{Status: criStatusRunning}}
		service := serviceTestService(serviceTestCRIEffective(t, nil), criFake, criFake, nil)
		tool := NewTools(service)[1]
		ctx := requeststate.WithToolScope(
			shellTestChatContext(t, chatID),
			requeststate.ScopeDreaming,
		)

		beforeSuccess := shellTestMetricCount(chatLabel, shellInfoToolName, "success")
		beforeError := shellTestMetricCount(chatLabel, shellInfoToolName, "error")
		_, err := tool.Call(ctx, "{}")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "not available on this execution surface")
		assert.Equal(t, beforeSuccess, shellTestMetricCount(chatLabel, shellInfoToolName, "success"))
		assert.Equal(t, beforeError+1, shellTestMetricCount(chatLabel, shellInfoToolName, "error"))
		assert.Zero(t, criFake.discoverCalls.Load())
	})

	t.Run("unavailable info still counts as success", func(t *testing.T) {
		const chatID int64 = 9100000004
		chatLabel := shellTestChatLabel(chatID)
		criFake := &serviceTestCRI{
			discovery: criDiscovery{Status: criStatusUnavailable, RecreationPending: false},
		}
		service := serviceTestService(serviceTestCRIEffective(t, nil), criFake, criFake, nil)
		tool := NewTools(service)[1]

		beforeSuccess := shellTestMetricCount(chatLabel, shellInfoToolName, "success")
		output, err := tool.Call(shellTestChatContext(t, chatID), "{}")
		require.NoError(t, err)
		assert.Contains(t, output, `"container_status":"unavailable"`)
		assert.Equal(t, beforeSuccess+1, shellTestMetricCount(chatLabel, shellInfoToolName, "success"))
	})
}

func TestShellServiceDoesNotRecordMetricsDuplicate(t *testing.T) {
	const chatID int64 = 9200000001
	chatLabel := shellTestChatLabel(chatID)
	runtime := &serviceTestRuntime{
		result: CompletedResult(0, "ok", "", 0, false, ""),
	}
	criFake := &serviceTestCRI{discovery: criDiscovery{Status: criStatusRunning}}
	service := serviceTestService(serviceTestHostEffective(t, nil), runtime, criFake, nil)
	tools := NewTools(service)
	ctx := shellTestChatContext(t, chatID)

	beforeExecuteSuccess := shellTestMetricCount(chatLabel, executeCommandToolName, "success")
	beforeInfoSuccess := shellTestMetricCount(chatLabel, shellInfoToolName, "success")

	_, err := service.ExecuteCommand(ctx, `{"command":"echo hi"}`)
	require.NoError(t, err)
	_, err = service.ShellInfo(ctx, "{}")
	require.NoError(t, err)
	assert.Equal(t, beforeExecuteSuccess, shellTestMetricCount(chatLabel, executeCommandToolName, "success"))
	assert.Equal(t, beforeInfoSuccess, shellTestMetricCount(chatLabel, shellInfoToolName, "success"))

	_, err = tools[0].Call(ctx, `{"command":"echo hi"}`)
	require.NoError(t, err)
	_, err = tools[1].Call(ctx, "{}")
	require.NoError(t, err)
	assert.Equal(t, beforeExecuteSuccess+1, shellTestMetricCount(chatLabel, executeCommandToolName, "success"))
	assert.Equal(t, beforeInfoSuccess+1, shellTestMetricCount(chatLabel, shellInfoToolName, "success"))
}

func TestShellToolsCallDelegation(t *testing.T) {
	result := CompletedResult(7, "out", "err", 1500*time.Millisecond, true, "")
	expected, err := result.JSON()
	require.NoError(t, err)
	runtime := &serviceTestRuntime{result: result}
	service := serviceTestService(serviceTestHostEffective(t, nil), runtime, nil, nil)
	tools := NewTools(service)

	output, err := tools[0].Call(t.Context(), `{"command":"echo hi"}`)
	require.NoError(t, err)
	assert.Equal(t, expected, output)
	req := runtime.lastRequest(t)
	assert.Equal(t, "echo hi", req.Command)

	serviceInfoOutput, err := service.ShellInfo(t.Context(), "{}")
	require.NoError(t, err)
	toolInfoOutput, err := tools[1].Call(t.Context(), "{}")
	require.NoError(t, err)
	assert.Equal(t, serviceInfoOutput, toolInfoOutput)
	assert.True(t, strings.Contains(toolInfoOutput, `"runtime":"host"`))

	runtimeErr := errors.New("execute_command runtime sentinel")
	runtime.err = runtimeErr
	failedOutput, err := tools[0].Call(t.Context(), `{"command":"echo hi"}`)
	assert.Empty(t, failedOutput)
	require.Error(t, err)
	assert.ErrorIs(t, err, runtimeErr)
}
