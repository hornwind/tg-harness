package tasktool

import (
	"context"
	"encoding/json"
	"fmt"
	"path/filepath"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// chatCtx builds a chat-scoped context the way production requests do.
func chatCtx(t *testing.T, chatID int64) context.Context {
	t.Helper()
	return requeststate.SetRequestIDInContext(
		t.Context(), requeststate.GenerateRequestID(chatID))
}

// newTestTools opens a temp bbolt repository and returns the four tools
// over it, in ToolNames order.
func newTestTools(t *testing.T) ([]langchainTool, *bboltstor.Repository) {
	t.Helper()
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "test.db"), "test")
	require.NoError(t, err)
	t.Cleanup(repo.Close)
	return NewTools(repo), repo
}

// callTool invokes a tool by name and requires success.
func callTool(t *testing.T, tools []langchainTool, ctx context.Context, name, input string) string {
	t.Helper()
	for _, tool := range tools {
		if tool.Name() != name {
			continue
		}
		out, err := tool.Call(ctx, input)
		require.NoError(t, err, fmt.Sprintf("%s call failed", name))
		return out
	}
	t.Fatalf("tool %s not found", name)
	return ""
}

func TestNewTools_OrderMatchesToolNames(t *testing.T) {
	tools, _ := newTestTools(t)
	require.Len(t, tools, len(ToolNames))
	for i, tool := range tools {
		assert.Equal(t, ToolNames[i], tool.Name())
		assert.False(t, tool.HasRequestScopedState())
	}
}

func TestGet_FullRecord(t *testing.T) {
	tools, _ := newTestTools(t)
	ctx := chatCtx(t, testChatID)

	callTool(t, tools, ctx, "TaskCreate",
		`{"subject":"Full","description":"Every field","metadata":{"k":"v"}}`)
	callTool(t, tools, ctx, "TaskCreate", `{"subject":"Second","description":"Blocked"}`)
	callTool(t, tools, ctx, "TaskCreate", `{"subject":"Third","description":"Blocker"}`)
	callTool(t, tools, ctx, "TaskUpdate", `{"taskId":"1","owner":"worker","status":"in_progress"}`)
	callTool(t, tools, ctx, "TaskUpdate", `{"taskId":"1","addBlockedBy":["3"]}`)
	callTool(t, tools, ctx, "TaskUpdate", `{"taskId":"2","addBlockedBy":["1"]}`)

	out := callTool(t, tools, ctx, "TaskGet", `{"taskId":"1"}`)
	var record map[string]any
	require.NoError(t, json.Unmarshal([]byte(out), &record))
	for _, key := range []string{"id", "subject", "description", "status", "owner", "metadata", "blocks", "blockedBy"} {
		assert.Contains(t, record, key, "full record must carry %s", key)
	}
	assert.Equal(t, "in_progress", record["status"])
	assert.Equal(t, "worker", record["owner"])
	assert.Equal(t, []any{"3"}, record["blockedBy"])
	assert.Equal(t, []any{"2"}, record["blocks"])
	assert.Equal(t, "v", record["metadata"].(map[string]any)["k"])
}

func TestList_EmptyList(t *testing.T) {
	tools, _ := newTestTools(t)
	ctx := chatCtx(t, testChatID)
	assert.Equal(t, `{"tasks":[]}`, callTool(t, tools, ctx, "TaskList", "{}"))
}

func TestList_SummaryKeysOnly(t *testing.T) {
	tools, _ := newTestTools(t)
	ctx := chatCtx(t, testChatID)
	callTool(t, tools, ctx, "TaskCreate",
		`{"subject":"Summary","description":"Long description","metadata":{"k":"v"}}`)
	callTool(t, tools, ctx, "TaskUpdate", `{"taskId":"1","owner":"worker","addBlockedBy":[]}`)

	out := callTool(t, tools, ctx, "TaskList", `{}`)
	var parsed struct {
		Tasks []map[string]any `json:"tasks"`
	}
	require.NoError(t, json.Unmarshal([]byte(out), &parsed))
	require.Len(t, parsed.Tasks, 1)
	summary := parsed.Tasks[0]
	assert.ElementsMatch(t, []string{"id", "subject", "status", "owner"}, keysOf(summary))
}

// keysOf returns the map's keys for set comparison.
func keysOf(m map[string]any) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	return keys
}

func TestUpdate_KeyPresence(t *testing.T) {
	tools, _ := newTestTools(t)
	ctx := chatCtx(t, testChatID)
	callTool(t, tools, ctx, "TaskCreate",
		`{"subject":"Original","description":"Original description","metadata":{"a":"1","b":"2"}}`)

	// empty-string subject sets empty, other fields untouched
	out := callTool(t, tools, ctx, "TaskUpdate", `{"taskId":"1","subject":""}`)
	var record map[string]any
	require.NoError(t, json.Unmarshal([]byte(out), &record))
	assert.Equal(t, "", record["subject"])
	assert.Equal(t, "Original description", record["description"])
	assert.Equal(t, map[string]any{"a": "1", "b": "2"}, record["metadata"])

	// null metadata entry deletes the key
	out = callTool(t, tools, ctx, "TaskUpdate", `{"taskId":"1","metadata":{"b":null,"c":"3"}}`)
	require.NoError(t, json.Unmarshal([]byte(out), &record))
	assert.Equal(t, map[string]any{"a": "1", "c": "3"}, record["metadata"])

	// taskId-only update changes nothing else
	out = callTool(t, tools, ctx, "TaskUpdate", `{"taskId":"1"}`)
	require.NoError(t, json.Unmarshal([]byte(out), &record))
	assert.Equal(t, "", record["subject"])
	assert.Equal(t, "Original description", record["description"])
	assert.Equal(t, map[string]any{"a": "1", "c": "3"}, record["metadata"])
}

func TestUpdate_DeleteConfirmation(t *testing.T) {
	tools, _ := newTestTools(t)
	ctx := chatCtx(t, testChatID)
	callTool(t, tools, ctx, "TaskCreate", `{"subject":"Doomed","description":"Removed"}`)

	out := callTool(t, tools, ctx, "TaskUpdate", `{"taskId":"1","status":"deleted"}`)
	assert.Equal(t, `{"taskId":"1","status":"deleted"}`, out)

	_, err := callToolErr(t, tools, ctx, "TaskGet", `{"taskId":"1"}`)
	require.Error(t, err)
}

// callToolErr invokes a tool by name and returns its error.
func callToolErr(t *testing.T, tools []langchainTool, ctx context.Context, name, input string) (string, error) {
	t.Helper()
	for _, tool := range tools {
		if tool.Name() == name {
			return tool.Call(ctx, input)
		}
	}
	t.Fatalf("tool %s not found", name)
	return "", nil
}

func TestTool_NoChatContext(t *testing.T) {
	tools, _ := newTestTools(t)
	ctx := t.Context() // no request ID -> no chat

	// TaskGet/TaskUpdate need a valid taskId so validation passes and the
	// missing chat context is what rejects the call.
	inputs := map[string]string{
		"TaskCreate": `{"subject":"s","description":"d"}`,
		"TaskGet":    `{"taskId":"1"}`,
		"TaskList":   `{}`,
		"TaskUpdate": `{"taskId":"1"}`,
	}
	for _, name := range ToolNames {
		_, err := callToolErr(t, tools, ctx, name, inputs[name])
		require.Error(t, err, "%s must fail without a chat context", name)
		assert.Contains(t, err.Error(), "task tools require a chat context")
	}
}

func TestTool_UnknownTaskID(t *testing.T) {
	tools, _ := newTestTools(t)
	ctx := chatCtx(t, testChatID)

	_, err := callToolErr(t, tools, ctx, "TaskGet", `{"taskId":"99"}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), `"99"`)
	assert.Contains(t, err.Error(), "TaskList")

	_, err = callToolErr(t, tools, ctx, "TaskUpdate", `{"taskId":"99","status":"completed"}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), `"99"`)
	assert.Contains(t, err.Error(), "TaskList")
}

func TestTool_ErrorMessages(t *testing.T) {
	tools, _ := newTestTools(t)
	ctx := chatCtx(t, testChatID)

	cases := []struct {
		name     string
		input    string
		contains []string
	}{
		{
			name:     "malformed json",
			input:    `{"subject":`,
			contains: []string{"TaskCreate failed", "not valid JSON", "Resend"},
		},
		{
			name:     "missing required subject",
			input:    `{"description":"d"}`,
			contains: []string{"TaskCreate failed", "subject is required"},
		},
		{
			name:     "empty required subject",
			input:    `{"subject":"","description":"d"}`,
			contains: []string{"TaskCreate failed", "subject must not be empty"},
		},
		{
			name:     "unknown field",
			input:    `{"subject":"s","description":"d","priority":1}`,
			contains: []string{"TaskCreate failed", "unknown parameter", "priority"},
		},
		{
			name:     "tasklist takes no parameters",
			input:    `{"all":true}`,
			contains: []string{"TaskList failed", "no parameters"},
		},
		{
			name:     "bad status value",
			input:    `{"taskId":"1","status":"done"}`,
			contains: []string{"TaskUpdate failed", `"done" is not valid`, `"deleted"`},
		},
		{
			name:     "scalar null rejected",
			input:    `{"taskId":"1","subject":null}`,
			contains: []string{"TaskUpdate failed", "subject must be a string", "null"},
		},
		{
			name:     "non-string taskId",
			input:    `{"taskId":1}`,
			contains: []string{"TaskUpdate failed", "taskId must be a string"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			toolName := "TaskCreate"
			if tc.name == "tasklist takes no parameters" {
				toolName = "TaskList"
			} else if tc.name == "bad status value" || tc.name == "scalar null rejected" || tc.name == "non-string taskId" {
				toolName = "TaskUpdate"
			}
			_, err := callToolErr(t, tools, ctx, toolName, tc.input)
			require.Error(t, err)
			for _, want := range tc.contains {
				assert.Contains(t, err.Error(), want)
			}
		})
	}
}

func TestOutputCasing_ToolOutputs(t *testing.T) {
	tools, _ := newTestTools(t)
	ctx := chatCtx(t, testChatID)

	created := callTool(t, tools, ctx, "TaskCreate",
		`{"subject":"Cased","description":"Description","metadata":{"k":"v"}}`)
	var record map[string]any
	require.NoError(t, json.Unmarshal([]byte(created), &record))
	assert.ElementsMatch(t, []string{"id", "subject", "description", "status", "metadata"}, keysOf(record))

	callTool(t, tools, ctx, "TaskCreate", `{"subject":"Blocked","description":"Description"}`)
	callTool(t, tools, ctx, "TaskUpdate", `{"taskId":"2","addBlockedBy":["1"]}`)

	got := callTool(t, tools, ctx, "TaskGet", `{"taskId":"2"}`)
	require.NoError(t, json.Unmarshal([]byte(got), &record))
	assert.Contains(t, record, "blockedBy")
	for _, snake := range []string{"task_id", "blocked_by", "next_id"} {
		assert.NotContains(t, record, snake)
	}

	listed := callTool(t, tools, ctx, "TaskList", `{}`)
	var listParsed map[string]any
	require.NoError(t, json.Unmarshal([]byte(listed), &listParsed))
	assert.Contains(t, listParsed, "tasks")
	assert.NotContains(t, listParsed, "next_id")

	deleted := callTool(t, tools, ctx, "TaskUpdate", `{"taskId":"2","status":"deleted"}`)
	assert.JSONEq(t, `{"taskId":"2","status":"deleted"}`, deleted)
}
