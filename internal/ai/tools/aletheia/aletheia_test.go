package aletheia

import (
	"context"
	"encoding/json"
	"errors"
	"maps"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Local mirror of the registry interface; the real interface cannot be
// imported without creating a cycle.
type shellLangChainTool interface {
	Name() string
	Description() string
	Call(ctx context.Context, input string) (string, error)
	GetOpenAISchema() llms.Tool
	ValidateParameters(params map[string]interface{}) error
	HasRequestScopedState() bool
}

var _ shellLangChainTool = (*Tool)(nil)

type shellFakeAdmitter struct {
	calls []toolRequest
	err   error
}

func (f *shellFakeAdmitter) admit(_ context.Context, req toolRequest) error {
	f.calls = append(f.calls, req)
	return f.err
}

func (f *shellFakeAdmitter) shutdown(context.Context) error { return nil }

func shellTestContext(t *testing.T, chatID int64) context.Context {
	t.Helper()
	return requeststate.SetRequestIDInContext(t.Context(), requeststate.GenerateRequestID(chatID))
}

func TestToolWireContract(t *testing.T) {
	tool := newTool(&shellFakeAdmitter{})
	assert.Equal(t, "aletheia", tool.Name())
	desc := strings.ToLower(tool.Description())
	assert.Contains(t, desc, "solve")
	assert.Contains(t, desc, "verify")
	assert.False(t, tool.HasRequestScopedState())

	schema := tool.GetOpenAISchema()
	require.Equal(t, "function", schema.Type)
	require.NotNil(t, schema.Function)
	assert.Equal(t, "aletheia", schema.Function.Name)
	assert.Equal(t, tool.Description(), schema.Function.Description)
	assert.False(t, schema.Function.Strict)

	params, ok := schema.Function.Parameters.(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "object", params["type"])
	assert.Equal(t, []string{"problem"}, params["required"])
	assert.Equal(t, false, params["additionalProperties"])

	props, ok := params["properties"].(map[string]any)
	require.True(t, ok)
	assert.ElementsMatch(t, []string{"problem", "context", "criteria", "candidate", "mode"}, slices.Collect(maps.Keys(props)))
	for name, raw := range props {
		prop, ok := raw.(map[string]any)
		require.True(t, ok, name)
		assert.Equal(t, "string", prop["type"], name)
	}
	modeProp := props["mode"].(map[string]any)
	assert.Equal(t, []string{"solve", "verify"}, modeProp["enum"])
	assert.Equal(t, "solve", modeProp["default"])
}

func TestValidateParametersAndCallAgree(t *testing.T) {
	tests := []struct {
		name        string
		params      map[string]any
		wantErrPart string
	}{
		{name: "minimal solve", params: map[string]any{"problem": "find the root"}},
		{name: "full solve with candidate", params: map[string]any{
			"problem": "p", "context": "c", "criteria": "r", "candidate": "answer", "mode": "solve",
		}},
		{name: "explicit empty mode defaults to solve", params: map[string]any{"problem": "p", "mode": ""}},
		{name: "verify with candidate", params: map[string]any{"problem": "p", "candidate": "answer", "mode": "verify"}},
		{name: "null params", params: nil, wantErrPart: "not null"},
		{name: "missing problem", params: map[string]any{"context": "c"}, wantErrPart: "\"problem\" is required"},
		{name: "blank problem", params: map[string]any{"problem": " \t\n"}, wantErrPart: "\"problem\" is required"},
		{name: "non-string problem", params: map[string]any{"problem": 12}, wantErrPart: "must be a string"},
		{name: "null field value", params: map[string]any{"problem": "p", "candidate": nil}, wantErrPart: "must be a string"},
		{name: "non-string context", params: map[string]any{"problem": "p", "context": true}, wantErrPart: "must be a string"},
		{name: "unknown field", params: map[string]any{"problem": "p", "system_prompt": "x"}, wantErrPart: "unknown field"},
		{name: "unknown mode", params: map[string]any{"problem": "p", "mode": "explain"}, wantErrPart: "unknown mode"},
		{name: "verify missing candidate", params: map[string]any{"problem": "p", "mode": "verify"}, wantErrPart: "requires a non-blank \"candidate\""},
		{name: "verify blank candidate", params: map[string]any{"problem": "p", "candidate": "   ", "mode": "verify"}, wantErrPart: "must not be blank"},
		{name: "solve blank candidate", params: map[string]any{"problem": "p", "candidate": "   "}, wantErrPart: "must not be blank"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			admitter := &shellFakeAdmitter{}
			tool := newTool(admitter)
			err := tool.ValidateParameters(tc.params)
			if tc.wantErrPart == "" {
				require.NoError(t, err)
			} else {
				require.Error(t, err)
				assert.Contains(t, err.Error(), tc.wantErrPart)
			}
			// Call path agrees for map-derived JSON objects.
			if tc.params == nil {
				out, callErr := tool.Call(shellTestContext(t, 42), "null")
				assert.Empty(t, out)
				require.Error(t, callErr)
				assert.Contains(t, callErr.Error(), "not null")
				assert.Empty(t, admitter.calls)
				return
			}
			data, err := json.Marshal(tc.params)
			require.NoError(t, err)
			out, callErr := tool.Call(shellTestContext(t, 42), string(data))
			if tc.wantErrPart == "" {
				require.NoError(t, callErr)
				assert.Equal(t, acknowledgmentText, out)
				require.Len(t, admitter.calls, 1)
			} else {
				assert.Empty(t, out)
				require.Error(t, callErr)
				assert.Contains(t, callErr.Error(), tc.wantErrPart)
				assert.Empty(t, admitter.calls)
			}
		})
	}
}

func TestCallDecodesAndBindsRequest(t *testing.T) {
	admitter := &shellFakeAdmitter{}
	tool := newTool(admitter)
	ctx := shellTestContext(t, 77)

	out, err := tool.Call(ctx, `{"problem":"prove P","context":"given Q","criteria":"short","candidate":"draft","mode":"solve"}`)
	require.NoError(t, err)
	assert.Equal(t, acknowledgmentText, out)
	require.Len(t, admitter.calls, 1)
	got := admitter.calls[0]
	assert.Equal(t, int64(77), got.ChatID)
	assert.Equal(t, "prove P", got.Problem)
	assert.Equal(t, "given Q", got.Context)
	assert.Equal(t, "short", got.Criteria)
	assert.Equal(t, "draft", got.Candidate)
	assert.Equal(t, modeSolve, got.Mode)

	admitter.calls = nil
	_, err = tool.Call(ctx, `{"problem":"prove P","candidate":"draft","mode":"verify"}`)
	require.NoError(t, err)
	require.Len(t, admitter.calls, 1)
	assert.Equal(t, modeVerify, admitter.calls[0].Mode)

	admitter.calls = nil
	_, err = tool.Call(ctx, `{"problem":"prove P"}`)
	require.NoError(t, err)
	require.Len(t, admitter.calls, 1)
	assert.Equal(t, modeSolve, admitter.calls[0].Mode)
	assert.Empty(t, admitter.calls[0].Candidate)
}

func TestCallRejectsBadJSONAndChatIDs(t *testing.T) {
	tool := newTool(&shellFakeAdmitter{})
	ctx := shellTestContext(t, 42)
	for _, input := range []string{"", "{", "[]", `"text"`, "null", `{"problem":"p"} extra`} {
		out, err := tool.Call(ctx, input)
		assert.Empty(t, out, input)
		require.Error(t, err, input)
		assert.Contains(t, strings.ToLower(err.Error()), "json object", input)
	}

	valid := `{"problem":"p"}`
	for name, badCtx := range map[string]context.Context{
		"background without request id": t.Context(),
		"malformed request id":          requeststate.SetRequestIDInContext(t.Context(), "not-a-request-id"),
		"zero chat id":                  requeststate.SetRequestIDInContext(t.Context(), "req_0_1"),
	} {
		t.Run(name, func(t *testing.T) {
			out, err := tool.Call(badCtx, valid)
			assert.Empty(t, out)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "no chat ID")
		})
	}
}

func TestCallRejectsCanceledOrNilContext(t *testing.T) {
	admitter := &shellFakeAdmitter{}
	tool := newTool(admitter)

	out, err := tool.Call(nil, `{"problem":"p"}`) //nolint:staticcheck // the intentional nil context must be rejected before admission
	assert.Empty(t, out)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "live context")

	ctx, cancel := context.WithCancel(shellTestContext(t, 42))
	cancel()
	out, err = tool.Call(ctx, `{"problem":"p"}`)
	assert.Empty(t, out)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "canceled")
	assert.Empty(t, admitter.calls)
}

func TestCallPropagatesAdmissionErrorWithoutAck(t *testing.T) {
	admitter := &shellFakeAdmitter{err: errors.New("aletheia is already solving a request in this chat; wait")}
	tool := newTool(admitter)
	out, err := tool.Call(shellTestContext(t, 42), `{"problem":"p"}`)
	assert.Empty(t, out)
	require.Error(t, err)
	assert.Equal(t, admitter.err, err)
	require.Len(t, admitter.calls, 1)
}
