package openaiclient

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestNativeMessageCapture(t *testing.T) {
	raw := []byte(`{"role":"assistant","content":null,"future":{"id":9007199254740993},"tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"bad{"}}]}`)
	var msg ChatMessage
	require.NoError(t, json.Unmarshal(raw, &msg))
	require.Equal(t, string(raw), string(msg.NativeMessage))
	raw[0] = ' '
	require.Equal(t, byte('{'), msg.NativeMessage[0])
	out, err := json.Marshal(msg)
	require.NoError(t, err)
	require.NotContains(t, string(out), "future")
}

func TestNativeStreamingCapture(t *testing.T) {
	body := `data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"Hi","future":{"id":9007199254740993},"tool_calls":[{"index":0,"id":"a","type":"function","function":{"name":"f","arguments":"{"}}]}}]}
data: {"choices":[{"index":0,"delta":{"content":"!","tool_calls":[{"index":0,"function":{"arguments":"}"}}]},"finish_reason":"tool_calls"}]}
data: [DONE]
`
	response, err := parseStreamingChatResponse(context.Background(), &http.Response{Body: io.NopCloser(strings.NewReader(body))}, &ChatRequest{})
	require.NoError(t, err)
	msg := response.Choices[0].Message
	require.NoError(t, msg.NativeCaptureError)
	require.JSONEq(t, `{"role":"assistant","content":"Hi!","future":{"id":9007199254740993},"tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{}"}}]}`, string(msg.NativeMessage))
	require.Equal(t, "{}", msg.ToolCalls[0].Function.Arguments)
}

func TestNativeStreamingCaptureRejectsLoss(t *testing.T) {
	for _, body := range []string{
		`data: {"choices":[{"index":0,"delta":{"content":"hi","future":{"a":1}}}]}
data: {"choices":[{"index":0,"delta":{"future":{"a":2}},"finish_reason":"stop"}]}
`,
		`data: garbage
data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}
`,
		`data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}
`,
	} {
		response, err := parseStreamingChatResponse(context.Background(), &http.Response{Body: io.NopCloser(strings.NewReader(body))}, &ChatRequest{})
		require.NoError(t, err)
		require.Error(t, response.Choices[0].Message.NativeCaptureError)
		require.Empty(t, response.Choices[0].Message.NativeMessage)
	}
}

func TestNativeStreamingParallelToolIndices(t *testing.T) {
	body := `data: {"choices":[{"index":1,"delta":{"content":"wrong"}},{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"a","type":"function","future":{"n":9007199254740993},"function":{"name":"one","arguments":"{"}},{"index":1,"id":"b","type":"function","function":{"name":"two","arguments":"["}}]}}]}
data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"arguments":"]"}},{"index":0,"function":{"arguments":"}"}}]},"finish_reason":"tool_calls"}]}
`
	response, err := parseStreamingChatResponse(context.Background(), &http.Response{Body: io.NopCloser(strings.NewReader(body))}, &ChatRequest{})
	require.NoError(t, err)
	msg := response.Choices[0].Message
	require.NoError(t, msg.NativeCaptureError)
	require.Equal(t, "{}", msg.ToolCalls[0].Function.Arguments)
	require.Equal(t, "[]", msg.ToolCalls[1].Function.Arguments)
	require.Contains(t, string(msg.NativeMessage), `9007199254740993`)
	require.Empty(t, msg.Content)
}

func TestNativeStreamMalformedToolAndPostFinish(t *testing.T) {
	for _, body := range []string{
		`data: {"choices":[{"index":0,"delta":{"tool_calls":[null]},"finish_reason":"tool_calls"}]}
`,
		`data: {"choices":[{"index":0,"delta":{"content":"first"},"finish_reason":"stop"}]}
data: {"choices":[{"index":0,"delta":{"content":"later"}}]}
`,
	} {
		response, err := parseStreamingChatResponse(context.Background(), &http.Response{Body: io.NopCloser(strings.NewReader(body))}, &ChatRequest{})
		require.NoError(t, err)
		require.Error(t, response.Choices[0].Message.NativeCaptureError)
		require.Empty(t, response.Choices[0].Message.NativeMessage)
	}
}

func TestNativeStreamRequiresIndices(t *testing.T) {
	for _, choice := range []string{
		`{"delta":{"content":"hi"},"finish_reason":"stop"}`,
		`{"index":null,"delta":{"content":"hi"},"finish_reason":"stop"}`,
		`{"index":-1,"delta":{"content":"hi"},"finish_reason":"stop"}`,
		`{"index":0,"delta":{"tool_calls":[{"index":null}]},"finish_reason":"stop"}`,
		`{"index":0,"delta":{"tool_calls":[{}]},"finish_reason":"stop"}`,
	} {
		body := "data: {\"choices\":[" + choice + "]}\n"
		calls := 0
		response, err := parseStreamingChatResponse(context.Background(), &http.Response{Body: io.NopCloser(strings.NewReader(body))}, &ChatRequest{StreamingFunc: func(context.Context, []byte) error { calls++; return nil }})
		require.NoError(t, err)
		require.Error(t, response.Choices[0].Message.NativeCaptureError)
		require.Empty(t, response.Choices[0].Message.NativeMessage)
		require.Zero(t, calls)
	}
}

func TestNativeStreamPreservesExplicitEmptyCalls(t *testing.T) {
	for _, fields := range []string{``, `,"function_call":null`, `,"tool_calls":null`, `,"tool_calls":[]`} {
		body := "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"answer\"" + fields + "},\"finish_reason\":\"stop\"}]}\n"
		response, err := parseStreamingChatResponse(context.Background(), &http.Response{Body: io.NopCloser(strings.NewReader(body))}, &ChatRequest{})
		require.NoError(t, err)
		msg := response.Choices[0].Message
		require.NoError(t, msg.NativeCaptureError)
		require.JSONEq(t, `{"role":"assistant","content":"answer"`+fields+`}`, string(msg.NativeMessage))
	}
}

func TestNativeStreamNullDoesNotOverwriteFunction(t *testing.T) {
	body := `data: {"choices":[{"index":0,"delta":{"role":"assistant","function_call":null,"tool_calls":null}}]}
data: {"choices":[{"index":0,"delta":{"function_call":{"name":"f","arguments":"{}"},"tool_calls":[{"index":0,"id":"a","type":"function","function":{"name":"g","arguments":"[]"}}]}}]}
data: {"choices":[{"index":0,"delta":{"function_call":null,"tool_calls":[]},"finish_reason":"tool_calls"}]}
`
	response, err := parseStreamingChatResponse(context.Background(), &http.Response{Body: io.NopCloser(strings.NewReader(body))}, &ChatRequest{})
	require.NoError(t, err)
	msg := response.Choices[0].Message
	require.NoError(t, msg.NativeCaptureError)
	require.JSONEq(t, `{"role":"assistant","function_call":{"name":"f","arguments":"{}"},"tool_calls":[{"id":"a","type":"function","function":{"name":"g","arguments":"[]"}}]}`, string(msg.NativeMessage))
}
