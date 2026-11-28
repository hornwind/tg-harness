package msghandler

import (
	"context"
	"encoding/json"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendmessage"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/require"
	"testing"
)

func TestSendDuringMainTurnWithoutSteering(t *testing.T) {
	server, bodies := newStatusCaptureServer(t, `{"choices":[{"message":{"role":"assistant","tool_calls":[{"id":"send1","type":"function","function":{"name":"send_message","arguments":"{\"text\":\"progress\"}"}}]}}]}`, `{"choices":[{"message":{"role":"assistant","content":"done"}}]}`)
	registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 0)
	mh := newStatusTestHandler(t)
	require.NoError(t, mh.toolExecutor.RegisterTool(sendmessage.New()))
	calls := 0
	ctx := sendmessage.Bind(t.Context(), func(ctx context.Context, text string) error {
		calls++
		require.Equal(t, "progress", text)
		_, sender := sendmessage.Consume(ctx)
		require.NotNil(t, sender)
		return nil
	})
	original := statusCarriage(1902)
	original.Msg.ID = 77
	answer, err := mh.HandleImmediateResponse(ctx, 1902, original)
	require.NoError(t, err)
	require.Equal(t, "done", answer.Msg.Text)
	bucket, e := mh.storage.GetCtxBucket("1902")
	require.NoError(t, e)
	stored, e := bucket.GetCurrentContext("")
	require.NoError(t, e)
	count := 0
	for _, m := range stored {
		if m.ID == 77 {
			count++
		}
	}
	require.Equal(t, 1, count)
	require.Equal(t, 1, calls)
	require.Len(t, bodies(), 2)
	var request map[string]interface{}
	require.NoError(t, json.Unmarshal([]byte(bodies()[1]), &request))
	require.Contains(t, bodies()[1], "queued")
}

type senderScopeProcessor struct{ t *testing.T }

func (p senderScopeProcessor) ProcessToolCall(ctx context.Context, call llms.ToolCall) (interface{}, error) {
	_, sender := sendmessage.Consume(ctx)
	if call.FunctionCall.Name == sendmessage.Name {
		require.NotNil(p.t, sender)
	} else {
		require.Nil(p.t, sender)
	}
	return nil, nil
}
func TestSenderOnlyDirectInvocation(t *testing.T) {
	processor := sendingProcessor{processor: senderScopeProcessor{t}, sender: func(context.Context, string) error { return nil }}
	for _, name := range []string{"delegate_task", sendmessage.Name, "context_compaction"} {
		_, err := processor.ProcessToolCall(t.Context(), llms.ToolCall{FunctionCall: &llms.FunctionCall{Name: name}})
		require.NoError(t, err)
	}
}

type nestedSendProbe struct {
	sendmessage.Tool
	check func(context.Context)
}

func (*nestedSendProbe) Name() string { return "nested_send_probe" }
func (p *nestedSendProbe) Call(ctx context.Context, _ string) (string, error) {
	p.check(ctx)
	return "checked", nil
}
func TestOrdinaryToolCannotInheritSender(t *testing.T) {
	server, _ := newStatusCaptureServer(t, `{"choices":[{"message":{"role":"assistant","tool_calls":[{"id":"probe","type":"function","function":{"name":"nested_send_probe","arguments":"{}"}}]}}]}`, `{"choices":[{"message":{"role":"assistant","content":"done"}}]}`)
	registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 0)
	mh := newStatusTestHandler(t)
	checked := false
	require.NoError(t, mh.toolExecutor.RegisterTool(&nestedSendProbe{check: func(ctx context.Context) {
		checked = true
		_, err := sendmessage.New().Call(ctx, `{"text":"leak"}`)
		require.ErrorContains(t, err, "interactive")
	}}))
	ctx := sendmessage.Bind(t.Context(), func(context.Context, string) error { t.Fatal("nested tool leaked sender"); return nil })
	_, err := mh.HandleImmediateResponse(ctx, 1904, statusCarriage(1904))
	require.NoError(t, err)
	require.True(t, checked)
}
