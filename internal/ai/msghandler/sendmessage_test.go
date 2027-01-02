package msghandler

import (
	"context"
	"encoding/json"
	"github.com/hornwind/tg-harness/internal/ai/stickers"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendmessage"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendsticker"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
	"testing"
)

func TestSendDuringMainTurnWithoutSteering(t *testing.T) {
	server, bodies := newStatusCaptureServer(t,
		`{"choices":[{"message":{"role":"assistant","content":null}}]}`,
		`{"choices":[{"message":{"role":"assistant","tool_calls":[{"id":"send1","type":"function","function":{"name":"send_message","arguments":"{\"text\":\"progress\"}"}}]}}]}`,
		`{"choices":[{"message":{"role":"assistant","content":"done"}}]}`,
	)
	registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 0)
	mh := newStatusTestHandler(t)
	require.NoError(t, mh.toolExecutor.RegisterTool(sendmessage.New()))
	require.NoError(t, mh.toolExecutor.RegisterTool(sendsticker.New(nil)))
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
	pool := agentpool.GetManager().Pool()
	submitted := pool.Stats().SubmittedTasks
	// An expired pool-task budget must not reach any main-turn model request.
	cfg := *config.GetConfig()
	cfg.AgentPool.TaskTimeout = "1ns"
	config.SetConfig(&cfg)
	answer, err := mh.HandleImmediateResponse(ctx, 1902, original)
	require.NoError(t, err)
	require.Equal(t, submitted, pool.Stats().SubmittedTasks, "main-turn generations must run outside the shared pool")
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
	requests := bodies()
	require.Len(t, requests, 3)
	var first map[string]json.RawMessage
	require.NoError(t, json.Unmarshal([]byte(requests[0]), &first))
	require.Contains(t, string(first["tools"]), `"name":"send_message"`)
	require.NotContains(t, string(first["tools"]), `"name":"send_sticker"`)
	for _, body := range requests[1:] {
		var request map[string]json.RawMessage
		require.NoError(t, json.Unmarshal([]byte(body), &request))
		require.JSONEq(t, string(first["tools"]), string(request["tools"]))
	}
	require.Contains(t, requests[2], "queued")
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
func (p *nestedSendProbe) GetOpenAISchema() llms.Tool {
	schema := p.Tool.GetOpenAISchema()
	schema.Function.Name = p.Name()
	return schema
}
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

func TestSendStickerDuringMainTurn(t *testing.T) {
	server, bodies := newStatusCaptureServer(t, `{"choices":[{"message":{"role":"assistant","tool_calls":[{"id":"sticker1","type":"function","function":{"name":"send_sticker","arguments":"{\"emoji\":\"🙂\"}"}}]}}]}`, `{"choices":[{"message":{"role":"assistant","content":"done"}}]}`)
	registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 0)
	mh := newStatusTestHandler(t)
	catalog, err := stickers.LoadCatalog("test_pack", func(string) (*tele.StickerSet, error) {
		return &tele.StickerSet{Type: tele.StickerRegular, Stickers: []tele.Sticker{{File: tele.File{FileID: "sticker-file"}, Emoji: "🙂"}}}, nil
	})
	require.NoError(t, err)
	require.NoError(t, mh.toolExecutor.RegisterTool(sendsticker.New(catalog)))
	calls := 0
	ctx := sendsticker.Bind(t.Context(), func(_ context.Context, id string) error { calls++; require.Equal(t, "sticker-file", id); return nil })
	answer, err := mh.HandleImmediateResponse(ctx, 1906, statusCarriage(1906))
	require.NoError(t, err)
	require.Equal(t, "done", answer.Msg.Text)
	require.Equal(t, 1, calls)
	require.Contains(t, bodies()[0], `"name":"send_sticker"`)
	require.Contains(t, bodies()[1], "queued")
}

type stickerScopeProcessor struct{ t *testing.T }

func (p stickerScopeProcessor) ProcessToolCall(ctx context.Context, call llms.ToolCall) (interface{}, error) {
	_, sender := sendsticker.Consume(ctx)
	if call.FunctionCall.Name == sendsticker.Name {
		require.NotNil(p.t, sender)
	} else {
		require.Nil(p.t, sender)
	}
	return "checked", nil
}
func TestStickerSenderOnlyDirectInvocation(t *testing.T) {
	p := sendingProcessor{processor: stickerScopeProcessor{t}, stickerSender: func(context.Context, string) error { return nil }}
	for _, name := range []string{"delegate_task", sendmessage.Name, sendsticker.Name, "context_compaction"} {
		_, err := p.ProcessToolCall(t.Context(), llms.ToolCall{FunctionCall: &llms.FunctionCall{Name: name}})
		require.NoError(t, err)
	}
}

func TestStickerUnavailableWithoutSender(t *testing.T) {
	server, bodies := newStatusCaptureServer(t, `{"choices":[{"message":{"role":"assistant","content":"done"}}]}`)
	registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 0)
	mh := newStatusTestHandler(t)
	require.NoError(t, mh.toolExecutor.RegisterTool(sendsticker.New(nil)))
	_, err := mh.HandleImmediateResponse(t.Context(), 1907, statusCarriage(1907))
	require.NoError(t, err)
	require.NotContains(t, bodies()[0], `"name":"send_sticker"`)
}
