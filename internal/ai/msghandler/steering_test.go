package msghandler

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strconv"
	"sync/atomic"
	"testing"

	"github.com/adrianbrad/queue"
	"github.com/hornwind/tg-harness/internal/ai/steering"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/require"
)

func TestSteeringWireAndPersistence(t *testing.T) {
	server, bodies := newStatusCaptureServer(t, statusToolCallScript("null", "native", 15), `{"choices":[{"message":{"role":"assistant","content":"done"}}]}`)
	registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 0)
	mh := newStatusTestHandler(t)
	const chatID int64 = 1801
	input := statusCarriage(chatID)
	input.Msg.ID = 2
	input.Msg.Username = "other"
	input.Msg.RelatedMsg = "quoted message"
	inputs := queue.NewBlocking([]*models.Carriage{}, queue.WithCapacity(8))
	require.NoError(t, mh.toolExecutor.RegisterTool(&steeringArrivalTool{arrive: func() error { return inputs.Offer(input) }}))
	polls := 0
	ctx := steering.Bind(t.Context(), func(ctx context.Context, accept func(*models.Carriage) bool) (*models.Carriage, error) {
		polls++
		head, err := inputs.Peek()
		require.NoError(t, err)
		require.Same(t, input, head, "input must arrive inside native tool execution, before the continuation polls")
		require.True(t, accept(head))
		return inputs.Get()
	})
	_, err := mh.HandleImmediateResponse(ctx, chatID, statusCarriage(chatID))
	require.NoError(t, err)
	require.Equal(t, 1, polls)
	requests := bodies()
	require.Len(t, requests, 2)
	var request struct {
		Messages []struct {
			Role      string `json:"role"`
			Reasoning string `json:"reasoning_content"`
			Calls     []struct {
				ID string `json:"id"`
			} `json:"tool_calls"`
			ID      string `json:"tool_call_id"`
			Content string `json:"content"`
		} `json:"messages"`
	}
	require.NoError(t, json.Unmarshal([]byte(requests[1]), &request))
	var id string
	for _, msg := range request.Messages {
		if msg.Role == "assistant" && len(msg.Calls) > 0 {
			require.Equal(t, "weighing the request", msg.Reasoning)
			require.Len(t, msg.Calls, 2)
			id = msg.Calls[1].ID
		}
		if msg.ID == id && id != "" {
			require.Contains(t, msg.Content, "quoted message")
			require.Contains(t, msg.Content, "other")
		}
	}
	require.NotEmpty(t, id)
	bucket, err := mh.storage.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	stored, err := bucket.GetCurrentContext("")
	require.NoError(t, err)
	var found int
	var replay []llms.ChatMessage
	for _, msg := range stored {
		if msg.ID == 2 {
			found++
			require.Equal(t, "other", msg.Username)
		}
		replay = append(replay, bboltstor.ModelToLangchain(msg))
	}
	require.Equal(t, 1, found)
	converted := ChatMessagesToMessageContents(replay)
	var calls, results int
	for _, msg := range converted {
		for _, part := range msg.Parts {
			switch p := part.(type) {
			case llms.ToolCall:
				if p.ID == id {
					calls++
				}
			case llms.ToolCallResponse:
				if p.ToolCallID == id {
					results++
				}
			}
		}
	}
	require.Equal(t, 1, calls)
	require.Equal(t, 1, results)
}

func TestSteeringTerminalDoesNotPoll(t *testing.T) {
	server, _ := newStatusCaptureServer(t, `{"choices":[{"message":{"role":"assistant","content":"done"}}]}`)
	registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 0)
	mh := newStatusTestHandler(t)
	ctx := steering.Bind(t.Context(), func(context.Context, func(*models.Carriage) bool) (*models.Carriage, error) {
		t.Fatal("terminal must not poll")
		return nil, nil
	})
	_, err := mh.HandleImmediateResponse(ctx, 1802, statusCarriage(1802))
	require.NoError(t, err)
}

func TestSteeringAccumulationSingleOwner(t *testing.T) {
	mh := newStatusTestHandler(t)
	const chatID int64 = 1803
	bucket, err := mh.storage.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	require.NoError(t, bucket.StoreMessages("accumulation", []models.Message{{ID: 4, Role: "user", Text: "pending"}}))
	input := statusCarriage(chatID)
	input.MsgType = models.MsgTypeReply
	admitted := false
	run := &chatSteeringRun{poll: func(ctx context.Context, accept func(*models.Carriage) bool) (*models.Carriage, error) {
		if !accept(input) {
			return nil, nil
		}
		admitted = true
		return input, nil
	}}
	history := []llms.MessageContent{{Role: llms.ChatMessageTypeAI, ReasoningContent: "real reasoning"}}
	require.NoError(t, mh.injectSteering(t.Context(), chatID, run, &history, 0))
	require.False(t, admitted)
	run.accumulationOwned = true
	require.NoError(t, mh.injectSteering(t.Context(), chatID, run, &history, 0))
	require.True(t, admitted)
	accumulated, err := bucket.GetCurrentContext("accumulation")
	require.NoError(t, err)
	require.Len(t, accumulated, 1)
	require.Equal(t, "real reasoning", history[0].ReasoningContent)
}

func TestSteeringStorageFailureDoesNotAppendUnpersistedExchange(t *testing.T) {
	mh := newStatusTestHandler(t)
	const chatID int64 = 1804
	bucket, err := mh.storage.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	bucket.(*MockContextBucket).errorOnStore = true
	input := statusCarriage(chatID)
	run := &chatSteeringRun{poll: func(context.Context, func(*models.Carriage) bool) (*models.Carriage, error) { return input, nil }}
	history := []llms.MessageContent{{Role: llms.ChatMessageTypeAI}}
	require.ErrorContains(t, mh.injectSteering(t.Context(), chatID, run, &history, 0), "persist steering input")
	require.Len(t, history, 1)
	require.Empty(t, history[0].Parts)
}

func TestSteeringInputSurvivesNextGenerationFailure(t *testing.T) {
	var requests atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if requests.Add(1) == 1 {
			fmt.Fprint(w, statusToolCallScript("null", "native", 15))
			return
		}
		w.WriteHeader(http.StatusBadRequest)
		fmt.Fprint(w, `{"error":{"message":"generation rejected","type":"invalid_request_error"}}`)
	}))
	defer server.Close()
	registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 0)
	mh := newStatusTestHandler(t)
	const chatID int64 = 1805
	input := statusCarriage(chatID)
	input.Msg.ID = 2
	ctx := steering.Bind(t.Context(), func(ctx context.Context, accept func(*models.Carriage) bool) (*models.Carriage, error) {
		require.True(t, accept(input))
		return input, nil
	})
	_, err := mh.HandleImmediateResponse(ctx, chatID, statusCarriage(chatID))
	require.Error(t, err)
	bucket, err := mh.storage.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	stored, err := bucket.GetCurrentContext("")
	require.NoError(t, err)
	require.Len(t, stored, 2)
	require.Equal(t, 1, stored[0].ID)
	require.Equal(t, 2, stored[1].ID)
	require.Equal(t, int32(2), requests.Load())
}

func TestSteeringReplySharesOuterAcknowledgement(t *testing.T) {
	server, _ := newStatusCaptureServer(t, statusToolCallScript("null", "native", 15), `{"choices":[{"message":{"role":"assistant","content":"done"}}]}`)
	registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 0)
	mh := newStatusTestHandler(t)
	const chatID int64 = 1806
	bucket, err := mh.storage.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	require.NoError(t, bucket.StoreMessages("accumulation", []models.Message{{ID: 7, Role: "user", Text: "earlier discussion"}}))
	injected := statusCarriage(chatID)
	injected.MsgType = models.MsgTypeReply
	injected.Msg.ID = 2
	calls := 0
	ctx := steering.Bind(t.Context(), func(ctx context.Context, accept func(*models.Carriage) bool) (*models.Carriage, error) {
		calls++
		require.True(t, accept(injected))
		return injected, nil
	})
	original := statusCarriage(chatID)
	original.MsgType = models.MsgTypeReply
	_, err = mh.HandleReplyResponse(ctx, chatID, original)
	require.NoError(t, err)
	require.Equal(t, 1, calls)
	accumulated, err := bucket.GetCurrentContext("accumulation")
	require.NoError(t, err)
	require.Empty(t, accumulated)
}

// Embed the normal probe schema and replace only its real execution.
type steeringArrivalTool struct {
	noopProbeTool
	arrive func() error
}

func (t *steeringArrivalTool) Call(context.Context, string) (string, error) {
	if err := t.arrive(); err != nil {
		return "", err
	}
	return "queued during native execution", nil
}

type cancelSteeringQueue struct {
	queue.Queue[*models.Carriage]
	cancel context.CancelFunc
}

func (q *cancelSteeringQueue) Get() (*models.Carriage, error) {
	c, err := q.Queue.Get()
	if err == nil {
		q.cancel()
	}
	return c, err
}

func TestSteeringCancellationAfterGetStopsNextGeneration(t *testing.T) {
	server, bodies := newStatusCaptureServer(t, statusToolCallScript("null", "native", 15))
	registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 0)
	mh := newStatusTestHandler(t)
	const chatID int64 = 1807
	input := statusCarriage(chatID)
	input.Msg.ID = 2
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	inputs := &cancelSteeringQueue{Queue: queue.NewBlocking([]*models.Carriage{input}, queue.WithCapacity(8)), cancel: cancel}
	ctx = steering.Bind(ctx, func(ctx context.Context, accept func(*models.Carriage) bool) (*models.Carriage, error) {
		head, err := inputs.Peek()
		require.NoError(t, err)
		require.True(t, accept(head))
		return inputs.Get()
	})
	_, err := mh.HandleImmediateResponse(ctx, chatID, statusCarriage(chatID))
	require.ErrorIs(t, err, context.Canceled)
	require.Len(t, bodies(), 1, "cancellation after claim prevents the continuation model request")
	require.True(t, inputs.IsEmpty(), "claimed message must not return to the queue")
	bucket, err := mh.storage.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	stored, err := bucket.GetCurrentContext("")
	require.NoError(t, err)
	require.Len(t, stored, 1, "canceled admission must not append an unprepared synthetic exchange")
	require.Equal(t, 1, stored[0].ID)
}
