package msghandler

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/adrianbrad/queue"
	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/steering"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/require"
)

func TestSteeringBatchesPendingMessagesInAuthorOrder(t *testing.T) {
	for _, tt := range []struct {
		name       string
		authors    []string
		types      []models.MsgType
		separators []string
	}{
		{"private", []string{"user1", "user1"}, []models.MsgType{models.MsgTypePrivate, models.MsgTypePrivate}, []string{"\n"}},
		{"group", []string{"user1", "user1", "user2", "user1"}, []models.MsgType{models.MsgTypeMention, models.MsgTypeReply, models.MsgTypeMention, models.MsgTypeReply}, []string{"\n", "\n---\n", "\n---\n"}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			mh := newStatusTestHandler(t)
			const chatID int64 = 1810
			var pending []*models.Carriage
			for i, author := range tt.authors {
				input := statusCarriage(chatID)
				input.Msg.ID = i + 10
				input.Msg.Username = author
				input.Msg.Text = fmt.Sprintf("pending-message-%d", i)
				input.Msg.Timestamp = fmt.Sprintf("timestamp-%d", i)
				input.Msg.Instructions = fmt.Sprintf("instructions-%d", i)
				input.MsgType = tt.types[i]
				input.ReplyTo = i + 20
				input.Recipient = fmt.Sprintf("recipient-%d", i)
				pending = append(pending, input)
			}
			run := &chatSteeringRun{poll: func(ctx context.Context, accept func(*models.Carriage) bool) ([]*models.Carriage, error) {
				for _, input := range pending {
					require.True(t, accept(input))
				}
				batch := pending
				pending = nil
				return batch, nil
			}}
			history := []llms.MessageContent{{Role: llms.ChatMessageTypeAI, ReasoningContent: "real reasoning"}}
			require.NoError(t, mh.injectSteering(t.Context(), chatID, run, &history, 0))
			require.Empty(t, pending, "one steering injection must consume all waiting messages")
			require.Len(t, history, 2, "the batch must produce exactly one tool result")
			require.Len(t, history[0].Parts, 1, "the batch must produce exactly one synthetic call")
			call, ok := history[0].Parts[0].(llms.ToolCall)
			require.True(t, ok)
			result, ok := history[1].Parts[0].(llms.ToolCallResponse)
			require.True(t, ok)
			require.Equal(t, call.ID, result.ToolCallID)
			require.Equal(t, "incoming_message", result.Name)
			var payload struct {
				Messages []struct {
					Type      models.MsgType `json:"type"`
					MessageID int            `json:"message_id"`
					Username  string         `json:"username"`
					ReplyTo   int            `json:"reply_to"`
					Recipient string         `json:"recipient"`
				} `json:"messages"`
				Content string `json:"content"`
			}
			require.NoError(t, json.Unmarshal([]byte(result.Content), &payload))
			require.Len(t, payload.Messages, len(tt.authors))
			var expected strings.Builder
			for i, author := range tt.authors {
				if i > 0 {
					expected.WriteString(tt.separators[i-1])
				}
				fmt.Fprintf(&expected, "<instructions>instructions-%d\n</instructions>\n<timestamp>timestamp-%d</timestamp>\n<username>%s</username>\npending-message-%d", i, i, author, i)
				require.Equal(t, tt.types[i], payload.Messages[i].Type)
				require.Equal(t, i+10, payload.Messages[i].MessageID)
				require.Equal(t, author, payload.Messages[i].Username)
				require.Equal(t, i+20, payload.Messages[i].ReplyTo)
				require.Equal(t, fmt.Sprintf("recipient-%d", i), payload.Messages[i].Recipient)
			}
			require.Equal(t, expected.String(), payload.Content)
			require.Equal(t, "real reasoning", history[0].ReasoningContent)
		})
	}
}

func TestSteeringDoesNotPersistRawFollowup(t *testing.T) {
	mh := newStatusTestHandler(t)
	const chatID int64 = 1811
	input := statusCarriage(chatID)
	run := &chatSteeringRun{poll: func(ctx context.Context, accept func(*models.Carriage) bool) ([]*models.Carriage, error) {
		if input == nil || !accept(input) {
			return nil, nil
		}
		claimed := input
		input = nil
		return []*models.Carriage{claimed}, nil
	}}
	history := []llms.MessageContent{{Role: llms.ChatMessageTypeAI}}
	require.NoError(t, mh.injectSteering(t.Context(), chatID, run, &history, 0))
	bucket, err := mh.storage.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	stored, err := bucket.GetCurrentContext("")
	require.NoError(t, err)
	require.Empty(t, stored, "steering must persist only through the normal tool-result history path")
}

func TestSteeringWireAndPersistence(t *testing.T) {
	server, bodies := newStatusCaptureServer(t, statusToolCallScript("null", "native", 15), `{"choices":[{"message":{"role":"assistant","content":"done"}}]}`)
	registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 0)
	mh := newStatusTestHandler(t)
	const chatID int64 = 1801
	input := statusCarriage(chatID)
	input.Msg.ID = 2
	input.Msg.Username = "other"
	input.Msg.RelatedMsg = "quoted message"
	second := statusCarriage(chatID)
	second.Msg.ID = 3
	second.Msg.Username = "TestBot"
	second.Msg.Text = "second followup"
	inputs := queue.NewBlocking([]*models.Carriage{}, queue.WithCapacity(8))
	require.NoError(t, mh.toolExecutor.RegisterTool(&steeringArrivalTool{arrive: func() error {
		if err := inputs.Offer(input); err != nil {
			return err
		}
		return inputs.Offer(second)
	}}))
	polls := 0
	ctx := steering.Bind(t.Context(), func(ctx context.Context, accept func(*models.Carriage) bool) ([]*models.Carriage, error) {
		polls++
		var batch []*models.Carriage
		for range inputs.Size() {
			head, err := inputs.Peek()
			require.NoError(t, err)
			require.True(t, accept(head))
			claimed, err := inputs.Get()
			require.NoError(t, err)
			batch = append(batch, claimed)
		}
		require.Equal(t, []*models.Carriage{input, second}, batch, "inputs must arrive inside native tool execution")
		return batch, nil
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
	var id, batchContent string
	for _, msg := range request.Messages {
		if msg.Role == "assistant" && len(msg.Calls) > 0 {
			require.Equal(t, "weighing the request", msg.Reasoning)
			require.Len(t, msg.Calls, 2)
			id = msg.Calls[1].ID
		}
		if msg.ID == id && id != "" {
			require.Contains(t, msg.Content, "quoted message")
			require.Contains(t, msg.Content, "other")
			require.Contains(t, msg.Content, "second followup")
			require.Contains(t, msg.Content, "TestBot")
			batchContent = msg.Content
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
		if msg.ID == 2 || msg.ID == 3 {
			found++
		}
		replay = append(replay, bboltstor.ModelToLangchain(msg))
	}
	require.Zero(t, found, "followups must not also be stored as standalone user messages")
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
					require.Equal(t, batchContent, p.Content, "the complete batch must survive tool-result persistence and replay")
					var payload struct {
						Messages []struct {
							Username string `json:"username"`
						} `json:"messages"`
						Content string `json:"content"`
					}
					require.NoError(t, json.Unmarshal([]byte(p.Content), &payload))
					require.Len(t, payload.Messages, 2)
					require.Equal(t, "other", payload.Messages[0].Username)
					require.Equal(t, "TestBot", payload.Messages[1].Username)
					require.NotContains(t, payload.Content, "<username>TestBot</username>", "metadata must retain the nickname omitted by the normal formatter")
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
	ctx := steering.Bind(t.Context(), func(context.Context, func(*models.Carriage) bool) ([]*models.Carriage, error) {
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
	run := &chatSteeringRun{poll: func(ctx context.Context, accept func(*models.Carriage) bool) ([]*models.Carriage, error) {
		if !accept(input) {
			return nil, nil
		}
		admitted = true
		return []*models.Carriage{input}, nil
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

func TestSteeringInjectionDoesNotWriteStorage(t *testing.T) {
	mh := newStatusTestHandler(t)
	const chatID int64 = 1804
	bucket, err := mh.storage.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	bucket.(*MockContextBucket).errorOnStore = true
	input := statusCarriage(chatID)
	run := &chatSteeringRun{poll: func(context.Context, func(*models.Carriage) bool) ([]*models.Carriage, error) {
		return []*models.Carriage{input}, nil
	}}
	history := []llms.MessageContent{{Role: llms.ChatMessageTypeAI}}
	require.NoError(t, mh.injectSteering(t.Context(), chatID, run, &history, 0))
	require.Len(t, history, 2)
	require.Len(t, history[0].Parts, 1)
}

func TestSteeringPreparationFailureDoesNotAppendPartialBatch(t *testing.T) {
	mh := newStatusTestHandler(t)
	config.GetConfig().GraphMemory = config.GraphMemoryConfig{
		Enabled: true, UserContext: config.GraphMemoryUserContextConfig{Enabled: true},
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	prepared := 0
	mh.SetUserContextReader(userContextReaderFunc(func(context.Context, int64, string, string) (memory.UserContextResult, error) {
		prepared++
		if prepared == 2 {
			cancel()
		}
		return memory.UserContextResult{XML: "<graph_memory>facts</graph_memory>"}, nil
	}))
	const chatID int64 = 1812
	run := &chatSteeringRun{poll: func(context.Context, func(*models.Carriage) bool) ([]*models.Carriage, error) {
		return []*models.Carriage{statusCarriage(chatID), statusCarriage(chatID)}, nil
	}}
	history := []llms.MessageContent{{Role: llms.ChatMessageTypeAI}}
	require.ErrorIs(t, mh.injectSteering(ctx, chatID, run, &history, 0), context.Canceled)
	require.Equal(t, 2, prepared)
	require.Len(t, history, 1)
	require.Empty(t, history[0].Parts)
}

func TestSteeringGenerationFailureDoesNotStoreRawFollowup(t *testing.T) {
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
	ctx := steering.Bind(t.Context(), func(ctx context.Context, accept func(*models.Carriage) bool) ([]*models.Carriage, error) {
		require.True(t, accept(input))
		return []*models.Carriage{input}, nil
	})
	_, err := mh.HandleImmediateResponse(ctx, chatID, statusCarriage(chatID))
	require.Error(t, err)
	bucket, err := mh.storage.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	stored, err := bucket.GetCurrentContext("")
	require.NoError(t, err)
	require.Len(t, stored, 1)
	require.Equal(t, 1, stored[0].ID)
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
	ctx := steering.Bind(t.Context(), func(ctx context.Context, accept func(*models.Carriage) bool) ([]*models.Carriage, error) {
		calls++
		require.True(t, accept(injected))
		return []*models.Carriage{injected}, nil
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
	ctx = steering.Bind(ctx, func(ctx context.Context, accept func(*models.Carriage) bool) ([]*models.Carriage, error) {
		head, err := inputs.Peek()
		require.NoError(t, err)
		require.True(t, accept(head))
		claimed, err := inputs.Get()
		return []*models.Carriage{claimed}, err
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
