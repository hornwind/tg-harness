package msghandler

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type simpleProbeTool struct {
	name string
	call func(context.Context, string) (string, error)
}

func (p *simpleProbeTool) Name() string        { return p.name }
func (p *simpleProbeTool) Description() string { return "Test probe tool." }
func (p *simpleProbeTool) Call(ctx context.Context, input string) (string, error) {
	return p.call(ctx, input)
}
func (p *simpleProbeTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        p.name,
			Description: p.Description(),
			Parameters: map[string]interface{}{
				"type":       "object",
				"properties": map[string]interface{}{},
			},
		},
	}
}
func (p *simpleProbeTool) ValidateParameters(map[string]interface{}) error { return nil }
func (p *simpleProbeTool) HasRequestScopedState() bool                     { return false }

func TestToolCallHandler_MissingExecutorFailsBeforeContinuation(t *testing.T) {
	server, bodies := newStatusCaptureServer(t,
		fmt.Sprintf(statusToolCallBody, "null", "call_missing", "noop_probe", 15),
		fmt.Sprintf(statusPlainBody, "unused", 40),
	)
	registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 0)
	mh := newStatusTestHandler(t)
	mh.toolExecutor = nil
	const chatID int64 = 991101

	_, err := mh.HandleImmediateResponse(t.Context(), chatID, statusCarriage(chatID))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "tool executor is unavailable")
	assert.Len(t, bodies(), 1, "missing outcomes must stop before a continuation request")

	bucket, err := mh.storage.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	stored, err := bucket.GetCurrentContext("")
	require.NoError(t, err)
	assert.Empty(t, stored, "a turn without tool outcomes must not persist")
}

func TestToolCallHandler_CanceledToolExecutionStopsContinuation(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	server, bodies := newStatusCaptureServer(t,
		fmt.Sprintf(statusToolCallBody, "null", "call_cancel", "cancel_probe", 15),
		fmt.Sprintf(statusPlainBody, "unused", 40),
	)
	registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 0)
	mh := newStatusTestHandler(t)
	require.NoError(t, mh.toolExecutor.RegisterTool(&simpleProbeTool{
		name: "cancel_probe",
		call: func(context.Context, string) (string, error) {
			cancel()
			return "canceled", nil
		},
	}))
	const chatID int64 = 991102

	_, err := mh.HandleImmediateResponse(ctx, chatID, statusCarriage(chatID))
	require.ErrorIs(t, err, context.Canceled)
	assert.Len(t, bodies(), 1, "cancellation must stop before a continuation request")

	bucket, err := mh.storage.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	stored, err := bucket.GetCurrentContext("")
	require.NoError(t, err)
	assert.Empty(t, stored, "a canceled turn must not persist")
}

func TestToolCallHandler_KnownToolFailureContinuesWithErrorResult(t *testing.T) {
	server, bodies := newStatusCaptureServer(t,
		fmt.Sprintf(statusToolCallBody, "null", "call_fail", "failing_probe", 15),
		fmt.Sprintf(statusPlainBody, "recovered", 40),
	)
	registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 0)
	mh := newStatusTestHandler(t)
	require.NoError(t, mh.toolExecutor.RegisterTool(&simpleProbeTool{
		name: "failing_probe",
		call: func(context.Context, string) (string, error) {
			return "", errors.New("known tool failure")
		},
	}))
	const chatID int64 = 991103

	result, err := mh.HandleImmediateResponse(t.Context(), chatID, statusCarriage(chatID))
	require.NoError(t, err)
	require.NotNil(t, result)
	assert.Equal(t, "recovered", result.Msg.Text)

	requests := bodies()
	require.Len(t, requests, 2)
	wire := parseWireMessages(t, requests[1])
	var forwarded string
	for _, message := range wire {
		if message.Role == "tool" && message.ToolCallID == "call_fail" {
			forwarded = wireText(message.Content)
		}
	}
	assert.Contains(t, forwarded, "known tool failure")

	bucket, err := mh.storage.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	stored, err := bucket.GetCurrentContext("")
	require.NoError(t, err)
	var resultRow *models.Message
	for _, row := range stored {
		if row.Role == "tool" {
			resultRow = row
		}
	}
	require.NotNil(t, resultRow)
	var record struct {
		Data struct {
			IsError *bool `json:"is_error"`
			Output  struct {
				Kind string `json:"kind"`
				Text string `json:"text"`
			} `json:"output"`
		} `json:"data"`
	}
	require.NoError(t, json.Unmarshal(resultRow.StorageRecord, &record))
	require.NotNil(t, record.Data.IsError)
	assert.True(t, *record.Data.IsError)
	assert.Equal(t, "text", record.Data.Output.Kind)
	assert.Contains(t, record.Data.Output.Text, "known tool failure")
}

type cancelAfterContextLengthRepo struct {
	*MockRepository
	mu     sync.Mutex
	cancel context.CancelFunc
	armed  bool
}

func (r *cancelAfterContextLengthRepo) GetCtxBucket(name string) (models.ContextBucket, error) {
	r.mu.Lock()
	cancel := r.armed
	r.armed = false
	r.mu.Unlock()
	if cancel {
		r.cancel()
	}
	bucket, err := r.MockRepository.GetCtxBucket(name)
	if err != nil {
		return nil, err
	}
	return &cancelAfterContextLengthBucket{
		MockContextBucket: bucket.(*MockContextBucket),
		repo:              r,
	}, nil
}

type cancelAfterContextLengthBucket struct {
	*MockContextBucket
	repo *cancelAfterContextLengthRepo
}

func (b *cancelAfterContextLengthBucket) Set(key string, value []byte) error {
	if err := b.MockContextBucket.Set(key, value); err != nil {
		return err
	}
	if key == contextLengthKey {
		b.repo.mu.Lock()
		b.repo.armed = true
		b.repo.mu.Unlock()
	}
	return nil
}

func TestImmediateResponse_CancellationDuringFinalBucketLookupPreventsStore(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	server, bodies := newStatusCaptureServer(t, fmt.Sprintf(statusPlainBody, "answer", 40))
	registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 100000)
	mh := newStatusTestHandler(t)
	repo := mh.storage.(*MockRepository)
	mh.storage = &cancelAfterContextLengthRepo{MockRepository: repo, cancel: cancel}
	const chatID int64 = 991104

	result, err := mh.HandleImmediateResponse(ctx, chatID, statusCarriage(chatID))
	require.ErrorIs(t, err, context.Canceled)
	assert.Nil(t, result)
	assert.Len(t, bodies(), 1)

	bucket, err := repo.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	stored, err := bucket.GetCurrentContext("")
	require.NoError(t, err)
	assert.Empty(t, stored, "a turn canceled during final bucket lookup must not commit")
}

var _ tools.LangChainTool = (*simpleProbeTool)(nil)

type cancelAfterContextLengthBoltRepo struct {
	models.Repository
	mu     sync.Mutex
	cancel context.CancelFunc
	armed  bool
}

func (r *cancelAfterContextLengthBoltRepo) GetCtxBucket(name string) (models.ContextBucket, error) {
	r.mu.Lock()
	cancel := r.armed
	r.armed = false
	r.mu.Unlock()
	if cancel {
		r.cancel()
	}
	bucket, err := r.Repository.GetCtxBucket(name)
	if err != nil {
		return nil, err
	}
	return &cancelAfterContextLengthBoltBucket{
		ContextBucket: bucket.(*bboltstor.ContextBucket),
		repo:          r,
	}, nil
}

type cancelAfterContextLengthBoltBucket struct {
	*bboltstor.ContextBucket
	repo *cancelAfterContextLengthBoltRepo
}

func (b *cancelAfterContextLengthBoltBucket) Set(key string, value []byte) error {
	if err := b.ContextBucket.Set(key, value); err != nil {
		return err
	}
	if key == contextLengthKey {
		b.repo.mu.Lock()
		b.repo.armed = true
		b.repo.mu.Unlock()
	}
	return nil
}

func TestAccumulationTurn_CancellationDuringFinalBucketLookupPreventsCommit(t *testing.T) {
	env := newAckTestEnv(t, 600026)
	ctrl := env.registerDefaultBackend()
	env.seedAccumulation("m1")
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	env.mh.storage = &cancelAfterContextLengthBoltRepo{Repository: env.repo, cancel: cancel}

	carriage, err := env.mh.HandleAccumulationResponse(ctx, env.chatID)
	require.ErrorIs(t, err, context.Canceled)
	assert.Nil(t, carriage)
	assert.Equal(t, 1, ctrl.callCount())

	assert.Empty(t, env.historyTexts(), "a canceled turn must not append history")
	assert.Equal(t, []string{"m1"}, env.accumulationTexts())
	intent := env.readIntent()
	require.NotNil(t, intent)
	assert.Equal(t, ackStageGenerating, intent.Stage)
}
