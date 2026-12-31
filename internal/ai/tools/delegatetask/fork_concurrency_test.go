package delegatetask

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type recordingProvider func(*http.Request) (*http.Response, error)

func (f recordingProvider) Do(req *http.Request) (*http.Response, error) { return f(req) }

func TestConcurrentForkRoundsKeepChatHistorySeparateAfterCancel(t *testing.T) {
	setupForkConfig(t)
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()

	requests := make(chan string, 3)
	release := make(chan struct{})
	defer close(release)
	client, err := openai.New(
		openai.WithModel("overlap-test"),
		openai.WithBaseURL("http://127.0.0.1:1"),
		openai.WithToken("test-key"),
		openai.WithHTTPClient(recordingProvider(func(req *http.Request) (*http.Response, error) {
			body, err := io.ReadAll(req.Body)
			if err != nil {
				return nil, err
			}
			requests <- string(body)
			if strings.Contains(string(body), "paused child task") {
				select {
				case <-release:
				case <-ctx.Done():
					return nil, ctx.Err()
				}
			}
			return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(leafAgentFinalResponse))}, nil
		})),
	)
	require.NoError(t, err)
	registry := core.GetBackendRegistry()
	require.NoError(t, registry.RegisterBackend("overlap-test", config.ModelConfig{
		ContextLength: 200000,
	}, true, models.ModelPurposeChat, client))
	t.Cleanup(func() { _ = registry.RemoveBackend("overlap-test") })
	backend, err := registry.GetBackend("overlap-test")
	require.NoError(t, err)
	provider := &mockSchemaProvider{}
	parent := Parent{Backend: backend, Tools: []llms.Tool{NewDelegateTaskTool(provider).GetOpenAISchema()}}
	executor := NewExecutionExecutor(parent, provider).(lightweight.ToolRoundBinder)

	historyA := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "chat A live prefix")}
	historyB := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "chat B live prefix")}
	roundA := executor.BindToolRound(lightweight.ToolRound{History: historyA})
	roundB := executor.BindToolRound(lightweight.ToolRound{History: historyB})

	readRequest := func() string {
		t.Helper()
		select {
		case body := <-requests:
			return body
		case <-ctx.Done():
			t.Fatal("waiting for child request", ctx.Err())
			return ""
		}
	}
	wait := func(done <-chan error) error {
		t.Helper()
		select {
		case err := <-done:
			return err
		case <-ctx.Done():
			t.Fatal("waiting for child result", ctx.Err())
			return nil
		}
	}
	invoke := func(ctx context.Context, round lightweight.ToolExecutor, prompt string) <-chan error {
		done := make(chan error, 1)
		go func() {
			_, err := round.ProcessToolCall(ctx, testDelegateToolCall(fmt.Sprintf(`{"prompt":%q,"fork_context":true}`, prompt)))
			done <- err
		}()
		return done
	}

	pool := agentpool.GetManager().Pool()
	before := pool.Stats().SubmittedTasks
	callerA, cancelA := context.WithCancel(ctx)
	defer cancelA()
	paused := invoke(callerA, roundA, "paused child task")
	pausedBody := readRequest()

	sibling := invoke(callerA, roundA, "sibling child task")
	siblingBody := readRequest()
	require.NoError(t, wait(sibling))

	callerB := invoke(ctx, roundB, "other child task")
	otherBody := readRequest()
	cancelA()
	require.ErrorIs(t, wait(paused), context.Canceled)
	require.NoError(t, wait(callerB))

	for _, body := range []string{pausedBody, siblingBody} {
		assert.Contains(t, body, "chat A live prefix")
		assert.NotContains(t, body, "chat B live prefix")
	}
	assert.NotContains(t, pausedBody, "sibling child task")
	assert.NotContains(t, siblingBody, "paused child task")
	assert.Contains(t, otherBody, "chat B live prefix")
	assert.NotContains(t, otherBody, "chat A live prefix")
	assert.Equal(t, "chat A live prefix", msgText(historyA[0]))
	assert.Equal(t, "chat B live prefix", msgText(historyB[0]))
	assert.Equal(t, before+3, pool.Stats().SubmittedTasks)
}
