package summaryroute_test

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
)

const offlineBaseURL = "http://127.0.0.1:1/v1"

type scriptStep struct {
	finish  string
	status  int
	content string
	usage   *wireUsage
	delay   time.Duration
	block   bool
	started chan<- struct{}
	hold    <-chan struct{}
}

type wireCompletion struct {
	ID      string       `json:"id"`
	Object  string       `json:"object"`
	Created int64        `json:"created"`
	Model   string       `json:"model"`
	Choices []wireChoice `json:"choices"`
	Usage   *wireUsage   `json:"usage,omitempty"`
}

type wireChoice struct {
	Index        int         `json:"index"`
	Message      wireMessage `json:"message"`
	FinishReason string      `json:"finish_reason"`
}

type wireMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type wireUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

type capturedMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type capturedRequest struct {
	Model               string            `json:"model"`
	MaxTokens           int               `json:"max_tokens"`
	MaxCompletionTokens int               `json:"max_completion_tokens"`
	Temperature         *float64          `json:"temperature"`
	TopP                float64           `json:"top_p"`
	FrequencyPenalty    float64           `json:"frequency_penalty"`
	PresencePenalty     float64           `json:"presence_penalty"`
	ReasoningEffort     string            `json:"reasoning_effort"`
	Tools               []json.RawMessage `json:"tools"`
	Messages            []capturedMessage `json:"messages"`
}

type attemptRecord struct {
	name    string
	request capturedRequest
}

type attemptCapture struct {
	mu       sync.Mutex
	records  []attemptRecord
	arrivals chan string
}

func newAttemptCapture() *attemptCapture {
	return &attemptCapture{arrivals: make(chan string, 32)}
}

func (c *attemptCapture) add(name string, request capturedRequest) {
	c.mu.Lock()
	c.records = append(c.records, attemptRecord{name: name, request: request})
	c.mu.Unlock()
	select {
	case c.arrivals <- name:
	default:
	}
}

func (c *attemptCapture) names() []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	names := make([]string, 0, len(c.records))
	for _, record := range c.records {
		names = append(names, record.name)
	}
	return names
}

func (c *attemptCapture) recordsCopy() []attemptRecord {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]attemptRecord(nil), c.records...)
}

func (c *attemptCapture) count() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.records)
}

func (c *attemptCapture) waitArrival(t *testing.T) string {
	t.Helper()
	select {
	case name := <-c.arrivals:
		return name
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for a backend request")
		return ""
	}
}

func newScriptedServer(t *testing.T, capture *attemptCapture, name string, steps ...scriptStep) *httptest.Server {
	t.Helper()
	require.NotEmpty(t, steps)

	var mu sync.Mutex
	next := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, "read failed", http.StatusInternalServerError)
			return
		}
		var request capturedRequest
		_ = json.Unmarshal(body, &request)
		capture.add(name, request)

		mu.Lock()
		index := next
		if index >= len(steps) {
			index = len(steps) - 1
		}
		step := steps[index]
		next++
		mu.Unlock()

		if step.started != nil {
			step.started <- struct{}{}
		}
		if step.hold != nil {
			select {
			case <-step.hold:
			case <-r.Context().Done():
				return
			}
		}
		if step.delay > 0 {
			timer := time.NewTimer(step.delay)
			select {
			case <-timer.C:
			case <-r.Context().Done():
				timer.Stop()
				return
			}
		}
		if step.block {
			select {
			case <-r.Context().Done():
			case <-time.After(5 * time.Second):
			}
			return
		}

		status := step.status
		if status == 0 {
			status = http.StatusOK
		}
		w.Header().Set("Content-Type", "application/json")
		if status != http.StatusOK {
			w.WriteHeader(status)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"error": map[string]any{"message": "scripted backend failure"},
			})
			return
		}

		response := wireCompletion{
			ID:      "chatcmpl-test",
			Object:  "chat.completion",
			Created: 1700000000,
			Model:   request.Model,
			Choices: []wireChoice{{
				Index:        0,
				Message:      wireMessage{Role: "assistant", Content: step.content},
				FinishReason: step.finish,
			}},
			Usage: step.usage,
		}
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(response)
	}))
	t.Cleanup(server.Close)
	return server
}

func newTestPool(t *testing.T, opts ...agentpool.Option) *agentpool.AgentPool {
	t.Helper()
	poolOpts := append([]agentpool.Option{agentpool.WithTaskTimeout(5 * time.Second)}, opts...)
	pool := agentpool.New(poolOpts...)
	t.Cleanup(pool.StopAndWait)
	return pool
}

func registerTestBackend(
	t *testing.T,
	registry *core.BackendRegistry,
	name string,
	serverURL string,
	purpose models.ModelPurpose,
	mutate func(*config.ModelConfig),
) *core.Backend {
	t.Helper()
	cfg := config.ModelConfig{
		Name:           name,
		URL:            serverURL,
		APIKey:         "test-key",
		Model:          "gpt-4",
		Purpose:        purpose,
		ContextLength:  4000,
		ThinkingMode:   "high",
		RequestTimeout: "5s",
	}
	if mutate != nil {
		mutate(&cfg)
	}
	llm, err := openai.New(
		openai.WithModel(cfg.Model),
		openai.WithBaseURL(cfg.URL),
		openai.WithToken(cfg.APIKey),
	)
	require.NoError(t, err)
	require.NoError(t, registry.RegisterBackend(name, cfg, true, purpose, llm))
	backend, err := registry.GetBackend(name)
	require.NoError(t, err)
	return backend
}

func summaryMessages(text string) []llms.MessageContent {
	return []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem, "Summarize the session."),
		llms.TextParts(llms.ChatMessageTypeHuman, text),
	}
}

func humanContent(request capturedRequest) string {
	for _, message := range request.Messages {
		if message.Role == "user" {
			return message.Content
		}
	}
	return ""
}

func totalTokensFor(prompt, completion int) *wireUsage {
	return &wireUsage{
		PromptTokens:     prompt,
		CompletionTokens: completion,
		TotalTokens:      prompt + completion,
	}
}

func assertNoToolDeclarations(t *testing.T, requests []attemptRecord) {
	t.Helper()
	for _, record := range requests {
		require.Empty(t, record.request.Tools, "summary requests must not advertise tools")
	}
}

// manualDeadlineContext exposes a deadline without a timer. Leaving its done
// channel open while the deadline is in the past represents an ancestor context
// whose own cancellation has not propagated yet.
type manualDeadlineContext struct {
	deadline time.Time
	done     chan struct{}
}

func newManualDeadlineContext(deadline time.Time) *manualDeadlineContext {
	return &manualDeadlineContext{
		deadline: deadline,
		done:     make(chan struct{}),
	}
}

func (c *manualDeadlineContext) Deadline() (time.Time, bool) {
	return c.deadline, true
}

func (c *manualDeadlineContext) Done() <-chan struct{} {
	return c.done
}

func (c *manualDeadlineContext) Err() error {
	select {
	case <-c.done:
		return context.DeadlineExceeded
	default:
		return nil
	}
}

func (c *manualDeadlineContext) Value(any) any {
	return nil
}

type blockingAgent struct {
	started chan struct{}
	release chan struct{}
	once    sync.Once
}

func newBlockingAgent() *blockingAgent {
	return &blockingAgent{
		started: make(chan struct{}),
		release: make(chan struct{}),
	}
}

func (a *blockingAgent) Execute(context.Context, *[]llms.MessageContent, ...llms.CallOption) (*llms.ContentResponse, error) {
	a.once.Do(func() { close(a.started) })
	<-a.release
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "blocker"}}}, nil
}

type functionAgent struct {
	execute func(ctx context.Context, history *[]llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error)
}

func (a *functionAgent) Execute(ctx context.Context, history *[]llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error) {
	if a.execute == nil {
		return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "ok"}}}, nil
	}
	return a.execute(ctx, history, opts...)
}

func waitForSignal(t *testing.T, ch <-chan struct{}, what string) {
	t.Helper()
	select {
	case <-ch:
	case <-time.After(5 * time.Second):
		t.Fatalf("timed out waiting for %s", what)
	}
}

func waitForResult[T any](t *testing.T, ch <-chan T, what string) T {
	t.Helper()
	select {
	case value := <-ch:
		return value
	case <-time.After(5 * time.Second):
		t.Fatalf("timed out waiting for %s", what)
		var zero T
		return zero
	}
}

var errScripted = errors.New("scripted failure")
