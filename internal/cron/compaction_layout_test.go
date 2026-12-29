package cron

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/ctxwiring"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

type cronLayoutRecordingBucket struct {
	*testContextBucket
	mu     sync.Mutex
	writes int
}

func (b *cronLayoutRecordingBucket) Set(key string, value []byte) error {
	b.mu.Lock()
	b.writes++
	b.mu.Unlock()
	return b.testContextBucket.Set(key, value)
}

func (b *cronLayoutRecordingBucket) CreateNestedBucket(bucketName string) error {
	b.mu.Lock()
	b.writes++
	b.mu.Unlock()
	return b.testContextBucket.CreateNestedBucket(bucketName)
}

func (b *cronLayoutRecordingBucket) StoreMessages(prefix string, messages []models.Message) error {
	b.mu.Lock()
	b.writes++
	b.mu.Unlock()
	return b.testContextBucket.StoreMessages(prefix, messages)
}

func (b *cronLayoutRecordingBucket) StoreAndSwitchContext(prefix string, messages []*models.Message) error {
	b.mu.Lock()
	b.writes++
	b.mu.Unlock()
	return b.testContextBucket.StoreAndSwitchContext(prefix, messages)
}

func (b *cronLayoutRecordingBucket) ShrinkTo(prefix string, keepLastN int) error {
	b.mu.Lock()
	b.writes++
	b.mu.Unlock()
	return b.testContextBucket.ShrinkTo(prefix, keepLastN)
}

func (b *cronLayoutRecordingBucket) writeCount() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.writes
}

func cronLayoutCount(layout sessioncompact.Layout, kind sessioncompact.SegmentKind) int {
	for _, seg := range layout.Segments {
		if seg.Kind == kind {
			return seg.Count
		}
	}
	return 0
}

func cronLayoutText(msgs []llms.MessageContent) string {
	var sb strings.Builder
	for _, msg := range msgs {
		for _, part := range msg.Parts {
			switch p := part.(type) {
			case llms.TextContent:
				sb.WriteString(p.Text)
				sb.WriteString("\n")
			case llms.ToolCall:
				if p.FunctionCall != nil {
					sb.WriteString(p.FunctionCall.Name)
					sb.WriteString("\n")
				}
			case llms.ToolCallResponse:
				sb.WriteString(p.Content)
				sb.WriteString("\n")
			}
		}
	}
	return sb.String()
}

func captureCronCompactionLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, obs := observer.New(zapcore.DebugLevel)
	sug := zap.New(core).Sugar()
	g := logging.GetLogger()
	origSug := g.SugaredLogger
	g.SugaredLogger = sug
	origController := controllerLog
	controllerLog = (&logging.Logger{SugaredLogger: sug}).WithString("component", "controller")
	origScheduler := log
	log = (&logging.Logger{SugaredLogger: sug}).WithString("component", "scheduler")
	t.Cleanup(func() {
		g.SugaredLogger = origSug
		controllerLog = origController
		log = origScheduler
	})
	return obs
}

type cronFailAfterCallsLLM struct {
	base   *mockLLM
	failAt int
	err    error
	calls  int
}

func (m *cronFailAfterCallsLLM) GenerateContent(ctx context.Context, messages []llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error) {
	m.calls++
	if m.calls == m.failAt {
		return nil, m.err
	}
	return m.base.GenerateContent(ctx, messages, opts...)
}

func (m *cronFailAfterCallsLLM) Call(ctx context.Context, prompt string, opts ...llms.CallOption) (string, error) {
	return m.base.Call(ctx, prompt, opts...)
}

// enableScheduledLeafCompaction installs a valid compaction policy that
// activates scheduled subagent compaction without requiring the orchestrator
// switch.
func enableScheduledLeafCompaction(t *testing.T, archiveDir, cleanupPrompt string) {
	t.Helper()
	appCfg := config.GetConfig()
	require.NotNil(t, appCfg)
	appCfg.Orchestrator = config.DefaultOrchestratorConfig()
	appCfg.Orchestrator.Compaction.Enabled = false
	appCfg.Orchestrator.Compaction.LeafEnabled = true
	appCfg.Orchestrator.Compaction.TriggerRatio = 0.2
	appCfg.Orchestrator.Compaction.TargetRatio = 0.1
	appCfg.Orchestrator.Compaction.GenerationReserve = 0
	appCfg.Orchestrator.Compaction.ArchiveDir = archiveDir
	appCfg.Orchestrator.Compaction.CleanupPrompt = cleanupPrompt
	appCfg.AgentPool = config.DefaultAgentPoolConfig()
	appCfg.AgentPool.TaskTimeout = "30s"
}

// cronCompactionHTTPCapture records request bodies sent by summary generation.
type cronCompactionHTTPCapture struct {
	mu     sync.Mutex
	bodies []string
}

func (c *cronCompactionHTTPCapture) add(body []byte) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.bodies = append(c.bodies, string(body))
}

func (c *cronCompactionHTTPCapture) count() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.bodies)
}

func (c *cronCompactionHTTPCapture) bodyText() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return strings.Join(c.bodies, "\n")
}

func cronSummaryWireResponse(marker string) string {
	return fmt.Sprintf(
		`{"id":"chatcmpl-cron-summary","object":"chat.completion","created":1700000000,"model":"cron-summary","choices":[{"index":0,"message":{"role":"assistant","content":%q},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`,
		marker,
	)
}

func cronSummaryHandler(marker string) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, cronSummaryWireResponse(marker))
	}
}

func registerCronCompactionBackend(
	t *testing.T,
	name string,
	contextLength int,
	maxTokens int,
	purpose models.ModelPurpose,
	handler http.HandlerFunc,
) (*cronCompactionHTTPCapture, *core.Backend) {
	t.Helper()
	capture := &cronCompactionHTTPCapture{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, "read failed", http.StatusInternalServerError)
			return
		}
		capture.add(body)
		handler(w, r)
	}))
	t.Cleanup(server.Close)
	modelCfg := config.ModelConfig{
		Name:           name,
		Model:          name,
		URL:            server.URL,
		APIKey:         "test-key",
		Purpose:        purpose,
		ContextLength:  contextLength,
		MaxTokens:      maxTokens,
		RequestTimeout: "5s",
	}
	client, err := openai.New(
		openai.WithModel(modelCfg.Model),
		openai.WithBaseURL(modelCfg.URL),
		openai.WithToken(modelCfg.APIKey),
	)
	require.NoError(t, err)
	registry := core.GetBackendRegistry()
	require.NoError(t, registry.RegisterBackend(name, modelCfg, true, purpose, client))
	t.Cleanup(func() { _ = registry.RemoveBackend(name) })
	backend, err := registry.GetBackend(name)
	require.NoError(t, err)
	return capture, backend
}

// cronPoolExecutor submits controller tasks to a real agent pool and signals
// when the completion callback returns.
type cronPoolExecutor struct {
	pool      *agentpool.AgentPool
	done      chan struct{}
	mu        sync.Mutex
	tasks     []*AgentTask
	callbacks atomic.Int64
}

func newCronPoolExecutor(t *testing.T) *cronPoolExecutor {
	t.Helper()
	pool := agentpool.New(
		agentpool.WithMaxWorkers(1),
		agentpool.WithTaskTimeout(30*time.Second),
	)
	t.Cleanup(pool.StopAndWait)
	return &cronPoolExecutor{
		pool: pool,
		done: make(chan struct{}, 1),
	}
}

func (e *cronPoolExecutor) Submit(ctx context.Context, task *AgentTask) error {
	e.mu.Lock()
	e.tasks = append(e.tasks, task)
	e.mu.Unlock()
	poolTask := &agentpool.AgentTask{
		ID:         task.ID,
		Agent:      task.Agent,
		History:    task.History,
		LLMOptions: task.LLMOptions,

		OnComplete: func(result *agentpool.AgentResult) {
			if task.OnComplete != nil {
				task.OnComplete(&AgentResult{
					TaskID:   result.TaskID,
					Response: result.Response,
					Error:    result.Error,
					Duration: result.Duration,
				})
			}
			e.callbacks.Add(1)
			select {
			case e.done <- struct{}{}:
			default:
			}
		},
	}
	return e.pool.Submit(ctx, poolTask)
}

func (e *cronPoolExecutor) Pool() *agentpool.AgentPool { return e.pool }

func (e *cronPoolExecutor) wait(t *testing.T) {
	t.Helper()
	select {
	case <-e.done:
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for scheduled subagent completion")
	}
}

func (e *cronPoolExecutor) callbackCount() int64 {
	return e.callbacks.Load()
}

func (e *cronPoolExecutor) submittedTasks() []*AgentTask {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]*AgentTask(nil), e.tasks...)
}

func newScheduledCompactionController(
	t *testing.T,
	repo *mockControllerRepo,
	registry BackendRegistry,
	tools ToolExecutor,
	sender ResponseSender,
	executor AgentExecutor,
	resolver AgentResolver,
) *Controller {
	t.Helper()
	cfg := DefaultControllerConfig()
	cfg.ArchiveDir = t.TempDir()
	ctrl, err := NewController(
		cfg,
		repo,
		make(chan struct{}, 1),
		registry,
		tools,
		sender,
		newMockPromptSubmitter(),
		executor,
		resolver,
	)
	require.NoError(t, err)
	ctrl.ctx, ctrl.cancel = context.WithCancel(t.Context())
	t.Cleanup(ctrl.cancel)
	return ctrl
}

func cronFilesUnder(t *testing.T, root string) []string {
	t.Helper()
	entries, err := os.ReadDir(root)
	require.NoError(t, err)
	var files []string
	for _, entry := range entries {
		path := filepath.Join(root, entry.Name())
		if entry.IsDir() {
			files = append(files, cronFilesUnder(t, path)...)
			continue
		}
		files = append(files, path)
	}
	return files
}

func cronCompactionToolCallResponse(id string) *llms.ContentResponse {
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{
			ToolCalls: []llms.ToolCall{{
				ID:           id,
				FunctionCall: &llms.FunctionCall{Name: "read_text_file", Arguments: "{}"},
			}},
		}},
	}
}

func cronCompactionTools() []llms.Tool {
	return []llms.Tool{
		{Type: "function", Function: &llms.FunctionDefinition{Name: "read_text_file"}},
		{Type: "function", Function: &llms.FunctionDefinition{Name: "get_weather"}},
	}
}

func TestScheduledContext_ForkLayoutMatchesMainPath(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{"s1": "CRON-SKILL-ONE", "s2": "CRON-SKILL-TWO"})

	bkt := newTestContextBucket()
	require.NoError(t, bkt.Set(ctxbuild.KeyPinnedMemory, []byte("CRON-PINNED-MARKER")))
	require.NoError(t, bkt.Set(ctxbuild.KeyCompactedContext, []byte("CRON-PRIOR-MARKER")))
	require.NoError(t, bkt.StoreAndSwitchContext("", []*models.Message{
		{Role: "user", Text: "CRON-INHERITED-USER"},
		{Role: "assistant", Text: "CRON-INHERITED-ASSISTANT"},
	}))
	rec := &cronLayoutRecordingBucket{testContextBucket: bkt}
	repo := newMockControllerRepo()
	repo.setCtxBucket(rec)

	resolver := newConfigurableAgentResolver()
	resolver.content["cron-agent"] = "CRON-AGENT-SYSTEM"
	resolver.skills["cron-agent"] = []string{"s1", "missing-skill", "s2"}
	ctrl := &Controller{repo: repo, agentResolver: resolver}
	run := &models.Run{
		ID:          "run-layout-fork",
		ChatID:      711,
		Prompt:      "CRON-TASK-PROMPT-MARKER",
		ForkContext: true,
		Agent:       "cron-agent",
	}

	built, err := ctrl.buildScheduledContext(t.Context(), run, ctrl.loadScheduledAgent(run))
	require.NoError(t, err)
	require.Equal(t, 0, rec.writeCount(), "context construction must not mutate the chat bucket")

	staticCount := cronLayoutCount(built.layout, sessioncompact.SegmentProtectedStatic)
	require.Greater(t, staticCount, 0)
	assert.Equal(t, 1, cronLayoutCount(built.layout, sessioncompact.SegmentProtectedPinnedMemory))
	assert.Equal(t, 1, cronLayoutCount(built.layout, sessioncompact.SegmentEligiblePriorSummary))
	assert.Equal(t, 0, cronLayoutCount(built.layout, sessioncompact.SegmentProtectedExamples))
	assert.Equal(t, 2, cronLayoutCount(built.layout, sessioncompact.SegmentEligibleInherited))
	assert.Equal(t, 4, cronLayoutCount(built.layout, sessioncompact.SegmentProtectedTask))
	prefixCount := staticCount + 4
	require.Equal(t, prefixCount+4, len(built.history))

	msgs := built.history
	assert.Contains(t, cronLayoutText(msgs[:staticCount]), "TEST-SYSTEM-PROMPT")
	assert.Contains(t, cronLayoutText(msgs[staticCount:staticCount+1]), "<pinned_memory>")
	assert.Contains(t, cronLayoutText(msgs[staticCount+1:staticCount+2]), "<context_summary>")
	assert.Contains(t, cronLayoutText(msgs[staticCount+2:staticCount+3]), "CRON-INHERITED-USER")
	assert.Contains(t, cronLayoutText(msgs[staticCount+3:staticCount+4]), "CRON-INHERITED-ASSISTANT")
	taskSuffix := msgs[staticCount+4:]
	require.Len(t, taskSuffix, 4)
	assert.Contains(t, cronLayoutText(taskSuffix[0:1]), "CRON-AGENT-SYSTEM")
	assert.Contains(t, cronLayoutText(taskSuffix[1:2]), "CRON-SKILL-ONE")
	assert.Contains(t, cronLayoutText(taskSuffix[2:3]), "CRON-SKILL-TWO")
	assert.NotContains(t, cronLayoutText(taskSuffix[1:3]), "missing-skill")
	assert.Equal(t, llms.ChatMessageTypeHuman, taskSuffix[3].Role)
	assert.Equal(t, "CRON-TASK-PROMPT-MARKER", msgText(taskSuffix[3]))

	mainMgr := ctxwiring.NewManager(repo, false, requeststate.ScopeMain)
	mainRes, err := mainMgr.Build(t.Context(), run.ChatID)
	require.NoError(t, err)
	require.Len(t, mainRes.Messages, prefixCount)
	for i := range mainRes.Messages {
		assert.Equal(t, mainRes.Messages[i].Role, msgs[i].Role)
		assert.Equal(t, msgText(mainRes.Messages[i]), msgText(msgs[i]))
	}
	assert.Equal(t, 0, rec.writeCount())
	assert.Equal(t, []byte("CRON-PINNED-MARKER"), bkt.data[ctxbuild.KeyPinnedMemory])
	assert.Equal(t, []byte("CRON-PRIOR-MARKER"), bkt.data[ctxbuild.KeyCompactedContext])
}

// TestScheduledSubagentCompaction_AdaptiveBothModes drives scheduled
// RunAsSubagent execution through the real controller, sessionrewrite and
// agent pool for isolated and fork layouts. With the leaf switch on, a large
// tool result is archived and summarized before the final answer, while the
// protected agent, skill and task prompt remain in the next request.
func TestScheduledSubagentCompaction_AdaptiveBothModes(t *testing.T) {
	for _, fork := range []bool{false, true} {
		t.Run(fmt.Sprintf("fork=%v", fork), func(t *testing.T) {
			setupTestConfig(t)
			seedSkills(t, map[string]string{"cron-s1": "CRON-SKILL-BODY-MARKER"})
			archiveDir := filepath.Join(t.TempDir(), "compaction")
			const cleanupPrompt = "CRON-CLEANUP-PROMPT-MARKER"
			enableScheduledLeafCompaction(t, archiveDir, cleanupPrompt)
			// The fork=true case also covers both switches being enabled; the
			// isolated case keeps the orchestrator switch off to prove leaf
			// independence.
			config.GetConfig().Orchestrator.Compaction.Enabled = fork

			summaryName := fmt.Sprintf("cron-summary-%t", fork)
			workerName := fmt.Sprintf("cron-worker-%t", fork)
			summaryCapture, _ := registerCronCompactionBackend(
				t, summaryName, 100000, 1000, models.ModelPurposeSummarization,
				cronSummaryHandler("CRON-SUMMARY-MARKER"),
			)
			_, workerCore := registerCronCompactionBackend(
				t, workerName, 20000, 0, models.ModelPurposeAgent,
				func(w http.ResponseWriter, _ *http.Request) {
					w.WriteHeader(http.StatusInternalServerError)
				},
			)

			bkt := newTestContextBucket()
			if fork {
				require.NoError(t, bkt.StoreAndSwitchContext("", []*models.Message{
					{Role: "user", Text: "CRON-INHERITED-USER-MARKER"},
					{Role: "assistant", Text: "CRON-INHERITED-ASSISTANT-MARKER"},
				}))
			}
			rec := &cronLayoutRecordingBucket{testContextBucket: bkt}
			repo := newMockControllerRepo()
			repo.setCtxBucket(rec)
			runBucket, err := repo.GetRunBucket("4242")
			require.NoError(t, err)
			bucket := runBucket.(*mockControllerRunBucket)

			llm := &mockLLM{responses: []*llms.ContentResponse{
				cronCompactionToolCallResponse("cron-compaction-call-1"),
				cronCompactionToolCallResponse("cron-compaction-call-2"),
				finalTextResponse("CRON-FINAL-ANSWER"),
			}}
			backend := &mockLLMBackend{
				llm:           llm,
				contextLength: 20000,
				name:          workerName,
				coreBackend:   workerCore,
			}
			registry := &mockBackendRegistry{
				backend:      backend,
				coreRegistry: core.GetBackendRegistry(),
			}
			firstResult := fmt.Sprintf(
				"CRON-FIRST-RESULT-MARKER-%s",
				strings.Repeat("r", 12000),
			)
			secondResult := fmt.Sprintf(
				"CRON-SECOND-RESULT-MARKER-%s",
				strings.Repeat("s", 12000),
			)
			tools := &mockToolExecutor{
				tools:   cronCompactionTools(),
				results: []any{firstResult, secondResult},
			}
			sender := newMockResponseSender()
			executor := newCronPoolExecutor(t)
			resolver := newConfigurableAgentResolver()
			resolver.content["cron-compact-agent"] = "CRON-AGENT-PROMPT-MARKER"
			resolver.skills["cron-compact-agent"] = []string{"missing-skill", "cron-s1"}
			ctrl := newScheduledCompactionController(
				t, repo, registry, tools, sender, executor, resolver,
			)
			run := &models.Run{
				ID:            fmt.Sprintf("run-compact-%t", fork),
				ChatID:        4242,
				JobName:       "cron-compact-job",
				Status:        models.StatusRunning,
				Prompt:        "CRON-TASK-PROMPT-MARKER",
				RunAsSubagent: true,
				ForkContext:   fork,
				Agent:         "cron-compact-agent",
			}
			bucket.addRun(run)

			ctrl.processSubagentFlow(run, runBucket)
			executor.wait(t)

			updated := bucket.getRun(run.ID)
			require.NotNil(t, updated)
			assert.Equal(t, models.StatusCompleted, updated.Status)
			assert.Equal(t, "CRON-FINAL-ANSWER", updated.Result)
			assert.Equal(t, int64(1), executor.callbackCount(), "completion callback must run once")
			assert.Equal(t, []string{"CRON-FINAL-ANSWER"}, sender.getMessages(4242))
			assert.Len(t, tools.calls, 2, "compaction must not replay tools")
			assert.Equal(t, 0, rec.writeCount(), "compaction must not rewrite the chat bucket")

			require.GreaterOrEqual(t, summaryCapture.count(), 1)
			assert.Contains(t, summaryCapture.bodyText(), cleanupPrompt,
				"summary cleanup must use the configured cleanup prompt")
			assert.Contains(t, summaryCapture.bodyText(), "CRON-FIRST-RESULT-MARKER")
			assert.NotContains(t, summaryCapture.bodyText(), "CRON-SECOND-RESULT-MARKER")

			require.Len(t, llm.capturedMessages, 3,
				"two tool rounds plus the final working request are expected")
			firstText := cronLayoutText(llm.capturedMessages[0])
			finalText := cronLayoutText(llm.capturedMessages[2])
			assert.Contains(t, firstText, "CRON-AGENT-PROMPT-MARKER")
			assert.Contains(t, firstText, "CRON-SKILL-BODY-MARKER")
			assert.Contains(t, firstText, "CRON-TASK-PROMPT-MARKER")
			assert.NotContains(t, firstText, "missing-skill")
			if fork {
				assert.Contains(t, firstText, "CRON-INHERITED-USER-MARKER")
				assert.Contains(t, firstText, "CRON-INHERITED-ASSISTANT-MARKER")
			} else {
				assert.NotContains(t, firstText, "CRON-INHERITED-USER-MARKER")
			}

			assert.Contains(t, finalText, "CRON-AGENT-PROMPT-MARKER")
			assert.Contains(t, finalText, "CRON-SKILL-BODY-MARKER")
			assert.Contains(t, finalText, "CRON-TASK-PROMPT-MARKER")
			assert.NotContains(t, finalText, "missing-skill")
			assert.Contains(t, finalText, "CRON-SUMMARY-MARKER",
				"compacted working history must carry the generated summary")
			assert.Contains(t, finalText, "CRON-SECOND-RESULT-MARKER",
				"the newest tool result stays protected and verbatim")
			assert.NotContains(t, finalText, "CRON-FIRST-RESULT-MARKER",
				"the compacted tool result must leave the live history")
			if fork {
				assert.Contains(t, finalText, "TEST-SYSTEM-PROMPT",
					"protected main system prompt must survive compaction in the post-compaction request")
			}

			files := cronFilesUnder(t, archiveDir)
			require.NotEmpty(t, files, "compaction must publish an archive")
			archiveContainsResult := false
			archiveReferenced := false
			for _, path := range files {
				data, readErr := os.ReadFile(path)
				require.NoError(t, readErr)
				if strings.Contains(string(data), "CRON-FIRST-RESULT-MARKER") {
					archiveContainsResult = true
				}
				if strings.Contains(finalText, path) {
					archiveReferenced = true
				}
			}
			assert.True(t, archiveContainsResult, "archive must preserve the original tool result")
			assert.True(t, archiveReferenced, "the next request must reference the archive path")
		})
	}
}

type cronCancelingToolExecutor struct {
	*mockToolExecutor
	onCall func()
}

func (e *cronCancelingToolExecutor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	result, err := e.mockToolExecutor.ProcessToolCall(ctx, tc)
	if e.onCall != nil {
		e.onCall()
	}
	return result, err
}

// TestScheduledSubagentCompaction_CancellationStopsWithoutReplay drives an
// enabled compaction run through the real controller and agent pool, cancels
// the controller during tool execution, and verifies the run stops cleanly
// without a follow-up request, chat response or tool replay.
func TestScheduledSubagentCompaction_CancellationStopsWithoutReplay(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{})
	archiveDir := filepath.Join(t.TempDir(), "compaction-cancel")
	enableScheduledLeafCompaction(t, archiveDir, "CANCEL-CLEANUP-PROMPT")

	summaryName := "cron-cancel-summary"
	workerName := "cron-cancel-worker"
	summaryCapture, _ := registerCronCompactionBackend(
		t, summaryName, 100000, 1000, models.ModelPurposeSummarization,
		cronSummaryHandler("CANCEL-SUMMARY-MARKER"),
	)
	_, workerCore := registerCronCompactionBackend(
		t, workerName, 20000, 0, models.ModelPurposeAgent,
		cronSummaryHandler("CANCEL-WORKER-MARKER"),
	)

	repo := newMockControllerRepo()
	runBucket, err := repo.GetRunBucket("4646")
	require.NoError(t, err)
	bucket := runBucket.(*mockControllerRunBucket)
	llm := &mockLLM{responses: []*llms.ContentResponse{
		cronCompactionToolCallResponse("cron-cancel-call-1"),
		finalTextResponse("SHOULD-NOT-ANSWER"),
	}}
	backend := &mockLLMBackend{
		llm:           llm,
		contextLength: 20000,
		name:          workerName,
		coreBackend:   workerCore,
	}
	registry := &mockBackendRegistry{
		backend:      backend,
		coreRegistry: core.GetBackendRegistry(),
	}
	tools := &cronCancelingToolExecutor{
		mockToolExecutor: &mockToolExecutor{
			tools:  cronCompactionTools(),
			result: fmt.Sprintf("CANCEL-TOOL-RESULT-%s", strings.Repeat("c", 12000)),
		},
	}
	sender := newMockResponseSender()
	executor := newCronPoolExecutor(t)
	ctrl := newScheduledCompactionController(
		t, repo, registry, tools, sender, executor, newConfigurableAgentResolver(),
	)
	tools.onCall = ctrl.cancel

	run := &models.Run{
		ID:            "run-cancel",
		ChatID:        4646,
		JobName:       "cron-cancel-job",
		Status:        models.StatusRunning,
		Prompt:        "CANCEL-TASK-MARKER",
		RunAsSubagent: true,
		ForkContext:   false,
	}
	bucket.addRun(run)

	ctrl.processSubagentFlow(run, runBucket)
	executor.wait(t)

	tasks := executor.submittedTasks()
	require.Len(t, tasks, 1)

	updated := bucket.getRun(run.ID)
	require.NotNil(t, updated)
	assert.Equal(t, models.StatusFailed, updated.Status)
	assert.Equal(t, "scheduled subagent stopped: execution was canceled; no result was produced", updated.Error)
	assert.Equal(t, int64(1), executor.callbackCount(), "cancellation completion callback must run once")
	assert.Empty(t, sender.getMessages(4646), "cancellation must not publish a chat response")
	assert.Equal(t, 1, llm.calls, "cancellation must prevent any later LLM request")
	assert.Len(t, tools.calls, 1, "cancellation must not replay tool calls")
	assert.Equal(t, 0, summaryCapture.count(), "cancellation must not start summary generation")
}

// TestScheduledSubagentCompaction_DisabledBothModes verifies that the
// orchestrator switch alone does not activate scheduled subagent compaction:
// no session compactor, rewrite binding, summary call or archive is created.
func TestScheduledSubagentCompaction_DisabledBothModes(t *testing.T) {
	for _, fork := range []bool{false, true} {
		t.Run(fmt.Sprintf("fork=%v", fork), func(t *testing.T) {
			setupTestConfig(t)
			seedSkills(t, map[string]string{})
			archiveDir := filepath.Join(t.TempDir(), "compaction-disabled")
			appCfg := config.GetConfig()
			require.NotNil(t, appCfg)
			appCfg.Orchestrator = config.DefaultOrchestratorConfig()
			appCfg.Orchestrator.Compaction.Enabled = true
			appCfg.Orchestrator.Compaction.LeafEnabled = false
			appCfg.Orchestrator.Compaction.ArchiveDir = archiveDir

			repo := newMockControllerRepo()
			runBucket, err := repo.GetRunBucket("4343")
			require.NoError(t, err)
			bucket := runBucket.(*mockControllerRunBucket)
			llm := &mockLLM{resp: finalTextResponse("disabled-answer")}
			backend := &mockLLMBackend{llm: llm, contextLength: 4000}
			registry := &mockBackendRegistry{backend: backend}
			executor := newMockAgentExecutor()
			sender := newMockResponseSender()
			ctrl := newScheduledCompactionController(
				t, repo, registry, &mockToolExecutor{tools: seededCronTools()},
				sender, executor, newConfigurableAgentResolver(),
			)
			run := &models.Run{
				ID:            fmt.Sprintf("run-disabled-%t", fork),
				ChatID:        4343,
				JobName:       "cron-disabled-job",
				Status:        models.StatusRunning,
				Prompt:        "DISABLED-PROMPT-MARKER",
				RunAsSubagent: true,
				ForkContext:   fork,
			}
			bucket.addRun(run)

			ctrl.processSubagentFlow(run, runBucket)

			tasks := executor.getSubmittedTasks()
			require.Len(t, tasks, 1)

			_, err = tasks[0].Agent.Execute(t.Context(), tasks[0].History, tasks[0].LLMOptions...)
			require.NoError(t, err)
			assert.Equal(t, 1, llm.calls)
			tasks[0].OnComplete(&AgentResult{
				TaskID:   tasks[0].ID,
				Response: finalTextResponse("disabled-answer"),
			})
			assert.Len(t, sender.getMessages(4343), 1)
			updated := bucket.getRun(run.ID)
			require.NotNil(t, updated)
			assert.Equal(t, models.StatusCompleted, updated.Status)
			_, statErr := os.Stat(archiveDir)
			assert.True(t, os.IsNotExist(statErr), "disabled path must not create archive storage")
		})
	}
}

// TestScheduledSubagentCompaction_SummaryFailureFallsBackToRunningBackend
// exercises a partial summary failure: the configured summarizer fails and
// the application summary boundary advances to the scheduled run's own
// registered working backend.
func TestScheduledSubagentCompaction_SummaryFailureFallsBackToRunningBackend(t *testing.T) {
	for _, fork := range []bool{false, true} {
		t.Run(fmt.Sprintf("fork=%v", fork), func(t *testing.T) {
			setupTestConfig(t)
			seedSkills(t, map[string]string{})
			archiveDir := filepath.Join(t.TempDir(), "compaction-fallback")
			enableScheduledLeafCompaction(t, archiveDir, "FALLBACK-CLEANUP-PROMPT")

			summaryName := fmt.Sprintf("cron-failing-summary-%t", fork)
			workerName := fmt.Sprintf("cron-fallback-worker-%t", fork)
			failingCapture, _ := registerCronCompactionBackend(
				t, summaryName, 100000, 1000, models.ModelPurposeSummarization,
				func(w http.ResponseWriter, _ *http.Request) {
					w.WriteHeader(http.StatusInternalServerError)
				},
			)
			fallbackCapture, workerCore := registerCronCompactionBackend(
				t, workerName, 20000, 0, models.ModelPurposeAgent,
				cronSummaryHandler("CRON-FALLBACK-SUMMARY-MARKER"),
			)

			repo := newMockControllerRepo()
			runBucket, err := repo.GetRunBucket("4444")
			require.NoError(t, err)
			bucket := runBucket.(*mockControllerRunBucket)
			llm := &mockLLM{responses: []*llms.ContentResponse{
				cronCompactionToolCallResponse("cron-fallback-call-1"),
				cronCompactionToolCallResponse("cron-fallback-call-2"),
				finalTextResponse("fallback-final-answer"),
			}}
			backend := &mockLLMBackend{
				llm:           llm,
				contextLength: 20000,
				name:          workerName,
				coreBackend:   workerCore,
			}
			registry := &mockBackendRegistry{
				backend:      backend,
				coreRegistry: core.GetBackendRegistry(),
			}
			tools := &mockToolExecutor{
				tools: cronCompactionTools(),
				results: []any{
					fmt.Sprintf("fallback-first-%s", strings.Repeat("f", 12000)),
					fmt.Sprintf("fallback-second-%s", strings.Repeat("s", 12000)),
				},
			}
			sender := newMockResponseSender()
			executor := newCronPoolExecutor(t)
			ctrl := newScheduledCompactionController(
				t, repo, registry, tools, sender, executor, newConfigurableAgentResolver(),
			)
			run := &models.Run{
				ID:            fmt.Sprintf("run-fallback-%t", fork),
				ChatID:        4444,
				JobName:       "cron-fallback-job",
				Status:        models.StatusRunning,
				Prompt:        "FALLBACK-TASK-MARKER",
				RunAsSubagent: true,
				ForkContext:   fork,
			}
			bucket.addRun(run)

			ctrl.processSubagentFlow(run, runBucket)
			executor.wait(t)

			assert.GreaterOrEqual(t, failingCapture.count(), 1,
				"the configured summarization backend must be attempted first")
			assert.GreaterOrEqual(t, fallbackCapture.count(), 1,
				"the running working backend must serve as the fallback summarizer")
			require.Len(t, llm.capturedMessages, 3)
			finalText := cronLayoutText(llm.capturedMessages[2])
			assert.Contains(t, finalText, "CRON-FALLBACK-SUMMARY-MARKER")
			assert.Contains(t, finalText, "FALLBACK-TASK-MARKER")
			assert.Contains(t, finalText, "fallback-second")
			assert.NotContains(t, finalText, "fallback-first")
			updated := bucket.getRun(run.ID)
			require.NotNil(t, updated)
			assert.Equal(t, models.StatusCompleted, updated.Status)
			assert.Equal(t, []string{"fallback-final-answer"}, sender.getMessages(4444))
			assert.Equal(t, int64(1), executor.callbackCount())
		})
	}
}

func TestScheduledSubagentCompaction_ProviderFailureScrubsCanaryAndReportsTotals(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{})
	archiveDir := filepath.Join(t.TempDir(), "compaction-canary")
	enableScheduledLeafCompaction(t, archiveDir, "CANARY-CLEANUP-PROMPT")
	const secretCanary = "CRON-SECRET-CANARY-6d92"
	const payloadCanary = "CRON-PAYLOAD-CANARY-e4a1"

	summaryCapture, _ := registerCronCompactionBackend(
		t, "cron-canary-summary", 100000, 1000, models.ModelPurposeSummarization,
		cronSummaryHandler("CRON-CANARY-SUMMARY-MARKER"),
	)
	_, workerCore := registerCronCompactionBackend(
		t, "cron-canary-worker", 20000, 0, models.ModelPurposeAgent,
		func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusInternalServerError)
		},
	)

	repo := newMockControllerRepo()
	runBucket, err := repo.GetRunBucket("4747")
	require.NoError(t, err)
	bucket := runBucket.(*mockControllerRunBucket)
	baseLLM := &mockLLM{responses: []*llms.ContentResponse{
		cronCompactionToolCallResponse("cron-canary-call-1"),
		cronCompactionToolCallResponse("cron-canary-call-2"),
		finalTextResponse("must-not-answer"),
	}}
	rawProviderErr := fmt.Errorf("provider returned secret %s and payload %s", secretCanary, payloadCanary)
	failingLLM := &cronFailAfterCallsLLM{base: baseLLM, failAt: 3, err: rawProviderErr}
	backend := &mockLLMBackend{
		llm:           failingLLM,
		contextLength: 20000,
		name:          "cron-canary-worker",
		coreBackend:   workerCore,
	}
	registry := &mockBackendRegistry{
		backend:      backend,
		coreRegistry: core.GetBackendRegistry(),
	}
	tools := &mockToolExecutor{
		tools: cronCompactionTools(),
		results: []any{
			fmt.Sprintf("CANARY-FIRST-%s-%s", payloadCanary, strings.Repeat("r", 12000)),
			fmt.Sprintf("CANARY-SECOND-%s", strings.Repeat("s", 12000)),
		},
	}
	sender := newMockResponseSender()
	executor := newCronPoolExecutor(t)
	ctrl := newScheduledCompactionController(
		t, repo, registry, tools, sender, executor, newConfigurableAgentResolver(),
	)
	run := &models.Run{
		ID:            "run-canary-failure",
		ChatID:        4747,
		JobName:       "cron-canary-job",
		Status:        models.StatusRunning,
		Prompt:        fmt.Sprintf("CANARY-TASK-%s", secretCanary),
		RunAsSubagent: true,
	}
	bucket.addRun(run)
	logs := captureCronCompactionLogs(t)

	ctrl.processSubagentFlow(run, runBucket)
	executor.wait(t)

	updated := bucket.getRun(run.ID)
	require.NotNil(t, updated)
	assert.Equal(t, models.StatusFailed, updated.Status)
	assert.Contains(t, updated.Error, "scheduled subagent failed: execution failed")
	assert.NotContains(t, updated.Error, secretCanary)
	assert.NotContains(t, updated.Error, payloadCanary)
	assert.NotContains(t, updated.Error, "provider returned secret")
	assert.Empty(t, sender.getMessages(4747))
	assert.Equal(t, int64(1), executor.callbackCount())
	assert.Equal(t, 3, failingLLM.calls)
	assert.Equal(t, 1, summaryCapture.count())

	for _, entry := range logs.All() {
		assert.NotContains(t, entry.Message, secretCanary)
		assert.NotContains(t, entry.Message, payloadCanary)
		for _, field := range entry.Context {
			value := fmt.Sprintf("%v", field.Interface)
			assert.NotContains(t, value, secretCanary)
			assert.NotContains(t, value, payloadCanary)
		}
	}
	totals := logs.FilterMessage("session compaction totals").All()
	require.Len(t, totals, 1, "one final totals report must follow scheduled compaction activity")
	fields := totals[0].ContextMap()
	assert.Equal(t, int64(1), fields["attempts"])
	assert.Equal(t, int64(1), fields["effective_attempts"])
	assert.Equal(t, int64(1), fields["summary_calls"])
	assert.Equal(t, int64(0), fields["fallback_attempts"])
	assert.Equal(t, int64(10), fields["summary_prompt_tokens"])
	assert.Equal(t, int64(5), fields["summary_completion_tokens"])
	assert.Equal(t, int64(15), fields["summary_total_tokens"])
	assert.Equal(t, "complete", fields["summary_prompt_status"])
	assert.Equal(t, "complete", fields["summary_completion_status"])
	assert.Equal(t, "complete", fields["summary_total_status"])
	assert.Equal(t, "committed", fields["last_outcome"])
}

func TestProcessSubagentFlow_GenericFailureScrubsRawProviderError(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{})
	const secretCanary = "CRON-GENERIC-SECRET-CANARY-5c30"
	const payloadCanary = "CRON-GENERIC-PAYLOAD-CANARY-91d7"
	repo := newMockControllerRepo()
	runBucket, err := repo.GetRunBucket("4748")
	require.NoError(t, err)
	bucket := runBucket.(*mockControllerRunBucket)
	backend := &mockLLMBackend{llm: &mockLLM{}, contextLength: 4000, name: "cron-generic"}
	registry := &mockBackendRegistry{
		backend:      backend,
		coreRegistry: core.GetBackendRegistry(),
	}
	sender := newMockResponseSender()
	executor := newMockAgentExecutor()
	ctrl := newScheduledCompactionController(
		t, repo, registry, &mockToolExecutor{tools: cronCompactionTools()},
		sender, executor, newMockAgentResolver(),
	)
	run := &models.Run{
		ID:            "run-generic-failure",
		ChatID:        4748,
		JobName:       "cron-generic-job",
		Status:        models.StatusRunning,
		Prompt:        "GENERIC-TASK",
		RunAsSubagent: true,
	}
	bucket.addRun(run)
	ctrl.processSubagentFlow(run, runBucket)
	tasks := executor.getSubmittedTasks()
	require.Len(t, tasks, 1)

	logs := captureCronCompactionLogs(t)
	tasks[0].OnComplete(&AgentResult{
		TaskID: tasks[0].ID,
		Error:  fmt.Errorf("provider returned secret %s and payload %s", secretCanary, payloadCanary),
	})

	updated := bucket.getRun(run.ID)
	require.NotNil(t, updated)
	assert.Equal(t, models.StatusFailed, updated.Status)
	assert.Equal(t, "scheduled subagent failed: execution failed (execution_error); check the model backend and application logs", updated.Error)
	assert.NotContains(t, updated.Error, secretCanary)
	assert.NotContains(t, updated.Error, payloadCanary)
	assert.Empty(t, sender.getMessages(4748))
	for _, entry := range logs.All() {
		assert.NotContains(t, entry.Message, secretCanary)
		assert.NotContains(t, entry.Message, payloadCanary)
		for _, field := range entry.Context {
			value := fmt.Sprintf("%v", field.Interface)
			assert.NotContains(t, value, secretCanary)
			assert.NotContains(t, value, payloadCanary)
		}
	}
	assert.Empty(t, logs.FilterMessage("session compaction totals").All(),
		"a run without compaction activity must not emit totals")
}

// TestScheduledSubagentCompaction_StorageFailureIsTerminal verifies that a
// required archive publication failure ends the run with safe actionable text,
// sends no chat response, and performs no second working request.
func TestScheduledSubagentCompaction_StorageFailureIsTerminal(t *testing.T) {
	for _, fork := range []bool{false, true} {
		t.Run(fmt.Sprintf("fork=%v", fork), func(t *testing.T) {
			setupTestConfig(t)
			seedSkills(t, map[string]string{})
			blockedArchive := filepath.Join(t.TempDir(), "blocked-archive")
			require.NoError(t, os.WriteFile(blockedArchive, []byte("sentinel"), 0o600))
			enableScheduledLeafCompaction(t, blockedArchive, "STORAGE-CLEANUP-PROMPT")

			summaryName := fmt.Sprintf("cron-storage-summary-%t", fork)
			workerName := fmt.Sprintf("cron-storage-worker-%t", fork)
			summaryCapture, _ := registerCronCompactionBackend(
				t, summaryName, 100000, 1000, models.ModelPurposeSummarization,
				cronSummaryHandler("STORAGE-SUMMARY-MARKER"),
			)
			_, workerCore := registerCronCompactionBackend(
				t, workerName, 4000, 0, models.ModelPurposeAgent,
				cronSummaryHandler("STORAGE-WORKER-MARKER"),
			)

			repo := newMockControllerRepo()
			runBucket, err := repo.GetRunBucket("4545")
			require.NoError(t, err)
			bucket := runBucket.(*mockControllerRunBucket)
			llm := &mockLLM{responses: []*llms.ContentResponse{
				cronCompactionToolCallResponse("cron-storage-call-1"),
				finalTextResponse("should-not-answer"),
			}}
			backend := &mockLLMBackend{
				llm:           llm,
				contextLength: 4000,
				name:          workerName,
				coreBackend:   workerCore,
			}
			registry := &mockBackendRegistry{
				backend:      backend,
				coreRegistry: core.GetBackendRegistry(),
			}
			tools := &mockToolExecutor{
				tools:  cronCompactionTools(),
				result: fmt.Sprintf("storage-result-%s", strings.Repeat("s", 12000)),
			}
			sender := newMockResponseSender()
			executor := newCronPoolExecutor(t)
			ctrl := newScheduledCompactionController(
				t, repo, registry, tools, sender, executor, newConfigurableAgentResolver(),
			)
			run := &models.Run{
				ID:            fmt.Sprintf("run-storage-%t", fork),
				ChatID:        4545,
				JobName:       "cron-storage-job",
				Status:        models.StatusRunning,
				Prompt:        "STORAGE-TASK-MARKER",
				RunAsSubagent: true,
				ForkContext:   fork,
			}
			bucket.addRun(run)

			ctrl.processSubagentFlow(run, runBucket)
			executor.wait(t)

			updated := bucket.getRun(run.ID)
			require.NotNil(t, updated)
			assert.Equal(t, models.StatusFailed, updated.Status)
			assert.Contains(t, updated.Error, "session compaction could not publish required archive files")
			assert.Contains(t, updated.Error, "orchestrator.compaction.archive_dir")
			assert.NotContains(t, updated.Error, "storage-result")
			assert.Empty(t, sender.getMessages(4545))
			assert.Equal(t, int64(1), executor.callbackCount())
			assert.Equal(t, 1, llm.calls, "a terminal compaction failure must stop before another request")
			assert.Equal(t, 0, summaryCapture.count(), "archive failure must precede summary generation")
			assert.Len(t, tools.calls, 1, "terminal failure must not replay tools")
		})
	}
}

func TestScheduledContext_IsolatedLayoutAndProtectedPrefix(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{"s1": "CRON-SKILL-BODY"})

	rec := &cronLayoutRecordingBucket{testContextBucket: newTestContextBucket()}
	repo := newMockControllerRepo()
	repo.setCtxBucket(rec)
	resolver := newConfigurableAgentResolver()
	resolver.content["cron-iso-agent"] = "CRON-ISO-AGENT-MARKER"
	resolver.skills["cron-iso-agent"] = []string{"s1", "missing-skill"}
	ctrl := &Controller{repo: repo, agentResolver: resolver}
	run := &models.Run{
		ID:          "run-layout-iso",
		ChatID:      712,
		Prompt:      "CRON-ISO-TASK-MARKER",
		ForkContext: false,
		Agent:       "cron-iso-agent",
	}

	built, err := ctrl.buildScheduledContext(t.Context(), run, ctrl.loadScheduledAgent(run))
	require.NoError(t, err)
	require.Equal(t, 0, rec.writeCount())
	require.Equal(t, 2, len(built.layout.Segments))
	assert.Equal(t, sessioncompact.SegmentProtectedStatic, built.layout.Segments[0].Kind)
	assert.Equal(t, len(built.history), built.layout.Segments[0].Count)
	assert.Equal(t, sessioncompact.SegmentEligibleWorking, built.layout.Segments[1].Kind)
	assert.Equal(t, 0, built.layout.Segments[1].Count)
	prefix := append([]llms.MessageContent(nil), built.history...)
	assert.Equal(t, llms.ChatMessageTypeSystem, prefix[0].Role)
	assert.Contains(t, cronLayoutText(prefix[:1]), "CRON-ISO-AGENT-MARKER")
	assert.Contains(t, cronLayoutText(prefix[:1]), "CRON-SKILL-BODY")
	assert.NotContains(t, cronLayoutText(prefix), "missing-skill")
	assert.Equal(t, llms.ChatMessageTypeHuman, prefix[len(prefix)-1].Role)
	assert.Equal(t, "CRON-ISO-TASK-MARKER", msgText(prefix[len(prefix)-1]))
	assert.Equal(t, 0, rec.writeCount())
}
