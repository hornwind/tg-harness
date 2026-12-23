package orchestrator

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"go.uber.org/zap/zaptest/observer"
)

func orchestratorMessageTexts(msgs []llms.MessageContent) string {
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

func orchestratorToolCallFor(id, name string) *llms.ContentResponse {
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{
			ToolCalls: []llms.ToolCall{{
				ID:           id,
				Type:         "function",
				FunctionCall: &llms.FunctionCall{Name: name, Arguments: "{}"},
			}},
		}},
	}
}

type orchestratorSummaryServer struct {
	mu       sync.Mutex
	requests []string
}

func orchestratorTokenTotals(chatID int64, backend string) map[string]float64 {
	totals := make(map[string]float64, len(metrics.GenerationInfoKind))
	for _, kind := range metrics.GenerationInfoKind {
		totals[kind] = testutil.ToFloat64(metrics.LLMTokensTotal.WithLabelValues(fmt.Sprintf("%d", chatID), backend, kind))
	}
	return totals
}

func newOrchestratorSummaryBackend(t *testing.T) *orchestratorSummaryServer {
	t.Helper()
	record := &orchestratorSummaryServer{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, "read failed", http.StatusInternalServerError)
			return
		}
		record.mu.Lock()
		record.requests = append(record.requests, string(body))
		record.mu.Unlock()
		var request struct {
			Model string `json:"model"`
		}
		_ = json.Unmarshal(body, &request)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":      "chatcmpl-test",
			"object":  "chat.completion",
			"created": 1700000000,
			"model":   request.Model,
			"choices": []map[string]any{{
				"index":         0,
				"message":       map[string]any{"role": "assistant", "content": "ORCH-SUMMARY"},
				"finish_reason": "stop",
			}},
			"usage": map[string]any{
				"prompt_tokens":     12,
				"completion_tokens": 3,
				"total_tokens":      15,
			},
		})
	}))
	t.Cleanup(server.Close)

	cfg := config.ModelConfig{
		Name:           "orch-test-summarizer",
		Model:          "test-summary-model",
		URL:            server.URL,
		APIKey:         "test-key",
		Purpose:        models.ModelPurposeSummarization,
		ContextLength:  100000,
		MaxTokens:      1000,
		RequestTimeout: "5s",
	}
	client, err := openai.New(
		openai.WithModel(cfg.Model),
		openai.WithBaseURL(cfg.URL),
		openai.WithToken(cfg.APIKey),
	)
	require.NoError(t, err)
	registry := core.GetBackendRegistry()
	require.NoError(t, registry.RegisterBackend(cfg.Name, cfg, true, models.ModelPurposeSummarization, client))
	t.Cleanup(func() { _ = registry.RemoveBackend(cfg.Name) })
	return record
}

func (s *orchestratorSummaryServer) captured() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.requests...)
}

// newCompactionRunBackend registers a real registry backend for the session
// backend's compaction metadata and returns the run-loop fake wired to it.
func newCompactionRunBackend(t *testing.T, llm llms.Model, name string, contextLength, maxTokens int) runBackend {
	t.Helper()
	client, err := openai.New(
		openai.WithModel("test-model"),
		openai.WithBaseURL("http://127.0.0.1:1/v1"),
		openai.WithToken("test-key"),
	)
	require.NoError(t, err)
	cfg := config.ModelConfig{
		Name:           name,
		Model:          "test-model",
		URL:            "http://127.0.0.1:1/v1",
		APIKey:         "test-key",
		Purpose:        models.ModelPurposeAgent,
		ContextLength:  contextLength,
		MaxTokens:      maxTokens,
		RequestTimeout: "5s",
	}
	registry := core.GetBackendRegistry()
	require.NoError(t, registry.RegisterBackend(name, cfg, true, models.ModelPurposeAgent, client))
	t.Cleanup(func() { _ = registry.RemoveBackend(name) })
	backend, err := registry.GetBackend(name)
	require.NoError(t, err)
	return runBackend{
		llm:         llm,
		ctxLen:      contextLength,
		name:        name,
		maxTokens:   maxTokens,
		coreBackend: backend,
	}
}

// TestRunSession_CompactionPreservesMinimalPrefix verifies the orchestrator
// construction layout through the real adaptive session loop with only the
// orchestrator switch enabled.
func TestRunSession_CompactionPreservesMinimalPrefix(t *testing.T) {
	runOrchestratorCompactionPrefixScenario(t, 260, false, "orch-compaction-working")
}

// TestRunSession_BothCompactionSwitchesEnabledPreservesMinimalPrefix verifies
// orchestrator compaction still activates independently when leaf compaction
// is also enabled.
func TestRunSession_BothCompactionSwitchesEnabledPreservesMinimalPrefix(t *testing.T) {
	runOrchestratorCompactionPrefixScenario(t, 263, true, "orch-compaction-working-both")
}

// runOrchestratorCompactionPrefixScenario verifies the orchestrator
// construction layout through the real adaptive session loop: the minimal
// BuildMinimal prefix stays exact, working history compacts into one
// human-role summary after the task, and the protected prefix and retained
// tool group keep their protocol order.
func runOrchestratorCompactionPrefixScenario(t *testing.T, chatID int64, leafEnabled bool, backendName string) {
	t.Helper()
	protectedMarker := fmt.Sprintf("PROTECTED-DUP-%s", strings.Repeat("p", 300))
	toolResultMarker := fmt.Sprintf("COMPACTED-RESULT-%s", strings.Repeat("y", 12000))
	retainedMarker := fmt.Sprintf("RETAINED-RESULT-%s", strings.Repeat("z", 12000))

	promptFile := filepath.Join(t.TempDir(), "orchestrator-prompt.txt")
	require.NoError(t, os.WriteFile(promptFile, []byte(protectedMarker), 0o644))
	archiveDir := t.TempDir()
	obs := observeLogs(t)
	beforeChatTokens := orchestratorTokenTotals(chatID, backendName)
	beforeSummaryTokens := orchestratorTokenTotals(chatID, "orch-test-summarizer")
	summaryBackend := newOrchestratorSummaryBackend(t)

	llm := &runLLM{responses: []*llms.ContentResponse{
		orchestratorToolCallFor("r1", "read_text_file"),
		orchestratorToolCallFor("r2", "second_tool"),
		finalAnswer("ORCH-FINAL"),
	}}
	h := newRunHarness(t, chatID, llm)
	h.bridge.results["read_text_file"] = toolResultMarker
	h.bridge.results["second_tool"] = retainedMarker
	h.bridge.schemas = append(h.bridge.schemas, llms.Tool{
		Type: "function", Function: &llms.FunctionDefinition{Name: "second_tool"},
	})
	backend := newCompactionRunBackend(t, llm, backendName, 20000, 1000)
	h.tool.resolveBackend = func() (sessionBackend, error) { return backend, nil }

	cfg := config.GetConfig()
	cfg.AgentPool = config.DefaultAgentPoolConfig()
	cfg.Orchestrator.SystemPromptFile = promptFile
	cfg.Orchestrator.RulesDir = ""
	cfg.Orchestrator.Compaction = config.CompactionConfig{
		Enabled:           true,
		LeafEnabled:       leafEnabled,
		TriggerRatio:      0.2,
		TargetRatio:       0.1,
		GenerationReserve: 0,
		ArchiveDir:        archiveDir,
		CleanupPrompt:     "",
	}
	cfg.Orchestrator.MaxIterations = 10

	input := fmt.Sprintf(`{"prompt": %q}`, protectedMarker)
	_, err := h.tool.Call(controlCtx(t, chatID), input)
	require.NoError(t, err)
	envs := waitEnvelopes(t, h.rec)
	require.Len(t, envs, 1)
	assert.Contains(t, envs[0].carriage.Msg.Text, "ORCH-FINAL")

	sent := llm.sentMessages()
	require.Len(t, sent, 3, "initial request, request after first compaction, final working request")
	initialPrefix := sent[0]
	require.GreaterOrEqual(t, len(initialPrefix), 2)
	require.Equal(t, llms.ChatMessageTypeHuman, initialPrefix[len(initialPrefix)-1].Role)
	assert.Equal(t, protectedMarker, msgTextOf(initialPrefix[len(initialPrefix)-1]))
	assert.Equal(t, 2, strings.Count(orchestratorMessageTexts(initialPrefix), protectedMarker),
		"system and task share protected text in the minimal prefix")

	// The summary generation is routed through the shared pool to the
	// configured summarization backend; its cleanup input excludes protected
	// system/task content and carries the archived working result.
	cleanupRequests := summaryBackend.captured()
	require.Len(t, cleanupRequests, 1)
	assert.Contains(t, cleanupRequests[0], toolResultMarker)
	assert.NotContains(t, cleanupRequests[0], retainedMarker)
	assert.NotContains(t, cleanupRequests[0], protectedMarker)
	assert.Contains(t, cleanupRequests[0], "BEGIN TRANSCRIPT DATA")

	finalWorking := sent[2]
	require.Equal(t, len(initialPrefix)+3, len(finalWorking))
	assert.Equal(t, initialPrefix, finalWorking[:len(initialPrefix)],
		"protected minimal prefix stays byte-identical after compaction")
	summary := finalWorking[len(initialPrefix)]
	require.Equal(t, llms.ChatMessageTypeHuman, summary.Role,
		"generated summary must remain human-role historical content")
	summaryText := orchestratorMessageTexts([]llms.MessageContent{summary})
	assert.Contains(t, summaryText, "ORCH-SUMMARY")

	entries, readErr := os.ReadDir(archiveDir)
	require.NoError(t, readErr)
	require.Len(t, entries, 1, "session archive lives in one private session directory")
	require.True(t, entries[0].IsDir())
	sessionDir := filepath.Join(archiveDir, entries[0].Name())
	archiveEntries, readDirErr := os.ReadDir(sessionDir)
	require.NoError(t, readDirErr)
	require.Len(t, archiveEntries, 1)
	archivePath := filepath.Join(sessionDir, archiveEntries[0].Name())
	absArchive, absErr := filepath.Abs(archivePath)
	require.NoError(t, absErr)
	assert.Contains(t, summaryText, absArchive)

	retainedCall := finalWorking[len(initialPrefix)+1]
	retainedResult := finalWorking[len(initialPrefix)+2]
	require.Equal(t, llms.ChatMessageTypeAI, retainedCall.Role)
	require.Equal(t, llms.ChatMessageTypeTool, retainedResult.Role)
	callParts := retainedCall.Parts
	responseParts := retainedResult.Parts
	require.Len(t, callParts, 1)
	require.Len(t, responseParts, 1)
	assert.Equal(t, "r2", callParts[0].(llms.ToolCall).ID)
	assert.Equal(t, "r2", responseParts[0].(llms.ToolCallResponse).ToolCallID)
	assert.Contains(t, responseParts[0].(llms.ToolCallResponse).Content, retainedMarker)

	data, readFileErr := os.ReadFile(archivePath)
	require.NoError(t, readFileErr)
	archiveText := string(data)
	assert.Contains(t, archiveText, toolResultMarker)
	assert.Contains(t, archiveText, "read_text_file")
	assert.Contains(t, archiveText, "[1] tool")
	assert.NotContains(t, archiveText, "system\n", "protected system authority must not enter the working archive")
	assert.NotContains(t, archiveText, retainedMarker)

	// The completed round two group stays live while the archived round one
	// is no longer verbatim in the working history.
	live := orchestratorMessageTexts(finalWorking)
	assert.NotContains(t, live, toolResultMarker)
	assert.Contains(t, live, retainedMarker)

	// The shared pool remains usable after the inline-free summary call.
	require.NotNil(t, agentpool.GetManager().Pool())

	totals := obs.FilterMessage("session compaction totals").All()
	require.Len(t, totals, 1, "one execution must emit one terminal totals report")
	totalsFields := totals[0].ContextMap()
	assert.Equal(t, int64(1), totalsFields["attempts"])
	assert.Equal(t, int64(1), totalsFields["effective_attempts"])
	assert.Equal(t, int64(1), totalsFields["summary_calls"])
	assert.Equal(t, int64(12), totalsFields["summary_prompt_tokens"])
	assert.Equal(t, int64(3), totalsFields["summary_completion_tokens"])
	assert.Equal(t, int64(15), totalsFields["summary_total_tokens"])
	assert.Equal(t, "complete", totalsFields["summary_prompt_status"])
	assert.False(t, observedLogsContainMarkers(obs, protectedMarker, toolResultMarker, retainedMarker, "ORCH-SUMMARY"))
	assert.Equal(t, beforeChatTokens, orchestratorTokenTotals(chatID, backendName),
		"working compaction must not alter chat-scoped token metrics")
	assert.Equal(t, beforeSummaryTokens, orchestratorTokenTotals(chatID, "orch-test-summarizer"),
		"summary generation must not alter chat-scoped token metrics")
}

func observedLogsContainMarkers(obs *observer.ObservedLogs, markers ...string) bool {
	for _, entry := range obs.All() {
		var sb strings.Builder
		sb.WriteString(entry.Message)
		for _, field := range entry.Context {
			fmt.Fprintf(&sb, " %s=%v", field.Key, field.Interface)
		}
		text := sb.String()
		for _, marker := range markers {
			if strings.Contains(text, marker) {
				return true
			}
		}
	}
	return false
}

// TestRunSession_LeafEnabledDoesNotEnableOrchestratorCompaction: the leaf
// switch is independent, so an orchestrator with enabled=false must not
// compact, archive, or contact a summarization backend even with
// leaf_enabled=true.
func TestRunSession_LeafEnabledDoesNotEnableOrchestratorCompaction(t *testing.T) {
	const chatID int64 = 261
	protectedMarker := fmt.Sprintf("PROTECTED-OFF-%s", strings.Repeat("p", 300))
	firstMarker := fmt.Sprintf("FIRST-UNCOMPACTED-%s", strings.Repeat("y", 12000))
	secondMarker := fmt.Sprintf("SECOND-UNCOMPACTED-%s", strings.Repeat("z", 12000))

	promptFile := filepath.Join(t.TempDir(), "orchestrator-prompt.txt")
	require.NoError(t, os.WriteFile(promptFile, []byte(protectedMarker), 0o644))
	archiveDir := t.TempDir()
	summaryBackend := newOrchestratorSummaryBackend(t)

	llm := &runLLM{responses: []*llms.ContentResponse{
		orchestratorToolCallFor("r1", "read_text_file"),
		orchestratorToolCallFor("r2", "second_tool"),
		finalAnswer("ORCH-OFF-FINAL"),
	}}
	h := newRunHarness(t, chatID, llm)
	h.bridge.results["read_text_file"] = firstMarker
	h.bridge.results["second_tool"] = secondMarker
	h.bridge.schemas = append(h.bridge.schemas, llms.Tool{
		Type: "function", Function: &llms.FunctionDefinition{Name: "second_tool"},
	})
	backend := newCompactionRunBackend(t, llm, "orch-compaction-working", 20000, 1000)
	h.tool.resolveBackend = func() (sessionBackend, error) { return backend, nil }

	cfg := config.GetConfig()
	cfg.AgentPool = config.DefaultAgentPoolConfig()
	cfg.Orchestrator.SystemPromptFile = promptFile
	cfg.Orchestrator.RulesDir = ""
	cfg.Orchestrator.Compaction = config.CompactionConfig{
		Enabled:           false,
		LeafEnabled:       true,
		TriggerRatio:      0.2,
		TargetRatio:       0.1,
		GenerationReserve: 0,
		ArchiveDir:        archiveDir,
		CleanupPrompt:     "",
	}
	cfg.Orchestrator.MaxIterations = 10

	input := fmt.Sprintf(`{"prompt": %q}`, protectedMarker)
	_, err := h.tool.Call(controlCtx(t, chatID), input)
	require.NoError(t, err)
	envs := waitEnvelopes(t, h.rec)
	require.Len(t, envs, 1)
	assert.Contains(t, envs[0].carriage.Msg.Text, "ORCH-OFF-FINAL")

	assert.Empty(t, summaryBackend.captured(), "disabled orchestrator compaction must not call a summarizer")
	entries, readErr := os.ReadDir(archiveDir)
	require.NoError(t, readErr)
	assert.Empty(t, entries, "disabled orchestrator compaction must not archive")

	sent := llm.sentMessages()
	require.Len(t, sent, 3)
	finalWorking := orchestratorMessageTexts(sent[2])
	assert.Contains(t, finalWorking, firstMarker, "no history was compacted")
	assert.Contains(t, finalWorking, secondMarker)
}

// TestRunSession_CompactionStorageFailureTerminalEnvelope forces the real
// sessioncompact -> lightweight-agent -> runSession chain to fail publishing
// a required archive when the request no longer fits, and asserts a single
// actionable failed envelope without leaking transcript or raw error text.
func TestRunSession_CompactionStorageFailureTerminalEnvelope(t *testing.T) {
	const chatID int64 = 262
	firstResult := fmt.Sprintf("STORAGE-TRANSCRIPT-CANARY-%s", strings.Repeat("x", 26000))
	secondResult := fmt.Sprintf("STORAGE-SECOND-CANARY-%s", strings.Repeat("y", 26000))
	rawErrCanary := "STORAGE-RAWERR-CANARY"

	obs := observeLogs(t)

	promptFile := filepath.Join(t.TempDir(), "orchestrator-prompt.txt")
	require.NoError(t, os.WriteFile(promptFile, []byte("orchestration prompt"), 0o644))
	blockedArchiveDir := filepath.Join(t.TempDir(), rawErrCanary)
	require.NoError(t, os.WriteFile(blockedArchiveDir, []byte("not a directory"), 0o644))

	llm := &runLLM{responses: []*llms.ContentResponse{
		orchestratorToolCallFor("r1", "read_text_file"),
		orchestratorToolCallFor("r2", "second_tool"),
		finalAnswer("SHOULD-NOT-BE-DELIVERED"),
	}}
	h := newRunHarness(t, chatID, llm)
	h.bridge.results["read_text_file"] = firstResult
	h.bridge.results["second_tool"] = secondResult
	h.bridge.schemas = append(h.bridge.schemas, llms.Tool{
		Type: "function", Function: &llms.FunctionDefinition{Name: "second_tool"},
	})
	backend := newCompactionRunBackend(t, llm, "orch-compaction-storage-fail", 30000, 1000)
	h.tool.resolveBackend = func() (sessionBackend, error) { return backend, nil }

	cfg := config.GetConfig()
	cfg.AgentPool = config.DefaultAgentPoolConfig()
	cfg.Orchestrator.SystemPromptFile = promptFile
	cfg.Orchestrator.RulesDir = ""
	cfg.Orchestrator.Compaction = config.CompactionConfig{
		Enabled:           true,
		LeafEnabled:       false,
		TriggerRatio:      0.2,
		TargetRatio:       0.1,
		GenerationReserve: 0,
		ArchiveDir:        blockedArchiveDir,
		CleanupPrompt:     "",
	}
	cfg.Orchestrator.MaxIterations = 10

	beforeFailed := sessionTupleValue("262", "failed")
	beforeStopped := sessionTupleValue("262", "stopped")

	_, err := h.tool.Call(controlCtx(t, chatID), `{"prompt": "force storage failure"}`)
	require.NoError(t, err)

	envs := waitEnvelopes(t, h.rec)
	require.Eventually(t, func() bool {
		_, found := h.tool.get(chatID)
		return !found
	}, 2*time.Second, 5*time.Millisecond, "session must leave the in-flight map after failing")
	require.Len(t, h.rec.all(), 1, "exactly one terminal delivery")

	text := envs[0].carriage.Msg.Text
	assert.Contains(t, text, "failed")
	assert.Contains(t, text, "compaction could not publish")
	assert.Contains(t, text, "archive_dir")
	assert.NotContains(t, text, firstResult)
	assert.NotContains(t, text, secondResult)
	assert.NotContains(t, text, rawErrCanary)
	assert.NotContains(t, text, "SHOULD-NOT-BE-DELIVERED")

	assert.Equal(t, beforeFailed+1, sessionTupleValue("262", "failed"))
	assert.Equal(t, beforeStopped, sessionTupleValue("262", "stopped"),
		"storage failure must not be counted as stopped")
	totals := obs.FilterMessage("session compaction totals").All()
	require.Len(t, totals, 1, "a failed execution still emits one terminal totals report")
	totalsFields := totals[0].ContextMap()
	assert.Equal(t, "storage_failure", totalsFields["terminal_reason"])
	assert.GreaterOrEqual(t, totalsFields["attempts"], int64(1))

	for _, entry := range obs.All() {
		assert.NotContains(t, entry.Message, firstResult, "log message for %q", entry.Message)
		assert.NotContains(t, entry.Message, secondResult, "log message for %q", entry.Message)
		assert.NotContains(t, entry.Message, rawErrCanary, "log message for %q", entry.Message)
		for _, value := range entry.ContextMap() {
			assert.NotContains(t, fmt.Sprint(value), firstResult, "log field in %q", entry.Message)
			assert.NotContains(t, fmt.Sprint(value), secondResult, "log field in %q", entry.Message)
			assert.NotContains(t, fmt.Sprint(value), rawErrCanary, "log field in %q", entry.Message)
		}
	}
}
