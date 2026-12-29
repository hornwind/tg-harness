package delegatetask

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

type leafCompactionProvider struct {
	tools   []llms.Tool
	repo    models.Repository
	mu      sync.Mutex
	results []string
	calls   int
}

func (p *leafCompactionProvider) GetRepository() models.Repository { return p.repo }

func (p *leafCompactionProvider) GetFilteredToolSchemas(excludeTools ...string) []llms.Tool {
	excluded := make(map[string]bool, len(excludeTools))
	for _, name := range excludeTools {
		excluded[name] = true
	}
	out := make([]llms.Tool, 0, len(p.tools))
	for _, tool := range p.tools {
		if tool.Function != nil && !excluded[tool.Function.Name] {
			out = append(out, tool)
		}
	}
	return out
}

func (p *leafCompactionProvider) ProcessToolCall(_ context.Context, _ llms.ToolCall) (interface{}, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	index := p.calls
	if index >= len(p.results) {
		index = len(p.results) - 1
	}
	p.calls++
	return p.results[index], nil
}

type leafCompactionCapture struct {
	mu   sync.Mutex
	body []string
}

func (c *leafCompactionCapture) add(body []byte) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.body = append(c.body, string(body))
}

func (c *leafCompactionCapture) all() []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]string(nil), c.body...)
}

func registerLeafCompactionBackend(t *testing.T, name string, contextLength int, maxTokens int, purpose models.ModelPurpose, handler http.HandlerFunc, extraOpts ...openai.Option) *leafCompactionCapture {
	t.Helper()
	capture := &leafCompactionCapture{}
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
	cfg := config.ModelConfig{
		Name:           name,
		Model:          name,
		URL:            server.URL,
		APIKey:         "test-key",
		Purpose:        purpose,
		ContextLength:  contextLength,
		MaxTokens:      maxTokens,
		RequestTimeout: "5s",
	}
	opts := []openai.Option{
		openai.WithModel(cfg.Model),
		openai.WithBaseURL(cfg.URL),
		openai.WithToken(cfg.APIKey),
	}
	opts = append(opts, extraOpts...)
	client, err := openai.New(opts...)
	require.NoError(t, err)
	registry := core.GetBackendRegistry()
	require.NoError(t, registry.RegisterBackend(name, cfg, true, purpose, client))
	t.Cleanup(func() { _ = registry.RemoveBackend(name) })
	return capture
}

func leafAgentToolCallResponse(index int) string {
	return fmt.Sprintf(`{
		"id": "chatcmpl-leaf-%d",
		"object": "chat.completion",
		"created": 1700000000,
		"model": "leaf-agent",
		"choices": [{
			"index": 0,
			"message": {
				"role": "assistant",
				"content": null,
				"tool_calls": [{
					"id": "leaf-call-%d",
					"type": "function",
					"function": {"name": "read_text_file", "arguments": "{}"}
				}]
			},
			"finish_reason": "tool_calls"
		}]
	}`, index, index)
}

const leafAgentFinalResponse = `{
	"id": "chatcmpl-leaf-final",
	"object": "chat.completion",
	"created": 1700000000,
	"model": "leaf-agent",
	"choices": [{
		"index": 0,
		"message": {"role": "assistant", "content": "leaf final answer"},
		"finish_reason": "stop"
	}]
}`

const leafSummaryResponse = `{
	"id": "chatcmpl-leaf-summary",
	"object": "chat.completion",
	"created": 1700000000,
	"model": "leaf-summary",
	"choices": [{
		"index": 0,
		"message": {"role": "assistant", "content": "LEAF-SUMMARY"},
		"finish_reason": "stop"
	}],
	"usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}
}`

func readAllFilesUnder(t *testing.T, root string) string {
	t.Helper()
	var sb strings.Builder
	entries, err := os.ReadDir(root)
	require.NoError(t, err)
	for _, entry := range entries {
		path := filepath.Join(root, entry.Name())
		if entry.IsDir() {
			sb.WriteString(readAllFilesUnder(t, path))
			continue
		}
		data, err := os.ReadFile(path)
		require.NoError(t, err)
		sb.Write(data)
	}
	return sb.String()
}

func TestDelegateTask_LeafCompactionUsesAdaptiveSession(t *testing.T) {
	runLeafCompactionScenario(t, 8585, false, "leaf-compact-agent", "leaf-compact-summary")
}

// TestDelegateTask_BothCompactionSwitchesEnabledCompactsLeaf verifies leaf
// compaction still activates independently when orchestrator compaction is
// also enabled.
func TestDelegateTask_BothCompactionSwitchesEnabledCompactsLeaf(t *testing.T) {
	runLeafCompactionScenario(t, 8595, true, "leaf-compact-agent-both", "leaf-compact-summary-both")
}

func configureLeafCompactionTest(t *testing.T, orchestratorEnabled bool, archiveDir string) {
	t.Helper()
	orch := config.DefaultOrchestratorConfig()
	orch.Compaction.Enabled = orchestratorEnabled
	orch.Compaction.LeafEnabled = true
	orch.Compaction.TriggerRatio = 0.2
	orch.Compaction.TargetRatio = 0.1
	orch.Compaction.ArchiveDir = archiveDir
	prev := config.GetConfig()
	config.SetConfig(&config.Config{
		CharacterName: "test-bot",
		Orchestrator:  orch,
		AgentPool:     config.DefaultAgentPoolConfig(),
		DelegateTask:  config.DefaultDelegateTaskConfig(),
		Worker:        config.DefaultWorkerConfig(),
		ChatWiki:      config.DefaultChatWikiConfig(),
	})
	t.Cleanup(func() { config.SetConfig(prev) })
}

func runLeafCompactionScenario(t *testing.T, chatID int64, orchestratorEnabled bool, agentBackendName, summaryBackendName string) {
	t.Helper()
	taskMarker := fmt.Sprintf("LEAF-TASK-PROTECTED-%s", strings.Repeat("t", 250))
	firstResult := fmt.Sprintf("FIRST-LEAF-RESULT-%s", strings.Repeat("a", 12000))
	secondResult := fmt.Sprintf("SECOND-LEAF-RESULT-%s", strings.Repeat("b", 12000))
	archiveDir := t.TempDir()

	agentResponses := []string{
		leafAgentToolCallResponse(1),
		leafAgentToolCallResponse(2),
		leafAgentFinalResponse,
	}
	var agentMu sync.Mutex
	agentCall := 0
	agentCapture := registerLeafCompactionBackend(t, agentBackendName, 20000, 0, models.ModelPurposeAgent, func(w http.ResponseWriter, _ *http.Request) {
		agentMu.Lock()
		idx := agentCall
		if idx >= len(agentResponses) {
			idx = len(agentResponses) - 1
		}
		agentCall++
		agentMu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, agentResponses[idx])
	})
	summaryCapture := registerLeafCompactionBackend(t, summaryBackendName, 100000, 1000, models.ModelPurposeSummarization, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, leafSummaryResponse)
	})

	configureLeafCompactionTest(t, orchestratorEnabled, archiveDir)

	provider := &leafCompactionProvider{
		tools:   []llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{Name: "read_text_file"}}},
		results: []string{firstResult, secondResult},
	}
	tool := NewDelegateTaskTool(provider)
	input := fmt.Sprintf(`{"prompt": %q}`, taskMarker)
	pool := agentpool.GetManager().Pool()
	require.NotNil(t, pool)
	beforeSubmitted := pool.Stats().SubmittedTasks
	out, err := tool.Call(contextWithChatID(chatID), input)
	require.NoError(t, err)
	assert.Equal(t, "leaf final answer", out)
	assert.Equal(t, uint64(1), pool.Stats().SubmittedTasks-beforeSubmitted,
		"nested summary cleanup must run inline on the active worker without a second submission")

	// Exactly one summary call routed through the configured summarizer.
	summaryRequests := summaryCapture.all()
	require.Len(t, summaryRequests, 1)
	assert.Contains(t, summaryRequests[0], firstResult)
	assert.NotContains(t, summaryRequests[0], secondResult)
	assert.NotContains(t, summaryRequests[0], taskMarker)

	// Three working requests: initial, after round one (no eligible compacted
	// material yet), and after round two (round one archived and summarized).
	workingRequests := agentCapture.all()
	require.Len(t, workingRequests, 3)
	var firstRequestBody, finalRequestBody struct {
		Messages []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
		Tools []json.RawMessage `json:"tools"`
	}
	require.NoError(t, json.Unmarshal([]byte(workingRequests[0]), &firstRequestBody))
	require.NoError(t, json.Unmarshal([]byte(workingRequests[2]), &finalRequestBody))
	assert.NotEmpty(t, firstRequestBody.Tools, "working requests carry effective tool declarations")

	prefixLen := len(firstRequestBody.Messages)
	require.GreaterOrEqual(t, len(finalRequestBody.Messages), prefixLen+2)
	for i := range prefixLen {
		assert.Equal(t, firstRequestBody.Messages[i].Role, finalRequestBody.Messages[i].Role, "prefix role %d", i)
		assert.Equal(t, firstRequestBody.Messages[i].Content, finalRequestBody.Messages[i].Content, "prefix content %d", i)
	}
	assert.Equal(t, taskMarker, firstRequestBody.Messages[prefixLen-1].Content)

	var finalText strings.Builder
	for _, message := range finalRequestBody.Messages {
		finalText.WriteString(message.Content)
		finalText.WriteString("\n")
	}
	assert.Contains(t, finalText.String(), "LEAF-SUMMARY")
	assert.Contains(t, finalText.String(), secondResult)
	assert.NotContains(t, finalText.String(), firstResult)

	archiveText := readAllFilesUnder(t, archiveDir)
	assert.Contains(t, archiveText, firstResult)
	assert.NotContains(t, archiveText, secondResult)
	assert.NotContains(t, archiveText, taskMarker)
}

func TestDelegateTask_ForkLeafCompactionPreservesProtectedPrefix(t *testing.T) {
	const (
		taskMarker         = "FORK-LEAF-TASK-MARKER"
		pinnedMarker       = "FORK-LEAF-PINNED-MARKER"
		inheritedUser      = "FORK-LEAF-INHERITED-USER"
		inheritedReply     = "FORK-LEAF-INHERITED-ASSISTANT"
		inheritedSummary   = "FORK-LEAF-INHERITED-SUMMARY"
		workingSummary     = "FORK-LEAF-WORKING-SUMMARY"
		finalAnswer        = "leaf final answer"
		firstResultPrefix  = "FORK-LEAF-FIRST-RESULT"
		secondResultPrefix = "FORK-LEAF-SECOND-RESULT"
	)
	taskPrompt := fmt.Sprintf("%s-%s", taskMarker, strings.Repeat("t", 250))
	inheritedUserText := fmt.Sprintf("%s-%s", inheritedUser, strings.Repeat("u", 5000))
	inheritedReplyText := fmt.Sprintf("%s-%s", inheritedReply, strings.Repeat("a", 5000))
	firstResult := fmt.Sprintf("%s-%s", firstResultPrefix, strings.Repeat("x", 12000))
	secondResult := fmt.Sprintf("%s-%s", secondResultPrefix, strings.Repeat("y", 12000))
	archiveDir := t.TempDir()

	setupForkConfig(t)
	seedForkSkills(t, map[string]string{})
	cfg := config.GetConfig()
	orch := config.DefaultOrchestratorConfig()
	orch.Compaction = config.CompactionConfig{
		Enabled:      false,
		LeafEnabled:  true,
		TriggerRatio: 0.2,
		TargetRatio:  0.1,
		ArchiveDir:   archiveDir,
	}
	cfg.Orchestrator = orch
	cfg.AgentPool = config.DefaultAgentPoolConfig()
	cfg.DelegateTask = config.DefaultDelegateTaskConfig()
	cfg.Worker = config.DefaultWorkerConfig()
	cfg.ChatWiki = config.DefaultChatWikiConfig()

	agentResponses := []string{
		leafAgentToolCallResponse(1),
		leafAgentToolCallResponse(2),
		leafAgentFinalResponse,
	}
	var agentMu sync.Mutex
	agentCall := 0
	const parentName = "fork-leaf-parent"
	agentCapture := registerLeafCompactionBackend(t, parentName, 20000, 18500, models.ModelPurposeChat, func(w http.ResponseWriter, _ *http.Request) {
		agentMu.Lock()
		idx := agentCall
		if idx >= len(agentResponses) {
			idx = len(agentResponses) - 1
		}
		agentCall++
		agentMu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, agentResponses[idx])
	})
	parent, err := core.GetBackendRegistry().GetBackend(parentName)
	require.NoError(t, err)

	var summaryMu sync.Mutex
	summaryCall := 0
	summaryResponses := []string{
		leafSummaryResponseFor(inheritedSummary),
		leafSummaryResponseFor(workingSummary),
	}
	summaryCapture := registerLeafCompactionBackend(t, "fork-leaf-summary", 100000, 1000, models.ModelPurposeSummarization, func(w http.ResponseWriter, _ *http.Request) {
		summaryMu.Lock()
		idx := summaryCall
		if idx >= len(summaryResponses) {
			idx = len(summaryResponses) - 1
		}
		summaryCall++
		summaryMu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, summaryResponses[idx])
	})

	bkt := newForkBucket()
	require.NoError(t, bkt.Set(ctxbuild.KeyPinnedMemory, []byte(pinnedMarker)))
	require.NoError(t, bkt.StoreAndSwitchContext("", []*models.Message{
		{Role: "user", Text: inheritedUserText},
		{Role: "assistant", Text: inheritedReplyText},
	}))
	provider := &leafCompactionProvider{
		repo:    &mockRepo{bucket: bkt},
		tools:   []llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{Name: "read_text_file"}}},
		results: []string{firstResult, secondResult},
	}
	tool := NewDelegateTaskTool(provider)
	beforeStoreCalls := bkt.storeCalls
	beforeSetCalls := bkt.setCalls
	beforeSwitchCalls := bkt.switchCalls
	beforeShrinkCalls := bkt.shrinkCalls
	input := fmt.Sprintf(`{"prompt": %q, "fork_context": true}`, taskPrompt)
	pool := agentpool.GetManager().Pool()
	require.NotNil(t, pool)
	beforeSubmitted := pool.Stats().SubmittedTasks
	obs := captureLeafLogs(t)
	out, err := tool.Call(core.WithToolBackend(contextWithChatID(8690), parent, parent.GetScaledParameters(0)), input)
	require.NoError(t, err)
	assert.Equal(t, finalAnswer, out)
	assert.Equal(t, uint64(1), pool.Stats().SubmittedTasks-beforeSubmitted,
		"nested fork summary cleanup must run inline on the active worker")
	reserveCorrections := obs.FilterMessage("automatic generation reserve corrected").All()
	require.Len(t, reserveCorrections, 1)
	fields := reserveCorrections[0].ContextMap()
	assert.Equal(t, parentName, fields["backend"])
	assert.EqualValues(t, 20000, fields["capacity"])
	assert.EqualValues(t, 18500, fields["original_reserve"])

	summaryRequests := summaryCapture.all()
	require.Len(t, summaryRequests, 2, "inherited region and working region each summarize once")
	assert.Contains(t, summaryRequests[0], inheritedUser)
	assert.Contains(t, summaryRequests[0], inheritedReply)
	assert.NotContains(t, summaryRequests[0], pinnedMarker)
	assert.NotContains(t, summaryRequests[0], taskMarker)
	assert.Contains(t, summaryRequests[1], firstResultPrefix)
	assert.NotContains(t, summaryRequests[1], secondResultPrefix)
	assert.NotContains(t, summaryRequests[1], pinnedMarker)
	assert.NotContains(t, summaryRequests[1], taskMarker)
	assert.NotContains(t, summaryRequests[1], inheritedUser)

	transcriptFiles := leafFilesWithSuffix(t, archiveDir, ".md")
	require.Len(t, transcriptFiles, 2, "inherited and working regions publish separate archive transcripts")
	inheritedArchivePath := ""
	workingArchivePath := ""
	for _, path := range transcriptFiles {
		data, readErr := os.ReadFile(path)
		require.NoError(t, readErr)
		text := string(data)
		switch {
		case strings.Contains(text, inheritedUser):
			require.Empty(t, inheritedArchivePath, "multiple inherited transcripts")
			inheritedArchivePath = path
			assert.Contains(t, text, inheritedReply)
			assert.NotContains(t, text, firstResultPrefix)
			assert.NotContains(t, text, pinnedMarker)
			assert.NotContains(t, text, taskMarker)
			assert.NotContains(t, text, "FORK-TEST-SYSTEM-PROMPT")
		case strings.Contains(text, firstResultPrefix):
			require.Empty(t, workingArchivePath, "multiple working transcripts")
			workingArchivePath = path
			assert.NotContains(t, text, inheritedUser)
			assert.NotContains(t, text, inheritedReply)
			assert.NotContains(t, text, secondResultPrefix)
			assert.NotContains(t, text, pinnedMarker)
			assert.NotContains(t, text, taskMarker)
			assert.NotContains(t, text, "FORK-TEST-SYSTEM-PROMPT")
		default:
			t.Fatalf("archive %s does not match a known region", path)
		}
	}
	require.NotEmpty(t, inheritedArchivePath)
	require.NotEmpty(t, workingArchivePath)

	workingRequests := agentCapture.all()
	require.Len(t, workingRequests, 3)
	var firstRequestBody, finalRequestBody struct {
		Messages []leafWireMessage `json:"messages"`
	}
	require.NoError(t, json.Unmarshal([]byte(workingRequests[0]), &firstRequestBody))
	require.NoError(t, json.Unmarshal([]byte(workingRequests[2]), &finalRequestBody))
	firstText := jsonMessagesText(firstRequestBody.Messages)
	finalText := jsonMessagesText(finalRequestBody.Messages)
	assert.Contains(t, firstText, inheritedSummary)
	assert.NotContains(t, firstText, inheritedUser)
	assert.Contains(t, firstText, pinnedMarker)
	assert.Contains(t, firstText, "FORK-TEST-SYSTEM-PROMPT")
	assert.Contains(t, finalText, "FORK-TEST-SYSTEM-PROMPT")
	assert.Contains(t, finalText, pinnedMarker)
	assert.Contains(t, finalText, taskPrompt)
	assert.Contains(t, finalText, inheritedSummary)
	assert.Contains(t, finalText, workingSummary)
	assert.Contains(t, finalText, secondResultPrefix)
	assert.NotContains(t, finalText, firstResultPrefix)
	assert.NotContains(t, finalText, inheritedUser)
	assert.NotContains(t, finalText, inheritedReply)

	workingSummaryIndex := -1
	for i, message := range finalRequestBody.Messages {
		if strings.Contains(message.Content, workingSummary) {
			require.Equal(t, -1, workingSummaryIndex, "working summary must appear in exactly one message")
			workingSummaryIndex = i
		}
	}
	require.NotEqual(t, -1, workingSummaryIndex)
	summaryMessage := finalRequestBody.Messages[workingSummaryIndex]
	assert.Equal(t, "user", summaryMessage.Role)
	assert.Equal(t, 1, strings.Count(summaryMessage.Content, workingArchivePath))
	require.Less(t, workingSummaryIndex+2, len(finalRequestBody.Messages))
	tailCallMessage := finalRequestBody.Messages[workingSummaryIndex+1]
	assert.Equal(t, "assistant", tailCallMessage.Role)
	require.Len(t, tailCallMessage.ToolCalls, 1, "the retained tail starts with the second tool-call request")
	tailToolMessage := finalRequestBody.Messages[workingSummaryIndex+2]
	assert.Equal(t, "tool", tailToolMessage.Role)
	assert.Equal(t, tailCallMessage.ToolCalls[0].ID, tailToolMessage.ToolCallID)
	assert.Contains(t, tailToolMessage.Content, secondResultPrefix)

	prefixLen := len(firstRequestBody.Messages)
	require.GreaterOrEqual(t, len(finalRequestBody.Messages), prefixLen+2)
	for i := range prefixLen {
		assert.Equal(t, firstRequestBody.Messages[i].Role, finalRequestBody.Messages[i].Role, "fork prefix role %d", i)
		assert.Equal(t, firstRequestBody.Messages[i].Content, finalRequestBody.Messages[i].Content, "fork prefix content %d", i)
	}

	archiveText := readAllFilesUnder(t, archiveDir)
	assert.Contains(t, archiveText, inheritedUser)
	assert.Contains(t, archiveText, inheritedReply)
	assert.Contains(t, archiveText, firstResultPrefix)
	assert.NotContains(t, archiveText, secondResultPrefix)
	assert.NotContains(t, archiveText, pinnedMarker)
	assert.NotContains(t, archiveText, taskMarker)
	assert.Equal(t, beforeStoreCalls, bkt.storeCalls)
	assert.Equal(t, beforeSetCalls, bkt.setCalls)
	assert.Equal(t, beforeSwitchCalls, bkt.switchCalls)
	assert.Equal(t, beforeShrinkCalls, bkt.shrinkCalls)
}

func leafFilesWithSuffix(t *testing.T, root, suffix string) []string {
	t.Helper()
	var files []string
	var walk func(string)
	walk = func(dir string) {
		entries, err := os.ReadDir(dir)
		require.NoError(t, err)
		for _, entry := range entries {
			path := filepath.Join(dir, entry.Name())
			if entry.IsDir() {
				walk(path)
				continue
			}
			if strings.HasSuffix(entry.Name(), suffix) {
				files = append(files, path)
			}
		}
	}
	walk(root)
	slices.Sort(files)
	return files
}

func leafSummaryResponseFor(content string) string {
	return fmt.Sprintf(`{
		"id": "chatcmpl-leaf-summary",
		"object": "chat.completion",
		"created": 1700000000,
		"model": "leaf-summary",
		"choices": [{
			"index": 0,
			"message": {"role": "assistant", "content": %q},
			"finish_reason": "stop"
		}],
		"usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}
	}`, content)
}

type leafWireMessage struct {
	Role       string             `json:"role"`
	Content    string             `json:"content"`
	ToolCallID string             `json:"tool_call_id"`
	ToolCalls  []leafWireToolCall `json:"tool_calls"`
}

type leafWireToolCall struct {
	ID   string `json:"id"`
	Type string `json:"type"`
}

func jsonMessagesText(messages []leafWireMessage) string {
	var sb strings.Builder
	for _, message := range messages {
		sb.WriteString(message.Content)
		sb.WriteString("\n")
	}
	return sb.String()
}

func TestDelegateTask_LeafFailureScrubsCanaryAndEmitsTotals(t *testing.T) {
	const secretCanary = "LEAF-SECRET-CANARY-3a4f"
	const payloadCanary = "LEAF-PAYLOAD-CANARY-8b17"
	taskMarker := fmt.Sprintf("LEAF-CANARY-TASK-%s-%s", secretCanary, strings.Repeat("t", 250))
	firstResult := fmt.Sprintf("FIRST-LEAF-%s-%s", payloadCanary, strings.Repeat("a", 12000))
	secondResult := fmt.Sprintf("SECOND-LEAF-%s", strings.Repeat("b", 12000))
	archiveDir := t.TempDir()
	configureLeafCompactionTest(t, false, archiveDir)

	var agentMu sync.Mutex
	agentCall := 0
	registerLeafCompactionBackend(t, "leaf-canary-agent", 20000, 0, models.ModelPurposeAgent, func(w http.ResponseWriter, _ *http.Request) {
		agentMu.Lock()
		idx := agentCall
		agentCall++
		agentMu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		switch idx {
		case 0:
			_, _ = fmt.Fprint(w, leafAgentToolCallResponse(1))
		case 1:
			_, _ = fmt.Fprint(w, leafAgentToolCallResponse(2))
		default:
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = fmt.Fprintf(w, `{"error":{"message":"provider returned secret %s and payload %s"}}`, secretCanary, payloadCanary)
		}
	})
	summaryCapture := registerLeafCompactionBackend(t, "leaf-canary-summary", 100000, 1000, models.ModelPurposeSummarization, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, leafSummaryResponse)
	})

	logs := captureLeafLogs(t)
	provider := &leafCompactionProvider{
		tools:   []llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{Name: "read_text_file"}}},
		results: []string{firstResult, secondResult},
	}
	tool := NewDelegateTaskTool(provider)
	_, err := tool.Call(contextWithChatID(8588), fmt.Sprintf(`{"prompt": %q}`, taskMarker))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "subagent execution failed")
	assert.Contains(t, err.Error(), "model backend returned an error")
	assert.NotContains(t, err.Error(), secretCanary)
	assert.NotContains(t, err.Error(), payloadCanary)
	assert.NotContains(t, err.Error(), "provider returned secret")

	foundCauseCanary := false
	for cause := err; cause != nil; cause = errors.Unwrap(cause) {
		if strings.Contains(cause.Error(), secretCanary) && strings.Contains(cause.Error(), payloadCanary) {
			foundCauseCanary = true
		}
	}
	assert.True(t, foundCauseCanary, "the wrapped provider error must preserve its typed cause")

	for _, entry := range logs.All() {
		assert.NotContains(t, entry.Message, secretCanary)
		assert.NotContains(t, entry.Message, payloadCanary)
		for _, field := range entry.Context {
			value := fmt.Sprintf("%v", field.Interface)
			assert.NotContains(t, value, secretCanary)
			assert.NotContains(t, value, payloadCanary)
		}
	}
	require.Len(t, summaryCapture.all(), 1)
	totals := logs.FilterMessage("session compaction totals").All()
	require.Len(t, totals, 1, "one final totals report must follow compaction activity even on failure")
	fields := totals[0].ContextMap()
	assert.Equal(t, int64(1), fields["attempts"])
	assert.Equal(t, int64(1), fields["effective_attempts"])
	assert.Equal(t, int64(1), fields["summary_calls"])
	assert.Equal(t, int64(0), fields["fallback_attempts"])
	assert.Equal(t, int64(12), fields["summary_prompt_tokens"])
	assert.Equal(t, int64(3), fields["summary_completion_tokens"])
	assert.Equal(t, int64(15), fields["summary_total_tokens"])
	assert.Equal(t, "complete", fields["summary_prompt_status"])
	assert.Equal(t, "complete", fields["summary_completion_status"])
	assert.Equal(t, "complete", fields["summary_total_status"])
	assert.Equal(t, "committed", fields["last_outcome"])
}

func TestDelegateTask_LeafSwitchIndependentOfOrchestratorSwitch(t *testing.T) {
	t.Run("orchestrator enabled leaf disabled does not compact leaf", func(t *testing.T) {
		archiveDir := t.TempDir()
		summaryCapture := registerLeafCompactionBackend(t, "leaf-disabled-summary", 100000, 1000, models.ModelPurposeSummarization, func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprint(w, leafSummaryResponse)
		})
		registerLeafCompactionBackend(t, "leaf-disabled-agent", 20000, 0, models.ModelPurposeAgent, func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprint(w, leafAgentFinalResponse)
		})
		orch := config.DefaultOrchestratorConfig()
		orch.Compaction.Enabled = true
		orch.Compaction.LeafEnabled = false
		orch.Compaction.ArchiveDir = archiveDir
		prev := config.GetConfig()
		config.SetConfig(&config.Config{
			CharacterName: "test-bot",
			Orchestrator:  orch,
			AgentPool:     config.DefaultAgentPoolConfig(),
			DelegateTask:  config.DefaultDelegateTaskConfig(),
			Worker:        config.DefaultWorkerConfig(),
			ChatWiki:      config.DefaultChatWikiConfig(),
		})
		t.Cleanup(func() { config.SetConfig(prev) })

		tool := NewDelegateTaskTool(&leafCompactionProvider{
			tools:   []llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{Name: "read_text_file"}}},
			results: []string{"unused"},
		})
		out, err := tool.Call(contextWithChatID(8586), `{"prompt": "disabled leaf"}`)
		require.NoError(t, err)
		assert.Equal(t, "leaf final answer", out)
		assert.Empty(t, summaryCapture.all())
		entries, err := os.ReadDir(archiveDir)
		require.NoError(t, err)
		assert.Empty(t, entries)
	})
}

func TestDelegateTask_ExecutionErrorPreservesSentinel(t *testing.T) {
	registerLeafCompactionBackend(t, "leaf-error-agent", 20000, 0, models.ModelPurposeAgent, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = fmt.Fprint(w, `{"error":{"message":"provider failed"}}`)
	})
	prev := config.GetConfig()
	config.SetConfig(&config.Config{
		CharacterName: "test-bot",
		Orchestrator:  config.DefaultOrchestratorConfig(),
		AgentPool:     config.DefaultAgentPoolConfig(),
		DelegateTask:  config.DefaultDelegateTaskConfig(),
		Worker:        config.DefaultWorkerConfig(),
		ChatWiki:      config.DefaultChatWikiConfig(),
	})
	t.Cleanup(func() { config.SetConfig(prev) })

	tool := NewDelegateTaskTool(&leafCompactionProvider{
		tools:   []llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{Name: "read_text_file"}}},
		results: []string{"unused"},
	})
	_, err := tool.Call(contextWithChatID(8587), `{"prompt": "fail"}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "subagent execution failed")
	assert.NotContains(t, err.Error(), "subagent submission failed")
}

type deadlineProviderDoer struct{}

func (deadlineProviderDoer) Do(*http.Request) (*http.Response, error) {
	return nil, fmt.Errorf("provider HTTP client timeout: %w", context.DeadlineExceeded)
}

func setupLeafCallConfig(t *testing.T) {
	t.Helper()
	prev := config.GetConfig()
	config.SetConfig(&config.Config{
		CharacterName: "test-bot",
		Orchestrator:  config.DefaultOrchestratorConfig(),
		AgentPool:     config.DefaultAgentPoolConfig(),
		DelegateTask:  config.DefaultDelegateTaskConfig(),
		Worker:        config.DefaultWorkerConfig(),
		ChatWiki:      config.DefaultChatWikiConfig(),
	})
	t.Cleanup(func() { config.SetConfig(prev) })
}

func newLeafStopTestTool() *delegateTaskTool {
	return NewDelegateTaskTool(&leafCompactionProvider{
		tools:   []llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{Name: "read_text_file"}}},
		results: []string{"unused"},
	})
}

func TestDelegateTask_CallerCancellationStopsLeaf(t *testing.T) {
	registerLeafCompactionBackend(t, "leaf-stop-agent", 20000, 0, models.ModelPurposeAgent, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, leafAgentFinalResponse)
	})
	setupLeafCallConfig(t)
	tool := newLeafStopTestTool()

	cases := []struct {
		name    string
		makeCtx func() (context.Context, context.CancelFunc)
		want    error
	}{
		{
			name: "canceled caller context",
			makeCtx: func() (context.Context, context.CancelFunc) {
				ctx, cancel := context.WithCancel(contextWithChatID(8601))
				cancel()
				return ctx, func() {}
			},
			want: context.Canceled,
		},
		{
			name: "expired caller deadline",
			makeCtx: func() (context.Context, context.CancelFunc) {
				return context.WithDeadline(contextWithChatID(8602), time.Now().Add(-time.Second))
			},
			want: context.DeadlineExceeded,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := tc.makeCtx()
			defer cancel()
			out, err := tool.Call(ctx, `{"prompt":"stop"}`)
			require.Error(t, err)
			assert.Empty(t, out)
			assert.Contains(t, err.Error(), "subagent stopped")
			assert.NotContains(t, err.Error(), "subagent submission failed")
			assert.ErrorIs(t, err, tc.want)
		})
	}
}

func TestDelegateTask_ProviderDeadlineIsExecutionFailureNotStop(t *testing.T) {
	registerLeafCompactionBackend(t, "leaf-timeout-agent", 20000, 0, models.ModelPurposeAgent,
		func(http.ResponseWriter, *http.Request) {},
		openai.WithHTTPClient(deadlineProviderDoer{}))
	setupLeafCallConfig(t)
	tool := newLeafStopTestTool()

	out, err := tool.Call(contextWithChatID(8603), `{"prompt":"timeout"}`)
	require.Error(t, err)
	assert.Empty(t, out)
	assert.Contains(t, err.Error(), "subagent execution failed")
	assert.NotContains(t, err.Error(), "subagent stopped")
	assert.NotContains(t, err.Error(), "subagent submission failed")
	assert.ErrorIs(t, err, context.DeadlineExceeded,
		"provider timeout error still wraps the deadline cause")
}

func TestLeafStoppedClassification(t *testing.T) {
	canceled, cancel := context.WithCancel(t.Context())
	cancel()
	cases := []struct {
		name string
		ctx  context.Context
		err  error
		want bool
	}{
		{
			name: "provider deadline with live context",
			ctx:  t.Context(),
			err:  fmt.Errorf("provider timeout: %w", context.DeadlineExceeded),
			want: false,
		},
		{
			name: "infrastructure failure with live context",
			ctx:  t.Context(),
			err:  fmt.Errorf("pool full"),
			want: false,
		},
		{
			name: "stop sentinel with live context",
			ctx:  t.Context(),
			err:  fmt.Errorf("wrapped: %w", lightweight.ErrContextCancelled),
			want: true,
		},
		{
			name: "caller cancellation with provider error",
			ctx:  canceled,
			err:  fmt.Errorf("provider error"),
			want: true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, leafStopped(tc.ctx, tc.err))
		})
	}
}
