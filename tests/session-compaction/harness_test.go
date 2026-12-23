package sessioncompaction

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/sessionrewrite"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

type scriptedStep struct {
	content      string
	reasoning    string
	toolCalls    []llms.ToolCall
	prepareTools func(messages []llms.MessageContent) []llms.ToolCall
	usage        map[string]any
	err          error
	onCall       func(ctx context.Context, call int) error
}

type modelCallRecord struct {
	messages []llms.MessageContent
	options  llms.CallOptions
}

type scriptedModel struct {
	mu       sync.Mutex
	steps    []scriptedStep
	calls    int
	requests []modelCallRecord
}

func (m *scriptedModel) GenerateContent(ctx context.Context, messages []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	m.mu.Lock()
	index := m.calls
	m.calls++
	step := scriptedStep{}
	hasStep := index < len(m.steps)
	if hasStep {
		step = m.steps[index]
	}
	var holder llms.CallOptions
	for _, opt := range options {
		if opt != nil {
			opt(&holder)
		}
	}
	record := modelCallRecord{
		messages: cloneMessages(messages),
		options:  holder,
	}
	record.options.Tools = slices.Clone(holder.Tools)
	m.requests = append(m.requests, record)
	m.mu.Unlock()

	if !hasStep {
		return nil, fmt.Errorf("unexpected working model call %d", index+1)
	}
	if step.onCall != nil {
		if err := step.onCall(ctx, index); err != nil {
			return nil, err
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if step.err != nil {
		return nil, step.err
	}
	toolCalls := step.toolCalls
	if step.prepareTools != nil {
		toolCalls = step.prepareTools(messages)
	}
	choice := &llms.ContentChoice{
		Content:          step.content,
		ReasoningContent: step.reasoning,
		ToolCalls:        cloneToolCalls(toolCalls),
	}
	if step.usage != nil {
		choice.GenerationInfo = map[string]any{}
		for key, value := range step.usage {
			choice.GenerationInfo[key] = value
		}
	}
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{choice}}, nil
}

func (m *scriptedModel) Call(context.Context, string, ...llms.CallOption) (string, error) {
	return "", errors.New("scalar model call is not expected")
}

func (m *scriptedModel) callsMade() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls
}

func (m *scriptedModel) requestSnapshot() []modelCallRecord {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]modelCallRecord, len(m.requests))
	for i, record := range m.requests {
		out[i] = modelCallRecord{
			messages: cloneMessages(record.messages),
			options:  record.options,
		}
		out[i].options.Tools = slices.Clone(record.options.Tools)
	}
	return out
}

type wireMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type capturedOpenAIRequest struct {
	Raw      string
	Model    string
	Tools    []json.RawMessage
	Messages []wireMessage
}

func (r capturedOpenAIRequest) messageTexts() []string {
	out := make([]string, 0, len(r.Messages))
	for _, message := range r.Messages {
		out = append(out, wireContentText(message.Content))
	}
	return out
}

func (r capturedOpenAIRequest) allText() string {
	return strings.Join(r.messageTexts(), "\n")
}

func wireContentText(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}
	var text string
	if err := json.Unmarshal(raw, &text); err == nil {
		return text
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(raw, &parts); err == nil {
		var sb strings.Builder
		for _, part := range parts {
			sb.WriteString(part.Text)
		}
		return sb.String()
	}
	return string(raw)
}

type wireUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

type summaryStep struct {
	status  int
	content string
	usage   *wireUsage
	onCall  func(ctx context.Context, request capturedOpenAIRequest) error
}

type summaryDoer struct {
	mu       sync.Mutex
	steps    []summaryStep
	calls    int
	requests []capturedOpenAIRequest
}

func (d *summaryDoer) Do(req *http.Request) (*http.Response, error) {
	body, err := io.ReadAll(req.Body)
	if err != nil {
		return nil, err
	}
	captured := parseCapturedRequest(string(body))

	d.mu.Lock()
	index := d.calls
	d.calls++
	step := summaryStep{}
	hasStep := index < len(d.steps)
	if hasStep {
		step = d.steps[index]
	}
	d.requests = append(d.requests, captured)
	d.mu.Unlock()

	if !hasStep {
		return nil, fmt.Errorf("unexpected summary model request %d", index+1)
	}
	if step.onCall != nil {
		if err := step.onCall(req.Context(), captured); err != nil {
			return nil, err
		}
	}
	if err := req.Context().Err(); err != nil {
		return nil, err
	}

	status := step.status
	if status == 0 {
		status = http.StatusOK
	}
	header := http.Header{}
	header.Set("Content-Type", "application/json")
	if status != http.StatusOK {
		payload, err := json.Marshal(map[string]any{
			"error": map[string]any{"message": "scripted offline backend failure"},
		})
		if err != nil {
			return nil, err
		}
		return &http.Response{
			StatusCode: status,
			Status:     http.StatusText(status),
			Header:     header,
			Body:       io.NopCloser(bytes.NewReader(payload)),
			Request:    req,
		}, nil
	}

	message := map[string]any{
		"role":    "assistant",
		"content": step.content,
	}
	response := map[string]any{
		"id":      "chatcmpl-offline",
		"object":  "chat.completion",
		"created": 1700000000,
		"model":   captured.Model,
		"choices": []map[string]any{{
			"index":         0,
			"message":       message,
			"finish_reason": "stop",
		}},
	}
	if step.usage != nil {
		response["usage"] = map[string]any{
			"prompt_tokens":     step.usage.PromptTokens,
			"completion_tokens": step.usage.CompletionTokens,
			"total_tokens":      step.usage.TotalTokens,
		}
	}
	payload, err := json.Marshal(response)
	if err != nil {
		return nil, err
	}
	return &http.Response{
		StatusCode: http.StatusOK,
		Status:     http.StatusText(http.StatusOK),
		Header:     header,
		Body:       io.NopCloser(bytes.NewReader(payload)),
		Request:    req,
	}, nil
}

func parseCapturedRequest(raw string) capturedOpenAIRequest {
	var decoded struct {
		Model    string            `json:"model"`
		Messages []wireMessage     `json:"messages"`
		Tools    []json.RawMessage `json:"tools"`
	}
	_ = json.Unmarshal([]byte(raw), &decoded)
	return capturedOpenAIRequest{
		Raw:      raw,
		Model:    decoded.Model,
		Tools:    decoded.Tools,
		Messages: decoded.Messages,
	}
}

func (d *summaryDoer) requestSnapshot() []capturedOpenAIRequest {
	d.mu.Lock()
	defer d.mu.Unlock()
	return slices.Clone(d.requests)
}

func (d *summaryDoer) callsMade() int {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.calls
}

type toolEffect struct {
	ID   string
	Name string
	Args string
}

type recordingExecutor struct {
	mu      sync.Mutex
	handler func(ctx context.Context, call llms.ToolCall) (any, error)
	effects []toolEffect
}

func (e *recordingExecutor) ProcessToolCall(ctx context.Context, call llms.ToolCall) (any, error) {
	name := ""
	args := ""
	if call.FunctionCall != nil {
		name = call.FunctionCall.Name
		args = call.FunctionCall.Arguments
	}
	e.mu.Lock()
	e.effects = append(e.effects, toolEffect{ID: call.ID, Name: name, Args: args})
	handler := e.handler
	e.mu.Unlock()
	if handler == nil {
		return "", nil
	}
	return handler(ctx, call)
}

func (e *recordingExecutor) effectsSnapshot() []toolEffect {
	e.mu.Lock()
	defer e.mu.Unlock()
	return slices.Clone(e.effects)
}

func observedLogger() (*logging.Logger, *observer.ObservedLogs) {
	core, logs := observer.New(zapcore.DebugLevel)
	return &logging.Logger{SugaredLogger: zap.New(core).Sugar()}, logs
}

func newPool(t *testing.T, workers int) *agentpool.AgentPool {
	t.Helper()
	pool := agentpool.New(
		agentpool.WithMaxWorkers(workers),
		agentpool.WithQueueSize(64),
		agentpool.WithTaskTimeout(15*time.Second),
	)
	t.Cleanup(pool.StopAndWait)
	return pool
}

func registerOfflineBackend(
	t *testing.T,
	registry *core.BackendRegistry,
	name string,
	purpose models.ModelPurpose,
	contextLength int,
	maxTokens int,
	available bool,
	doer *summaryDoer,
) *core.Backend {
	t.Helper()
	client, err := openai.New(
		openai.WithModel(fmt.Sprintf("%s-model", name)),
		openai.WithBaseURL("http://offline.invalid/v1"),
		openai.WithToken("offline-placeholder"),
		openai.WithHTTPClient(doer),
	)
	require.NoError(t, err)
	modelCfg := config.ModelConfig{
		Name:           name,
		Model:          fmt.Sprintf("%s-model", name),
		URL:            "http://offline.invalid/v1",
		APIKey:         "offline-placeholder",
		Purpose:        purpose,
		ContextLength:  contextLength,
		MaxTokens:      maxTokens,
		RequestTimeout: "5s",
	}
	require.NoError(t, registry.RegisterBackend(name, modelCfg, available, purpose, client))
	backend, err := registry.GetBackend(name)
	require.NoError(t, err)
	return backend
}

type sessionFixtureParams struct {
	t               *testing.T
	registry        *core.BackendRegistry
	pool            *agentpool.AgentPool
	working         *core.Backend
	workingName     string
	contextTokens   int
	maxTokensHint   int
	targetRatio     float64
	triggerRatio    float64
	generationResv  int
	archiveDir      string
	identity        string
	chatID          int64
	layout          sessioncompact.Layout
	tools           []llms.Tool
	replayReasoning bool
	cleanupPrompt   string
	logger          *logging.Logger
}

func newApplicationSession(t *testing.T, p sessionFixtureParams) *sessionrewrite.ApplicationSession {
	t.Helper()
	if p.targetRatio == 0 {
		p.targetRatio = 0.1
	}
	if p.triggerRatio == 0 {
		p.triggerRatio = 0.2
	}
	if p.archiveDir == "" {
		p.archiveDir = t.TempDir()
	}
	if p.identity == "" {
		p.identity = "offline-session"
	}
	if p.workingName == "" {
		p.workingName = "working"
	}
	if p.cleanupPrompt == "" {
		p.cleanupPrompt = "OFFLINE CLEANUP SYSTEM PROMPT"
	}
	appSession, err := sessionrewrite.NewSession(sessionrewrite.SessionParams{
		Compaction: config.CompactionConfig{
			Enabled:           true,
			LeafEnabled:       true,
			TriggerRatio:      p.triggerRatio,
			TargetRatio:       p.targetRatio,
			GenerationReserve: p.generationResv,
			ArchiveDir:        p.archiveDir,
			CleanupPrompt:     p.cleanupPrompt,
		},
		Registry:        p.registry,
		Pool:            p.pool,
		Running:         p.working,
		BackendName:     p.workingName,
		ContextTokens:   p.contextTokens,
		MaxTokensHint:   p.maxTokensHint,
		Tools:           p.tools,
		ReplayReasoning: p.replayReasoning,
		Layout:          p.layout,
		Identity:        p.identity,
		ChatID:          p.chatID,
		Logger:          p.logger,
		TaskTimeout:     5 * time.Second,
	})
	require.NoError(t, err)
	return appSession
}

func newWorkingAgent(
	t *testing.T,
	model llms.Model,
	executor lightweight.ToolExecutor,
	appSession *sessionrewrite.ApplicationSession,
	logger *logging.Logger,
) *lightweight.Agent {
	t.Helper()
	opts := []lightweight.Option{
		lightweight.WithMaxIterations(40),
		lightweight.WithSessionCompactor(appSession.Session),
	}
	if logger != nil {
		opts = append(opts, lightweight.WithLogger(logger))
	}
	return lightweight.New(model, executor, opts...)
}

func systemMessage(text string) llms.MessageContent {
	return llms.TextParts(llms.ChatMessageTypeSystem, text)
}

func humanMessage(text string) llms.MessageContent {
	return llms.TextParts(llms.ChatMessageTypeHuman, text)
}

func assistantMessage(text string) llms.MessageContent {
	return llms.TextParts(llms.ChatMessageTypeAI, text)
}

func toolCall(name, id, args string) llms.ToolCall {
	return llms.ToolCall{
		ID:           id,
		Type:         "function",
		FunctionCall: &llms.FunctionCall{Name: name, Arguments: args},
	}
}

func toolCallMessage(calls ...llms.ToolCall) llms.MessageContent {
	parts := make([]llms.ContentPart, 0, len(calls))
	for _, call := range calls {
		parts = append(parts, call)
	}
	return llms.MessageContent{Role: llms.ChatMessageTypeAI, Parts: parts}
}

func toolResponseMessage(id, name, content string) llms.MessageContent {
	return llms.MessageContent{
		Role: llms.ChatMessageTypeTool,
		Parts: []llms.ContentPart{llms.ToolCallResponse{
			ToolCallID: id,
			Name:       name,
			Content:    content,
		}},
	}
}

func fixedWidth(prefix string, size int) string {
	if len(prefix) > size {
		panic(fmt.Sprintf("prefix %q exceeds size %d", prefix, size))
	}
	return fmt.Sprintf("%s%s", prefix, strings.Repeat("x", size-len(prefix)))
}

func cloneMessages(messages []llms.MessageContent) []llms.MessageContent {
	cloned := make([]llms.MessageContent, len(messages))
	for i, message := range messages {
		cloned[i] = message
		cloned[i].Parts = make([]llms.ContentPart, len(message.Parts))
		for j, part := range message.Parts {
			switch typed := part.(type) {
			case llms.ToolCall:
				value := typed
				if typed.FunctionCall != nil {
					function := *typed.FunctionCall
					value.FunctionCall = &function
				}
				cloned[i].Parts[j] = value
			default:
				cloned[i].Parts[j] = part
			}
		}
	}
	return cloned
}

func cloneToolCalls(calls []llms.ToolCall) []llms.ToolCall {
	if len(calls) == 0 {
		return nil
	}
	out := make([]llms.ToolCall, len(calls))
	for i, call := range calls {
		out[i] = call
		if call.FunctionCall != nil {
			function := *call.FunctionCall
			out[i].FunctionCall = &function
		}
	}
	return out
}

func messageText(message llms.MessageContent) string {
	var sb strings.Builder
	for _, part := range message.Parts {
		switch typed := part.(type) {
		case llms.TextContent:
			sb.WriteString(typed.Text)
		case llms.ToolCallResponse:
			sb.WriteString(typed.Content)
		}
	}
	return sb.String()
}

func historyText(messages []llms.MessageContent) string {
	var sb strings.Builder
	for _, message := range messages {
		sb.WriteString(messageText(message))
		sb.WriteString("\n")
	}
	return sb.String()
}

func messagesEqual(a, b llms.MessageContent) bool {
	if a.Role != b.Role || a.ReasoningContent != b.ReasoningContent || len(a.Parts) != len(b.Parts) {
		return false
	}
	for i := range a.Parts {
		if !contentPartsEqual(a.Parts[i], b.Parts[i]) {
			return false
		}
	}
	return true
}

func contentPartsEqual(a, b llms.ContentPart) bool {
	switch left := a.(type) {
	case llms.TextContent:
		right, ok := b.(llms.TextContent)
		return ok && left.Text == right.Text
	case llms.ToolCall:
		right, ok := b.(llms.ToolCall)
		if !ok || left.ID != right.ID || left.Type != right.Type {
			return false
		}
		if (left.FunctionCall == nil) != (right.FunctionCall == nil) {
			return false
		}
		if left.FunctionCall == nil {
			return true
		}
		return left.FunctionCall.Name == right.FunctionCall.Name &&
			left.FunctionCall.Arguments == right.FunctionCall.Arguments
	case llms.ToolCallResponse:
		right, ok := b.(llms.ToolCallResponse)
		return ok && left.ToolCallID == right.ToolCallID &&
			left.Name == right.Name && left.Content == right.Content
	default:
		return reflect.DeepEqual(a, b)
	}
}

func archiveFiles(t *testing.T, root string) []string {
	t.Helper()
	entries, err := os.ReadDir(root)
	require.NoError(t, err)
	var files []string
	for _, entry := range entries {
		path := filepath.Join(root, entry.Name())
		if entry.IsDir() {
			files = append(files, archiveFiles(t, path)...)
			continue
		}
		files = append(files, path)
	}
	slices.Sort(files)
	return files
}

func archiveTranscriptFiles(t *testing.T, root string) []string {
	t.Helper()
	files := archiveFiles(t, root)
	var out []string
	for _, path := range files {
		if strings.HasSuffix(path, ".md") {
			out = append(out, path)
		}
	}
	return out
}

func fileText(t *testing.T, path string) string {
	t.Helper()
	data, err := os.ReadFile(path)
	require.NoError(t, err)
	return string(data)
}

func totalsEntries(logs *observer.ObservedLogs) []observer.LoggedEntry {
	return logs.FilterMessage("session compaction totals").All()
}

func requireSummaryBeforeTail(
	t *testing.T,
	messages []llms.MessageContent,
	archivePath string,
	summaryMarker string,
	nextMarker string,
) int {
	t.Helper()
	require.NotEmpty(t, archivePath)
	count := 0
	index := -1
	for i, message := range messages {
		if strings.Contains(historyText([]llms.MessageContent{message}), archivePath) {
			count++
			index = i
		}
	}
	require.Equal(t, 1, count, "archive reference %q must appear in exactly one message", archivePath)
	require.GreaterOrEqual(t, index, 0)
	assert.Equal(t, llms.ChatMessageTypeHuman, messages[index].Role,
		"summary and archive reference must be one historical user-role message")
	text := messageText(messages[index])
	if summaryMarker != "" {
		assert.Contains(t, text, summaryMarker)
	}
	if nextMarker != "" {
		require.Less(t, index+1, len(messages), "summary message must be followed by its retained tail")
		assert.Contains(t, historyText(messages[index+1:index+2]), nextMarker,
			"summary must be directly adjacent to the first retained tail message")
	}
	return index
}

func extractResultPathFromPreview(text string) string {
	for _, line := range strings.Split(text, "\n") {
		if _, after, ok := strings.Cut(line, "Full tool result file (absolute path): "); ok {
			return strings.TrimSpace(after)
		}
	}
	return ""
}

func requireNoTempFiles(t *testing.T, root string) {
	t.Helper()
	entries, err := os.ReadDir(root)
	if errors.Is(err, os.ErrNotExist) {
		return
	}
	require.NoError(t, err)
	for _, entry := range entries {
		path := filepath.Join(root, entry.Name())
		if entry.IsDir() {
			requireNoTempFiles(t, path)
			continue
		}
		assert.False(t, strings.HasPrefix(entry.Name(), "."), "leftover temporary file %s", path)
	}
}

func containsAny(text string, needles ...string) bool {
	for _, needle := range needles {
		if strings.Contains(text, needle) {
			return true
		}
	}
	return false
}
