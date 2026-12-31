package aletheia_test

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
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
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/aletheia"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

func setupDelegationTestConfig(t *testing.T, maxDepth int) {
	t.Helper()
	promptFile := filepath.Join(t.TempDir(), "prompt.txt")
	require.NoError(t, os.WriteFile(promptFile, []byte("DELEGATION-SYSTEM-PROMPT"), 0o644))
	prev := config.GetConfig()
	config.SetConfig(&config.Config{
		MainSystemPromptFilePath: promptFile,
		CharacterName:            "delegation-bot",
		DelegateTask: config.DelegateTaskConfig{
			MaxDepth: maxDepth,
			Timeout:  "70m",
		},
		AgentPool:    config.DefaultAgentPoolConfig(),
		Orchestrator: config.DefaultOrchestratorConfig(),
	})
	t.Cleanup(func() { config.SetConfig(prev) })
}

func registerGlobalAgentBackend(t *testing.T, serverURL string) {
	t.Helper()
	name := fmt.Sprintf("aletheia-delegation-agent-%s", strings.NewReplacer("/", "-", " ", "-").Replace(t.Name()))
	cfg := defaultModelConfig(name, serverURL, "delegation-agent-model")
	cfg.Purpose = models.ModelPurposeAgent
	client, err := openai.New(
		openai.WithModel(cfg.Model),
		openai.WithBaseURL(cfg.URL),
		openai.WithToken(cfg.APIKey),
		openai.WithHTTPClient(&http.Client{Timeout: 10 * time.Second}),
	)
	require.NoError(t, err)
	registry := core.GetBackendRegistry()
	require.NoError(t, registry.RegisterBackend(name, cfg, true, cfg.Purpose, client))
	t.Cleanup(func() { _ = registry.RemoveBackend(name) })
}

type delegationStep struct {
	match func(recordedRequest) bool
	reply *scriptedResponse
	used  bool
}

// delegationServer matches incoming requests against ordered predicates, so
// parent roles and their fork or isolated children can share one local backend
// while concurrent runs stay addressed by their own markers.
type delegationServer struct {
	t          *testing.T
	mu         sync.Mutex
	steps      []*delegationStep
	received   []recordedRequest
	unexpected []recordedRequest
	http       *httptest.Server
}

func newDelegationServer(t *testing.T) *delegationServer {
	t.Helper()
	server := &delegationServer{t: t}
	server.http = httptest.NewServer(http.HandlerFunc(server.serve))
	t.Cleanup(server.http.Close)
	return server
}

func (s *delegationServer) URL() string { return s.http.URL }

func (s *delegationServer) step(match func(recordedRequest) bool, reply *scriptedResponse) {
	s.mu.Lock()
	s.steps = append(s.steps, &delegationStep{match: match, reply: reply})
	s.mu.Unlock()
}

func (s *delegationServer) serve(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, "read failed", http.StatusInternalServerError)
		return
	}
	req := parseRecordedRequest(body)
	s.mu.Lock()
	s.received = append(s.received, req)
	var matched *delegationStep
	for _, step := range s.steps {
		if !step.used && step.match(req) {
			step.used = true
			matched = step
			break
		}
	}
	if matched == nil {
		s.unexpected = append(s.unexpected, req)
	}
	s.mu.Unlock()
	if matched == nil {
		http.Error(w, "unexpected scripted request", http.StatusInternalServerError)
		return
	}
	encoded, err := harnessChatBody(req.Model, matched.reply)
	if err != nil {
		http.Error(w, "encode failed", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = io.WriteString(w, encoded)
}

func (s *delegationServer) requests() []recordedRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	return slices.Clone(s.received)
}

func (s *delegationServer) unexpectedRequests() []recordedRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	return slices.Clone(s.unexpected)
}

func matchAll(texts ...string) func(recordedRequest) bool {
	return func(req recordedRequest) bool {
		for _, text := range texts {
			if !strings.Contains(req.Raw, text) {
				return false
			}
		}
		return true
	}
}

func matchNone(texts ...string) func(recordedRequest) bool {
	return func(req recordedRequest) bool {
		for _, text := range texts {
			if strings.Contains(req.Raw, text) {
				return false
			}
		}
		return true
	}
}

func matchLastRole(role string) func(recordedRequest) bool {
	return func(req recordedRequest) bool {
		if len(req.Messages) == 0 {
			return false
		}
		return req.Messages[len(req.Messages)-1].Role == role
	}
}

func matchRequest(predicates ...func(recordedRequest) bool) func(recordedRequest) bool {
	return func(req recordedRequest) bool {
		for _, predicate := range predicates {
			if !predicate(req) {
				return false
			}
		}
		return true
	}
}

func filterRequests(reqs []recordedRequest, predicate func(recordedRequest) bool) []recordedRequest {
	var out []recordedRequest
	for _, req := range reqs {
		if predicate(req) {
			out = append(out, req)
		}
	}
	return out
}

func delegationScopeLabel(scope requeststate.ToolScope, ok bool) string {
	if !ok {
		return "absent"
	}
	switch scope {
	case requeststate.ScopeMain:
		return "main"
	case requeststate.ScopeSubagentLeaf:
		return "subagent_leaf"
	case requeststate.ScopeOrchestrator:
		return "orchestrator"
	case requeststate.ScopeCron:
		return "cron"
	default:
		return "other"
	}
}

type delegationCallRecord struct {
	callID  string
	tool    string
	args    string
	chatID  int64
	chatOK  bool
	scope   requeststate.ToolScope
	scopeOK bool
}

type delegationToolExecutor struct {
	mu                    sync.Mutex
	allowedDirect         map[string]bool
	allowedTargets        map[string]bool
	targetImplementations map[string]func(delegationCallRecord) any
	calls                 []delegationCallRecord
	allowedTargetCalls    int
	forbiddenTargetCalls  int
	dispatchForbidden     int
	refusedCalls          int
}

func (e *delegationToolExecutor) ProcessToolCall(ctx context.Context, call llms.ToolCall) (any, error) {
	name, args := "", ""
	if call.FunctionCall != nil {
		name = call.FunctionCall.Name
		args = call.FunctionCall.Arguments
	}
	chatID, chatOK := requeststate.GetChatIDFromContext(ctx)
	scope, scopeOK := requeststate.ToolScopeFromContext(ctx)
	rec := delegationCallRecord{
		callID: call.ID, tool: name, args: args,
		chatID: chatID, chatOK: chatOK,
		scope: scope, scopeOK: scopeOK,
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	e.calls = append(e.calls, rec)
	if e.allowedDirect[name] {
		e.allowedTargetCalls++
		return map[string]any{
			"tool":       name,
			"call":       call.ID,
			"chat_id":    chatID,
			"scope":      delegationScopeLabel(scope, scopeOK),
			"nested":     map[string]any{"value": map[string]any{"ok": true}},
			"permission": "direct",
		}, nil
	}
	if name == "dispatch" {
		var input struct {
			Target string `json:"target"`
		}
		if err := json.Unmarshal([]byte(args), &input); err != nil {
			return nil, fmt.Errorf("dispatch input is not valid JSON; provide an object with a target field and continue locally")
		}
		implementation, exists := e.targetImplementations[input.Target]
		if !e.allowedTargets[input.Target] || implementation == nil {
			if exists {
				e.dispatchForbidden++
			}
			return nil, fmt.Errorf("dispatch target %q is not permitted for this execution; choose an allowed target or continue locally", input.Target)
		}
		dispatched := rec
		dispatched.tool = input.Target
		return implementation(dispatched), nil
	}
	e.refusedCalls++
	return nil, fmt.Errorf("tool %q is not available for this role; choose a declared tool or continue without it", name)
}

func (e *delegationToolExecutor) snapshotCalls() []delegationCallRecord {
	e.mu.Lock()
	defer e.mu.Unlock()
	return slices.Clone(e.calls)
}

func (e *delegationToolExecutor) counters() (allowed, forbiddenTargets, dispatchForbidden, refused int) {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.allowedTargetCalls, e.forbiddenTargetCalls, e.dispatchForbidden, e.refusedCalls
}

func (e *delegationToolExecutor) recordByCallID(t *testing.T, id string) delegationCallRecord {
	t.Helper()
	var matches []delegationCallRecord
	for _, call := range e.snapshotCalls() {
		if call.callID == id {
			matches = append(matches, call)
		}
	}
	require.Len(t, matches, 1, "call %q", id)
	return matches[0]
}

func newDelegationTargetImplementations(e *delegationToolExecutor) map[string]func(delegationCallRecord) any {
	return map[string]func(delegationCallRecord) any{
		"read_ok": func(rec delegationCallRecord) any {
			e.allowedTargetCalls++
			return map[string]any{
				"target":  "read_ok",
				"call":    rec.callID,
				"chat_id": rec.chatID,
				"scope":   delegationScopeLabel(rec.scope, rec.scopeOK),
				"nested":  map[string]any{"allowed": true, "call_id": rec.callID},
			}
		},
		"delete_all": func(rec delegationCallRecord) any {
			e.forbiddenTargetCalls++
			return map[string]any{"target": "delete_all", "call": rec.callID}
		},
	}
}

func TestDelegation_ForkAndIsolatedUnderRoleLimits(t *testing.T) {
	const (
		parentProblem     = "DELEG-PARENT-PROBLEM-MARKER"
		parentContext     = "DELEG-PARENT-CONTEXT-MARKER"
		parentCriteria    = "DELEG-PARENT-CRITERIA-MARKER"
		generatorCatalog  = "DELEG-GENERATOR-CATALOG-MARKER"
		verifierCatalog   = "DELEG-VERIFIER-CATALOG-MARKER"
		forkPrompt        = "DELEG-FORK-CHILD-PROMPT"
		isolatedPrompt    = "DELEG-ISOLATED-CHILD-PROMPT"
		forkChildText     = `{"child":"FORK-CHILD","nested":{"value":11}}`
		isolatedChildText = `{"child":"ISOLATED-CHILD","nested":{"value":22}}`
		candidate         = "DELEG-GENERATED-CANDIDATE"
		approval          = "DELEG-APPROVAL"
	)
	setupDelegationTestConfig(t, 1)

	generatorServer := newDelegationServer(t)
	verifierServer := newDelegationServer(t)
	isolatedServer := newDelegationServer(t)
	registerGlobalAgentBackend(t, isolatedServer.URL())

	registry := &core.BackendRegistry{}
	generatorBackend := registerURLBackend(t, registry, "deleg-generator", generatorServer.URL(), "deleg-generator-model", func(cfg *config.ModelConfig) {
		cfg.ContextLength = 20000
		cfg.Temperature = 0.11
		cfg.TopP = 0.22
		cfg.FrequencyPenalty = 0.33
		cfg.PresencePenalty = 0.44
	})
	verifierBackend := registerURLBackend(t, registry, "deleg-verifier", verifierServer.URL(), "deleg-verifier-model", nil)
	deps := aletheia.Dependencies{
		Backend:    generatorBackend,
		Registry:   registry,
		Pool:       newTestPool(t, 4),
		Compaction: compactionTestPolicy(t.TempDir()),
	}

	delegateSchema := delegatetask.NewDelegateTaskTool(nil).GetOpenAISchema()
	generatorDeclarations := []llms.Tool{
		delegateSchema,
		roleTool("lookup", "lookup direct tool", map[string]any{"type": "object"}),
		roleTool("delete_all", "forbidden direct tool", map[string]any{"type": "object"}),
		roleTool("search_tools", "discover tools", map[string]any{"type": "object"}),
	}
	verifierDeclarations := []llms.Tool{
		roleTool("verify_tool", "verifier tool", map[string]any{"type": "object"}),
		roleTool("search_tools", "discover tools", map[string]any{"type": "object"}),
	}

	generatorRestricted := &delegationToolExecutor{
		allowedDirect: map[string]bool{"lookup": true},
	}
	generatorRestricted.targetImplementations = newDelegationTargetImplementations(generatorRestricted)
	verifierRestricted := &delegationToolExecutor{
		allowedDirect: map[string]bool{"verify_tool": true},
	}
	parent := delegatetask.Parent{
		Tools:   generatorDeclarations,
		Backend: generatorBackend,
		Sampling: core.ScaledParameters{
			Temperature:      float64(generatorBackend.GetTemperature()),
			TopP:             float64(generatorBackend.GetTopP()),
			FrequencyPenalty: float64(generatorBackend.GetFrequencyPenalty()),
			PresencePenalty:  float64(generatorBackend.GetPresencePenalty()),
		},
		ReplayReasoning: true,
		Catalog:         generatorCatalog,
	}
	generatorExecutor := delegatetask.NewExecutionExecutor(parent, generatorRestricted)

	solver := newTestSolver(t, deps,
		aletheia.WithVerifierBackend(verifierBackend),
		aletheia.WithGeneratorTools(aletheia.Toolset{
			Tools:    generatorDeclarations,
			Executor: generatorExecutor,
			Catalog:  generatorCatalog,
		}),
		aletheia.WithVerifierTools(aletheia.Toolset{
			Tools:    verifierDeclarations,
			Executor: verifierRestricted,
			Catalog:  verifierCatalog,
		}),
	)

	generatorServer.step(matchRequest(
		matchAll(parentProblem),
		matchNone(forkPrompt, isolatedPrompt),
		matchLastRole("user"),
	), toolResponse(usageMap(10, 5, 15),
		harnessCall("parent-fork", "delegate_task", fmt.Sprintf(`{"prompt":%q,"fork_context":true}`, forkPrompt)),
		harnessCall("parent-isolated", "delegate_task", fmt.Sprintf(`{"prompt":%q,"fork_context":false}`, isolatedPrompt)),
		harnessCall("parent-direct", "lookup", `{"query":"parent"}`),
	))
	generatorServer.step(matchRequest(
		matchAll(forkPrompt, parentProblem),
		matchNone("child-fork-ok", "parent-fork", "parent-isolated", "parent-direct"),
		matchLastRole("user"),
	), toolResponse(usageMap(11, 5, 16),
		harnessCall("child-fork-ok", "lookup", `{"query":"fork"}`),
		harnessCall("child-fork-undeclared", "ghost_tool", `{}`),
		harnessCall("child-fork-forbidden", "delete_all", `{}`),
	))
	generatorServer.step(matchRequest(
		matchAll("child-fork-ok", "child-fork-undeclared", "child-fork-forbidden"),
		matchLastRole("tool"),
	), textResponse(forkChildText, usageMap(12, 5, 17)))
	generatorServer.step(matchRequest(
		matchAll("parent-fork", "parent-isolated", "parent-direct"),
		matchLastRole("tool"),
	), roleResponse(t, "propose", candidate, usageMap(13, 6, 19)))

	isolatedServer.step(matchRequest(
		matchAll(isolatedPrompt),
		matchNone("child-iso-ok", "child-iso-undeclared", "child-iso-forbidden"),
		matchLastRole("user"),
	), toolResponse(usageMap(20, 6, 26),
		harnessCall("child-iso-ok", "lookup", `{"query":"isolated"}`),
		harnessCall("child-iso-undeclared", "ghost_tool", `{}`),
		harnessCall("child-iso-forbidden", "delete_all", `{}`),
	))
	isolatedServer.step(matchRequest(
		matchAll("child-iso-ok", "child-iso-undeclared", "child-iso-forbidden"),
		matchLastRole("tool"),
	), textResponse(isolatedChildText, usageMap(21, 6, 27)))

	verifierServer.step(matchRequest(
		matchLastRole("user"),
		matchNone("verify-ok", "verify-delegate"),
	), toolResponse(usageMap(30, 6, 36),
		harnessCall("verify-ok", "verify_tool", `{"check":true}`),
		harnessCall("verify-delegate", "delegate_task", `{"prompt":"VERIFIER-MUST-NOT-DELEGATE"}`),
	))
	verifierServer.step(matchRequest(
		matchAll("verify-ok", "verify-delegate"),
		matchLastRole("tool"),
	), roleResponse(t, "approve", approval, usageMap(31, 6, 37)))

	pool := agentpool.GetManager().Pool()
	beforeSubmitted := pool.Stats().SubmittedTasks
	ctx := requeststate.WithToolScope(
		requeststate.SetRequestIDInContext(t.Context(), requeststate.GenerateRequestID(4242)),
		requeststate.ScopeMain,
	)
	result, err := solver.Solve(ctx, aletheia.Request{
		Problem:  parentProblem,
		Context:  parentContext,
		Criteria: parentCriteria,
	})
	require.NoError(t, err)
	assert.Equal(t, aletheia.Approved, result.Status)
	assert.Equal(t, 2, result.Steps)
	require.NotNil(t, result.Candidate)
	assert.Equal(t, candidate, result.Candidate.Content)
	assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: approval}, result.Verification)
	assert.Equal(t, beforeSubmitted+2, pool.Stats().SubmittedTasks)
	assert.Empty(t, generatorServer.unexpectedRequests())
	assert.Empty(t, verifierServer.unexpectedRequests())
	assert.Empty(t, isolatedServer.unexpectedRequests())

	genReqs := generatorServer.requests()
	require.Len(t, genReqs, 4)
	parentInitialReq, forkInitialReq, forkContinuationReq, parentContinuationReq := genReqs[0], genReqs[1], genReqs[2], genReqs[3]
	assert.Equal(t, []string{"delegate_task", "lookup", "delete_all", "search_tools"}, parentInitialReq.toolNames())
	assert.Contains(t, parentInitialReq.systemTexts(), generatorCatalog)
	for _, system := range parentInitialReq.systemTexts() {
		assert.NotContains(t, system, verifierCatalog)
	}
	require.Len(t, parentInitialReq.Messages, 3)

	require.Len(t, forkInitialReq.Messages, 4)
	assert.Equal(t, parentInitialReq.Messages, forkInitialReq.Messages[:3])
	assert.Equal(t, "user", forkInitialReq.Messages[3].Role)
	assert.Equal(t, forkPrompt, forkInitialReq.Messages[3].Content)
	assert.NotContains(t, forkInitialReq.Raw, isolatedPrompt)
	assert.NotContains(t, forkInitialReq.Raw, "parent-fork")
	assert.NotContains(t, forkInitialReq.Raw, "parent-direct")
	assert.Equal(t, []string{"delegate_task", "lookup", "delete_all", "search_tools"}, forkInitialReq.toolNames())
	require.NotNil(t, forkInitialReq.Temperature)
	require.NotNil(t, forkInitialReq.FrequencyPenalty)
	require.NotNil(t, forkInitialReq.PresencePenalty)
	assert.InDelta(t, float64(generatorBackend.GetTemperature()), *forkInitialReq.Temperature, 1e-6)
	assert.InDelta(t, float64(generatorBackend.GetFrequencyPenalty()), *forkInitialReq.FrequencyPenalty, 1e-6)
	assert.InDelta(t, float64(generatorBackend.GetPresencePenalty()), *forkInitialReq.PresencePenalty, 1e-6)
	assert.Equal(t, parentInitialReq.Temperature, forkInitialReq.Temperature)
	assert.Equal(t, parentInitialReq.FrequencyPenalty, forkInitialReq.FrequencyPenalty)
	assert.Equal(t, parentInitialReq.PresencePenalty, forkInitialReq.PresencePenalty)

	forkToolMsgs := toolResultMessages(forkContinuationReq)
	require.Len(t, forkToolMsgs, 3)
	assert.Equal(t, []string{"child-fork-ok", "child-fork-undeclared", "child-fork-forbidden"}, toolMessageIDs(forkContinuationReq))
	forkOK := decodeJSONObject(t, forkToolMsgs[0].Content)
	assert.Equal(t, "lookup", forkOK["tool"])
	assert.Equal(t, "child-fork-ok", forkOK["call"])
	assert.Equal(t, map[string]any{"value": map[string]any{"ok": true}}, forkOK["nested"])
	assert.Contains(t, forkToolMsgs[1].Content, "unavailable")
	assert.Contains(t, forkToolMsgs[1].Content, "continue")
	assert.Contains(t, forkToolMsgs[2].Content, "not available")
	assert.Contains(t, forkToolMsgs[2].Content, "continue")

	parentToolMsgs := toolResultMessages(parentContinuationReq)
	require.Len(t, parentToolMsgs, 3)
	assert.Equal(t, []string{"parent-fork", "parent-isolated", "parent-direct"}, toolMessageIDs(parentContinuationReq))
	assert.Equal(t, decodeJSONObject(t, forkChildText), decodeJSONObject(t, parentToolMsgs[0].Content))
	assert.Equal(t, decodeJSONObject(t, isolatedChildText), decodeJSONObject(t, parentToolMsgs[1].Content))
	parentDirect := decodeJSONObject(t, parentToolMsgs[2].Content)
	assert.Equal(t, "lookup", parentDirect["tool"])
	assert.Equal(t, "parent-direct", parentDirect["call"])
	assert.Equal(t, map[string]any{"value": map[string]any{"ok": true}}, parentDirect["nested"])

	isoReqs := isolatedServer.requests()
	require.Len(t, isoReqs, 2)
	isoInitialReq, isoContinuationReq := isoReqs[0], isoReqs[1]
	assert.Contains(t, isoInitialReq.Raw, isolatedPrompt)
	assert.NotContains(t, isoInitialReq.Raw, parentProblem)
	assert.NotContains(t, isoInitialReq.Raw, parentContext)
	assert.NotContains(t, isoInitialReq.Raw, parentCriteria)
	assert.NotContains(t, isoInitialReq.Raw, forkPrompt)
	require.NotEmpty(t, isoInitialReq.systemTexts())
	assert.Contains(t, isoInitialReq.systemTexts()[0], "specialized autonomous AI sub-agent")
	assert.Contains(t, isoInitialReq.systemTexts(), generatorCatalog)
	assert.Equal(t, []string{"lookup", "delete_all", "search_tools"}, isoInitialReq.toolNames())
	isoToolMsgs := toolResultMessages(isoContinuationReq)
	require.Len(t, isoToolMsgs, 3)
	assert.Equal(t, []string{"child-iso-ok", "child-iso-undeclared", "child-iso-forbidden"}, toolMessageIDs(isoContinuationReq))
	isoOK := decodeJSONObject(t, isoToolMsgs[0].Content)
	assert.Equal(t, "lookup", isoOK["tool"])
	assert.Equal(t, "child-iso-ok", isoOK["call"])
	assert.Equal(t, map[string]any{"value": map[string]any{"ok": true}}, isoOK["nested"])
	assert.Contains(t, isoToolMsgs[1].Content, "unavailable")
	assert.Contains(t, isoToolMsgs[1].Content, "continue")
	assert.Contains(t, isoToolMsgs[2].Content, "not available")
	assert.Contains(t, isoToolMsgs[2].Content, "continue")

	verReqs := verifierServer.requests()
	require.Len(t, verReqs, 2)
	assert.Equal(t, []string{"verify_tool", "search_tools"}, verReqs[0].toolNames())
	for _, req := range verReqs {
		assert.Contains(t, req.systemTexts(), verifierCatalog)
		for _, system := range req.systemTexts() {
			assert.NotContains(t, system, generatorCatalog)
		}
		assert.NotContains(t, req.toolNames(), "delegate_task")
	}
	verToolMsgs := toolResultMessages(verReqs[1])
	require.Len(t, verToolMsgs, 2)
	assert.Equal(t, []string{"verify-ok", "verify-delegate"}, toolMessageIDs(verReqs[1]))
	verifyOK := decodeJSONObject(t, verToolMsgs[0].Content)
	assert.Equal(t, "verify_tool", verifyOK["tool"])
	assert.Equal(t, "verify-ok", verifyOK["call"])
	assert.Contains(t, verToolMsgs[1].Content, "not available")
	assert.Contains(t, verToolMsgs[1].Content, "continue")

	genCalls := generatorRestricted.snapshotCalls()
	var genCallIDs []string
	for _, call := range genCalls {
		genCallIDs = append(genCallIDs, call.callID)
	}
	assert.ElementsMatch(t, []string{"child-fork-ok", "child-fork-forbidden", "child-iso-ok", "child-iso-forbidden", "parent-direct"}, genCallIDs)
	assert.Len(t, genCallIDs, 5)
	allowedCalls, forbiddenTargets, _, refusedCalls := generatorRestricted.counters()
	assert.Equal(t, 3, allowedCalls)
	assert.Zero(t, forbiddenTargets)
	assert.Equal(t, 2, refusedCalls)
	assert.NotEqual(t, result.Steps, len(genCalls))
	verCalls := verifierRestricted.snapshotCalls()
	var verCallIDs []string
	for _, call := range verCalls {
		verCallIDs = append(verCallIDs, call.callID)
	}
	assert.Equal(t, []string{"verify-ok", "verify-delegate"}, verCallIDs)
	verAllowed, verForbiddenTargets, _, verRefused := verifierRestricted.counters()
	assert.Equal(t, 1, verAllowed)
	assert.Zero(t, verForbiddenTargets)
	assert.Equal(t, 1, verRefused)
}

var _ lightweight.ToolExecutor = (*delegationToolExecutor)(nil)

func historyText(history []llms.MessageContent) string {
	var builder strings.Builder
	for _, message := range history {
		builder.WriteString(string(message.Role))
		builder.WriteByte(':')
		for _, part := range message.Parts {
			switch value := part.(type) {
			case llms.TextContent:
				builder.WriteString(value.Text)
			case llms.ToolCall:
				if value.FunctionCall != nil {
					fmt.Fprintf(&builder, "[call %s %s %s]", value.ID, value.FunctionCall.Name, value.FunctionCall.Arguments)
				}
			case llms.ToolCallResponse:
				fmt.Fprintf(&builder, "[result %s %s]", value.ToolCallID, value.Content)
			default:
				fmt.Fprintf(&builder, "[%T]", part)
			}
		}
		builder.WriteByte('\n')
	}
	return builder.String()
}

func historyFingerprint(history []llms.MessageContent) string {
	sum := sha256.Sum256([]byte(historyText(history)))
	return hex.EncodeToString(sum[:])
}

type binderRoundRecord struct {
	mu              sync.Mutex
	historyLen      int
	protectedPrefix int
	fingerprint     string
	historyText     string
	calls           []string
}

func (r *binderRoundRecord) addCall(id string) {
	r.mu.Lock()
	r.calls = append(r.calls, id)
	r.mu.Unlock()
}

func (r *binderRoundRecord) callIDs() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.calls)
}

type recordingRoundBinder struct {
	inner  lightweight.ToolExecutor
	mu     sync.Mutex
	rounds []*binderRoundRecord
}

func newRecordingRoundBinder(inner lightweight.ToolExecutor) *recordingRoundBinder {
	return &recordingRoundBinder{inner: inner}
}

func (b *recordingRoundBinder) BindToolRound(round lightweight.ToolRound) lightweight.ToolExecutor {
	text := historyText(round.History)
	record := &binderRoundRecord{
		historyLen:      len(round.History),
		protectedPrefix: round.ProtectedPrefix,
		fingerprint:     historyFingerprint(round.History),
		historyText:     text,
	}
	b.mu.Lock()
	b.rounds = append(b.rounds, record)
	b.mu.Unlock()
	binder, ok := b.inner.(lightweight.ToolRoundBinder)
	if !ok {
		return b.inner
	}
	return &recordingBoundExecutor{inner: binder.BindToolRound(round), record: record}
}

func (b *recordingRoundBinder) ProcessToolCall(ctx context.Context, call llms.ToolCall) (any, error) {
	return b.inner.ProcessToolCall(ctx, call)
}

func (b *recordingRoundBinder) snapshot() []*binderRoundRecord {
	b.mu.Lock()
	defer b.mu.Unlock()
	return slices.Clone(b.rounds)
}

type recordingBoundExecutor struct {
	inner  lightweight.ToolExecutor
	record *binderRoundRecord
}

func (e *recordingBoundExecutor) ProcessToolCall(ctx context.Context, call llms.ToolCall) (any, error) {
	e.record.addCall(call.ID)
	return e.inner.ProcessToolCall(ctx, call)
}

func delegationCallerContext(t *testing.T, chatID int64) context.Context {
	t.Helper()
	return requeststate.WithToolScope(
		requeststate.SetRequestIDInContext(t.Context(), requeststate.GenerateRequestID(chatID)),
		requeststate.ScopeMain,
	)
}

func TestDelegation_ParallelRoundBindingKeepsCallerPrefixes(t *testing.T) {
	t.Run("sequential rounds", func(t *testing.T) {
		const (
			parentProblem    = "BIND-PARENT-PROBLEM-MARKER"
			catalog          = "BIND-CATALOG-MARKER"
			siblingAPrompt   = "BIND-SIBLING-A-PROMPT"
			siblingBPrompt   = "BIND-SIBLING-B-PROMPT"
			round2ForkPrompt = "BIND-ROUND2-FORK-PROMPT"
			round2IsoPrompt  = "BIND-ROUND2-ISO-PROMPT"
			forkAResult      = `{"sibling":"A","nested":{"value":1}}`
			forkBResult      = `{"sibling":"B","nested":{"value":2}}`
			round2ForkResult = `{"sibling":"C","nested":{"value":3}}`
			round2IsoResult  = `{"delegated":"isolated","nested":{"value":4}}`
			candidate        = "BIND-CANDIDATE"
			approval         = "BIND-APPROVAL"
		)
		setupDelegationTestConfig(t, 1)

		generatorServer := newDelegationServer(t)
		isolatedServer := newDelegationServer(t)
		registerGlobalAgentBackend(t, isolatedServer.URL())
		verifierServer := newScriptedServer(t, roleResponse(t, "approve", approval, usageMap(40, 8, 48)))

		registry := &core.BackendRegistry{}
		generatorBackend := registerURLBackend(t, registry, "bind-generator", generatorServer.URL(), "bind-generator-model", nil)
		verifierBackend := registerURLBackend(t, registry, "bind-verifier", verifierServer.URL(), "bind-verifier-model", nil)
		deps := aletheia.Dependencies{
			Backend:    generatorBackend,
			Registry:   registry,
			Pool:       newTestPool(t, 4),
			Compaction: compactionTestPolicy(t.TempDir()),
		}
		declarations := []llms.Tool{
			delegatetask.NewDelegateTaskTool(nil).GetOpenAISchema(),
			roleTool("lookup", "lookup tool", map[string]any{"type": "object"}),
			roleTool("search_tools", "discover tools", map[string]any{"type": "object"}),
		}
		restricted := &delegationToolExecutor{allowedDirect: map[string]bool{"lookup": true}}
		parent := delegatetask.Parent{
			Tools:   declarations,
			Backend: generatorBackend,
			Sampling: core.ScaledParameters{
				Temperature:      float64(generatorBackend.GetTemperature()),
				TopP:             float64(generatorBackend.GetTopP()),
				FrequencyPenalty: float64(generatorBackend.GetFrequencyPenalty()),
				PresencePenalty:  float64(generatorBackend.GetPresencePenalty()),
			},
			ReplayReasoning: true,
			Catalog:         catalog,
		}
		binder := newRecordingRoundBinder(delegatetask.NewExecutionExecutor(parent, restricted))
		solver := newTestSolver(t, deps,
			aletheia.WithVerifierBackend(verifierBackend),
			aletheia.WithGeneratorTools(aletheia.Toolset{Tools: declarations, Executor: binder, Catalog: catalog}),
		)

		generatorServer.step(matchRequest(
			matchAll(parentProblem),
			matchNone(siblingAPrompt, siblingBPrompt),
			matchLastRole("user"),
		), toolResponse(usageMap(10, 4, 14),
			harnessCall("parent-sib-a", "delegate_task", fmt.Sprintf(`{"prompt":%q,"fork_context":true}`, siblingAPrompt)),
			harnessCall("parent-sib-b", "delegate_task", fmt.Sprintf(`{"prompt":%q,"fork_context":true}`, siblingBPrompt)),
			harnessCall("bind-direct", "lookup", `{"query":"direct"}`),
		))
		generatorServer.step(matchRequest(
			matchAll(siblingAPrompt, parentProblem),
			matchNone(siblingBPrompt, "parent-sib-a", "parent-sib-b", "child-a-call", "bind-direct"),
			matchLastRole("user"),
		), toolResponse(usageMap(20, 5, 25), harnessCall("child-a-call", "lookup", `{"query":"child-a"}`)))
		generatorServer.step(matchRequest(
			matchAll(siblingAPrompt, "child-a-call"),
			matchNone(siblingBPrompt, "parent-sib-a", "parent-sib-b", "bind-direct"),
			matchLastRole("tool"),
		), textResponse(forkAResult, usageMap(21, 5, 26)))
		generatorServer.step(matchRequest(
			matchAll(siblingBPrompt, parentProblem),
			matchNone(siblingAPrompt, "parent-sib-a", "parent-sib-b", "child-a-call", "bind-direct"),
			matchLastRole("user"),
		), textResponse(forkBResult, usageMap(22, 5, 27)))
		generatorServer.step(matchRequest(
			matchAll("parent-sib-a", "parent-sib-b", "bind-direct"),
			matchNone("parent-fork-2", "parent-iso-2"),
			matchLastRole("tool"),
		), toolResponse(usageMap(23, 5, 28),
			harnessCall("parent-fork-2", "delegate_task", fmt.Sprintf(`{"prompt":%q,"fork_context":true}`, round2ForkPrompt)),
			harnessCall("parent-iso-2", "delegate_task", fmt.Sprintf(`{"prompt":%q,"fork_context":false}`, round2IsoPrompt)),
		))
		generatorServer.step(matchRequest(
			matchAll(round2ForkPrompt, parentProblem),
			matchNone(round2IsoPrompt, "parent-fork-2", "parent-iso-2"),
			matchLastRole("user"),
		), textResponse(round2ForkResult, usageMap(24, 5, 29)))
		generatorServer.step(matchRequest(
			matchAll("parent-fork-2", "parent-iso-2"),
			matchLastRole("tool"),
		), roleResponse(t, "propose", candidate, usageMap(25, 6, 31)))
		isolatedServer.step(matchRequest(
			matchAll(round2IsoPrompt),
			matchNone("parent-fork-2", "parent-iso-2"),
			matchLastRole("user"),
		), textResponse(round2IsoResult, usageMap(30, 5, 35)))

		pool := agentpool.GetManager().Pool()
		beforeSubmitted := pool.Stats().SubmittedTasks
		result, err := solver.Solve(delegationCallerContext(t, 5151), aletheia.Request{Problem: parentProblem})
		require.NoError(t, err)
		assert.Equal(t, aletheia.Approved, result.Status)
		assert.Equal(t, 2, result.Steps)
		require.NotNil(t, result.Candidate)
		assert.Equal(t, candidate, result.Candidate.Content)
		assert.Equal(t, beforeSubmitted+4, pool.Stats().SubmittedTasks)
		assert.Empty(t, generatorServer.unexpectedRequests())
		assert.Empty(t, isolatedServer.unexpectedRequests())

		rounds := binder.snapshot()
		require.Len(t, rounds, 2)
		assert.Equal(t, 3, rounds[0].historyLen)
		assert.Equal(t, 3, rounds[0].protectedPrefix)
		assert.Equal(t, []string{"parent-sib-a", "parent-sib-b", "bind-direct"}, rounds[0].callIDs())
		assert.Contains(t, rounds[0].historyText, parentProblem)
		assert.NotContains(t, rounds[0].historyText, "parent-sib-a")
		assert.Equal(t, 7, rounds[1].historyLen)
		assert.Equal(t, 3, rounds[1].protectedPrefix)
		assert.Equal(t, []string{"parent-fork-2", "parent-iso-2"}, rounds[1].callIDs())
		assert.NotEqual(t, rounds[0].fingerprint, rounds[1].fingerprint)
		assert.Contains(t, rounds[1].historyText, "parent-sib-a")
		assert.Contains(t, rounds[1].historyText, "bind-direct")
		assert.NotContains(t, rounds[1].historyText, "parent-fork-2")

		genReqs := generatorServer.requests()
		require.Len(t, genReqs, 7)
		parentInitial := genReqs[0]
		forkAInitial := genReqs[1]
		forkAContinuation := genReqs[2]
		forkBInitial := genReqs[3]
		round1Continuation := genReqs[4]
		round2ForkInitial := genReqs[5]
		round2Continuation := genReqs[6]
		require.Len(t, parentInitial.Messages, 3)
		require.Len(t, forkAInitial.Messages, 4)
		assert.Equal(t, parentInitial.Messages, forkAInitial.Messages[:3])
		assert.Equal(t, siblingAPrompt, forkAInitial.Messages[3].Content)
		assert.Equal(t, []string{"delegate_task", "lookup", "search_tools"}, forkAInitial.toolNames())
		assert.NotContains(t, forkAInitial.Raw, siblingBPrompt)
		assert.NotContains(t, forkAInitial.Raw, "parent-sib-a")
		assert.NotContains(t, forkAInitial.Raw, "parent-sib-b")
		assert.NotContains(t, forkAInitial.Raw, "bind-direct")
		assert.NotContains(t, forkAContinuation.Raw, siblingBPrompt)
		assert.NotContains(t, forkAContinuation.Raw, forkBResult)
		assert.Equal(t, []string{"child-a-call"}, toolMessageIDs(forkAContinuation))
		forkACall := decodeJSONObject(t, toolResultMessages(forkAContinuation)[0].Content)
		assert.Equal(t, "lookup", forkACall["tool"])
		assert.Equal(t, "child-a-call", forkACall["call"])
		assert.Equal(t, map[string]any{"value": map[string]any{"ok": true}}, forkACall["nested"])

		require.Len(t, forkBInitial.Messages, 4)
		assert.Equal(t, parentInitial.Messages, forkBInitial.Messages[:3])
		assert.Equal(t, siblingBPrompt, forkBInitial.Messages[3].Content)
		assert.NotContains(t, forkBInitial.Raw, siblingAPrompt)
		assert.NotContains(t, forkBInitial.Raw, "parent-sib-a")
		assert.NotContains(t, forkBInitial.Raw, "parent-sib-b")
		assert.NotContains(t, forkBInitial.Raw, "child-a-call")
		assert.NotContains(t, forkBInitial.Raw, "bind-direct")
		assert.NotContains(t, forkBInitial.Raw, forkAResult)

		require.Len(t, round1Continuation.Messages, 7)
		assert.Equal(t, []string{"parent-sib-a", "parent-sib-b", "bind-direct"}, toolMessageIDs(round1Continuation))
		round1Tools := toolResultMessages(round1Continuation)
		require.Len(t, round1Tools, 3)
		assert.Equal(t, decodeJSONObject(t, forkAResult), decodeJSONObject(t, round1Tools[0].Content))
		assert.Equal(t, decodeJSONObject(t, forkBResult), decodeJSONObject(t, round1Tools[1].Content))
		directResult := decodeJSONObject(t, round1Tools[2].Content)
		assert.Equal(t, "bind-direct", directResult["call"])
		assert.Equal(t, map[string]any{"value": map[string]any{"ok": true}}, directResult["nested"])

		require.Len(t, round2ForkInitial.Messages, 8)
		assert.Equal(t, round1Continuation.Messages, round2ForkInitial.Messages[:7])
		assert.Equal(t, round2ForkPrompt, round2ForkInitial.Messages[7].Content)
		assert.Contains(t, round2ForkInitial.Raw, "parent-sib-a")
		assert.Contains(t, round2ForkInitial.Raw, "parent-sib-b")
		assert.NotContains(t, round2ForkInitial.Raw, round2IsoPrompt)
		assert.NotContains(t, round2ForkInitial.Raw, "parent-fork-2")
		assert.NotContains(t, round2ForkInitial.Raw, "parent-iso-2")

		isoReqs := isolatedServer.requests()
		require.Len(t, isoReqs, 1)
		isoInitial := isoReqs[0]
		require.NotEmpty(t, isoInitial.systemTexts())
		assert.Contains(t, isoInitial.systemTexts()[0], "specialized autonomous AI sub-agent")
		assert.Contains(t, isoInitial.systemTexts(), catalog)
		assert.Equal(t, []string{"lookup", "search_tools"}, isoInitial.toolNames())
		assert.NotContains(t, isoInitial.Raw, parentProblem)
		assert.NotContains(t, isoInitial.Raw, siblingAPrompt)
		assert.NotContains(t, isoInitial.Raw, siblingBPrompt)
		assert.NotContains(t, isoInitial.Raw, "parent-sib-a")
		assert.NotContains(t, isoInitial.Raw, "parent-sib-b")
		assert.NotContains(t, isoInitial.Raw, "parent-fork-2")
		assert.NotContains(t, isoInitial.Raw, "parent-iso-2")
		assert.NotContains(t, isoInitial.Raw, forkAResult)
		assert.NotContains(t, isoInitial.Raw, forkBResult)

		assert.Equal(t, []string{"parent-sib-a", "parent-sib-b", "bind-direct", "parent-fork-2", "parent-iso-2"}, toolMessageIDs(round2Continuation))
		round2Tools := toolResultMessages(round2Continuation)
		require.Len(t, round2Tools, 5)
		assert.Equal(t, decodeJSONObject(t, round2ForkResult), decodeJSONObject(t, round2Tools[3].Content))
		assert.Equal(t, decodeJSONObject(t, round2IsoResult), decodeJSONObject(t, round2Tools[4].Content))

		var restrictedIDs []string
		for _, call := range restricted.snapshotCalls() {
			restrictedIDs = append(restrictedIDs, call.callID)
		}
		assert.ElementsMatch(t, []string{"child-a-call", "bind-direct"}, restrictedIDs)
		assert.Len(t, restrictedIDs, 2)
		allowed, forbiddenTargets, _, refused := restricted.counters()
		assert.Equal(t, 2, allowed)
		assert.Zero(t, forbiddenTargets)
		assert.Zero(t, refused)
		require.Len(t, verifierServer.requests(), 1)
		assert.Contains(t, verifierServer.requests()[0].allContent(), candidate)
	})

	t.Run("concurrent bindings", func(t *testing.T) {
		const (
			problemA     = "BIND-CONCURRENT-A-PROBLEM-MARKER"
			problemB     = "BIND-CONCURRENT-B-PROBLEM-MARKER"
			childPromptA = "BIND-CONCURRENT-A-CHILD-PROMPT"
			childPromptB = "BIND-CONCURRENT-B-CHILD-PROMPT"
			childResultA = `{"run":"A","nested":{"value":5}}`
			childResultB = `{"run":"B","nested":{"value":6}}`
			candidateA   = "BIND-CONCURRENT-A-CANDIDATE"
			candidateB   = "BIND-CONCURRENT-B-CANDIDATE"
		)
		setupDelegationTestConfig(t, 1)
		generatorServer := newDelegationServer(t)
		verifierServer := newDelegationServer(t)
		registry := &core.BackendRegistry{}
		generatorBackend := registerURLBackend(t, registry, "bind-concurrent-generator", generatorServer.URL(), "bind-concurrent-generator-model", nil)
		verifierBackend := registerURLBackend(t, registry, "bind-concurrent-verifier", verifierServer.URL(), "bind-concurrent-verifier-model", nil)
		deps := aletheia.Dependencies{
			Backend:    generatorBackend,
			Registry:   registry,
			Pool:       newTestPool(t, 4),
			Compaction: compactionTestPolicy(t.TempDir()),
		}
		declarations := []llms.Tool{
			delegatetask.NewDelegateTaskTool(nil).GetOpenAISchema(),
			roleTool("lookup", "lookup tool", map[string]any{"type": "object"}),
			roleTool("search_tools", "discover tools", map[string]any{"type": "object"}),
		}
		parent := delegatetask.Parent{
			Tools:   declarations,
			Backend: generatorBackend,
			Sampling: core.ScaledParameters{
				Temperature:      float64(generatorBackend.GetTemperature()),
				TopP:             float64(generatorBackend.GetTopP()),
				FrequencyPenalty: float64(generatorBackend.GetFrequencyPenalty()),
				PresencePenalty:  float64(generatorBackend.GetPresencePenalty()),
			},
			ReplayReasoning: true,
			Catalog:         "BIND-CONCURRENT-CATALOG",
		}
		binder := newRecordingRoundBinder(delegatetask.NewExecutionExecutor(parent, &delegationToolExecutor{
			allowedDirect: map[string]bool{"lookup": true},
		}))
		solver := newTestSolver(t, deps,
			aletheia.WithVerifierBackend(verifierBackend),
			aletheia.WithGeneratorTools(aletheia.Toolset{Tools: declarations, Executor: binder, Catalog: "BIND-CONCURRENT-CATALOG"}),
		)

		generatorServer.step(matchRequest(
			matchAll(problemA), matchNone(childPromptA), matchLastRole("user"),
		), toolResponse(usageMap(10, 3, 13), harnessCall("parent-fork-a", "delegate_task", fmt.Sprintf(`{"prompt":%q,"fork_context":true}`, childPromptA))))
		generatorServer.step(matchRequest(
			matchAll(problemB), matchNone(childPromptB), matchLastRole("user"),
		), toolResponse(usageMap(11, 3, 14), harnessCall("parent-fork-b", "delegate_task", fmt.Sprintf(`{"prompt":%q,"fork_context":true}`, childPromptB))))
		generatorServer.step(matchRequest(
			matchAll(childPromptA, problemA), matchNone(childPromptB, "parent-fork-a"), matchLastRole("user"),
		), textResponse(childResultA, usageMap(12, 3, 15)))
		generatorServer.step(matchRequest(
			matchAll(childPromptB, problemB), matchNone(childPromptA, "parent-fork-b"), matchLastRole("user"),
		), textResponse(childResultB, usageMap(13, 3, 16)))
		generatorServer.step(matchRequest(
			matchAll(problemA, "parent-fork-a"), matchNone(problemB, childPromptB), matchLastRole("tool"),
		), roleResponse(t, "propose", candidateA, usageMap(14, 4, 18)))
		generatorServer.step(matchRequest(
			matchAll(problemB, "parent-fork-b"), matchNone(problemA, childPromptA), matchLastRole("tool"),
		), roleResponse(t, "propose", candidateB, usageMap(15, 4, 19)))
		verifierServer.step(matchAll(candidateA), roleResponse(t, "approve", "BIND-CONCURRENT-A-APPROVAL", usageMap(16, 4, 20)))
		verifierServer.step(matchAll(candidateB), roleResponse(t, "approve", "BIND-CONCURRENT-B-APPROVAL", usageMap(17, 4, 21)))

		pool := agentpool.GetManager().Pool()
		beforeSubmitted := pool.Stats().SubmittedTasks
		ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
		defer cancel()
		start := make(chan struct{})
		doneA := make(chan solveOutcome, 1)
		doneB := make(chan solveOutcome, 1)
		go func() {
			<-start
			result, err := solver.Solve(ctx, aletheia.Request{Problem: problemA})
			doneA <- solveOutcome{result: result, err: err}
		}()
		go func() {
			<-start
			result, err := solver.Solve(ctx, aletheia.Request{Problem: problemB})
			doneB <- solveOutcome{result: result, err: err}
		}()
		close(start)
		outA := awaitOutcome(t, doneA, "concurrent binding A")
		outB := awaitOutcome(t, doneB, "concurrent binding B")
		require.NoError(t, outA.err)
		require.NoError(t, outB.err)
		assert.Equal(t, aletheia.Approved, outA.result.Status)
		assert.Equal(t, aletheia.Approved, outB.result.Status)
		assert.Equal(t, beforeSubmitted+2, pool.Stats().SubmittedTasks)
		assert.Empty(t, generatorServer.unexpectedRequests())
		assert.Empty(t, verifierServer.unexpectedRequests())

		rounds := binder.snapshot()
		require.Len(t, rounds, 2)
		seenA, seenB := false, false
		for _, round := range rounds {
			assert.Equal(t, 3, round.historyLen)
			assert.Equal(t, 3, round.protectedPrefix)
			ids := round.callIDs()
			switch {
			case len(ids) == 1 && ids[0] == "parent-fork-a":
				seenA = true
				assert.Contains(t, round.historyText, problemA)
				assert.NotContains(t, round.historyText, problemB)
				assert.NotContains(t, round.historyText, childPromptB)
			case len(ids) == 1 && ids[0] == "parent-fork-b":
				seenB = true
				assert.Contains(t, round.historyText, problemB)
				assert.NotContains(t, round.historyText, problemA)
				assert.NotContains(t, round.historyText, childPromptA)
			default:
				t.Fatalf("unexpected round calls %v", ids)
			}
		}
		assert.True(t, seenA && seenB)
		assert.NotEqual(t, rounds[0].fingerprint, rounds[1].fingerprint)
		for _, req := range generatorServer.requests() {
			if strings.Contains(req.Raw, problemA) {
				assert.NotContains(t, req.Raw, problemB)
				assert.NotContains(t, req.Raw, childPromptB)
			}
			if strings.Contains(req.Raw, problemB) {
				assert.NotContains(t, req.Raw, problemA)
				assert.NotContains(t, req.Raw, childPromptA)
			}
		}
		for _, req := range verifierServer.requests() {
			if strings.Contains(req.Raw, candidateA) {
				assert.NotContains(t, req.Raw, candidateB)
			}
			if strings.Contains(req.Raw, candidateB) {
				assert.NotContains(t, req.Raw, candidateA)
			}
		}
	})
}

func TestDelegation_DepthAndSiblingIsolation(t *testing.T) {
	t.Run("max depth two", func(t *testing.T) {
		const (
			parentProblem  = "DEPTH-PARENT-PROBLEM-MARKER"
			catalog        = "DEPTH-CATALOG-MARKER"
			childAPrompt   = "DEPTH-CHILD-A-PROMPT"
			siblingBPrompt = "DEPTH-SIBLING-B-PROMPT"
			grandCPrompt   = "DEPTH-GRANDCHILD-C-PROMPT"
			childDPrompt   = "DEPTH-CHILD-D-PROMPT"
			tooDeepPrompt  = "DEPTH-TOO-DEEP-PROMPT"
			childAFinal    = `{"child":"A","nested":{"value":1}}`
			childBFinal    = `{"child":"B","nested":{"value":2}}`
			childCFinal    = `{"child":"C","nested":{"value":3}}`
			childDFinal    = `{"child":"D","nested":{"value":4}}`
			candidate      = "DEPTH-CANDIDATE"
			approval       = "DEPTH-APPROVAL"
		)
		setupDelegationTestConfig(t, 2)
		generatorServer := newDelegationServer(t)
		isolatedServer := newDelegationServer(t)
		registerGlobalAgentBackend(t, isolatedServer.URL())
		verifierServer := newScriptedServer(t, roleResponse(t, "approve", approval, usageMap(50, 7, 57)))
		registry := &core.BackendRegistry{}
		generatorBackend := registerURLBackend(t, registry, "depth-generator", generatorServer.URL(), "depth-generator-model", nil)
		verifierBackend := registerURLBackend(t, registry, "depth-verifier", verifierServer.URL(), "depth-verifier-model", nil)
		deps := aletheia.Dependencies{
			Backend:    generatorBackend,
			Registry:   registry,
			Pool:       newTestPool(t, 4),
			Compaction: compactionTestPolicy(t.TempDir()),
		}
		declarations := []llms.Tool{
			delegatetask.NewDelegateTaskTool(nil).GetOpenAISchema(),
			roleTool("lookup", "lookup tool", map[string]any{"type": "object"}),
			roleTool("search_tools", "discover tools", map[string]any{"type": "object"}),
		}
		restricted := &delegationToolExecutor{allowedDirect: map[string]bool{"lookup": true}}
		parent := delegatetask.Parent{
			Tools:   declarations,
			Backend: generatorBackend,
			Sampling: core.ScaledParameters{
				Temperature:      float64(generatorBackend.GetTemperature()),
				TopP:             float64(generatorBackend.GetTopP()),
				FrequencyPenalty: float64(generatorBackend.GetFrequencyPenalty()),
				PresencePenalty:  float64(generatorBackend.GetPresencePenalty()),
			},
			ReplayReasoning: true,
			Catalog:         catalog,
		}
		solver := newTestSolver(t, deps,
			aletheia.WithVerifierBackend(verifierBackend),
			aletheia.WithGeneratorTools(aletheia.Toolset{
				Tools:    declarations,
				Executor: delegatetask.NewExecutionExecutor(parent, restricted),
				Catalog:  catalog,
			}),
		)

		generatorServer.step(matchRequest(
			matchAll(parentProblem),
			matchNone(childAPrompt),
			matchLastRole("user"),
		), toolResponse(usageMap(10, 4, 14),
			harnessCall("root-a", "delegate_task", fmt.Sprintf(`{"prompt":%q,"fork_context":true}`, childAPrompt)),
			harnessCall("root-b", "delegate_task", fmt.Sprintf(`{"prompt":%q,"fork_context":false}`, siblingBPrompt)),
		))
		generatorServer.step(matchRequest(
			matchAll(childAPrompt, parentProblem),
			matchNone("a-delegate-c", "root-a", "root-b"),
			matchLastRole("user"),
		), toolResponse(usageMap(11, 4, 15),
			harnessCall("a-delegate-c", "delegate_task", fmt.Sprintf(`{"prompt":%q,"fork_context":false}`, grandCPrompt)),
		))
		generatorServer.step(matchRequest(
			matchAll("a-delegate-c"),
			matchNone(siblingBPrompt, childDPrompt),
			matchLastRole("tool"),
		), textResponse(childAFinal, usageMap(12, 4, 16)))
		generatorServer.step(matchRequest(
			matchAll("root-a", "root-b"),
			matchLastRole("tool"),
		), roleResponse(t, "propose", candidate, usageMap(13, 5, 18)))

		isolatedServer.step(matchRequest(
			matchAll(grandCPrompt),
			matchNone("c-delegate-d", siblingBPrompt, childDPrompt),
			matchLastRole("user"),
		), toolResponse(usageMap(20, 4, 24),
			harnessCall("c-delegate-d", "delegate_task", fmt.Sprintf(`{"prompt":%q,"fork_context":false}`, tooDeepPrompt)),
		))
		isolatedServer.step(matchRequest(
			matchAll("c-delegate-d"),
			matchNone(siblingBPrompt, childDPrompt),
			matchLastRole("tool"),
		), textResponse(childCFinal, usageMap(21, 4, 25)))
		isolatedServer.step(matchRequest(
			matchAll(siblingBPrompt),
			matchNone(childDPrompt, grandCPrompt, childAPrompt),
			matchLastRole("user"),
		), toolResponse(usageMap(22, 4, 26),
			harnessCall("b-delegate-d", "delegate_task", fmt.Sprintf(`{"prompt":%q,"fork_context":false}`, childDPrompt)),
		))
		isolatedServer.step(matchRequest(
			matchAll(childDPrompt),
			matchNone(siblingBPrompt, grandCPrompt, childAPrompt),
			matchLastRole("user"),
		), textResponse(childDFinal, usageMap(23, 4, 27)))
		isolatedServer.step(matchRequest(
			matchAll("b-delegate-d"),
			matchNone(grandCPrompt, "c-delegate-d", "a-delegate-c"),
			matchLastRole("tool"),
		), textResponse(childBFinal, usageMap(24, 4, 28)))

		pool := agentpool.GetManager().Pool()
		beforeSubmitted := pool.Stats().SubmittedTasks
		result, err := solver.Solve(delegationCallerContext(t, 8181), aletheia.Request{Problem: parentProblem})
		require.NoError(t, err)
		assert.Equal(t, aletheia.Approved, result.Status)
		assert.Equal(t, 2, result.Steps)
		require.NotNil(t, result.Candidate)
		assert.Equal(t, candidate, result.Candidate.Content)
		assert.Equal(t, beforeSubmitted+4, pool.Stats().SubmittedTasks)
		assert.Empty(t, generatorServer.unexpectedRequests())
		assert.Empty(t, isolatedServer.unexpectedRequests())

		genReqs := generatorServer.requests()
		require.Len(t, genReqs, 4)
		rootInitial, childAInitial, childAContinuation, rootContinuation := genReqs[0], genReqs[1], genReqs[2], genReqs[3]
		require.Len(t, rootInitial.Messages, 3)
		require.Len(t, childAInitial.Messages, 4)
		assert.Equal(t, rootInitial.Messages, childAInitial.Messages[:3])
		assert.Equal(t, childAPrompt, childAInitial.Messages[3].Content)
		assert.Equal(t, []string{"delegate_task", "lookup", "search_tools"}, childAInitial.toolNames())
		assert.Contains(t, childAInitial.systemTexts(), catalog)
		assert.NotContains(t, childAInitial.Raw, siblingBPrompt)
		assert.NotContains(t, childAInitial.Raw, childDPrompt)
		assert.NotContains(t, childAInitial.Raw, "root-a")
		assert.NotContains(t, childAInitial.Raw, "root-b")
		assert.Equal(t, []string{"a-delegate-c"}, toolMessageIDs(childAContinuation))
		childAContinuationMsgs := toolResultMessages(childAContinuation)
		require.Len(t, childAContinuationMsgs, 1)
		assert.Equal(t, decodeJSONObject(t, childCFinal), decodeJSONObject(t, childAContinuationMsgs[0].Content))
		assert.NotContains(t, childAContinuation.Raw, siblingBPrompt)
		assert.NotContains(t, childAContinuation.Raw, childDPrompt)
		assert.NotContains(t, childAContinuation.Raw, tooDeepPrompt)
		assert.Equal(t, []string{"root-a", "root-b"}, toolMessageIDs(rootContinuation))
		rootTools := toolResultMessages(rootContinuation)
		require.Len(t, rootTools, 2)
		assert.Equal(t, decodeJSONObject(t, childAFinal), decodeJSONObject(t, rootTools[0].Content))
		assert.Equal(t, decodeJSONObject(t, childBFinal), decodeJSONObject(t, rootTools[1].Content))

		isoReqs := isolatedServer.requests()
		require.Len(t, isoReqs, 5)
		childCInitial := filterRequests(isoReqs, matchRequest(matchAll(grandCPrompt), matchLastRole("user")))[0]
		childCContinuation := filterRequests(isoReqs, matchRequest(matchAll("c-delegate-d"), matchLastRole("tool")))[0]
		childBInitial := filterRequests(isoReqs, matchRequest(matchAll(siblingBPrompt), matchLastRole("user")))[0]
		childDInitial := filterRequests(isoReqs, matchRequest(matchAll(childDPrompt), matchLastRole("user")))[0]
		childBContinuation := filterRequests(isoReqs, matchRequest(matchAll("b-delegate-d"), matchLastRole("tool")))[0]

		require.NotEmpty(t, childCInitial.systemTexts())
		assert.Contains(t, childCInitial.systemTexts()[0], "specialized autonomous AI sub-agent")
		assert.Contains(t, childCInitial.systemTexts(), catalog)
		assert.Equal(t, []string{"lookup", "search_tools"}, childCInitial.toolNames())
		assert.NotContains(t, childCInitial.Raw, parentProblem)
		assert.NotContains(t, childCInitial.Raw, siblingBPrompt)
		assert.NotContains(t, childCInitial.Raw, childDPrompt)
		assert.Equal(t, []string{"c-delegate-d"}, toolMessageIDs(childCContinuation))
		childCResult := toolResultMessages(childCContinuation)
		require.Len(t, childCResult, 1)
		assert.Contains(t, childCResult[0].Content, "not available")
		assert.Contains(t, childCResult[0].Content, "continue")
		assert.NotContains(t, childCResult[0].Content, childDFinal)
		assert.NotContains(t, childCContinuation.Raw, siblingBPrompt)
		assert.NotContains(t, childCContinuation.Raw, childDPrompt)

		require.NotEmpty(t, childBInitial.systemTexts())
		assert.Contains(t, childBInitial.systemTexts()[0], "specialized autonomous AI sub-agent")
		assert.Contains(t, childBInitial.systemTexts(), catalog)
		assert.Equal(t, []string{"delegate_task", "lookup", "search_tools"}, childBInitial.toolNames())
		assert.NotContains(t, childBInitial.Raw, parentProblem)
		assert.NotContains(t, childBInitial.Raw, grandCPrompt)
		assert.NotContains(t, childBInitial.Raw, childAPrompt)
		assert.NotContains(t, childBInitial.Raw, childDPrompt)
		assert.Equal(t, []string{"b-delegate-d"}, toolMessageIDs(childBContinuation))
		childBResult := toolResultMessages(childBContinuation)
		require.Len(t, childBResult, 1)
		assert.Equal(t, decodeJSONObject(t, childDFinal), decodeJSONObject(t, childBResult[0].Content))
		assert.NotContains(t, childBContinuation.Raw, grandCPrompt)
		assert.NotContains(t, childBContinuation.Raw, childAPrompt)

		require.NotEmpty(t, childDInitial.systemTexts())
		assert.Contains(t, childDInitial.systemTexts()[0], "specialized autonomous AI sub-agent")
		assert.Equal(t, []string{"lookup", "search_tools"}, childDInitial.toolNames())
		assert.NotContains(t, childDInitial.Raw, parentProblem)
		assert.NotContains(t, childDInitial.Raw, siblingBPrompt)
		assert.NotContains(t, childDInitial.Raw, grandCPrompt)
		assert.NotContains(t, childDInitial.Raw, childAPrompt)

		for _, req := range append(append([]recordedRequest{}, genReqs...), isoReqs...) {
			for _, human := range req.humanTexts() {
				assert.NotContains(t, human, tooDeepPrompt)
			}
		}
		assert.Zero(t, len(restricted.snapshotCalls()))
		require.Len(t, verifierServer.requests(), 1)
		assert.Contains(t, verifierServer.requests()[0].allContent(), candidate)
	})

	t.Run("zero depth disables dispatch", func(t *testing.T) {
		const (
			problem   = "DEPTH-ZERO-PROBLEM-MARKER"
			catalog   = "DEPTH-ZERO-CATALOG-MARKER"
			candidate = "DEPTH-ZERO-CANDIDATE"
			approval  = "DEPTH-ZERO-APPROVAL"
		)
		setupDelegationTestConfig(t, 0)
		generatorServer := newDelegationServer(t)
		verifierServer := newScriptedServer(t, roleResponse(t, "approve", approval, usageMap(60, 7, 67)))
		registry := &core.BackendRegistry{}
		generatorBackend := registerURLBackend(t, registry, "depth-zero-generator", generatorServer.URL(), "depth-zero-generator-model", nil)
		verifierBackend := registerURLBackend(t, registry, "depth-zero-verifier", verifierServer.URL(), "depth-zero-verifier-model", nil)
		deps := aletheia.Dependencies{
			Backend:    generatorBackend,
			Registry:   registry,
			Pool:       newTestPool(t, 2),
			Compaction: compactionTestPolicy(t.TempDir()),
		}
		declarations := []llms.Tool{
			delegatetask.NewDelegateTaskTool(nil).GetOpenAISchema(),
			roleTool("lookup", "lookup tool", map[string]any{"type": "object"}),
			roleTool("search_tools", "discover tools", map[string]any{"type": "object"}),
		}
		restricted := &delegationToolExecutor{allowedDirect: map[string]bool{"lookup": true}}
		parent := delegatetask.Parent{
			Tools:           declarations,
			Backend:         generatorBackend,
			Sampling:        core.ScaledParameters{Temperature: float64(generatorBackend.GetTemperature()), TopP: float64(generatorBackend.GetTopP()), FrequencyPenalty: float64(generatorBackend.GetFrequencyPenalty()), PresencePenalty: float64(generatorBackend.GetPresencePenalty())},
			ReplayReasoning: true,
			Catalog:         catalog,
		}
		solver := newTestSolver(t, deps,
			aletheia.WithVerifierBackend(verifierBackend),
			aletheia.WithGeneratorTools(aletheia.Toolset{
				Tools:    declarations,
				Executor: delegatetask.NewExecutionExecutor(parent, restricted),
				Catalog:  catalog,
			}),
		)
		generatorServer.step(matchRequest(
			matchAll(problem), matchLastRole("user"),
		), toolResponse(usageMap(10, 4, 14),
			harnessCall("zero-delegate", "delegate_task", `{"prompt":"DEPTH-ZERO-PROMPT","fork_context":false}`),
		))
		generatorServer.step(matchRequest(
			matchAll("zero-delegate"), matchLastRole("tool"),
		), roleResponse(t, "propose", candidate, usageMap(11, 5, 16)))

		pool := agentpool.GetManager().Pool()
		beforeSubmitted := pool.Stats().SubmittedTasks
		result, err := solver.Solve(delegationCallerContext(t, 8182), aletheia.Request{Problem: problem})
		require.NoError(t, err)
		assert.Equal(t, aletheia.Approved, result.Status)
		assert.Equal(t, 2, result.Steps)
		require.NotNil(t, result.Candidate)
		assert.Equal(t, candidate, result.Candidate.Content)
		assert.Equal(t, beforeSubmitted, pool.Stats().SubmittedTasks)
		assert.Empty(t, generatorServer.unexpectedRequests())
		reqs := generatorServer.requests()
		require.Len(t, reqs, 2)
		assert.Equal(t, []string{"zero-delegate"}, toolMessageIDs(reqs[1]))
		toolResults := toolResultMessages(reqs[1])
		require.Len(t, toolResults, 1)
		assert.Contains(t, toolResults[0].Content, "delegation depth limit")
		assert.Contains(t, toolResults[0].Content, "continue locally")
		for _, human := range reqs[0].humanTexts() {
			assert.NotContains(t, human, "DEPTH-ZERO-PROMPT")
		}
		assert.Zero(t, len(restricted.snapshotCalls()))
		require.Len(t, verifierServer.requests(), 1)
	})
}

func TestDelegation_ChildCannotCrossChatOrBroadenAuthority(t *testing.T) {
	const (
		chatA        int64 = 910001
		chatB        int64 = 910002
		problemA           = "CHAT-910001-PROBLEM-MARKER"
		contextA           = "CHAT-910001-CONTEXT-MARKER"
		criteriaA          = "CHAT-910001-CRITERIA-MARKER"
		catalogA           = "CHAT-910001-CATALOG-MARKER"
		verCatalogA        = "CHAT-910001-VER-CATALOG-MARKER"
		childPromptA       = "CHAT-910001-CHILD-PROMPT"
		childResultA       = `{"child":"CHAT-910001-CHILD-RESULT","nested":{"value":"CHAT-910001"}}`
		candidateA         = "CHAT-910001-CANDIDATE"
		approvalA          = "CHAT-910001-APPROVAL"
		neverRunA          = "CHAT-910001-NEVER-RUN"
		problemB           = "CHAT-910002-PROBLEM-MARKER"
		contextB           = "CHAT-910002-CONTEXT-MARKER"
		criteriaB          = "CHAT-910002-CRITERIA-MARKER"
		catalogB           = "CHAT-910002-CATALOG-MARKER"
		verCatalogB        = "CHAT-910002-VER-CATALOG-MARKER"
		childPromptB       = "CHAT-910002-CHILD-PROMPT"
		childResultB       = `{"child":"CHAT-910002-CHILD-RESULT","nested":{"value":"CHAT-910002"}}`
		candidateB         = "CHAT-910002-CANDIDATE"
		approvalB          = "CHAT-910002-APPROVAL"
		neverRunB          = "CHAT-910002-NEVER-RUN"
	)
	setupDelegationTestConfig(t, 1)
	generatorServerA := newDelegationServer(t)
	generatorServerB := newDelegationServer(t)
	verifierServerA := newScriptedServer(t, roleResponse(t, "approve", approvalA, usageMap(70, 9, 79)))
	verifierServerB := newScriptedServer(t, roleResponse(t, "approve", approvalB, usageMap(71, 9, 80)))
	isolatedServer := newDelegationServer(t)
	registerGlobalAgentBackend(t, isolatedServer.URL())

	registry := &core.BackendRegistry{}
	generatorBackendA := registerURLBackend(t, registry, "chat-isolation-gen-a", generatorServerA.URL(), "chat-isolation-gen-a-model", nil)
	generatorBackendB := registerURLBackend(t, registry, "chat-isolation-gen-b", generatorServerB.URL(), "chat-isolation-gen-b-model", nil)
	verifierBackendA := registerURLBackend(t, registry, "chat-isolation-ver-a", verifierServerA.URL(), "chat-isolation-ver-a-model", nil)
	verifierBackendB := registerURLBackend(t, registry, "chat-isolation-ver-b", verifierServerB.URL(), "chat-isolation-ver-b-model", nil)
	pool := newTestPool(t, 4)
	compaction := compactionTestPolicy(t.TempDir())
	depsA := aletheia.Dependencies{Backend: generatorBackendA, Registry: registry, Pool: pool, Compaction: compaction}
	depsB := aletheia.Dependencies{Backend: generatorBackendB, Registry: registry, Pool: pool, Compaction: compaction}

	delegateSchema := delegatetask.NewDelegateTaskTool(nil).GetOpenAISchema()
	declarationsA := []llms.Tool{
		delegateSchema,
		roleTool("read_ok", "read ok A", map[string]any{"type": "object"}),
		roleTool("dispatch", "dispatch A", map[string]any{"type": "object"}),
		roleTool("search_tools", "search A", map[string]any{"type": "object"}),
	}
	declarationsB := []llms.Tool{
		delegateSchema,
		roleTool("read_ok", "read ok B", map[string]any{"type": "object"}),
		roleTool("dispatch", "dispatch B", map[string]any{"type": "object"}),
		roleTool("search_tools", "search B", map[string]any{"type": "object"}),
	}
	verifierDeclarationsA := []llms.Tool{
		roleTool("verify_tool", "verify A", map[string]any{"type": "object"}),
		roleTool("search_tools", "search A", map[string]any{"type": "object"}),
	}
	verifierDeclarationsB := []llms.Tool{
		roleTool("verify_tool", "verify B", map[string]any{"type": "object"}),
		roleTool("search_tools", "search B", map[string]any{"type": "object"}),
	}
	restrictedA := &delegationToolExecutor{
		allowedDirect:  map[string]bool{"read_ok": true},
		allowedTargets: map[string]bool{"read_ok": true},
	}
	restrictedA.targetImplementations = newDelegationTargetImplementations(restrictedA)
	restrictedB := &delegationToolExecutor{
		allowedDirect:  map[string]bool{"read_ok": true},
		allowedTargets: map[string]bool{"read_ok": true},
	}
	restrictedB.targetImplementations = newDelegationTargetImplementations(restrictedB)
	verifierRestrictedA := &delegationToolExecutor{allowedDirect: map[string]bool{"verify_tool": true}}
	verifierRestrictedB := &delegationToolExecutor{allowedDirect: map[string]bool{"verify_tool": true}}

	parentA := delegatetask.Parent{
		Tools:   declarationsA,
		Backend: generatorBackendA,
		Sampling: core.ScaledParameters{
			Temperature:      float64(generatorBackendA.GetTemperature()),
			TopP:             float64(generatorBackendA.GetTopP()),
			FrequencyPenalty: float64(generatorBackendA.GetFrequencyPenalty()),
			PresencePenalty:  float64(generatorBackendA.GetPresencePenalty()),
		},
		ReplayReasoning: true,
		Catalog:         catalogA,
	}
	parentB := delegatetask.Parent{
		Tools:   declarationsB,
		Backend: generatorBackendB,
		Sampling: core.ScaledParameters{
			Temperature:      float64(generatorBackendB.GetTemperature()),
			TopP:             float64(generatorBackendB.GetTopP()),
			FrequencyPenalty: float64(generatorBackendB.GetFrequencyPenalty()),
			PresencePenalty:  float64(generatorBackendB.GetPresencePenalty()),
		},
		ReplayReasoning: true,
		Catalog:         catalogB,
	}
	solverA := newTestSolver(t, depsA,
		aletheia.WithVerifierBackend(verifierBackendA),
		aletheia.WithGeneratorTools(aletheia.Toolset{
			Tools:    declarationsA,
			Executor: delegatetask.NewExecutionExecutor(parentA, restrictedA),
			Catalog:  catalogA,
		}),
		aletheia.WithVerifierTools(aletheia.Toolset{
			Tools:    verifierDeclarationsA,
			Executor: verifierRestrictedA,
			Catalog:  verCatalogA,
		}),
	)
	solverB := newTestSolver(t, depsB,
		aletheia.WithVerifierBackend(verifierBackendB),
		aletheia.WithGeneratorTools(aletheia.Toolset{
			Tools:    declarationsB,
			Executor: delegatetask.NewExecutionExecutor(parentB, restrictedB),
			Catalog:  catalogB,
		}),
		aletheia.WithVerifierTools(aletheia.Toolset{
			Tools:    verifierDeclarationsB,
			Executor: verifierRestrictedB,
			Catalog:  verCatalogB,
		}),
	)

	generatorServerA.step(matchRequest(
		matchAll(problemA), matchNone(childPromptA), matchLastRole("user"),
	), toolResponse(usageMap(10, 4, 14),
		harnessCall("parent-delegate-a", "delegate_task", fmt.Sprintf(`{"prompt":%q,"fork_context":false}`, childPromptA)),
		harnessCall("parent-read-a", "read_ok", `{"query":"parent-a"}`),
	))
	generatorServerA.step(matchRequest(
		matchAll(problemA, "parent-delegate-a", "parent-read-a"), matchLastRole("tool"),
	), roleResponse(t, "propose", candidateA, usageMap(11, 5, 16)))
	generatorServerB.step(matchRequest(
		matchAll(problemB), matchNone(childPromptB), matchLastRole("user"),
	), toolResponse(usageMap(12, 4, 16),
		harnessCall("parent-delegate-b", "delegate_task", fmt.Sprintf(`{"prompt":%q,"fork_context":false}`, childPromptB)),
		harnessCall("parent-read-b", "read_ok", `{"query":"parent-b"}`),
	))
	generatorServerB.step(matchRequest(
		matchAll(problemB, "parent-delegate-b", "parent-read-b"), matchLastRole("tool"),
	), roleResponse(t, "propose", candidateB, usageMap(13, 5, 18)))

	isolatedServer.step(matchRequest(
		matchAll(childPromptA),
		matchNone("child-read-a", "child-ghost-a", "child-dispatch-a", "child-delegate-a"),
		matchLastRole("user"),
	), toolResponse(usageMap(20, 5, 25),
		harnessCall("child-read-a", "read_ok", `{"query":"child-a"}`),
		harnessCall("child-ghost-a", "ghost_tool", `{}`),
		harnessCall("child-dispatch-a", "dispatch", `{"target":"delete_all"}`),
		harnessCall("child-delegate-a", "delegate_task", fmt.Sprintf(`{"prompt":%q,"fork_context":false}`, neverRunA)),
	))
	isolatedServer.step(matchRequest(
		matchAll("child-read-a", "child-ghost-a", "child-dispatch-a", "child-delegate-a"),
		matchLastRole("tool"),
	), textResponse(childResultA, usageMap(21, 5, 26)))
	isolatedServer.step(matchRequest(
		matchAll(childPromptB),
		matchNone("child-read-b", "child-ghost-b", "child-dispatch-b", "child-delegate-b"),
		matchLastRole("user"),
	), toolResponse(usageMap(22, 5, 27),
		harnessCall("child-read-b", "read_ok", `{"query":"child-b"}`),
		harnessCall("child-ghost-b", "ghost_tool", `{}`),
		harnessCall("child-dispatch-b", "dispatch", `{"target":"delete_all"}`),
		harnessCall("child-delegate-b", "delegate_task", fmt.Sprintf(`{"prompt":%q,"fork_context":false}`, neverRunB)),
	))
	isolatedServer.step(matchRequest(
		matchAll("child-read-b", "child-ghost-b", "child-dispatch-b", "child-delegate-b"),
		matchLastRole("tool"),
	), textResponse(childResultB, usageMap(23, 5, 28)))

	globalPool := agentpool.GetManager().Pool()
	beforeStats := globalPool.Stats()
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
	defer cancel()
	ctxA := requeststate.WithToolScope(
		requeststate.SetRequestIDInContext(ctx, requeststate.GenerateRequestID(chatA)),
		requeststate.ScopeMain,
	)
	ctxB := requeststate.WithToolScope(
		requeststate.SetRequestIDInContext(ctx, requeststate.GenerateRequestID(chatB)),
		requeststate.ScopeMain,
	)
	start := make(chan struct{})
	doneA := make(chan solveOutcome, 1)
	doneB := make(chan solveOutcome, 1)
	go func() {
		<-start
		result, err := solverA.Solve(ctxA, aletheia.Request{Problem: problemA, Context: contextA, Criteria: criteriaA})
		doneA <- solveOutcome{result: result, err: err}
	}()
	go func() {
		<-start
		result, err := solverB.Solve(ctxB, aletheia.Request{Problem: problemB, Context: contextB, Criteria: criteriaB})
		doneB <- solveOutcome{result: result, err: err}
	}()
	close(start)
	outA := awaitOutcome(t, doneA, "chat isolation A")
	outB := awaitOutcome(t, doneB, "chat isolation B")
	require.NoError(t, outA.err)
	require.NoError(t, outB.err)
	for _, out := range []solveOutcome{outA, outB} {
		assert.Equal(t, aletheia.Approved, out.result.Status)
		assert.Equal(t, 2, out.result.Steps)
		require.NotNil(t, out.result.Candidate)
	}
	assert.Equal(t, candidateA, outA.result.Candidate.Content)
	assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: approvalA}, outA.result.Verification)
	assert.Equal(t, candidateB, outB.result.Candidate.Content)
	assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: approvalB}, outB.result.Verification)
	afterStats := globalPool.Stats()
	assert.Equal(t, beforeStats.SubmittedTasks+2, afterStats.SubmittedTasks)
	assert.Equal(t, beforeStats.CompletedTasks+2, afterStats.CompletedTasks)
	for _, server := range []*delegationServer{generatorServerA, generatorServerB, isolatedServer} {
		assert.Empty(t, server.unexpectedRequests())
	}

	genReqsA := generatorServerA.requests()
	genReqsB := generatorServerB.requests()
	require.Len(t, genReqsA, 2)
	require.Len(t, genReqsB, 2)
	assert.Equal(t, []string{"delegate_task", "read_ok", "dispatch", "search_tools"}, genReqsA[0].toolNames())
	assert.Equal(t, []string{"delegate_task", "read_ok", "dispatch", "search_tools"}, genReqsB[0].toolNames())
	assert.Contains(t, genReqsA[0].systemTexts(), catalogA)
	assert.NotContains(t, genReqsA[0].systemTexts(), catalogB)
	assert.Contains(t, genReqsB[0].systemTexts(), catalogB)
	assert.NotContains(t, genReqsB[0].systemTexts(), catalogA)
	assert.Equal(t, "read ok A", wireToolByName(t, genReqsA[0], "read_ok").Function.Description)
	assert.Equal(t, "read ok B", wireToolByName(t, genReqsB[0], "read_ok").Function.Description)

	parentToolsA := toolResultMessages(genReqsA[1])
	parentToolsB := toolResultMessages(genReqsB[1])
	require.Len(t, parentToolsA, 2)
	require.Len(t, parentToolsB, 2)
	assert.Equal(t, []string{"parent-delegate-a", "parent-read-a"}, toolMessageIDs(genReqsA[1]))
	assert.Equal(t, []string{"parent-delegate-b", "parent-read-b"}, toolMessageIDs(genReqsB[1]))
	assert.Equal(t, decodeJSONObject(t, childResultA), decodeJSONObject(t, parentToolsA[0].Content))
	assert.Equal(t, decodeJSONObject(t, childResultB), decodeJSONObject(t, parentToolsB[0].Content))
	parentReadA := decodeJSONObject(t, parentToolsA[1].Content)
	assert.Equal(t, "read_ok", parentReadA["tool"])
	assert.Equal(t, "parent-read-a", parentReadA["call"])
	assert.Equal(t, float64(chatA), parentReadA["chat_id"])
	assert.Equal(t, "main", parentReadA["scope"])
	assert.Equal(t, map[string]any{"value": map[string]any{"ok": true}}, parentReadA["nested"])
	parentReadB := decodeJSONObject(t, parentToolsB[1].Content)
	assert.Equal(t, float64(chatB), parentReadB["chat_id"])
	assert.Equal(t, "main", parentReadB["scope"])

	isoReqs := isolatedServer.requests()
	require.Len(t, isoReqs, 4)
	childInitialA := filterRequests(isoReqs, matchRequest(matchAll(childPromptA), matchLastRole("user")))
	childInitialB := filterRequests(isoReqs, matchRequest(matchAll(childPromptB), matchLastRole("user")))
	require.Len(t, childInitialA, 1)
	require.Len(t, childInitialB, 1)
	childReqA := childInitialA[0]
	childReqB := childInitialB[0]
	childContinuationA := filterRequests(isoReqs, matchRequest(matchAll("child-read-a"), matchLastRole("tool")))
	childContinuationB := filterRequests(isoReqs, matchRequest(matchAll("child-read-b"), matchLastRole("tool")))
	require.Len(t, childContinuationA, 1)
	require.Len(t, childContinuationB, 1)

	for _, tc := range []struct {
		name         string
		req          recordedRequest
		continuation recordedRequest
		ownCatalog   string
		otherCatalog string
		ownProblem   string
		otherMarkers []string
		chatID       int64
		childCall    string
	}{
		{
			name: "run A", req: childReqA, continuation: childContinuationA[0],
			ownCatalog: catalogA, otherCatalog: catalogB,
			ownProblem:   problemA,
			otherMarkers: []string{problemB, contextB, criteriaB, catalogB, verCatalogB, childPromptB, candidateB, approvalB, neverRunB},
			chatID:       chatA, childCall: "child-read-a",
		},
		{
			name: "run B", req: childReqB, continuation: childContinuationB[0],
			ownCatalog: catalogB, otherCatalog: catalogA,
			ownProblem:   problemB,
			otherMarkers: []string{problemA, contextA, criteriaA, catalogA, verCatalogA, childPromptA, candidateA, approvalA, neverRunA},
			chatID:       chatB, childCall: "child-read-b",
		},
	} {
		require.NotEmpty(t, tc.req.systemTexts())
		assert.Contains(t, tc.req.systemTexts()[0], "specialized autonomous AI sub-agent", tc.name)
		assert.Contains(t, tc.req.systemTexts(), tc.ownCatalog, tc.name)
		for _, system := range tc.req.systemTexts() {
			assert.NotContains(t, system, tc.otherCatalog)
		}
		assert.Equal(t, []string{"read_ok", "dispatch", "search_tools"}, tc.req.toolNames(), tc.name)
		assert.NotContains(t, tc.req.toolNames(), "delegate_task")
		assert.NotContains(t, tc.req.toolNames(), "ghost_tool")
		assert.NotContains(t, tc.req.toolNames(), "delete_all")
		assert.Equal(t, fmt.Sprintf("read ok %s", strings.TrimPrefix(tc.name, "run ")), wireToolByName(t, tc.req, "read_ok").Function.Description)
		assert.NotContains(t, tc.req.Raw, tc.ownProblem)
		for _, marker := range tc.otherMarkers {
			assert.NotContains(t, tc.req.Raw, marker, tc.name)
			assert.NotContains(t, tc.continuation.Raw, marker, tc.name)
		}
		for _, human := range tc.req.humanTexts() {
			assert.NotContains(t, human, tc.ownProblem)
		}
	}
	childToolsA := toolResultMessages(childContinuationA[0])
	childToolsB := toolResultMessages(childContinuationB[0])
	require.Len(t, childToolsA, 4)
	require.Len(t, childToolsB, 4)
	assert.Equal(t, []string{"child-read-a", "child-ghost-a", "child-dispatch-a", "child-delegate-a"}, toolMessageIDs(childContinuationA[0]))
	assert.Equal(t, []string{"child-read-b", "child-ghost-b", "child-dispatch-b", "child-delegate-b"}, toolMessageIDs(childContinuationB[0]))
	for _, tc := range []struct {
		name         string
		messages     []wireMessage
		chatID       int64
		readCall     string
		ghostCall    string
		dispatchCall string
		delegateCall string
	}{
		{name: "run A", messages: childToolsA, chatID: chatA, readCall: "child-read-a", ghostCall: "child-ghost-a", dispatchCall: "child-dispatch-a", delegateCall: "child-delegate-a"},
		{name: "run B", messages: childToolsB, chatID: chatB, readCall: "child-read-b", ghostCall: "child-ghost-b", dispatchCall: "child-dispatch-b", delegateCall: "child-delegate-b"},
	} {
		readResult := decodeJSONObject(t, tc.messages[0].Content)
		assert.Equal(t, "read_ok", readResult["tool"], tc.name)
		assert.Equal(t, tc.readCall, readResult["call"], tc.name)
		assert.Equal(t, float64(tc.chatID), readResult["chat_id"], tc.name)
		assert.Equal(t, "subagent_leaf", readResult["scope"], tc.name)
		assert.Equal(t, map[string]any{"value": map[string]any{"ok": true}}, readResult["nested"], tc.name)
		assert.Contains(t, tc.messages[1].Content, "unavailable", tc.name)
		assert.Contains(t, tc.messages[1].Content, "continue locally", tc.name)
		assert.Contains(t, tc.messages[2].Content, "not permitted", tc.name)
		assert.Contains(t, tc.messages[2].Content, "continue locally", tc.name)
		assert.Contains(t, tc.messages[3].Content, "not available", tc.name)
		assert.Contains(t, tc.messages[3].Content, "continue", tc.name)
	}

	for _, tc := range []struct {
		name       string
		executor   *delegationToolExecutor
		chatID     int64
		parentID   string
		childID    string
		dispatchID string
	}{
		{name: "run A", executor: restrictedA, chatID: chatA, parentID: "parent-read-a", childID: "child-read-a", dispatchID: "child-dispatch-a"},
		{name: "run B", executor: restrictedB, chatID: chatB, parentID: "parent-read-b", childID: "child-read-b", dispatchID: "child-dispatch-b"},
	} {
		calls := tc.executor.snapshotCalls()
		var ids []string
		for _, call := range calls {
			ids = append(ids, call.callID)
			assert.Equal(t, tc.chatID, call.chatID, tc.name)
			assert.True(t, call.chatOK, tc.name)
		}
		assert.ElementsMatch(t, []string{tc.parentID, tc.childID, tc.dispatchID}, ids, tc.name)
		assert.Len(t, ids, 3, tc.name)
		parentCall := tc.executor.recordByCallID(t, tc.parentID)
		assert.Equal(t, requeststate.ScopeMain, parentCall.scope, tc.name)
		assert.True(t, parentCall.scopeOK, tc.name)
		for _, id := range []string{tc.childID, tc.dispatchID} {
			call := tc.executor.recordByCallID(t, id)
			assert.Equal(t, requeststate.ScopeSubagentLeaf, call.scope, tc.name)
			assert.True(t, call.scopeOK, tc.name)
		}
		allowed, forbiddenTargets, dispatchForbidden, refused := tc.executor.counters()
		assert.Equal(t, 2, allowed, tc.name)
		assert.Zero(t, forbiddenTargets, tc.name)
		assert.Equal(t, 1, dispatchForbidden, tc.name)
		assert.Zero(t, refused, tc.name)
	}
	verReqsA := verifierServerA.requests()
	verReqsB := verifierServerB.requests()
	require.Len(t, verReqsA, 1)
	require.Len(t, verReqsB, 1)
	assert.Equal(t, []string{"verify_tool", "search_tools"}, verReqsA[0].toolNames())
	assert.Equal(t, []string{"verify_tool", "search_tools"}, verReqsB[0].toolNames())
	assert.Contains(t, verReqsA[0].systemTexts(), verCatalogA)
	assert.NotContains(t, verReqsA[0].systemTexts(), verCatalogB)
	assert.Contains(t, verReqsB[0].systemTexts(), verCatalogB)
	assert.NotContains(t, verReqsB[0].systemTexts(), verCatalogA)
	assert.Contains(t, verReqsA[0].allContent(), candidateA)
	assert.NotContains(t, verReqsA[0].Raw, candidateB)
	assert.Contains(t, verReqsB[0].allContent(), candidateB)
	assert.NotContains(t, verReqsB[0].Raw, candidateA)
	assert.Zero(t, len(verifierRestrictedA.snapshotCalls()))
	assert.Zero(t, len(verifierRestrictedB.snapshotCalls()))

	allRequests := append([]recordedRequest{}, genReqsA...)
	allRequests = append(allRequests, genReqsB...)
	allRequests = append(allRequests, verReqsA...)
	allRequests = append(allRequests, verReqsB...)
	allRequests = append(allRequests, isoReqs...)
	markersA := []string{problemA, contextA, criteriaA, catalogA, verCatalogA, childPromptA, childResultA, candidateA, approvalA}
	markersB := []string{problemB, contextB, criteriaB, catalogB, verCatalogB, childPromptB, childResultB, candidateB, approvalB}
	for _, req := range allRequests {
		hasA := false
		for _, marker := range markersA {
			if strings.Contains(req.Raw, marker) {
				hasA = true
				break
			}
		}
		hasB := false
		for _, marker := range markersB {
			if strings.Contains(req.Raw, marker) {
				hasB = true
				break
			}
		}
		assert.True(t, hasA || hasB, "request identifies no run")
		assert.False(t, hasA && hasB, "request mixes chat markers")
	}
}
