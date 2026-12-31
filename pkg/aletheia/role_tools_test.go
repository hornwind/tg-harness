package aletheia_test

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/pkg/aletheia"
	"github.com/hornwind/tg-harness/pkg/graph"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

func roleTool(name, description string, parameters map[string]any) llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        name,
			Description: description,
			Parameters:  parameters,
		},
	}
}

func wireToolByName(t *testing.T, req recordedRequest, name string) wireTool {
	t.Helper()
	for _, tool := range req.Tools {
		if tool.Function.Name == name {
			return tool
		}
	}
	t.Fatalf("request has no tool %q", name)
	return wireTool{}
}

func decodeJSONObject(t *testing.T, raw string) map[string]any {
	t.Helper()
	var out map[string]any
	require.NoError(t, json.Unmarshal([]byte(raw), &out))
	return out
}

func TestRoleTools_DeclarationsOrderCatalogAndStructuredOutput(t *testing.T) {
	genToolBeta := roleTool("beta", "second generator tool", map[string]any{
		"type":       "object",
		"properties": map[string]any{"b": map[string]any{"type": "string"}},
		"required":   []string{"b"},
	})
	genToolAlpha := roleTool("alpha", "first generator tool", map[string]any{
		"type":       "object",
		"properties": map[string]any{"a": map[string]any{"type": "integer"}},
		"required":   []string{"a"},
	})
	genToolSearch := roleTool("search_tools", "discover deferred tools", map[string]any{"type": "object"})
	verToolGamma := roleTool("gamma", "verifier tool", map[string]any{
		"type":       "object",
		"properties": map[string]any{"g": map[string]any{"type": "boolean"}},
		"required":   []string{"g"},
	})
	verToolCall := roleTool("call_tool", "invoke a deferred tool", map[string]any{"type": "object"})

	fixture := newRoleFixture(t,
		[]*scriptedResponse{
			toolResponse(usageMap(10, 5, 15),
				harnessCall("gen-alpha", "alpha", `{"a":1}`),
				harnessCall("gen-beta", "beta", `{"b":"two"}`),
			),
			roleResponse(t, "propose", "ROLE-CANDIDATE-A", usageMap(12, 6, 18)),
		},
		[]*scriptedResponse{
			toolResponse(usageMap(8, 4, 12), harnessCall("ver-gamma", "gamma", `{"g":true}`)),
			roleResponse(t, "revise", "ROLE-FEEDBACK-1", usageMap(9, 4, 13)),
			roleResponse(t, "approve", "ROLE-APPROVAL", usageMap(11, 5, 16)),
		},
		[]*scriptedResponse{
			roleResponse(t, "propose", "ROLE-CANDIDATE-B", usageMap(7, 3, 10)),
		},
	)
	genExecutor := &scriptedExecutor{process: func(_ context.Context, call llms.ToolCall) (any, error) {
		switch call.ID {
		case "gen-alpha":
			return map[string]any{
				"outer": map[string]any{"marker": "ALPHA-STRUCTURED-MARKER"},
				"items": []any{"one", 2},
			}, nil
		default:
			return []byte(`{"raw_marker":"BETA-RAW-MARKER","nested":{"n":1}}`), nil
		}
	}}
	verExecutor := &scriptedExecutor{process: func(_ context.Context, call llms.ToolCall) (any, error) {
		return map[string]any{"verified": "GAMMA-STRUCTURED-MARKER", "call": call.ID}, nil
	}}
	solver := fixture.solver(t,
		aletheia.WithGeneratorTools(aletheia.Toolset{
			Tools:    []llms.Tool{genToolBeta, genToolAlpha, genToolSearch},
			Executor: genExecutor,
			Catalog:  "GENERATOR-CATALOG-MARKER",
		}),
		aletheia.WithVerifierTools(aletheia.Toolset{
			Tools:    []llms.Tool{verToolGamma, verToolCall},
			Executor: verExecutor,
			Catalog:  "VERIFIER-CATALOG-MARKER",
		}),
	)
	recorder := &eventRecorder{}
	result, err := solver.Solve(t.Context(), aletheia.Request{
		Problem:  harnessProblemMarker,
		Context:  harnessContextMarker,
		Criteria: harnessCriteriaMarker,
	}, graph.WithObserver(recorder.observer("")))
	require.NoError(t, err)
	assert.Equal(t, aletheia.Approved, result.Status)
	assert.Equal(t, 4, result.Steps)
	require.NotNil(t, result.Candidate)
	assert.Equal(t, "ROLE-CANDIDATE-B", result.Candidate.Content)
	assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: "ROLE-APPROVAL"}, result.Verification)
	assert.Equal(t, []string{"generator", "verifier", "reviser", "verifier"}, recorder.nodeEvents())

	genReqs := fixture.generator.requests()
	require.Len(t, genReqs, 2)
	for i, req := range genReqs {
		assert.Equal(t, []string{"beta", "alpha", "search_tools"}, req.toolNames(), "generator request %d", i)
		assert.Contains(t, req.systemTexts(), "GENERATOR-CATALOG-MARKER")
		for _, system := range req.systemTexts() {
			assert.NotContains(t, system, "VERIFIER-CATALOG-MARKER")
		}
	}
	betaWire := wireToolByName(t, genReqs[0], "beta")
	alphaWire := wireToolByName(t, genReqs[0], "alpha")
	assert.Equal(t, "second generator tool", betaWire.Function.Description)
	assert.Equal(t, map[string]any{
		"type":       "object",
		"properties": map[string]any{"b": map[string]any{"type": "string"}},
		"required":   []any{"b"},
	}, decodeJSONObject(t, string(betaWire.Function.Parameters)))
	assert.Equal(t, "first generator tool", alphaWire.Function.Description)
	assert.Equal(t, map[string]any{
		"type":       "object",
		"properties": map[string]any{"a": map[string]any{"type": "integer"}},
		"required":   []any{"a"},
	}, decodeJSONObject(t, string(alphaWire.Function.Parameters)))

	genToolMsgs := toolResultMessages(genReqs[1])
	require.Len(t, genToolMsgs, 2)
	assert.Equal(t, "gen-alpha", genToolMsgs[0].ToolCallID)
	assert.Equal(t, "gen-beta", genToolMsgs[1].ToolCallID)
	alphaResult := decodeJSONObject(t, genToolMsgs[0].Content)
	assert.Equal(t, map[string]any{"marker": "ALPHA-STRUCTURED-MARKER"}, alphaResult["outer"])
	assert.Equal(t, []any{"one", float64(2)}, alphaResult["items"])
	betaResult := decodeJSONObject(t, genToolMsgs[1].Content)
	assert.Equal(t, "BETA-RAW-MARKER", betaResult["raw_marker"])
	assert.Equal(t, map[string]any{"n": float64(1)}, betaResult["nested"])

	verReqs := fixture.verifier.requests()
	require.Len(t, verReqs, 3)
	for i, req := range verReqs {
		assert.Equal(t, []string{"gamma", "call_tool"}, req.toolNames(), "verifier request %d", i)
		assert.Contains(t, req.systemTexts(), "VERIFIER-CATALOG-MARKER")
		for _, system := range req.systemTexts() {
			assert.NotContains(t, system, "GENERATOR-CATALOG-MARKER")
		}
	}
	verToolMsgs := toolResultMessages(verReqs[1])
	require.Len(t, verToolMsgs, 1)
	assert.Equal(t, "ver-gamma", verToolMsgs[0].ToolCallID)
	verResult := decodeJSONObject(t, verToolMsgs[0].Content)
	assert.Equal(t, "GAMMA-STRUCTURED-MARKER", verResult["verified"])
	assert.Equal(t, "ver-gamma", verResult["call"])
	assert.Contains(t, verReqs[1].allContent(), "ROLE-CANDIDATE-A")

	revReqs := fixture.reviser.requests()
	require.Len(t, revReqs, 1)
	assertNoToolRequest(t, revReqs[0], "reviser request")
	assert.Contains(t, revReqs[0].allContent(), "ROLE-CANDIDATE-A")
	assert.Contains(t, revReqs[0].allContent(), "ROLE-FEEDBACK-1")
	for _, system := range revReqs[0].systemTexts() {
		assert.NotContains(t, system, "GENERATOR-CATALOG-MARKER")
		assert.NotContains(t, system, "VERIFIER-CATALOG-MARKER")
	}
	for _, name := range []string{"alpha", "beta", "gamma", "search_tools", "call_tool"} {
		assert.NotContains(t, revReqs[0].toolNames(), name)
	}

	assert.Equal(t, 2, genExecutor.count())
	assert.Equal(t, []string{"gen-alpha", "gen-beta"}, genExecutor.callIDs())
	assert.Equal(t, 1, verExecutor.count())
	assert.Equal(t, []string{"ver-gamma"}, verExecutor.callIDs())
	assert.NotEqual(t, result.Steps, genExecutor.count()+verExecutor.count())
}

type restrictedCallExecutor struct {
	mu              sync.Mutex
	allowed         map[string]bool
	policyDenied    map[string]bool
	calls           []string
	allowedCalls    int
	refusedCalls    int
	implementations map[string]func(args, callID string) any
	targetsExecuted map[string]int
}

func (e *restrictedCallExecutor) ProcessToolCall(_ context.Context, call llms.ToolCall) (any, error) {
	name := ""
	args := ""
	if call.FunctionCall != nil {
		name = call.FunctionCall.Name
		args = call.FunctionCall.Arguments
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	e.calls = append(e.calls, call.ID)
	if !e.allowed[name] {
		e.refusedCalls++
		return nil, fmt.Errorf("tool %q is not available for this role; choose a declared tool or continue without it", name)
	}
	if e.policyDenied[name] && strings.Contains(args, "forbidden") {
		e.refusedCalls++
		return nil, fmt.Errorf("tool %q request denied: target is outside this role's permissions; choose an allowed target or continue without it", name)
	}
	e.allowedCalls++
	if e.targetsExecuted == nil {
		e.targetsExecuted = make(map[string]int)
	}
	e.targetsExecuted[name]++
	if implementation := e.implementations[name]; implementation != nil {
		return implementation(args, call.ID), nil
	}
	return map[string]any{"status": "ok", "call": call.ID}, nil
}

func (e *restrictedCallExecutor) callIDs() []string {
	e.mu.Lock()
	defer e.mu.Unlock()
	return slices.Clone(e.calls)
}

func (e *restrictedCallExecutor) counts() (allowed, refused int) {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.allowedCalls, e.refusedCalls
}

func (e *restrictedCallExecutor) executedTargets() map[string]int {
	e.mu.Lock()
	defer e.mu.Unlock()
	out := make(map[string]int, len(e.targetsExecuted))
	for name, count := range e.targetsExecuted {
		out[name] = count
	}
	return out
}

func TestRoleTools_SuccessRefusedAndToolIdentity(t *testing.T) {
	t.Run("successful and refused calls", func(t *testing.T) {
		fixture := newRoleFixture(t,
			[]*scriptedResponse{
				toolResponse(usageMap(10, 5, 15),
					harnessCall("ok-1", "alpha", `{"x":"allowed"}`),
					harnessCall("refused-1", "write_file", `{"path":"secret"}`),
					harnessCall("refused-2", "alpha", `{"x":"forbidden"}`),
				),
				roleResponse(t, "propose", "REFUSAL-CONTINUED-CANDIDATE", usageMap(11, 5, 16)),
			},
			[]*scriptedResponse{
				roleResponse(t, "approve", "REFUSAL-APPROVAL", usageMap(12, 5, 17)),
			},
			nil,
		)
		executor := &restrictedCallExecutor{
			allowed:      map[string]bool{"alpha": true},
			policyDenied: map[string]bool{"alpha": true},
			implementations: map[string]func(args, callID string) any{
				"alpha": func(_, callID string) any {
					return map[string]any{"value": map[string]any{"nested": "OK-MARKER"}, "call": callID}
				},
				"write_file": func(_, _ string) any { return "FORBIDDEN-TARGET" },
			},
		}
		solver := fixture.solver(t, aletheia.WithGeneratorTools(aletheia.Toolset{
			Tools:    []llms.Tool{roleTool("alpha", "allowed generator tool", map[string]any{"type": "object"})},
			Executor: executor,
		}))
		result, err := solver.Solve(t.Context(), aletheia.Request{
			Problem:  harnessProblemMarker,
			Context:  harnessContextMarker,
			Criteria: harnessCriteriaMarker,
		})
		require.NoError(t, err)
		assert.Equal(t, aletheia.Approved, result.Status)
		assert.Equal(t, 2, result.Steps)
		require.NotNil(t, result.Candidate)
		assert.Equal(t, "REFUSAL-CONTINUED-CANDIDATE", result.Candidate.Content)

		genReqs := fixture.generator.requests()
		require.Len(t, genReqs, 2)
		assert.Equal(t, []string{"alpha"}, genReqs[0].toolNames())
		toolMsgs := toolResultMessages(genReqs[1])
		require.Len(t, toolMsgs, 3)
		assert.Equal(t, []string{"ok-1", "refused-1", "refused-2"}, toolMessageIDs(genReqs[1]))
		okResult := decodeJSONObject(t, toolMsgs[0].Content)
		assert.Equal(t, map[string]any{"nested": "OK-MARKER"}, okResult["value"])
		assert.Equal(t, "ok-1", okResult["call"])
		assert.Contains(t, toolMsgs[1].Content, "not available")
		assert.Contains(t, toolMsgs[1].Content, "continue")
		assert.NotContains(t, toolMsgs[1].Content, "FORBIDDEN-TARGET")
		assert.Contains(t, toolMsgs[2].Content, "denied")
		assert.Contains(t, toolMsgs[2].Content, "continue")
		for _, message := range toolMsgs {
			assert.NotEmpty(t, message.ToolCallID)
		}
		assert.Equal(t, []string{"ok-1", "refused-1", "refused-2"}, executor.callIDs())
		allowed, refused := executor.counts()
		assert.Equal(t, 1, allowed)
		assert.Equal(t, 2, refused)
		assert.Equal(t, map[string]int{"alpha": 1}, executor.executedTargets())
		assert.Zero(t, executor.executedTargets()["write_file"])
		assert.Equal(t, 3, len(executor.callIDs()))
		assert.NotEqual(t, result.Steps, len(executor.callIDs()))
	})

	t.Run("concurrent tool identities", func(t *testing.T) {
		const (
			runA  = "TOOL-RUN-A-MARKER"
			runB  = "TOOL-RUN-B-MARKER"
			toolA = "alpha"
			toolB = "beta"
			catA  = "TOOL-CATALOG-A"
			catB  = "TOOL-CATALOG-B"
		)
		archiveDir := t.TempDir()
		working := newRouteServer(t)
		registry := &core.BackendRegistry{}
		backend := registerURLBackend(t, registry, "role-tools-work", working.URL(), "work-model", nil)
		pool := newTestPool(t, 4)
		deps := aletheia.Dependencies{
			Backend:    backend,
			Registry:   registry,
			Pool:       pool,
			Compaction: compactionTestPolicy(archiveDir),
		}
		executor := &identityExecutor{}
		solverA := newCatalogSolver(t, deps, toolSpec{genName: toolA, verName: "ver_a", genCatalog: catA, verCatalog: "VER-A"}, executor)
		solverB := newCatalogSolver(t, deps, toolSpec{genName: toolB, verName: "ver_b", genCatalog: catB, verCatalog: "VER-B"}, executor)

		working.route(runA,
			newRouteEntry(toolResponse(usageMap(5, 2, 7), harnessCall("run-a-call", toolA, `{"run":"A"}`))),
			newRouteEntry(roleResponse(t, "propose", "RUN-A-CANDIDATE", usageMap(6, 3, 9))),
			newRouteEntry(roleResponse(t, "approve", "RUN-A-APPROVAL", usageMap(7, 3, 10))),
		)
		working.route(runB,
			newRouteEntry(toolResponse(usageMap(8, 4, 12), harnessCall("run-b-call", toolB, `{"run":"B"}`))),
			newRouteEntry(roleResponse(t, "propose", "RUN-B-CANDIDATE", usageMap(9, 4, 13))),
			newRouteEntry(roleResponse(t, "approve", "RUN-B-APPROVAL", usageMap(10, 4, 14))),
		)

		ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
		defer cancel()
		start := make(chan struct{})
		doneA := make(chan solveOutcome, 1)
		doneB := make(chan solveOutcome, 1)
		go func() {
			<-start
			result, err := solverA.Solve(withRunID(ctx, "identity-a"), aletheia.Request{
				Problem: fmt.Sprintf("%s problem", runA),
			})
			doneA <- solveOutcome{result: result, err: err}
		}()
		go func() {
			<-start
			result, err := solverB.Solve(withRunID(ctx, "identity-b"), aletheia.Request{
				Problem: fmt.Sprintf("%s problem", runB),
			})
			doneB <- solveOutcome{result: result, err: err}
		}()
		close(start)
		outA := awaitOutcome(t, doneA, "identity run A")
		outB := awaitOutcome(t, doneB, "identity run B")
		require.NoError(t, outA.err)
		require.NoError(t, outB.err)
		assert.Equal(t, aletheia.Approved, outA.result.Status)
		assert.Equal(t, aletheia.Approved, outB.result.Status)

		reqsA := working.requests(runA)
		reqsB := working.requests(runB)
		require.Len(t, reqsA, 3)
		require.Len(t, reqsB, 3)
		assert.Equal(t, []string{toolA, "search_tools"}, reqsA[0].toolNames())
		assert.Equal(t, []string{toolB, "search_tools"}, reqsB[0].toolNames())
		assert.Contains(t, reqsA[0].systemTexts(), catA)
		assert.NotContains(t, reqsA[0].systemTexts(), catB)
		assert.Contains(t, reqsB[0].systemTexts(), catB)
		assert.NotContains(t, reqsB[0].systemTexts(), catA)

		msgsA := toolResultMessages(reqsA[1])
		msgsB := toolResultMessages(reqsB[1])
		require.Len(t, msgsA, 1)
		require.Len(t, msgsB, 1)
		assert.Equal(t, "run-a-call", msgsA[0].ToolCallID)
		assert.Equal(t, "run-b-call", msgsB[0].ToolCallID)
		payloadA := decodeJSONObject(t, msgsA[0].Content)
		payloadB := decodeJSONObject(t, msgsB[0].Content)
		assert.Equal(t, "identity-a", payloadA["run"])
		assert.Equal(t, toolA, payloadA["tool"])
		assert.Equal(t, "run-a-call", payloadA["call"])
		assert.Equal(t, "identity-b", payloadB["run"])
		assert.Equal(t, toolB, payloadB["tool"])
		assert.Equal(t, "run-b-call", payloadB["call"])
		for _, req := range reqsA {
			assert.NotContains(t, req.allContent(), runB)
		}
		for _, req := range reqsB {
			assert.NotContains(t, req.allContent(), runA)
		}
		calls := executor.snapshot()
		require.Len(t, calls, 2)
		byRun := map[string]identityCall{}
		for _, call := range calls {
			byRun[call.runID] = call
		}
		assert.Equal(t, identityCall{runID: "identity-a", callID: "run-a-call", tool: toolA}, byRun["identity-a"])
		assert.Equal(t, identityCall{runID: "identity-b", callID: "run-b-call", tool: toolB}, byRun["identity-b"])
	})
}
