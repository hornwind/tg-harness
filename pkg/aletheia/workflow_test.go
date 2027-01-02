package aletheia

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/graph"
)

type generatorStep struct {
	content string
	propose bool
	err     error
	before  func(*runState)
}

type verifierStep struct {
	verdict  Verdict
	feedback string
	err      error
	before   func(*runState)
}

type reviserStep struct {
	content string
	propose bool
	err     error
	before  func(*runState)
}

type workflowScript struct {
	generator []generatorStep
	verifier  []verifierStep
	reviser   []reviserStep
}

func scriptedNodes(t *testing.T, script workflowScript) roleNodes {
	t.Helper()
	generator := func(_ context.Context, in runState) (runState, error) {
		if len(script.generator) == 0 {
			err := fmt.Errorf("unexpected generator invocation")
			t.Errorf("unexpected generator invocation")
			return in, err
		}
		step := script.generator[0]
		script.generator = script.generator[1:]
		if step.before != nil {
			step.before(&in)
		}
		if step.err != nil {
			return in, step.err
		}
		if step.propose {
			return in.acceptGeneratorProposal(step.content), nil
		}
		return in.acceptGeneratorUnsolved(step.content), nil
	}
	verifier := func(_ context.Context, in runState) (runState, error) {
		if len(script.verifier) == 0 {
			err := fmt.Errorf("unexpected verifier invocation")
			t.Errorf("unexpected verifier invocation")
			return in, err
		}
		step := script.verifier[0]
		script.verifier = script.verifier[1:]
		if step.before != nil {
			step.before(&in)
		}
		if step.err != nil {
			return in, step.err
		}
		next, err := in.acceptVerification(step.verdict, step.feedback)
		if err != nil {
			t.Errorf("scripted verifier transition: %v", err)
			return in, err
		}
		return next, nil
	}
	reviser := func(_ context.Context, in runState) (runState, error) {
		if len(script.reviser) == 0 {
			err := fmt.Errorf("unexpected reviser invocation")
			t.Errorf("unexpected reviser invocation")
			return in, err
		}
		step := script.reviser[0]
		script.reviser = script.reviser[1:]
		if step.before != nil {
			step.before(&in)
		}
		if step.err != nil {
			return in, step.err
		}
		if step.propose {
			return in.acceptReviserProposal(step.content), nil
		}
		return in.acceptReviserRestart(step.content), nil
	}
	return roleNodes{generator: generator, verifier: verifier, reviser: reviser}
}

type workflowEvent struct {
	kind  graph.EventKind
	node  graph.NodeID
	next  graph.NodeID
	label string
	step  int
}

type workflowRecorder struct {
	events []workflowEvent
}

func (r *workflowRecorder) observe(_ context.Context, event graph.Event) {
	r.events = append(r.events, workflowEvent{
		kind:  event.Kind,
		node:  event.Node,
		next:  event.Next,
		label: event.Label,
		step:  event.Step,
	})
}

func (r *workflowRecorder) nodeSequence() []graph.NodeID {
	nodes := make([]graph.NodeID, 0, len(r.events))
	for _, event := range r.events {
		if event.kind == graph.NodeStarted {
			nodes = append(nodes, event.node)
		}
	}
	return nodes
}

func (r *workflowRecorder) labels() []string {
	labels := make([]string, 0, len(r.events))
	for _, event := range r.events {
		if event.kind == graph.Transition {
			labels = append(labels, event.label)
		}
	}
	return labels
}

type workflowOutcome struct {
	raw      graph.Result[runState]
	runErr   error
	mapped   Result
	mapErr   error
	recorder *workflowRecorder
}

func workflowRunScript(t *testing.T, script workflowScript, initial runState, compileOpts []graph.CompileOption, runOpts ...graph.RunOption) workflowOutcome {
	t.Helper()
	workflow, err := buildGraph(scriptedNodes(t, script), compileOpts...)
	require.NoError(t, err)
	recorder := &workflowRecorder{}
	options := make([]graph.RunOption, 0, len(runOpts)+1)
	options = append(options, graph.WithObserver(recorder.observe))
	options = append(options, runOpts...)
	raw, runErr := workflow.Run(t.Context(), initial, options...)
	mapped, mapErr := mapResult(raw, runErr)
	return workflowOutcome{raw: raw, runErr: runErr, mapped: mapped, mapErr: mapErr, recorder: recorder}
}

func workflowRun(t *testing.T, script workflowScript, initial runState, runOpts ...graph.RunOption) workflowOutcome {
	t.Helper()
	return workflowRunScript(t, script, initial, nil, runOpts...)
}

func workflowInitial(t *testing.T, req Request, mode runMode) runState {
	t.Helper()
	initial, err := initialRunState(req, mode)
	require.NoError(t, err)
	return initial
}

func workflowNoopNode(_ context.Context, in runState) (runState, error) {
	return in, nil
}

func workflowRequireAdmissionExhaustion(t *testing.T, runErr error, node graph.NodeID, step int) {
	t.Helper()
	require.Error(t, runErr)
	execution, ok := errors.AsType[*graph.ExecutionError](runErr)
	require.True(t, ok, "error type %T", runErr)
	require.Equal(t, graph.PhaseAdmission, execution.Phase)
	require.Equal(t, node, execution.Node)
	require.Equal(t, step, execution.Step)
	require.ErrorIs(t, runErr, graph.ErrMaxStepsExceeded)
}

func workflowRequireEntryTransition(t *testing.T, events []workflowEvent, wantNext graph.NodeID, wantLabel string) {
	t.Helper()
	transitionIndex := -1
	nodeIndex := -1
	for i, event := range events {
		if event.kind == graph.Transition && event.node == graph.Start {
			require.Equal(t, 0, event.step)
			require.Equal(t, wantNext, event.next)
			require.Equal(t, wantLabel, event.label)
			if transitionIndex == -1 {
				transitionIndex = i
			}
		}
		if event.kind == graph.NodeStarted && event.node == wantNext {
			require.Equal(t, 1, event.step)
			if nodeIndex == -1 {
				nodeIndex = i
			}
		}
	}
	require.NotEqual(t, -1, transitionIndex)
	require.NotEqual(t, -1, nodeIndex)
	require.Less(t, transitionIndex, nodeIndex)
}

func workflowFourStepScript() workflowScript {
	return workflowScript{
		generator: []generatorStep{{content: "A", propose: true}},
		verifier: []verifierStep{
			{verdict: Revise, feedback: "feedback1"},
			{verdict: Approve, feedback: "feedback2"},
		},
		reviser: []reviserStep{{content: "B", propose: true}},
	}
}

func TestBuildGraph_Topology(t *testing.T) {
	noop := roleNodes{
		generator: workflowNoopNode,
		verifier:  workflowNoopNode,
		reviser:   workflowNoopNode,
	}
	workflow, err := buildGraph(noop)
	require.NoError(t, err)
	require.NotNil(t, workflow)

	topology := workflow.Topology()
	require.Equal(t, "aletheia", topology.Name)
	require.Len(t, topology.Nodes, 5)

	ordinary := make([]graph.NodeInfo, 0, 3)
	for _, info := range topology.Nodes {
		require.Equal(t, string(info.ID), info.Label)
		if info.ID == graph.Start || info.ID == graph.End {
			continue
		}
		ordinary = append(ordinary, info)
	}
	require.ElementsMatch(t, []graph.NodeInfo{
		{ID: nodeGenerator, Label: "generator"},
		{ID: nodeVerifier, Label: "verifier"},
		{ID: nodeReviser, Label: "reviser"},
	}, ordinary)

	type workflowEdge struct {
		from  graph.NodeID
		to    graph.NodeID
		label string
	}
	gotEdges := make([]workflowEdge, 0, len(topology.Edges))
	seenLabels := make(map[graph.NodeID]map[string]bool)
	for _, edge := range topology.Edges {
		require.True(t, edge.Conditional, "unconditional edge %s -> %s", edge.From, edge.To)
		gotEdges = append(gotEdges, workflowEdge{from: edge.From, to: edge.To, label: edge.Label})
		labels, ok := seenLabels[edge.From]
		if !ok {
			labels = make(map[string]bool)
			seenLabels[edge.From] = labels
		}
		require.False(t, labels[edge.Label], "duplicate label %q from %s", edge.Label, edge.From)
		labels[edge.Label] = true
	}
	wantEdges := []workflowEdge{
		{from: graph.Start, to: nodeGenerator, label: "start_generator"},
		{from: graph.Start, to: nodeVerifier, label: "start_verifier"},
		{from: nodeGenerator, to: nodeVerifier, label: "propose"},
		{from: nodeGenerator, to: graph.End, label: "unsolved"},
		{from: nodeVerifier, to: graph.End, label: "approve"},
		{from: nodeVerifier, to: nodeReviser, label: "revise"},
		{from: nodeVerifier, to: nodeGenerator, label: "restart"},
		{from: nodeVerifier, to: graph.End, label: "inconclusive"},
		{from: nodeVerifier, to: graph.End, label: "reject_revise"},
		{from: nodeVerifier, to: graph.End, label: "reject_restart"},
		{from: nodeReviser, to: nodeVerifier, label: "propose"},
		{from: nodeReviser, to: nodeGenerator, label: "restart"},
	}
	require.ElementsMatch(t, wantEdges, gotEdges)

	t.Run("labels stay static during a run", func(t *testing.T) {
		const (
			problemMarker  = "problem-marker-934"
			contextMarker  = "context-marker-934"
			criteriaMarker = "criteria-marker-934"
			contentMarker  = "candidate-marker-934"
			feedbackMarker = "feedback-marker-934"
		)
		allowed := map[string]bool{
			"start_generator": true,
			"start_verifier":  true,
			"propose":         true,
			"unsolved":        true,
			"approve":         true,
			"revise":          true,
			"restart":         true,
			"inconclusive":    true,
			"reject_revise":   true,
			"reject_restart":  true,
		}
		initial := workflowInitial(t, Request{
			Problem:  problemMarker,
			Context:  contextMarker,
			Criteria: criteriaMarker,
		}, modeSolve)
		out := workflowRun(t, workflowScript{
			generator: []generatorStep{
				{content: contentMarker, propose: true},
				{content: contentMarker, propose: true},
			},
			verifier: []verifierStep{
				{verdict: Restart, feedback: feedbackMarker},
				{verdict: Approve, feedback: feedbackMarker},
			},
		}, initial)
		require.NoError(t, out.runErr)
		require.NoError(t, out.mapErr)
		labels := out.recorder.labels()
		assert.Equal(t, []string{"start_generator", "propose", "restart", "propose", "approve"}, labels)
		for _, label := range labels {
			require.True(t, allowed[label], "non-static label %q", label)
			for _, marker := range []string{problemMarker, contextMarker, criteriaMarker, contentMarker, feedbackMarker} {
				require.NotContains(t, label, marker)
			}
		}
	})

	t.Run("compile errors", func(t *testing.T) {
		for _, tc := range []struct {
			name  string
			nodes roleNodes
			opts  []graph.CompileOption
		}{
			{
				name:  "nil generator",
				nodes: roleNodes{verifier: workflowNoopNode, reviser: workflowNoopNode},
			},
			{
				name:  "nil verifier",
				nodes: roleNodes{generator: workflowNoopNode, reviser: workflowNoopNode},
			},
			{
				name:  "nil reviser",
				nodes: roleNodes{generator: workflowNoopNode, verifier: workflowNoopNode},
			},
			{
				name:  "all nil",
				nodes: roleNodes{},
			},
			{
				name:  "zero default max steps",
				nodes: noop,
				opts:  []graph.CompileOption{graph.WithDefaultMaxSteps(0)},
			},
			{
				name:  "nil compile option",
				nodes: noop,
				opts:  []graph.CompileOption{nil},
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				compiled, err := buildGraph(tc.nodes, tc.opts...)
				require.Error(t, err)
				require.Nil(t, compiled)
			})
		}
	})

	t.Run("selectRoute rejects unknown routes", func(t *testing.T) {
		for _, next := range []route{route("bogus"), route("")} {
			got, err := selectRoute(runState{next: next})
			require.Error(t, err)
			require.Empty(t, got)
		}
		for _, next := range []route{
			routeStartGenerator,
			routeStartVerifier,
			routePropose,
			routeUnsolved,
			routeApprove,
			routeRevise,
			routeRestart,
			routeInconclusive,
			routeRejectRevise,
			routeRejectRestart,
		} {
			got, err := selectRoute(runState{next: next})
			require.NoError(t, err)
			require.Equal(t, next, got)
		}
	})

	t.Run("graph routing failures", func(t *testing.T) {
		for _, tc := range []struct {
			name              string
			next              route
			wantUnknownBranch bool
			wantErrText       string
		}{
			{
				name:        "unknown internal route",
				next:        route("bogus"),
				wantErrText: "unknown internal route",
			},
			{
				name:              "route absent from source table",
				next:              routeApprove,
				wantUnknownBranch: true,
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				nodes := roleNodes{
					generator: func(_ context.Context, in runState) (runState, error) {
						next := in.acceptGeneratorProposal("A")
						next.next = tc.next
						return next, nil
					},
					verifier: workflowNoopNode,
					reviser:  workflowNoopNode,
				}
				compiled, err := buildGraph(nodes)
				require.NoError(t, err)
				initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
				raw, runErr := compiled.Run(t.Context(), initial)
				require.Error(t, runErr)
				execution, ok := errors.AsType[*graph.ExecutionError](runErr)
				require.True(t, ok)
				require.Equal(t, graph.PhaseRouting, execution.Phase)
				require.Equal(t, nodeGenerator, execution.Node)
				require.Equal(t, 1, execution.Step)
				require.Equal(t, 1, raw.Steps)
				require.NotNil(t, raw.State.candidate)
				require.Equal(t, "A", raw.State.candidate.Content)
				if tc.wantUnknownBranch {
					require.ErrorIs(t, runErr, graph.ErrUnknownBranch)
				}
				if tc.wantErrText != "" {
					require.ErrorContains(t, execution.Err, tc.wantErrText)
				}
				mapped, mapErr := mapResult(raw, runErr)
				require.Error(t, mapErr)
				require.Empty(t, mapped.Status)
				require.Empty(t, mapped.Explanation)
				require.NotNil(t, mapped.Candidate)
				require.Equal(t, "A", mapped.Candidate.Content)
				require.Nil(t, mapped.Verification)
				require.Equal(t, 1, mapped.Steps)
				mappedExecution, ok := errors.AsType[*graph.ExecutionError](mapErr)
				require.True(t, ok)
				require.Equal(t, graph.PhaseRouting, mappedExecution.Phase)
				if tc.wantUnknownBranch {
					require.ErrorIs(t, mapErr, graph.ErrUnknownBranch)
				}
				require.NotEqual(t, Exhausted, mapped.Status)
			})
		}
	})
}

func TestWorkflow_EntryIsVirtual(t *testing.T) {
	t.Run("verify starts at verifier with zero-step entry", func(t *testing.T) {
		initial := workflowInitial(t, Request{
			Problem:   "problem",
			Candidate: &Candidate{Content: "A"},
		}, modeVerify)
		out := workflowRun(t, workflowScript{
			verifier: []verifierStep{{verdict: Approve, feedback: "ok"}},
		}, initial, graph.WithMaxSteps(1))
		require.NoError(t, out.runErr)
		require.NoError(t, out.mapErr)
		require.Equal(t, 1, out.raw.Steps)
		require.Equal(t, nodeVerifier, out.raw.LastNode)
		require.Equal(t, []graph.NodeID{nodeVerifier}, out.recorder.nodeSequence())
		workflowRequireEntryTransition(t, out.recorder.events, nodeVerifier, "start_verifier")
		require.Equal(t, Approved, out.mapped.Status)
		require.NotNil(t, out.mapped.Candidate)
		require.Equal(t, "A", out.mapped.Candidate.Content)
		require.NotNil(t, out.mapped.Verification)
		require.Equal(t, Approve, out.mapped.Verification.Verdict)
		require.Equal(t, "ok", out.mapped.Verification.Feedback)
	})

	t.Run("solve from scratch starts at generator with zero-step entry", func(t *testing.T) {
		initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
		out := workflowRun(t, workflowScript{
			generator: []generatorStep{{content: "no solution"}},
		}, initial, graph.WithMaxSteps(1))
		require.NoError(t, out.runErr)
		require.NoError(t, out.mapErr)
		require.Equal(t, 1, out.raw.Steps)
		require.Equal(t, nodeGenerator, out.raw.LastNode)
		require.Equal(t, []graph.NodeID{nodeGenerator}, out.recorder.nodeSequence())
		workflowRequireEntryTransition(t, out.recorder.events, nodeGenerator, "start_generator")
		require.Equal(t, Unsolved, out.mapped.Status)
		require.Equal(t, "no solution", out.mapped.Explanation)
		require.Nil(t, out.mapped.Candidate)
		require.Nil(t, out.mapped.Verification)
	})

	t.Run("solve with candidate starts at verifier", func(t *testing.T) {
		initial := workflowInitial(t, Request{
			Problem:   "problem",
			Candidate: &Candidate{Content: "A"},
		}, modeSolve)
		out := workflowRun(t, workflowScript{
			verifier: []verifierStep{{verdict: Approve, feedback: "ok"}},
		}, initial, graph.WithMaxSteps(1))
		require.NoError(t, out.runErr)
		require.NoError(t, out.mapErr)
		require.Equal(t, 1, out.raw.Steps)
		require.Equal(t, []graph.NodeID{nodeVerifier}, out.recorder.nodeSequence())
		workflowRequireEntryTransition(t, out.recorder.events, nodeVerifier, "start_verifier")
		require.Equal(t, Approved, out.mapped.Status)
	})
}

func TestWorkflow_SolveTransitions(t *testing.T) {
	t.Run("from scratch approve", func(t *testing.T) {
		initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
		out := workflowRun(t, workflowScript{
			generator: []generatorStep{{content: "A", propose: true}},
			verifier:  []verifierStep{{verdict: Approve, feedback: "verified"}},
		}, initial)
		require.NoError(t, out.runErr)
		require.NoError(t, out.mapErr)
		require.Equal(t, []graph.NodeID{nodeGenerator, nodeVerifier}, out.recorder.nodeSequence())
		require.Equal(t, 2, out.raw.Steps)
		require.Equal(t, 2, out.mapped.Steps)
		require.Equal(t, Approved, out.mapped.Status)
		require.NotNil(t, out.mapped.Candidate)
		require.Equal(t, "A", out.mapped.Candidate.Content)
		require.NotNil(t, out.mapped.Verification)
		require.Equal(t, Approve, out.mapped.Verification.Verdict)
		require.Equal(t, "verified", out.mapped.Verification.Feedback)
		require.Empty(t, out.mapped.Explanation)
		require.Same(t, out.raw.State.candidate, out.mapped.Candidate)
		require.Same(t, out.raw.State.verification, out.mapped.Verification)
	})

	t.Run("generator unsolved", func(t *testing.T) {
		initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
		out := workflowRun(t, workflowScript{
			generator: []generatorStep{{content: "cannot determine"}},
		}, initial)
		require.NoError(t, out.runErr)
		require.NoError(t, out.mapErr)
		require.Equal(t, []graph.NodeID{nodeGenerator}, out.recorder.nodeSequence())
		require.Equal(t, 1, out.raw.Steps)
		require.Equal(t, 1, out.mapped.Steps)
		require.Equal(t, Unsolved, out.mapped.Status)
		require.Equal(t, "cannot determine", out.mapped.Explanation)
		require.Nil(t, out.mapped.Candidate)
		require.Nil(t, out.mapped.Verification)
		require.Equal(t, []string{"start_generator", "unsolved"}, out.recorder.labels())
	})

	t.Run("with candidate revise then approve", func(t *testing.T) {
		initial := workflowInitial(t, Request{
			Problem:   "problem",
			Candidate: &Candidate{Content: "A"},
		}, modeSolve)
		out := workflowRun(t, workflowScript{
			verifier: []verifierStep{
				{verdict: Revise, feedback: "feedback1"},
				{verdict: Approve, feedback: "feedback2"},
			},
			reviser: []reviserStep{{content: "B", propose: true}},
		}, initial)
		require.NoError(t, out.runErr)
		require.NoError(t, out.mapErr)
		require.Equal(t, []graph.NodeID{nodeVerifier, nodeReviser, nodeVerifier}, out.recorder.nodeSequence())
		require.Equal(t, 3, out.mapped.Steps)
		require.Equal(t, Approved, out.mapped.Status)
		require.NotNil(t, out.mapped.Candidate)
		require.NotSame(t, initial.candidate, out.mapped.Candidate)
		require.Equal(t, "B", out.mapped.Candidate.Content)
		require.NotNil(t, out.mapped.Verification)
		require.Equal(t, Approve, out.mapped.Verification.Verdict)
		require.Equal(t, "feedback2", out.mapped.Verification.Feedback)
		require.False(t, slices.Contains(out.recorder.nodeSequence(), nodeGenerator))
	})

	t.Run("with candidate restart then approve", func(t *testing.T) {
		initial := workflowInitial(t, Request{
			Problem:   "problem",
			Candidate: &Candidate{Content: "A"},
		}, modeSolve)
		var incoming runState
		out := workflowRun(t, workflowScript{
			verifier: []verifierStep{
				{verdict: Restart, feedback: "feedback1"},
				{verdict: Approve, feedback: "feedback2"},
			},
			generator: []generatorStep{{
				content: "B",
				propose: true,
				before:  func(state *runState) { incoming = *state },
			}},
		}, initial)
		require.NoError(t, out.runErr)
		require.NoError(t, out.mapErr)
		require.Equal(t, []graph.NodeID{nodeVerifier, nodeGenerator, nodeVerifier}, out.recorder.nodeSequence())
		require.Equal(t, 3, out.mapped.Steps)
		require.Equal(t, Approved, out.mapped.Status)
		require.NotNil(t, out.mapped.Candidate)
		require.NotSame(t, initial.candidate, out.mapped.Candidate)
		require.Equal(t, "B", out.mapped.Candidate.Content)
		require.NotNil(t, out.mapped.Verification)
		require.Equal(t, Approve, out.mapped.Verification.Verdict)
		require.Equal(t, "feedback2", out.mapped.Verification.Feedback)
		require.Equal(t, "feedback1", incoming.restartReason)
		require.Same(t, initial.candidate, incoming.candidate)
		require.Equal(t, "A", incoming.candidate.Content)
		require.NotNil(t, incoming.verification)
		require.Equal(t, Restart, incoming.verification.Verdict)
		require.Equal(t, "feedback1", incoming.verification.Feedback)
	})

	t.Run("generator unsolved after verifier restart", func(t *testing.T) {
		initial := workflowInitial(t, Request{
			Problem:   "problem",
			Candidate: &Candidate{Content: "A"},
		}, modeSolve)
		out := workflowRun(t, workflowScript{
			verifier:  []verifierStep{{verdict: Restart, feedback: "feedback1"}},
			generator: []generatorStep{{content: "cannot continue"}},
		}, initial)
		require.NoError(t, out.runErr)
		require.NoError(t, out.mapErr)
		require.Equal(t, []graph.NodeID{nodeVerifier, nodeGenerator}, out.recorder.nodeSequence())
		require.Equal(t, 2, out.mapped.Steps)
		require.Equal(t, Unsolved, out.mapped.Status)
		require.Equal(t, "cannot continue", out.mapped.Explanation)
		require.NotContains(t, out.mapped.Explanation, "feedback1")
		require.Same(t, initial.candidate, out.mapped.Candidate)
		require.Equal(t, "A", out.mapped.Candidate.Content)
		require.NotNil(t, out.mapped.Verification)
		require.Equal(t, Restart, out.mapped.Verification.Verdict)
		require.Equal(t, "feedback1", out.mapped.Verification.Feedback)
	})

	t.Run("reviser restart flow", func(t *testing.T) {
		initial := workflowInitial(t, Request{
			Problem:   "problem",
			Candidate: &Candidate{Content: "A"},
		}, modeSolve)
		var incoming runState
		out := workflowRun(t, workflowScript{
			verifier: []verifierStep{
				{verdict: Revise, feedback: "feedback1"},
				{verdict: Approve, feedback: "feedback3"},
			},
			reviser: []reviserStep{{content: "reason2", propose: false}},
			generator: []generatorStep{{
				content: "C",
				propose: true,
				before:  func(state *runState) { incoming = *state },
			}},
		}, initial)
		require.NoError(t, out.runErr)
		require.NoError(t, out.mapErr)
		require.Equal(t, []graph.NodeID{nodeVerifier, nodeReviser, nodeGenerator, nodeVerifier}, out.recorder.nodeSequence())
		require.Equal(t, 4, out.mapped.Steps)
		require.Equal(t, Approved, out.mapped.Status)
		require.NotNil(t, out.mapped.Candidate)
		require.NotSame(t, initial.candidate, out.mapped.Candidate)
		require.Equal(t, "C", out.mapped.Candidate.Content)
		require.NotNil(t, out.mapped.Verification)
		require.Equal(t, Approve, out.mapped.Verification.Verdict)
		require.Equal(t, "feedback3", out.mapped.Verification.Feedback)
		require.Equal(t, "reason2", incoming.restartReason)
		require.NotEqual(t, "feedback1", incoming.restartReason)
		require.Same(t, initial.candidate, incoming.candidate)
		require.Equal(t, "A", incoming.candidate.Content)
		require.NotNil(t, incoming.verification)
		require.Equal(t, Revise, incoming.verification.Verdict)
		require.Equal(t, "feedback1", incoming.verification.Feedback)
	})

	t.Run("inconclusive in solve", func(t *testing.T) {
		initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
		out := workflowRun(t, workflowScript{
			generator: []generatorStep{{content: "A", propose: true}},
			verifier:  []verifierStep{{verdict: InconclusiveVerdict, feedback: "unclear"}},
		}, initial)
		require.NoError(t, out.runErr)
		require.NoError(t, out.mapErr)
		require.Equal(t, []graph.NodeID{nodeGenerator, nodeVerifier}, out.recorder.nodeSequence())
		require.Equal(t, 2, out.mapped.Steps)
		require.Equal(t, Inconclusive, out.mapped.Status)
		require.NotNil(t, out.mapped.Candidate)
		require.Equal(t, "A", out.mapped.Candidate.Content)
		require.NotNil(t, out.mapped.Verification)
		require.Equal(t, InconclusiveVerdict, out.mapped.Verification.Verdict)
		require.Equal(t, "unclear", out.mapped.Verification.Feedback)
		require.Empty(t, out.mapped.Explanation)
	})

	t.Run("identical text replacement", func(t *testing.T) {
		initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
		var (
			generatedCandidate *Candidate
			replacedCandidate  *Candidate
			beforeReviser      runState
			afterReviser       runState
		)
		out := workflowRun(t, workflowScript{
			generator: []generatorStep{{content: "A", propose: true}},
			verifier: []verifierStep{
				{
					verdict:  Revise,
					feedback: "feedback1",
					before:   func(state *runState) { generatedCandidate = state.candidate },
				},
				{
					verdict:  Approve,
					feedback: "ok",
					before: func(state *runState) {
						afterReviser = *state
						replacedCandidate = state.candidate
					},
				},
			},
			reviser: []reviserStep{{
				content: "A",
				propose: true,
				before:  func(state *runState) { beforeReviser = *state },
			}},
		}, initial)
		require.NoError(t, out.runErr)
		require.NoError(t, out.mapErr)
		require.Equal(t, []graph.NodeID{nodeGenerator, nodeVerifier, nodeReviser, nodeVerifier}, out.recorder.nodeSequence())
		require.Equal(t, 4, out.mapped.Steps)
		require.Equal(t, Approved, out.mapped.Status)
		require.NotNil(t, generatedCandidate)
		require.NotNil(t, replacedCandidate)
		require.NotSame(t, generatedCandidate, replacedCandidate)
		require.Equal(t, "A", generatedCandidate.Content)
		require.Equal(t, "A", replacedCandidate.Content)
		require.Same(t, generatedCandidate, beforeReviser.candidate)
		require.NotNil(t, beforeReviser.verification)
		require.Equal(t, Revise, beforeReviser.verification.Verdict)
		require.Equal(t, "feedback1", beforeReviser.verification.Feedback)
		require.Same(t, replacedCandidate, afterReviser.candidate)
		require.Equal(t, "A", afterReviser.candidate.Content)
		require.Nil(t, afterReviser.verification)
	})
}

func TestWorkflow_VerifyOnly(t *testing.T) {
	const feedback = "verify-feedback"
	for _, tc := range []struct {
		name       string
		verdict    Verdict
		wantStatus Status
		wantNext   route
		wantLabel  string
	}{
		{name: "approve", verdict: Approve, wantStatus: Approved, wantNext: routeApprove, wantLabel: "approve"},
		{name: "revise", verdict: Revise, wantStatus: Rejected, wantNext: routeRejectRevise, wantLabel: "reject_revise"},
		{name: "restart", verdict: Restart, wantStatus: Rejected, wantNext: routeRejectRestart, wantLabel: "reject_restart"},
		{name: "inconclusive", verdict: InconclusiveVerdict, wantStatus: Inconclusive, wantNext: routeInconclusive, wantLabel: "inconclusive"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			original := &Candidate{Content: "A"}
			initial := workflowInitial(t, Request{Problem: "problem", Candidate: original}, modeVerify)
			require.NotSame(t, original, initial.candidate)

			out := workflowRun(t, workflowScript{
				verifier: []verifierStep{{verdict: tc.verdict, feedback: feedback}},
			}, initial, graph.WithMaxSteps(10))

			require.NoError(t, out.runErr)
			require.NoError(t, out.mapErr)
			require.Equal(t, []graph.NodeID{nodeVerifier}, out.recorder.nodeSequence())
			require.Equal(t, 1, out.raw.Steps)
			require.Equal(t, 1, out.mapped.Steps)
			require.Equal(t, tc.wantStatus, out.mapped.Status)
			require.Equal(t, tc.wantStatus, out.raw.State.status)
			require.Equal(t, tc.wantNext, out.raw.State.next)
			require.Empty(t, out.raw.State.restartReason)
			require.Same(t, initial.candidate, out.raw.State.candidate)
			require.Same(t, initial.candidate, out.mapped.Candidate)
			require.NotSame(t, original, out.mapped.Candidate)
			require.Equal(t, "A", out.mapped.Candidate.Content)
			require.NotNil(t, out.mapped.Verification)
			require.Equal(t, tc.verdict, out.mapped.Verification.Verdict)
			require.Equal(t, feedback, out.mapped.Verification.Feedback)
			require.Empty(t, out.mapped.Explanation)
			require.Equal(t, []string{"start_verifier", tc.wantLabel}, out.recorder.labels())
			require.False(t, slices.Contains(out.recorder.nodeSequence(), nodeGenerator))
			require.False(t, slices.Contains(out.recorder.nodeSequence(), nodeReviser))
			if tc.verdict == Revise || tc.verdict == Restart {
				require.False(t, slices.Contains(out.recorder.labels(), "revise"))
				require.False(t, slices.Contains(out.recorder.labels(), "restart"))
			}
		})
	}

	t.Run("limit one approval", func(t *testing.T) {
		initial := workflowInitial(t, Request{
			Problem:   "problem",
			Candidate: &Candidate{Content: "A"},
		}, modeVerify)
		out := workflowRun(t, workflowScript{
			verifier: []verifierStep{{verdict: Approve, feedback: "ok"}},
		}, initial, graph.WithMaxSteps(1))
		require.NoError(t, out.runErr)
		require.NoError(t, out.mapErr)
		require.Equal(t, 1, out.mapped.Steps)
		require.Equal(t, Approved, out.mapped.Status)
		require.Equal(t, []graph.NodeID{nodeVerifier}, out.recorder.nodeSequence())
	})
}

func TestWorkflow_LimitsAndExhaustion(t *testing.T) {
	t.Run("limit 1 after proposal", func(t *testing.T) {
		initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
		out := workflowRun(t, workflowScript{
			generator: []generatorStep{{content: "A", propose: true}},
		}, initial, graph.WithMaxSteps(1))
		workflowRequireAdmissionExhaustion(t, out.runErr, nodeVerifier, 2)
		require.Equal(t, 1, out.raw.Steps)
		require.NoError(t, out.mapErr)
		require.Equal(t, Exhausted, out.mapped.Status)
		require.Equal(t, 1, out.mapped.Steps)
		require.NotNil(t, out.mapped.Candidate)
		require.Equal(t, "A", out.mapped.Candidate.Content)
		require.Nil(t, out.mapped.Verification)
		require.Equal(t, exhaustedExplanation, out.mapped.Explanation)
	})

	t.Run("limit 2 approval", func(t *testing.T) {
		initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
		out := workflowRun(t, workflowScript{
			generator: []generatorStep{{content: "A", propose: true}},
			verifier:  []verifierStep{{verdict: Approve, feedback: "ok"}},
		}, initial, graph.WithMaxSteps(2))
		require.NoError(t, out.runErr)
		require.NoError(t, out.mapErr)
		require.Equal(t, Approved, out.mapped.Status)
		require.Equal(t, 2, out.mapped.Steps)
		require.NotNil(t, out.mapped.Candidate)
		require.Equal(t, "A", out.mapped.Candidate.Content)
		require.NotNil(t, out.mapped.Verification)
		require.Equal(t, Approve, out.mapped.Verification.Verdict)
	})

	t.Run("limit 2 revise", func(t *testing.T) {
		initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
		out := workflowRun(t, workflowScript{
			generator: []generatorStep{{content: "A", propose: true}},
			verifier:  []verifierStep{{verdict: Revise, feedback: "revise-feedback"}},
		}, initial, graph.WithMaxSteps(2))
		workflowRequireAdmissionExhaustion(t, out.runErr, nodeReviser, 3)
		require.Equal(t, 2, out.raw.Steps)
		require.NoError(t, out.mapErr)
		require.Equal(t, Exhausted, out.mapped.Status)
		require.Equal(t, 2, out.mapped.Steps)
		require.NotNil(t, out.mapped.Candidate)
		require.Equal(t, "A", out.mapped.Candidate.Content)
		require.NotNil(t, out.mapped.Verification)
		require.Equal(t, Revise, out.mapped.Verification.Verdict)
		require.Equal(t, "revise-feedback", out.mapped.Verification.Feedback)
		require.Equal(t, exhaustedExplanation, out.mapped.Explanation)
		require.NotContains(t, out.mapped.Explanation, "revise-feedback")
	})

	t.Run("limit 3 replacement", func(t *testing.T) {
		for _, replacement := range []struct {
			name    string
			content string
		}{
			{name: "new text", content: "B"},
			{name: "identical text", content: "A"},
		} {
			t.Run(replacement.name, func(t *testing.T) {
				initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
				var firstCandidate *Candidate
				out := workflowRun(t, workflowScript{
					generator: []generatorStep{{content: "A", propose: true}},
					verifier: []verifierStep{{
						verdict:  Revise,
						feedback: "feedback",
						before:   func(state *runState) { firstCandidate = state.candidate },
					}},
					reviser: []reviserStep{{content: replacement.content, propose: true}},
				}, initial, graph.WithMaxSteps(3))
				workflowRequireAdmissionExhaustion(t, out.runErr, nodeVerifier, 4)
				require.Equal(t, 3, out.raw.Steps)
				require.NoError(t, out.mapErr)
				require.Equal(t, Exhausted, out.mapped.Status)
				require.Equal(t, 3, out.mapped.Steps)
				require.NotNil(t, firstCandidate)
				require.NotNil(t, out.mapped.Candidate)
				require.NotSame(t, firstCandidate, out.mapped.Candidate)
				require.Equal(t, replacement.content, out.mapped.Candidate.Content)
				require.Nil(t, out.mapped.Verification)
				require.Equal(t, exhaustedExplanation, out.mapped.Explanation)
			})
		}
	})

	t.Run("limit 4 approval", func(t *testing.T) {
		initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
		out := workflowRun(t, workflowScript{
			generator: []generatorStep{{content: "A", propose: true}},
			verifier: []verifierStep{
				{verdict: Revise, feedback: "feedback1"},
				{verdict: Approve, feedback: "feedback2"},
			},
			reviser: []reviserStep{{content: "B", propose: true}},
		}, initial, graph.WithMaxSteps(4))
		require.NoError(t, out.runErr)
		require.NoError(t, out.mapErr)
		require.Equal(t, Approved, out.mapped.Status)
		require.Equal(t, 4, out.mapped.Steps)
		require.NotNil(t, out.mapped.Candidate)
		require.Equal(t, "B", out.mapped.Candidate.Content)
		require.NotNil(t, out.mapped.Verification)
		require.Equal(t, Approve, out.mapped.Verification.Verdict)
		require.Equal(t, "feedback2", out.mapped.Verification.Feedback)
	})

	t.Run("limit 2 after verifier restart", func(t *testing.T) {
		initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
		out := workflowRun(t, workflowScript{
			generator: []generatorStep{{content: "A", propose: true}},
			verifier:  []verifierStep{{verdict: Restart, feedback: "feedback1"}},
		}, initial, graph.WithMaxSteps(2))
		workflowRequireAdmissionExhaustion(t, out.runErr, nodeGenerator, 3)
		require.Equal(t, 2, out.raw.Steps)
		require.NoError(t, out.mapErr)
		require.Equal(t, Exhausted, out.mapped.Status)
		require.Equal(t, 2, out.mapped.Steps)
		require.NotNil(t, out.mapped.Candidate)
		require.Equal(t, "A", out.mapped.Candidate.Content)
		require.NotNil(t, out.mapped.Verification)
		require.Equal(t, Restart, out.mapped.Verification.Verdict)
		require.Equal(t, "feedback1", out.mapped.Verification.Feedback)
		require.Equal(t, "feedback1", out.mapped.Explanation)
	})

	t.Run("limit 3 after reviser restart", func(t *testing.T) {
		initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
		out := workflowRun(t, workflowScript{
			generator: []generatorStep{{content: "A", propose: true}},
			verifier:  []verifierStep{{verdict: Revise, feedback: "feedback1"}},
			reviser:   []reviserStep{{content: "reason2", propose: false}},
		}, initial, graph.WithMaxSteps(3))
		workflowRequireAdmissionExhaustion(t, out.runErr, nodeGenerator, 4)
		require.Equal(t, 3, out.raw.Steps)
		require.NoError(t, out.mapErr)
		require.Equal(t, Exhausted, out.mapped.Status)
		require.Equal(t, 3, out.mapped.Steps)
		require.NotNil(t, out.mapped.Candidate)
		require.Equal(t, "A", out.mapped.Candidate.Content)
		require.NotNil(t, out.mapped.Verification)
		require.Equal(t, Revise, out.mapped.Verification.Verdict)
		require.Equal(t, "feedback1", out.mapped.Verification.Feedback)
		require.Equal(t, "reason2", out.mapped.Explanation)
	})

	t.Run("last-step approval stands", func(t *testing.T) {
		t.Run("solve", func(t *testing.T) {
			initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
			out := workflowRun(t, workflowScript{
				generator: []generatorStep{{content: "A", propose: true}},
				verifier:  []verifierStep{{verdict: Approve, feedback: "ok"}},
			}, initial, graph.WithMaxSteps(2))
			require.NoError(t, out.runErr)
			require.NoError(t, out.mapErr)
			require.Equal(t, Approved, out.mapped.Status)
			require.Equal(t, 2, out.mapped.Steps)
			require.NotEqual(t, Exhausted, out.mapped.Status)
		})
		t.Run("verify", func(t *testing.T) {
			initial := workflowInitial(t, Request{
				Problem:   "problem",
				Candidate: &Candidate{Content: "A"},
			}, modeVerify)
			out := workflowRun(t, workflowScript{
				verifier: []verifierStep{{verdict: Approve, feedback: "ok"}},
			}, initial, graph.WithMaxSteps(1))
			require.NoError(t, out.runErr)
			require.NoError(t, out.mapErr)
			require.Equal(t, Approved, out.mapped.Status)
			require.Equal(t, 1, out.mapped.Steps)
		})
	})

	t.Run("unlimited and overrides", func(t *testing.T) {
		t.Run("compile default one exhausts", func(t *testing.T) {
			initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
			out := workflowRunScript(t, workflowFourStepScript(), initial, []graph.CompileOption{graph.WithDefaultMaxSteps(1)})
			workflowRequireAdmissionExhaustion(t, out.runErr, nodeVerifier, 2)
			require.Equal(t, 1, out.raw.Steps)
			require.NoError(t, out.mapErr)
			require.Equal(t, Exhausted, out.mapped.Status)
			require.Equal(t, 1, out.mapped.Steps)
			require.Equal(t, exhaustedExplanation, out.mapped.Explanation)
		})

		t.Run("run max steps overrides default", func(t *testing.T) {
			initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
			out := workflowRunScript(
				t,
				workflowFourStepScript(),
				initial,
				[]graph.CompileOption{graph.WithDefaultMaxSteps(1)},
				graph.WithMaxSteps(4),
			)
			require.NoError(t, out.runErr)
			require.NoError(t, out.mapErr)
			require.Equal(t, Approved, out.mapped.Status)
			require.Equal(t, 4, out.mapped.Steps)
			require.Equal(t, 4, out.raw.Steps)
			require.NotNil(t, out.mapped.Candidate)
			require.Equal(t, "B", out.mapped.Candidate.Content)
			require.NotNil(t, out.mapped.Verification)
			require.Equal(t, Approve, out.mapped.Verification.Verdict)
			require.Equal(t, "feedback2", out.mapped.Verification.Feedback)
		})

		t.Run("unlimited run option overrides default", func(t *testing.T) {
			initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
			out := workflowRunScript(
				t,
				workflowFourStepScript(),
				initial,
				[]graph.CompileOption{graph.WithDefaultMaxSteps(1)},
				graph.WithUnlimitedSteps(),
			)
			require.NoError(t, out.runErr)
			require.NoError(t, out.mapErr)
			require.Equal(t, Approved, out.mapped.Status)
			require.Equal(t, 4, out.mapped.Steps)
			require.Equal(t, 4, out.raw.Steps)
		})

		t.Run("compile default two enforces limit", func(t *testing.T) {
			initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
			out := workflowRunScript(t, workflowFourStepScript(), initial, []graph.CompileOption{graph.WithDefaultMaxSteps(2)})
			workflowRequireAdmissionExhaustion(t, out.runErr, nodeReviser, 3)
			require.Equal(t, 2, out.raw.Steps)
			require.NoError(t, out.mapErr)
			require.Equal(t, Exhausted, out.mapped.Status)
			require.Equal(t, 2, out.mapped.Steps)
			require.NotNil(t, out.mapped.Candidate)
			require.Equal(t, "A", out.mapped.Candidate.Content)
			require.NotNil(t, out.mapped.Verification)
			require.Equal(t, Revise, out.mapped.Verification.Verdict)
		})
	})

	t.Run("run option error", func(t *testing.T) {
		initial := workflowInitial(t, Request{
			Problem:   "problem",
			Candidate: &Candidate{Content: "A"},
		}, modeSolve)
		workflow, err := buildGraph(scriptedNodes(t, workflowScript{
			verifier: []verifierStep{{verdict: Approve, feedback: "must not run"}},
		}))
		require.NoError(t, err)
		raw, runErr := workflow.Run(t.Context(), initial, graph.WithMaxSteps(0))
		require.Error(t, runErr)
		require.Equal(t, 0, raw.Steps)
		require.Equal(t, initial, raw.State)
		require.Same(t, initial.candidate, raw.State.candidate)
		require.Same(t, initial.usage, raw.State.usage)
		require.Nil(t, raw.ObserverErrors)

		mapped, mapErr := mapResult(raw, runErr)
		require.Error(t, mapErr)
		require.Empty(t, mapped.Status)
		require.Empty(t, mapped.Explanation)
		require.Same(t, initial.candidate, mapped.Candidate)
		require.Nil(t, mapped.Verification)
		require.Equal(t, 0, mapped.Steps)
		require.Equal(t, Usage{}, mapped.Usage)
		require.Nil(t, mapped.ObserverErrors)
		require.ErrorIs(t, mapErr, runErr)
	})

	t.Run("node-returned sentinel remains failure", func(t *testing.T) {
		nested := &graph.ExecutionError{
			Node:  nodeVerifier,
			Phase: graph.PhaseAdmission,
			Step:  2,
			Err:   graph.ErrMaxStepsExceeded,
		}
		for _, tc := range []struct {
			name string
			err  error
		}{
			{name: "direct sentinel", err: graph.ErrMaxStepsExceeded},
			{name: "wrapped sentinel", err: fmt.Errorf("wrapped: %w", graph.ErrMaxStepsExceeded)},
			{name: "nested execution error", err: nested},
		} {
			t.Run(tc.name, func(t *testing.T) {
				initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
				out := workflowRun(t, workflowScript{
					generator: []generatorStep{{content: "A", propose: true}},
					verifier:  []verifierStep{{err: tc.err}},
				}, initial)
				require.Error(t, out.runErr)
				execution, ok := errors.AsType[*graph.ExecutionError](out.runErr)
				require.True(t, ok)
				require.Equal(t, graph.PhaseNode, execution.Phase)
				require.Equal(t, nodeVerifier, execution.Node)
				require.Equal(t, 2, execution.Step)
				require.ErrorIs(t, out.runErr, graph.ErrMaxStepsExceeded)
				require.Equal(t, 2, out.raw.Steps)
				require.Error(t, out.mapErr)
				require.Empty(t, out.mapped.Status)
				require.NotEqual(t, Exhausted, out.mapped.Status)
				require.Empty(t, out.mapped.Explanation)
				require.NotNil(t, out.mapped.Candidate)
				require.Equal(t, "A", out.mapped.Candidate.Content)
				require.Nil(t, out.mapped.Verification)
				require.Equal(t, 2, out.mapped.Steps)
				require.ErrorIs(t, out.mapErr, graph.ErrMaxStepsExceeded)
				mappedExecution, ok := errors.AsType[*graph.ExecutionError](out.mapErr)
				require.True(t, ok)
				require.Equal(t, graph.PhaseNode, mappedExecution.Phase)
			})
		}
	})

	t.Run("synthetic error classification", func(t *testing.T) {
		base := runState{
			candidate:   &Candidate{Content: "A"},
			next:        routeApprove,
			status:      Approved,
			explanation: "uncommitted explanation",
			usage:       &Usage{},
		}
		for _, tc := range []struct {
			name string
			err  error
		}{
			{
				name: "admission wrong error",
				err:  &graph.ExecutionError{Node: nodeVerifier, Phase: graph.PhaseAdmission, Step: 2, Err: errors.New("other")},
			},
			{
				name: "admission wrapped sentinel",
				err:  &graph.ExecutionError{Node: nodeVerifier, Phase: graph.PhaseAdmission, Step: 2, Err: fmt.Errorf("wrapped: %w", graph.ErrMaxStepsExceeded)},
			},
			{
				name: "wrapped admission execution error",
				err: fmt.Errorf("outer: %w", &graph.ExecutionError{
					Node:  nodeVerifier,
					Phase: graph.PhaseAdmission,
					Step:  2,
					Err:   graph.ErrMaxStepsExceeded,
				}),
			},
			{
				name: "node phase exact sentinel",
				err:  &graph.ExecutionError{Node: nodeVerifier, Phase: graph.PhaseNode, Step: 2, Err: graph.ErrMaxStepsExceeded},
			},
			{
				name: "routing phase exact sentinel",
				err:  &graph.ExecutionError{Node: nodeVerifier, Phase: graph.PhaseRouting, Step: 2, Err: graph.ErrMaxStepsExceeded},
			},
			{
				name: "bare sentinel",
				err:  graph.ErrMaxStepsExceeded,
			},
			{
				name: "wrapped sentinel",
				err:  fmt.Errorf("wrapped: %w", graph.ErrMaxStepsExceeded),
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				result := graph.Result[runState]{State: base, Steps: 3}
				mapped, mapErr := mapResult(result, tc.err)
				require.Error(t, mapErr)
				require.Empty(t, mapped.Status)
				require.Empty(t, mapped.Explanation)
				require.Same(t, base.candidate, mapped.Candidate)
				require.Nil(t, mapped.Verification)
				require.Equal(t, 3, mapped.Steps)
				require.ErrorIs(t, mapErr, tc.err)
			})
		}

		direct := &graph.ExecutionError{
			Node:  nodeVerifier,
			Phase: graph.PhaseAdmission,
			Step:  2,
			Err:   graph.ErrMaxStepsExceeded,
		}
		result := graph.Result[runState]{State: base, Steps: 1}
		mapped, mapErr := mapResult(result, direct)
		require.NoError(t, mapErr)
		require.Equal(t, Exhausted, mapped.Status)
		require.Equal(t, exhaustedExplanation, mapped.Explanation)
		require.Same(t, base.candidate, mapped.Candidate)
		require.Equal(t, 1, mapped.Steps)
	})
}

func TestWorkflow_ConcurrentRunsIndependent(t *testing.T) {
	generator := func(_ context.Context, in runState) (runState, error) {
		in.usage.Generator.PromptTokens = int64(len(in.problem))
		in.usage.Generator.TotalTokens = int64(len(in.problem) * 2)
		return in.acceptGeneratorProposal(fmt.Sprintf("answer:%s", in.problem)), nil
	}
	verifier := func(_ context.Context, in runState) (runState, error) {
		in.usage.Verifier.CompletionTokens = int64(len(in.problem) * 3)
		return in.acceptVerification(Approve, fmt.Sprintf("verified:%s", in.problem))
	}
	reviser := func(_ context.Context, in runState) (runState, error) {
		return in, fmt.Errorf("unexpected reviser invocation")
	}
	workflow, err := buildGraph(roleNodes{
		generator: generator,
		verifier:  verifier,
		reviser:   reviser,
	})
	require.NoError(t, err)

	const runCount = 24
	type outcome struct {
		result Result
		err    error
	}
	outcomes := make([]outcome, runCount)
	ctx := t.Context()
	start := make(chan struct{})
	var wait sync.WaitGroup
	for i := range runCount {
		wait.Add(1)
		go func(index int) {
			defer wait.Done()
			problem := fmt.Sprintf("problem-%02d-marker", index)
			initial, initialErr := initialRunState(Request{Problem: problem}, modeSolve)
			if initialErr != nil {
				outcomes[index] = outcome{err: initialErr}
				return
			}
			<-start
			raw, runErr := workflow.Run(ctx, initial)
			if runErr != nil {
				outcomes[index] = outcome{err: runErr}
				return
			}
			mapped, mapErr := mapResult(raw, runErr)
			if mapErr != nil {
				outcomes[index] = outcome{err: mapErr}
				return
			}
			outcomes[index] = outcome{result: mapped}
		}(i)
	}
	close(start)
	wait.Wait()

	for index, got := range outcomes {
		problem := fmt.Sprintf("problem-%02d-marker", index)
		require.NoError(t, got.err)
		require.Equal(t, Approved, got.result.Status)
		require.Equal(t, 2, got.result.Steps)
		require.NotNil(t, got.result.Candidate)
		require.Equal(t, fmt.Sprintf("answer:%s", problem), got.result.Candidate.Content)
		require.NotNil(t, got.result.Verification)
		require.Equal(t, Approve, got.result.Verification.Verdict)
		require.Equal(t, fmt.Sprintf("verified:%s", problem), got.result.Verification.Feedback)
		require.Empty(t, got.result.Explanation)
		require.Equal(t, int64(len(problem)), got.result.Usage.Generator.PromptTokens)
		require.Equal(t, int64(len(problem)*2), got.result.Usage.Generator.TotalTokens)
		require.Equal(t, int64(len(problem)*3), got.result.Usage.Verifier.CompletionTokens)
		require.Zero(t, got.result.Usage.Verifier.PromptTokens)
		require.Zero(t, got.result.Usage.Reviser.TotalTokens)
		require.Zero(t, got.result.Usage.Compaction.TotalTokens)
	}
}
