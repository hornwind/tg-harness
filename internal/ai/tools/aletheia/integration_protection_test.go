package aletheia

import (
	"context"
	"encoding/json"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	toolscontextstatus "github.com/hornwind/tg-harness/internal/ai/tools/contextstatus"
	"github.com/hornwind/tg-harness/internal/models"
	pkgcontextstatus "github.com/hornwind/tg-harness/pkg/contextstatus"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type jobObservation struct {
	requestID  string
	chatID     int64
	chatOK     bool
	actor      string
	scope      requeststate.ToolScope
	scopeOK    bool
	granted    bool
	deadline   time.Time
	deadlineOK bool
	ctxErr     error
}

func observeJobContext(ctx context.Context) jobObservation {
	requestID, _ := requeststate.GetRequestIDFromContext(ctx)
	chatID, chatOK := requeststate.GetChatIDFromContext(ctx)
	scope, scopeOK := requeststate.ToolScopeFromContext(ctx)
	deadline, deadlineOK := ctx.Deadline()
	return jobObservation{
		requestID: requestID, chatID: chatID, chatOK: chatOK,
		actor: requeststate.ActorFromContext(ctx), scope: scope, scopeOK: scopeOK,
		granted:  requeststate.GraphToolsGrantFromContext(ctx),
		deadline: deadline, deadlineOK: deadlineOK, ctxErr: ctx.Err(),
	}
}

func TestIntegration_JobContextMetadataAndScopeIsolation(t *testing.T) {
	logs := captureIntegrationLogs(t)
	observations := make(chan jobObservation, 1)
	probe := &fixtureTool{
		name: "probe_tool",
		call: func(ctx context.Context, input string) (string, error) {
			obs := observeJobContext(ctx)
			if err := requeststate.GetSharedManager().SetState(obs.requestID, "probe", struct{}{}); err != nil {
				return "", err
			}
			observations <- obs
			return "probe-ok", nil
		},
	}
	firstReply := &scriptedReply{
		toolCalls: []fixtureToolCall{{ID: "call-probe", Name: "probe_tool", Args: `{"q":"TOOL-PAYLOAD-MARKER"}`}},
		usage:     100,
		started:   make(chan struct{}),
		release:   make(chan struct{}),
	}
	gen := newScriptedServer(t,
		firstReply,
		roleReply(t, "propose", "CANDIDATE-MARKER", 100),
	)
	ver := newScriptedServer(t, roleReply(t, "approve", "APPROVED", 100))
	cfg := integrationBackendConfig("it-generator", "it-verifier", "")
	cfg.Timeout = "15s"
	tool, sink := newIntegrationToolForTest(t, integrationOptions{
		generator: gen, verifier: ver, cfg: cfg, source: newFixtureToolSource(probe),
	})

	baseCtx, cancelIncoming := context.WithCancel(t.Context())
	defer cancelIncoming()
	incomingRequestID := requeststate.GenerateRequestID(4242)
	incomingCtx := requeststate.SetRequestIDInContext(baseCtx, incomingRequestID)
	incomingCtx = requeststate.WithActor(incomingCtx, "main-actor")
	incomingCtx = requeststate.WithToolScope(incomingCtx, requeststate.ScopeMain)
	incomingCtx = requeststate.WithGraphToolsGrant(incomingCtx)
	require.Equal(t, requeststate.ScopeMain, mustScope(t, incomingCtx))
	require.True(t, requeststate.GraphToolsGrantFromContext(incomingCtx))

	ack, err := tool.Call(
		incomingCtx,
		callArgs(t, map[string]any{"problem": "PROBLEM-MARKER"}),
	)
	require.NoError(t, err)
	require.NotEmpty(t, ack)

	waitScriptedStart(t, firstReply)
	cancelIncoming()
	require.ErrorIs(t, incomingCtx.Err(), context.Canceled)
	firstReply.unblock()

	var obs jobObservation
	select {
	case obs = <-observations:
	case <-time.After(10 * time.Second):
		t.Fatal("timed out waiting for probe tool observation")
	}

	assert.True(t, obs.chatOK)
	assert.Equal(t, int64(4242), obs.chatID)
	assert.Equal(t, "main-actor", obs.actor)
	assert.True(t, obs.scopeOK)
	assert.Equal(t, requeststate.ScopeSubagentLeaf, obs.scope)
	assert.False(t, obs.granted, "job context must withdraw any inherited graph-tools grant")
	assert.NotEqual(t, incomingRequestID, obs.requestID)
	encodedChatID, ok := requeststate.GetChatIDFromRequestID(obs.requestID)
	require.True(t, ok)
	assert.Equal(t, int64(4242), encodedChatID)
	assert.True(t, obs.deadlineOK)
	assert.False(t, obs.deadline.IsZero())
	remaining := time.Until(obs.deadline)
	assert.Positive(t, remaining)
	assert.LessOrEqual(t, remaining, 15*time.Second, "job deadline must come from the configured timeout")
	assert.NoError(t, obs.ctxErr, "canceling the incoming call context must not cancel the job context")

	offer := waitForOffer(t, sink)
	carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeReply)
	assert.Equal(t, "CANDIDATE-MARKER", carriage.Msg.Text)
	assertIntegrationOutcomeText(t, carriage.Msg.Text, "PROBLEM-MARKER", "TOOL-PAYLOAD-MARKER")

	manager := requeststate.GetSharedManager()
	require.Eventually(t, func() bool {
		_, present := manager.GetState(obs.requestID, "probe")
		return !present
	}, 10*time.Second, 10*time.Millisecond, "job request state must be cleaned after delivery")

	waitIntegrationJobIdle(t, tool)
	assert.Equal(t, 1, sink.count())
	assertLogRecordsExclude(t, logs, "PROBLEM-MARKER", "CANDIDATE-MARKER", "TOOL-PAYLOAD-MARKER")
}

func mustScope(t *testing.T, ctx context.Context) requeststate.ToolScope {
	t.Helper()
	scope, ok := requeststate.ToolScopeFromContext(ctx)
	require.True(t, ok)
	return scope
}

func integrationAllowedDirectTools() []string {
	return []string{
		"delegate_task",
		"agent",
		"orchestrator_status",
		"orchestrator_stop",
		"search_tools",
		"call_tool",
		"context_status",
		"probe_tool",
		"execute_command",
		"shell_info",
		"mcp_aleth_probe",
	}
}

func TestIntegration_RoleToolsetExclusionsAndRefusal(t *testing.T) {
	t.Run("declarations exclude fixed names and match across roles", func(t *testing.T) {
		allowed := integrationAllowedDirectTools()
		excludedFixtures := make(map[string]*fixtureTool, len(roleExcludedTools))
		source := newFixtureToolSource()
		for _, name := range roleExcludedTools {
			fixture := &fixtureTool{name: name}
			excludedFixtures[name] = fixture
			source.add(fixture)
		}
		for _, name := range allowed {
			source.add(&fixtureTool{name: name})
		}

		gen := newScriptedServer(t, roleReply(t, "propose", "DRAFT-MARKER", 100))
		ver := newScriptedServer(t,
			roleReply(t, "revise", "REVISE-FEEDBACK", 100),
			roleReply(t, "approve", "APPROVED", 100),
		)
		rev := newScriptedServer(t, roleReply(t, "propose", "REVISED-MARKER", 100))
		tool, sink := newIntegrationToolForTest(t, integrationOptions{
			generator: gen, verifier: ver, reviser: rev, source: source,
		})

		ack, err := tool.Call(
			incomingCallContext(t, 4242, "main-actor"),
			callArgs(t, map[string]any{"problem": "PROBLEM-MARKER"}),
		)
		require.NoError(t, err)
		require.NotEmpty(t, ack)

		offer := waitForOffer(t, sink)
		carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeReply)
		assert.Equal(t, "REVISED-MARKER", carriage.Msg.Text)
		waitIntegrationJobIdle(t, tool)

		allRequests := slices.Concat(gen.requests(), ver.requests(), rev.requests())
		require.Len(t, allRequests, 4)
		for _, req := range allRequests {
			assert.Equal(t, allowed, req.Tools, "all role declarations must be identical and contain the allowed surface")
			for _, excluded := range roleExcludedTools {
				assert.NotContains(t, req.Tools, excluded)
			}
		}

		lookups := source.lookupNames()
		assert.Equal(t, allowed, lookups, "excluded names must be skipped before lookup")
		for _, excluded := range roleExcludedTools {
			assert.NotContains(t, lookups, excluded)
			assert.Zero(t, excludedFixtures[excluded].calls.Load(), excluded)
			assert.True(t, slices.Contains(lightweight.SubagentExcludedTools, excluded),
				"deferred-bridge exclusions must cover role-excluded tool %q", excluded)
		}
		assert.Contains(t, lightweight.SubagentExcludedTools, "aletheia")
	})

	t.Run("undeclared calls are refused before dispatch", func(t *testing.T) {
		sendMessage := &fixtureTool{name: "send_message"}
		ghost := &fixtureTool{name: "ghost_tool"}
		source := newFixtureToolSource()
		for _, name := range roleExcludedTools {
			if name == sendMessage.name {
				source.add(sendMessage)
				continue
			}
			source.add(&fixtureTool{name: name})
		}
		for _, name := range integrationAllowedDirectTools() {
			source.add(&fixtureTool{name: name})
		}
		gen := newScriptedServer(t,
			toolCallReply(100,
				fixtureToolCall{ID: "call-send", Name: "send_message", Args: "{}"},
				fixtureToolCall{ID: "call-ghost", Name: "ghost_tool", Args: "{}"},
			),
			roleReply(t, "propose", "CANDIDATE-MARKER", 100),
		)
		ver := newScriptedServer(t, roleReply(t, "approve", "APPROVED", 100))
		tool, sink := newIntegrationToolForTest(t, integrationOptions{
			generator: gen, verifier: ver, source: source,
		})

		ack, err := tool.Call(
			incomingCallContext(t, 4242, "main-actor"),
			callArgs(t, map[string]any{"problem": "PROBLEM-MARKER"}),
		)
		require.NoError(t, err)
		require.NotEmpty(t, ack)

		offer := waitForOffer(t, sink)
		carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeReply)
		assert.Equal(t, "CANDIDATE-MARKER", carriage.Msg.Text)
		waitIntegrationJobIdle(t, tool)

		assert.Zero(t, sendMessage.calls.Load(), "excluded fixture tool must never be called")
		assert.Zero(t, ghost.calls.Load(), "undeclared fixture tool must never be called")
		lookups := source.lookupNames()
		assert.NotContains(t, lookups, "send_message")
		assert.NotContains(t, lookups, "ghost_tool")

		requests := gen.requests()
		require.Len(t, requests, 2)
		// The delegation executor rejects names outside the parent declaration
		// list before the restricted executor runs, so its generic refusal is
		// what the model sees for an undeclared tool call.
		for _, callID := range []string{"call-send", "call-ghost"} {
			refusal := toolMessageContent(requests[1], callID)
			assert.Contains(t, refusal, "unavailable")
			assert.Contains(t, refusal, "declared")
		}
		assert.Equal(t, 2, gen.count())
		assert.Equal(t, 1, ver.count())
	})

	t.Run("tools registered after construction appear at job time", func(t *testing.T) {
		source := newFixtureToolSource(&fixtureTool{name: "probe_tool"})
		gen := newScriptedServer(t,
			toolCallReply(100, fixtureToolCall{ID: "call-late", Name: "late_tool", Args: "{}"}),
			roleReply(t, "propose", "CANDIDATE-MARKER", 100),
		)
		ver := newScriptedServer(t, roleReply(t, "approve", "APPROVED", 100))
		tool, sink := newIntegrationToolForTest(t, integrationOptions{
			generator: gen, verifier: ver, source: source,
		})
		late := &fixtureTool{
			name: "late_tool",
			call: func(context.Context, string) (string, error) { return "LATE-RESULT", nil },
		}
		source.add(late)

		ack, err := tool.Call(
			incomingCallContext(t, 4242, "main-actor"),
			callArgs(t, map[string]any{"problem": "PROBLEM-MARKER"}),
		)
		require.NoError(t, err)
		require.NotEmpty(t, ack)

		offer := waitForOffer(t, sink)
		carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeReply)
		assert.Equal(t, "CANDIDATE-MARKER", carriage.Msg.Text)
		waitIntegrationJobIdle(t, tool)

		requests := gen.requests()
		require.Len(t, requests, 2)
		assert.Contains(t, requests[0].Tools, "late_tool")
		assert.Equal(t, int64(1), late.calls.Load())
		assert.Contains(t, toolMessageContent(requests[1], "call-late"), "LATE-RESULT")
	})
}

func TestIntegration_RoleToolExecutorPreservesRawStrings(t *testing.T) {
	cases := []struct {
		name string
		raw  string
	}{
		{name: "plain text", raw: "hello"},
		{name: "quoted string", raw: `"hello"`},
		{name: "json null", raw: "null"},
		{name: "large integer", raw: "9007199254740993"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			probe := &fixtureTool{
				name: "probe_raw",
				call: func(context.Context, string) (string, error) { return tc.raw, nil },
			}
			gen := newScriptedServer(t,
				toolCallReply(100, fixtureToolCall{ID: "call-raw", Name: "probe_raw", Args: "{}"}),
				roleReply(t, "propose", "CANDIDATE-MARKER", 100),
			)
			ver := newScriptedServer(t, roleReply(t, "approve", "APPROVED", 100))
			tool, sink := newIntegrationToolForTest(t, integrationOptions{
				generator: gen, verifier: ver, source: newFixtureToolSource(probe),
			})

			ack, err := tool.Call(
				incomingCallContext(t, 4242, "main-actor"),
				callArgs(t, map[string]any{"problem": "PROBLEM-MARKER"}),
			)
			require.NoError(t, err)
			require.NotEmpty(t, ack)

			offer := waitForOffer(t, sink)
			carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeReply)
			assert.Equal(t, "CANDIDATE-MARKER", carriage.Msg.Text)
			waitIntegrationJobIdle(t, tool)
			assert.Equal(t, int64(1), probe.calls.Load())

			requests := gen.requests()
			require.Len(t, requests, 2)
			expected, marshalErr := json.Marshal(tc.raw)
			require.NoError(t, marshalErr)
			assert.Equal(t, string(expected), toolMessageContent(requests[1], "call-raw"))
		})
	}
}

type capacityObservation struct {
	tool     string
	capacity int64
	bound    bool
}

type capacityRecorder struct {
	mu      sync.Mutex
	entries []capacityObservation
}

func (r *capacityRecorder) record(toolName string, ctx context.Context) {
	entry := capacityObservation{tool: toolName}
	if tracker, ok := pkgcontextstatus.FromContext(ctx); ok {
		entry.bound = true
		entry.capacity = tracker.Snapshot().Capacity
	}
	r.mu.Lock()
	r.entries = append(r.entries, entry)
	r.mu.Unlock()
}

func (r *capacityRecorder) capacitiesFor(toolName string) []int64 {
	r.mu.Lock()
	defer r.mu.Unlock()
	var capacities []int64
	for _, entry := range r.entries {
		if entry.tool == toolName && entry.bound {
			capacities = append(capacities, entry.capacity)
		}
	}
	return capacities
}

type recordingContextStatusTool struct {
	inner *toolscontextstatus.Tool
	rec   *capacityRecorder
}

func (t *recordingContextStatusTool) Name() string        { return t.inner.Name() }
func (t *recordingContextStatusTool) Description() string { return t.inner.Description() }
func (t *recordingContextStatusTool) GetOpenAISchema() llms.Tool {
	return t.inner.GetOpenAISchema()
}
func (t *recordingContextStatusTool) Call(ctx context.Context, input string) (string, error) {
	t.rec.record(t.inner.Name(), ctx)
	return t.inner.Call(ctx, input)
}

func newCapacityFixtureSource(rec *capacityRecorder) *fixtureToolSource {
	probe := &fixtureTool{
		name: "probe_tool",
		call: func(ctx context.Context, input string) (string, error) {
			rec.record("probe_tool", ctx)
			return "probe-ok", nil
		},
	}
	status := &recordingContextStatusTool{inner: toolscontextstatus.New(), rec: rec}
	return newFixtureToolSource(probe, status)
}

func syntheticStatusCallIDs(req recordedRequest) []string {
	var ids []string
	for _, msg := range req.Messages {
		for _, call := range msg.ToolCalls {
			if call.Function.Name == pkgcontextstatus.ToolName && strings.HasPrefix(call.ID, "call_ctxstatus_") {
				ids = append(ids, call.ID)
			}
		}
	}
	return ids
}

func newParentTracker() *pkgcontextstatus.Tracker {
	parent := pkgcontextstatus.New(999999, pkgcontextstatus.InjectOff)
	parent.Acknowledge(pkgcontextstatus.Snapshot{Utilization: 0.99, UtilizationValid: true})
	return parent
}

func assertParentTrackerUntouched(t *testing.T, parent *pkgcontextstatus.Tracker) {
	t.Helper()
	snap := parent.Snapshot()
	assert.Equal(t, uint64(0), snap.Seq)
	assert.True(t, snap.WatermarkSet)
	assert.Equal(t, 0.99, snap.Watermark)
}

func TestIntegration_PerRoleContextStatusCapacity(t *testing.T) {
	t.Run("generator stays silent at sixty five percent", func(t *testing.T) {
		rec := &capacityRecorder{}
		parent := newParentTracker()
		// The manual status round lets the real status adapter report the
		// generator's own bound capacity; the preceding tool call at 65% must
		// stay silent without a synthetic status call.
		gen := newScriptedServer(t,
			toolCallReply(130000, fixtureToolCall{ID: "call-probe", Name: "probe_tool", Args: "{}"}),
			toolCallReply(1000, fixtureToolCall{ID: "call-gen-status", Name: "context_status", Args: "{}"}),
			roleReply(t, "propose", "CANDIDATE-MARKER", 1000),
		)
		ver := newScriptedServer(t, roleReply(t, "approve", "APPROVED", 1000))
		tool, sink := newIntegrationToolForTest(t, integrationOptions{
			generator: gen, verifier: ver, source: newCapacityFixtureSource(rec),
		})
		ctx := pkgcontextstatus.Bind(incomingCallContext(t, 4242, "main-actor"), parent)

		ack, err := tool.Call(ctx, callArgs(t, map[string]any{"problem": "PROBLEM-MARKER"}))
		require.NoError(t, err)
		require.NotEmpty(t, ack)

		offer := waitForOffer(t, sink)
		carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeReply)
		assert.Equal(t, "CANDIDATE-MARKER", carriage.Msg.Text)
		waitIntegrationJobIdle(t, tool)

		requests := gen.requests()
		require.Len(t, requests, 3)
		assert.Empty(t, syntheticStatusCallIDs(requests[1]),
			"sixty five percent of the generator capacity must not inject a synthetic status call")
		assert.Empty(t, syntheticStatusCallIDs(requests[2]))
		statusResult := toolMessageContent(requests[2], "call-gen-status")
		assert.Contains(t, statusResult, "Context usage:")
		assert.Contains(t, statusResult, "200,000")
		assert.Equal(t, []int64{200000}, rec.capacitiesFor("probe_tool"))
		assert.Equal(t, []int64{200000}, rec.capacitiesFor(pkgcontextstatus.ToolName))
		assert.Equal(t, 1, ver.count())
		assertParentTrackerUntouched(t, parent)
	})

	t.Run("verifier injects at one hundred thirty percent", func(t *testing.T) {
		rec := &capacityRecorder{}
		parent := newParentTracker()
		gen := newScriptedServer(t, roleReply(t, "propose", "DRAFT-MARKER", 1000))
		ver := newScriptedServer(t,
			toolCallReply(130000, fixtureToolCall{ID: "call-ver-probe", Name: "probe_tool", Args: "{}"}),
			roleReply(t, "approve", "APPROVED", 40000),
		)
		tool, sink := newIntegrationToolForTest(t, integrationOptions{
			generator: gen, verifier: ver, source: newCapacityFixtureSource(rec),
		})
		ctx := pkgcontextstatus.Bind(incomingCallContext(t, 4242, "main-actor"), parent)

		ack, err := tool.Call(ctx, callArgs(t, map[string]any{"problem": "PROBLEM-MARKER"}))
		require.NoError(t, err)
		require.NotEmpty(t, ack)

		offer := waitForOffer(t, sink)
		carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeReply)
		assert.Equal(t, "DRAFT-MARKER", carriage.Msg.Text)
		waitIntegrationJobIdle(t, tool)

		requests := ver.requests()
		require.Len(t, requests, 2)
		ids := syntheticStatusCallIDs(requests[1])
		require.Len(t, ids, 1, "one hundred thirty percent of the verifier capacity must inject once")
		statusResult := toolMessageContent(requests[1], ids[0])
		assert.Contains(t, statusResult, "Context usage:")
		assert.Contains(t, statusResult, "100,000")
		assert.Equal(t, []int64{100000}, rec.capacitiesFor("probe_tool"))
		assert.Equal(t, []int64{100000}, rec.capacitiesFor(pkgcontextstatus.ToolName))
		assertParentTrackerUntouched(t, parent)
	})

	t.Run("reviser injects at one hundred thirty percent", func(t *testing.T) {
		rec := &capacityRecorder{}
		parent := newParentTracker()
		gen := newScriptedServer(t, roleReply(t, "propose", "DRAFT-MARKER", 1000))
		ver := newScriptedServer(t,
			roleReply(t, "revise", "REVISE-FEEDBACK", 1000),
			roleReply(t, "approve", "APPROVED", 1000),
		)
		rev := newScriptedServer(t,
			toolCallReply(130000, fixtureToolCall{ID: "call-rev-probe", Name: "probe_tool", Args: "{}"}),
			roleReply(t, "propose", "REVISED-MARKER", 40000),
		)
		tool, sink := newIntegrationToolForTest(t, integrationOptions{
			generator: gen, verifier: ver, reviser: rev, source: newCapacityFixtureSource(rec),
		})
		ctx := pkgcontextstatus.Bind(incomingCallContext(t, 4242, "main-actor"), parent)

		ack, err := tool.Call(ctx, callArgs(t, map[string]any{"problem": "PROBLEM-MARKER"}))
		require.NoError(t, err)
		require.NotEmpty(t, ack)

		offer := waitForOffer(t, sink)
		carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeReply)
		assert.Equal(t, "REVISED-MARKER", carriage.Msg.Text)
		waitIntegrationJobIdle(t, tool)

		requests := rev.requests()
		require.Len(t, requests, 2)
		ids := syntheticStatusCallIDs(requests[1])
		require.Len(t, ids, 1, "one hundred thirty percent of the reviser capacity must inject once")
		statusResult := toolMessageContent(requests[1], ids[0])
		assert.Contains(t, statusResult, "Context usage:")
		assert.Contains(t, statusResult, "100,000")
		assert.Equal(t, []int64{100000}, rec.capacitiesFor("probe_tool"))
		assert.Equal(t, []int64{100000}, rec.capacitiesFor(pkgcontextstatus.ToolName))
		assertParentTrackerUntouched(t, parent)
	})
}

func TestIntegration_DelegationBindingVisibility(t *testing.T) {
	probe := &fixtureTool{
		name: "probe_tool",
		call: func(context.Context, string) (string, error) { return "RAW-ROUND-RESULT", nil },
	}
	delegate := &fixtureTool{name: "delegate_task"}
	ghost := &fixtureTool{name: "ghost_tool"}
	gen := newScriptedServer(t,
		toolCallReply(100,
			fixtureToolCall{ID: "call-probe", Name: "probe_tool", Args: `{"x":"TOOL-PAYLOAD-MARKER"}`},
			fixtureToolCall{ID: "call-ghost", Name: "ghost_tool", Args: "{}"},
		),
		roleReply(t, "propose", "CANDIDATE-MARKER", 100),
	)
	ver := newScriptedServer(t, roleReply(t, "approve", "APPROVED", 100))
	source := newFixtureToolSource(delegate, probe)
	tool, sink := newIntegrationToolForTest(t, integrationOptions{
		generator: gen, verifier: ver, source: source,
	})

	ack, err := tool.Call(
		incomingCallContext(t, 4242, "main-actor"),
		callArgs(t, map[string]any{"problem": "PROBLEM-MARKER"}),
	)
	require.NoError(t, err)
	require.NotEmpty(t, ack)

	offer := waitForOffer(t, sink)
	carriage := assertIntegrationEnvelope(t, offer, 4242, models.MsgTypeReply)
	assert.Equal(t, "CANDIDATE-MARKER", carriage.Msg.Text)
	waitIntegrationJobIdle(t, tool)

	requests := gen.requests()
	require.Len(t, requests, 2)
	assert.Contains(t, requests[0].Tools, "delegate_task")
	assert.Contains(t, requests[0].Tools, "probe_tool")
	verRequests := ver.requests()
	require.Len(t, verRequests, 1)
	assert.Contains(t, verRequests[0].Tools, "delegate_task")
	assert.Contains(t, verRequests[0].Tools, "probe_tool")

	expected, marshalErr := json.Marshal("RAW-ROUND-RESULT")
	require.NoError(t, marshalErr)
	assert.Equal(t, string(expected), toolMessageContent(requests[1], "call-probe"))
	refusal := toolMessageContent(requests[1], "call-ghost")
	assert.Contains(t, refusal, "unavailable")
	assert.Contains(t, refusal, "declared")

	assert.Equal(t, int64(1), probe.calls.Load())
	assert.Zero(t, delegate.calls.Load())
	assert.Zero(t, ghost.calls.Load())
	lookups := source.lookupNames()
	assert.Contains(t, lookups, "delegate_task")
	assert.Contains(t, lookups, "probe_tool")
	assert.NotContains(t, lookups, "ghost_tool")
}
