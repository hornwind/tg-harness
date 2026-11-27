package dreaming_test

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"
)

// This file exercises the saturated-pool admission-rejection path on a REAL
// agent pool in NonBlocking mode. It covers admission rejection ONLY: a child
// the pool refuses at Submit. The accepted-but-queued-child starvation
// topology (a child waiting behind a parent that waits for it) is deliberately
// NOT covered — the user declined that experiment as disproportionate work —
// and no limiter or staging machinery is added here.

// childAttempt records what one GraphWire-shaped child submission did.
type childAttempt struct {
	mu        sync.Mutex
	attempts  int
	submitErr error
	returned  error
	elapsed   time.Duration
	completed bool
}

func (c *childAttempt) snapshot() (attempts int, submitErr, returned error, elapsed time.Duration, completed bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.attempts, c.submitErr, c.returned, c.elapsed, c.completed
}

// graphWireChildSubmit models the synchronous generation call the ingestion
// path makes on the shared pool, shaped exactly like GraphWire's attemptOnce:
// a zero-tool agent submitted with Submit, drained through a buffered
// completion channel, and a Submit refusal wrapped as a terminal QueryError
// that is never retried. The rejection branch is the path under test.
func graphWireChildSubmit(ctx context.Context, pool *agentpool.AgentPool, llm llms.Model, rec *childAttempt) error {
	resultCh := make(chan *agentpool.AgentResult, 1)
	history := lightweight.BuildHistory("graphwire child system", "generate the extraction", nil)
	task := &agentpool.AgentTask{
		Agent:   lightweight.New(llm, nil, lightweight.WithMaxIterations(1)),
		History: &history,
		OnComplete: func(result *agentpool.AgentResult) {
			rec.mu.Lock()
			rec.completed = true
			rec.mu.Unlock()
			resultCh <- result
		},
	}

	rec.mu.Lock()
	rec.attempts++
	rec.mu.Unlock()

	start := time.Now()
	err := pool.Submit(ctx, task)
	elapsed := time.Since(start)

	rec.mu.Lock()
	rec.submitErr = err
	rec.elapsed = elapsed
	rec.mu.Unlock()

	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			cancelled := grapherr.NewCancelledError("generate", ctxErr)
			rec.mu.Lock()
			rec.returned = cancelled
			rec.mu.Unlock()
			return cancelled
		}
		// Terminal: the attempt never ran and is not retried.
		queryErr := grapherr.QueryError("generate", fmt.Errorf(
			"the agent pool did not accept the generation task: %w; the attempt never ran and is not retried; check pool capacity or lifecycle and call again", err))
		rec.mu.Lock()
		rec.returned = queryErr
		rec.mu.Unlock()
		return queryErr
	}

	result := <-resultCh
	rec.mu.Lock()
	rec.returned = result.Error
	rec.mu.Unlock()
	return result.Error
}

// submitFiller submits one fake pool task whose model holds until released
// (held) or answers at once (quick). It returns the model and a channel closed
// when the task's completion callback fires.
func submitFiller(t *testing.T, pool *agentpool.AgentPool, name string, held bool) (*fakeModel, chan struct{}) {
	t.Helper()
	m := newFakeModel(t, name, held, modelTurn{Content: "filler answer"})
	llm := m.backend(t).GetLLM()
	history := lightweight.BuildHistory("filler system", "wait for release", nil)
	done := make(chan struct{})
	task := &agentpool.AgentTask{
		Agent:   lightweight.New(llm, nil, lightweight.WithMaxIterations(1)),
		History: &history,
		OnComplete: func(*agentpool.AgentResult) {
			close(done)
		},
	}
	require.NoError(t, pool.Submit(t.Context(), task))
	return m, done
}

// probeSubmit submits a quick task and returns the admission error, so a test
// can confirm the pool is full (ErrPoolFull) or has drained (nil).
func probeSubmit(t *testing.T, pool *agentpool.AgentPool) error {
	t.Helper()
	m := newFakeModel(t, fmt.Sprintf("dreaming-probe-%d", time.Now().UnixNano()), false, modelTurn{Content: "probe"})
	llm := m.backend(t).GetLLM()
	history := lightweight.BuildHistory("probe system", "probe", nil)
	return pool.Submit(t.Context(), &agentpool.AgentTask{
		Agent:   lightweight.New(llm, nil, lightweight.WithMaxIterations(1)),
		History: &history,
	})
}

func awaitDone(t *testing.T, done chan struct{}) {
	t.Helper()
	select {
	case <-done:
	case <-time.After(waitCeiling):
		t.Fatal("a filler task never completed")
	}
}

// startSaturatedParent fills a real NonBlocking pool (two workers, queue of
// one) with blocking fakes, admits one dreaming run whose graph agent holds on
// the last free worker, and refills the queue so the pool is saturated again
// while the parent runs. Releasing the graph gate lets the parent's add_memory
// tool submit a GraphWire-shaped child into a full pool. The fillers release at
// cleanup so the pool drains.
func startSaturatedParent(t *testing.T, graphTurns []modelTurn) (*runEnv, *childAttempt, *fakeModel, chan models.RunStatus) {
	t.Helper()
	env := newRunEnv(t, runOptions{
		poolWorkers: 2,
		poolQueue:   1,
		holdGraph:   true,
		inputs:      []diskInput{{name: "100-compaction.md", content: "Alice works at Acme"}},
		graph:       graphTurns,
	})
	childModel := newFakeModel(t, "dreaming-verify-child", false, modelTurn{Content: `{"ok":true}`})
	childLLM := childModel.backend(t).GetLLM()
	rec := &childAttempt{}
	env.seams.admissionFn = func(ctx context.Context) error {
		return graphWireChildSubmit(ctx, env.pool, childLLM, rec)
	}

	// Both workers busy, queue full: the pool refuses a probe.
	fillerA, _ := submitFiller(t, env.pool, "dreaming-filler-a", true)
	fillerA.gate.awaitEntered(t)
	fillerB, _ := submitFiller(t, env.pool, "dreaming-filler-b", true)
	fillerB.gate.awaitEntered(t)
	_, doneC := submitFiller(t, env.pool, "dreaming-filler-c", false) // queued, quick
	require.ErrorIs(t, probeSubmit(t, env.pool), agentpool.ErrPoolFull, "the pool must be saturated before the parent runs")

	// Free one worker: releasing B lets its worker drain the quick queued C
	// and exit, leaving a single free worker for the parent.
	fillerB.unblock()
	awaitDone(t, doneC)

	done := env.start(t, env.coord)
	awaitRequests(t, env.graph, 1) // the parent's graph agent holds on the freed worker

	// Refill the queue so the pool is saturated while the parent runs.
	_, _ = submitFiller(t, env.pool, "dreaming-filler-d", true)
	return env, rec, childModel, done
}

// TestSaturationAdmissionRejectionErrPoolFull pins the nested rejection path:
// a dreaming parent running on a saturated real pool submits a GraphWire-shaped
// child whose Submit returns ErrPoolFull promptly, the parent receives a
// terminal QueryError (no retry), and the run reports the refusal honestly. A
// second occurrence whose own task submission is refused fails truthfully with
// the capacity event logged and its buffer retained.
func TestSaturationAdmissionRejectionErrPoolFull(t *testing.T) {
	apply := modelTurn{ToolCalls: []modelCall{
		{Name: "add_memory", Args: `{"name":"Alice at Acme","text":"Alice works at Acme"}`},
	}}
	report := modelTurn{Content: "OUTCOME SUMMARY\nadded: 0\nnote: the generation child was refused by the full pool; reported honestly"}
	env, rec, childModel, done := startSaturatedParent(t, []modelTurn{apply, report})

	env.graph.unblock()
	assert.Equal(t, models.StatusCompleted, awaitStatus(t, done),
		"a finished graph pass is a success; the refused child is reported honestly, not a coordinator failure")

	attempts, submitErr, returned, elapsed, completed := rec.snapshot()
	assert.Equal(t, 1, attempts, "GraphWire does not retry ErrPoolFull: exactly one submission attempt")
	require.ErrorIs(t, submitErr, agentpool.ErrPoolFull, "the child Submit returns ErrPoolFull")
	assert.Less(t, elapsed, 2*time.Second, "the rejection is prompt: no hang in the admission-rejection path")
	assert.False(t, completed, "the refused child's completion callback never fires")
	assert.Zero(t, childModel.requestCount(), "the refused child never reached its model")
	qerr, ok := errors.AsType[*grapherr.Error](returned)
	require.True(t, ok, "the parent receives a terminal grapherr error")
	assert.Equal(t, grapherr.KindQuery, qerr.Kind, "the refusal is a terminal QueryError, not a retryable transport class")
	require.ErrorIs(t, returned, agentpool.ErrPoolFull)

	// The terminal refusal reaches the parent as its tool response.
	requests := env.graph.received()
	require.Len(t, requests, 2)
	responses := requests[1].toolResponses()
	require.Len(t, responses, 1)
	assert.Contains(t, responses[0], "not accepted")
	assert.Equal(t, 1, env.seams.mutationCount(), "the add seam was reached once; the child it submitted was refused")
	assert.Equal(t, 1, countWith(env.logs, "outcome summary logged verbatim"))
	env.awaitReleased(t)

	// A fresh occurrence against the still-saturated pool fails at its own
	// submission: the run fails truthfully, logs the capacity event, retains
	// its buffer, and purges nothing.
	purgeBefore := purgeCount(env.logs)
	plantInput(t, env.chatDir, "300-compaction.md", "a newer fact")
	_, _ = submitFiller(t, env.pool, "dreaming-filler-e", true) // refills the queue
	require.ErrorIs(t, probeSubmit(t, env.pool), agentpool.ErrPoolFull, "the pool is saturated again for the second occurrence")
	retained := diskState(t, env.chatDir)

	second := env.run(t, env.coord)
	assert.True(t, second.admitted)
	assert.Equal(t, models.StatusFailed, second.status, "a refused submission fails the run truthfully")
	fields := loggedFields(t, env.logs, zapcore.ErrorLevel, "the consolidator task did not complete")
	assert.Equal(t, "consolidator", fields["stage"])
	assert.Equal(t, true, fields["pool_at_capacity"], "the capacity event is a typed field")
	assert.Contains(t, loggedErrorText(t, fields), "did not accept the consolidator task")
	assert.Equal(t, retained, diskState(t, env.chatDir), "a submission-refused run retains its input")
	assert.Equal(t, purgeBefore, purgeCount(env.logs), "no purge follows a failed run")
}

// saturatePool fills both workers and the queue of a two-worker, queue-one pool
// with blocking fakes and confirms a probe is refused. It returns the filler
// models and their completion channels so a test can drain the pool.
func saturatePool(t *testing.T, env *runEnv) ([]*fakeModel, []chan struct{}) {
	t.Helper()
	var fillers []*fakeModel
	var dones []chan struct{}
	for _, name := range []string{"dreaming-sat-a", "dreaming-sat-b", "dreaming-sat-c"} {
		m, done := submitFiller(t, env.pool, name, true)
		fillers = append(fillers, m)
		dones = append(dones, done)
	}
	fillers[0].gate.awaitEntered(t)
	fillers[1].gate.awaitEntered(t)
	require.ErrorIs(t, probeSubmit(t, env.pool), agentpool.ErrPoolFull)
	return fillers, dones
}

// TestSaturationGuardReleasedOnCompletion pins the ownership accounting under
// saturation: an accepted parent's guard releases only on its observed
// completion (a held parent skips in-between occurrences), and a refused
// submission releases the guard immediately because the rejected task was
// never accepted — no phantom pending count keeps the chat locked.
func TestSaturationGuardReleasedOnCompletion(t *testing.T) {
	t.Run("an accepted parent releases on observed completion", func(t *testing.T) {
		env, _, _, done := startSaturatedParent(t, []modelTurn{{Content: "OUTCOME SUMMARY\nadded: 0"}})

		admittedBefore := countWith(env.logs, "dreaming run admitted")
		second := env.run(t, env.coord)
		assert.False(t, second.admitted, "the held parent skips an in-between occurrence")
		assert.Equal(t, models.StatusCompleted, second.status)
		assert.Equal(t, admittedBefore, countWith(env.logs, "dreaming run admitted"))
		assert.Zero(t, countWith(env.logs, "ownership released"), "the guard stays held while the parent runs")

		env.graph.unblock()
		assert.Equal(t, models.StatusCompleted, awaitStatus(t, done))
		env.awaitReleased(t)
		released := loggedFields(t, env.logs, zapcore.InfoLevel, "ownership released")
		assert.Equal(t, int64(runChatID), released["chat_id"])
		assert.Equal(t, runJobName, released["job_name"])

		third := env.run(t, env.coord)
		assert.True(t, third.admitted, "after the release the next occurrence is admitted")
		assert.Equal(t, models.StatusCompleted, third.status)
	})

	t.Run("a refused submission releases the guard immediately", func(t *testing.T) {
		env := newRunEnv(t, runOptions{
			poolWorkers: 2,
			poolQueue:   1,
			inputs:      []diskInput{{name: "100-compaction.md", content: "Alice works at Acme"}},
		})
		fillers, dones := saturatePool(t, env)
		retained := diskState(t, env.chatDir)

		first := env.run(t, env.coord)
		assert.True(t, first.admitted)
		assert.Equal(t, models.StatusFailed, first.status)
		fields := loggedFields(t, env.logs, zapcore.ErrorLevel, "the consolidator task did not complete")
		assert.Equal(t, true, fields["pool_at_capacity"])
		assert.Equal(t, retained, diskState(t, env.chatDir))

		// The rejected task was never accepted, so the guard releases at once
		// rather than waiting for a completion callback that will never fire.
		env.awaitReleased(t)
		released := loggedFields(t, env.logs, zapcore.InfoLevel, "ownership released")
		assert.Equal(t, int64(runChatID), released["chat_id"])

		// Once capacity frees, the chat is admitted again: the refusal left no
		// stuck guard.
		for _, f := range fillers {
			f.unblock()
		}
		for _, done := range dones {
			awaitDone(t, done)
		}
		next := env.run(t, env.coord)
		assert.True(t, next.admitted)
		assert.Equal(t, models.StatusCompleted, next.status)
		assert.Empty(t, diskState(t, env.chatDir))
	})
}
