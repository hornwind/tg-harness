package worker

import (
	"context"
	"testing"
	"time"

	"github.com/adrianbrad/queue"
	"github.com/cenkalti/backoff/v5"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/stretchr/testify/require"
)

// The accumulation check runs on a timer owned by the consumer goroutine,
// with intervals computed locally from the owned backoff policy - no library
// Ticker, whose policy mutation from another goroutine is documented-unsafe.
// The deep accumulation-success path (through the real message handler and
// its summarization LLM call) cannot run in unit tests until the handler is
// behind a seam; until then the end-to-end repair roster owns the proof that
// a real success turn rearms the timer deterministically and without a
// policy race.

// After a successful accumulation turn the policy resets, so the loop's next
// rearm schedules the initial interval (answerCooldown), never the grown
// one the turns before it walked up to.
func TestBackoffReset_RearmsToInitialInterval(t *testing.T) {
	bcf := backoff.NewExponentialBackOff()
	bcf.InitialInterval = answerCooldown
	bcf.MaxInterval = backoffMaxInterval
	// Zero factor disables the library's jitter so the interval assertions
	// are exact; production keeps the default factor.
	bcf.RandomizationFactor = 0
	bcf.Reset()

	first := bcf.NextBackOff()
	require.Equal(t, answerCooldown, first)
	grown := bcf.NextBackOff()
	require.Greater(t, grown, answerCooldown, "repeated turns must grow the interval")

	// The success-turn policy reset, then the interval the loop's rearm
	// consumes: the fresh initial interval, not the grown one.
	bcf.Reset()
	require.Equal(t, answerCooldown, bcf.NextBackOff())
}

// rearmTimer rearms a fired timer to the policy interval and never leaves a
// stale value behind: the next select pass must not see an immediate firing,
// and the rearmed timer must fire again exactly once at the interval.
// Go 1.26 timers use synchronous channels; the assertions pin observable
// behavior under current timer semantics, not legacy drain mechanics.
func TestRearmTimer_DrainsStaleTick(t *testing.T) {
	const interval = 40 * time.Millisecond
	bcf := backoff.NewExponentialBackOff()
	bcf.InitialInterval = interval
	bcf.MaxInterval = interval
	bcf.RandomizationFactor = 0
	bcf.Reset()

	timer := time.NewTimer(bcf.NextBackOff())
	defer timer.Stop()

	// Fire with nobody receiving: the value stays pending on the channel.
	time.Sleep(2 * interval)

	rearmTimer(timer, bcf)

	select {
	case <-timer.C:
		t.Fatal("stale tick fired immediately after rearm")
	default:
	}

	time.Sleep(2 * interval)
	select {
	case <-timer.C:
	default:
		t.Fatal("rearmed timer did not fire at the policy interval")
	}
	select {
	case <-timer.C:
		t.Fatal("timer fired more than once in one interval")
	default:
	}
}

// A green -race canary over the restructured loop: run it for a chat with a
// nil consumer config while the poll case fires repeatedly and the check
// timer stays armed, then cancel and require a prompt clean exit. The
// nil-config guard keeps the deep success path (and its policy reset) out
// of reach here, so a reintroduced library Ticker cannot be shown to race
// in this scenario; that proof belongs to the end-to-end roster once the
// handler seam exists.
func TestRunConsumer_TimerOwnership_NoRaceUnderRaceDetector(t *testing.T) {
	withNilConsumerConfig(t)

	const chatID = int64(880130)
	// The consumer resolves its queue through the read-only lookup and never
	// creates one, so seed it directly: the worker is not a producer.
	pool := queuepool.GetQueuePool()
	if pool.ChatQueues == nil {
		pool.ChatQueues = make(map[int64]*queuepool.ChatQueue)
	}
	pool.ChatQueues[chatID] = &queuepool.ChatQueue{
		Inputs:  queue.NewBlocking([]*models.Carriage{}, queue.WithCapacity(1)),
		Outputs: queue.NewBlocking([]*models.Carriage{}, queue.WithCapacity(1)),
	}

	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() { done <- RunConsumer(ctx, chatID) }()

	time.Sleep(1500 * time.Millisecond)
	cancel()

	select {
	case err := <-done:
		require.NoError(t, err)
	case <-time.After(2 * time.Second):
		t.Fatal("RunConsumer did not exit after cancellation")
	}
}
