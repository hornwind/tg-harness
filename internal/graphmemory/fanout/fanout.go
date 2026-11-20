package fanout

import (
	"context"
	"sync"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// MaxCoroutinesDefault mirrors the upstream graphiti semaphore default:
// every fan-out call site passes the configurable max_coroutines, which
// defaults to 20 per call site; it is not a global cap.
const MaxCoroutinesDefault = 20

// RunBounded runs f(i) for each i in [0, n) with at most limit calls in
// flight. Each result lands at its submission index, so positional
// pairings (e.g. embedding-to-name zips) stay strict. On the first error
// it stops submitting new work but waits for already-started calls, then
// returns the first error in chronological order of occurrence; siblings
// are never canceled. A limit <= 0 falls back to MaxCoroutinesDefault,
// mirroring the upstream default; there is no unbounded mode. Nested
// fan-outs multiply: callers derive and document the worst-case
// concurrency formula.
//
// Errors returned by f come back verbatim and partial results are
// discarded. A context already canceled at entry fails before starting
// any call; a context canceled mid-flight stops submission and, when no
// f error occurred first, reports the Canceled kind wrapping ctx.Err()
// once the started calls have drained. f must not panic: panics
// propagate to the caller of RunBounded.
func RunBounded[T any](ctx context.Context, limit int, n int, f func(ctx context.Context, i int) (T, error)) ([]T, error) {
	if limit <= 0 {
		limit = MaxCoroutinesDefault
	}
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError("fan-out", err)
	}
	if n <= 0 {
		return []T{}, nil
	}

	results := make([]T, n)
	sem := make(chan struct{}, limit)
	var mu sync.Mutex
	var firstErr error
	var firstSeq, seq uint64
	var wg sync.WaitGroup

	record := func(err error) {
		mu.Lock()
		defer mu.Unlock()
		cur := seq
		seq++
		// seq only ever increases under mu and the first recorder holds the
		// smallest value, so firstErr==nil is the only live condition; the
		// comparison is kept as an invariant guard, not a reachable branch.
		if firstErr == nil || cur < firstSeq {
			firstErr, firstSeq = err, cur
		}
	}
	stopped := func() bool {
		mu.Lock()
		errSeen := firstErr != nil
		mu.Unlock()
		return errSeen || ctx.Err() != nil
	}

loop:
	for i := range n {
		if stopped() {
			break
		}
		select {
		case sem <- struct{}{}:
		case <-ctx.Done():
			break loop
		}
		wg.Go(func() {
			defer func() { <-sem }()
			res, err := f(ctx, i)
			if err != nil {
				record(err)
				return
			}
			// Each goroutine writes its own index; no lock needed.
			results[i] = res
		})
	}
	wg.Wait()

	if firstErr != nil {
		return nil, firstErr
	}
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError("fan-out", err)
	}
	return results, nil
}
