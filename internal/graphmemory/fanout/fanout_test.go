package fanout

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

func TestRunBoundedSubmissionOrder(t *testing.T) {
	t.Parallel()
	res, err := RunBounded(t.Context(), 4, 200, func(_ context.Context, i int) (string, error) {
		time.Sleep(time.Duration(i%7) * time.Millisecond)
		return fmt.Sprintf("item-%d", i), nil
	})
	if err != nil {
		t.Fatalf("RunBounded: %v", err)
	}
	if len(res) != 200 {
		t.Fatalf("got %d results, want 200", len(res))
	}
	for i, r := range res {
		if want := fmt.Sprintf("item-%d", i); r != want {
			t.Fatalf("result[%d] = %q, want %q", i, r, want)
		}
	}
}

func TestRunBoundedFirstChronologicalError(t *testing.T) {
	t.Parallel()
	late := errors.New("late harder failure")
	early := errors.New("early soft failure")

	// Both calls are in flight; index 1 fails immediately and index 0
	// fails later and "harder": the FIRST-occurring error must win even
	// though it was submitted second.
	res, err := RunBounded(t.Context(), 2, 2, func(_ context.Context, i int) (int, error) {
		if i == 0 {
			time.Sleep(150 * time.Millisecond)
			return 0, late
		}
		return 1, early
	})
	if res != nil {
		t.Errorf("results on error = %v, want nil", res)
	}
	if !errors.Is(err, early) {
		t.Errorf("got %v, want the first-occurring error %v", err, early)
	}
}

func TestRunBoundedWaitsForStartedSiblings(t *testing.T) {
	t.Parallel()
	siblingStarted := make(chan struct{})
	siblingRelease := make(chan struct{})
	errored := make(chan struct{})
	done := make(chan error, 1)

	f := func(_ context.Context, i int) (int, error) {
		if i == 1 {
			close(siblingStarted)
			<-siblingRelease
			return 1, nil
		}
		<-siblingStarted
		close(errored)
		return 0, errors.New("first failure")
	}

	go func() {
		_, err := RunBounded(t.Context(), 2, 2, f)
		done <- err
	}()

	<-errored
	select {
	case err := <-done:
		t.Fatalf("RunBounded returned %v before the started sibling drained", err)
	case <-time.After(100 * time.Millisecond):
	}
	close(siblingRelease)
	select {
	case err := <-done:
		if err == nil {
			t.Fatal("RunBounded returned nil error; want the sibling-visible failure")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("RunBounded did not return after the sibling drained")
	}
}

func TestRunBoundedRespectsLimit(t *testing.T) {
	t.Parallel()
	var mu sync.Mutex
	inFlight, high := 0, 0

	res, err := RunBounded(t.Context(), 5, 60, func(_ context.Context, i int) (int, error) {
		mu.Lock()
		inFlight++
		if inFlight > high {
			high = inFlight
		}
		mu.Unlock()
		time.Sleep(2 * time.Millisecond)
		mu.Lock()
		inFlight--
		mu.Unlock()
		return i * i, nil
	})
	if err != nil {
		t.Fatalf("RunBounded: %v", err)
	}
	if high != 5 {
		t.Errorf("high-water mark %d, want full utilization of limit 5", high)
	}
	for i, r := range res {
		if r != i*i {
			t.Fatalf("result[%d] = %d, want %d", i, r, i*i)
		}
	}
}

func TestRunBoundedMidFlightCancelDrains(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithCancel(t.Context())
	began := make(chan int, 4)
	finished := make(chan int, 4)
	var ran atomic.Int32

	f := func(ctx context.Context, i int) (int, error) { //nolint:unparam // the signature is fixed by the API under test
		ran.Add(1)
		began <- i
		<-ctx.Done() // started work drains: it sees cancellation and completes
		finished <- i
		return i, nil
	}

	done := make(chan error, 1)
	go func() {
		_, err := RunBounded(ctx, 2, 4, f)
		done <- err
	}()

	<-began
	<-began // both slots occupied
	cancel()

	select {
	case err := <-done:
		t.Fatalf("RunBounded returned %v before the started calls drained", err)
	case <-finished:
	}
	<-finished

	var err error
	select {
	case err = <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("RunBounded did not return after the drain")
	}
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindCancelled {
		t.Fatalf("want a Canceled-kind error, got %v", err)
	}
	if !errors.Is(err, context.Canceled) {
		t.Errorf("Canceled error must wrap ctx.Err(), got %v", err)
	}
	if got := ran.Load(); got != 2 {
		t.Errorf("%d calls submitted; the 2 in-flight calls must drain and no more may start", got)
	}
}

func TestRunBoundedEntryCancel(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	var calls atomic.Int32
	_, err := RunBounded(ctx, 4, 10, func(_ context.Context, i int) (int, error) {
		calls.Add(1)
		return i, nil
	})
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindCancelled {
		t.Fatalf("want a Canceled-kind error, got %v", err)
	}
	if !errors.Is(err, context.Canceled) {
		t.Errorf("Canceled error must wrap ctx.Err(), got %v", err)
	}
	if calls.Load() != 0 {
		t.Errorf("f ran %d times on an already-canceled context; want 0", calls.Load())
	}
}

func TestRunBoundedZeroN(t *testing.T) {
	t.Parallel()
	var calls atomic.Int32
	res, err := RunBounded(t.Context(), 4, 0, func(_ context.Context, i int) (int, error) {
		calls.Add(1)
		return i, nil
	})
	if err != nil {
		t.Fatalf("RunBounded with n=0: %v", err)
	}
	if res == nil {
		t.Error("n=0 must return an empty non-nil slice")
	}
	if len(res) != 0 {
		t.Errorf("n=0 returned %d results", len(res))
	}
	if calls.Load() != 0 {
		t.Errorf("f ran %d times with n=0; want 0", calls.Load())
	}
}

// A limit <= 0 falls back to MaxCoroutinesDefault; there is no unbounded
// mode.
func TestRunBoundedLimitFallback(t *testing.T) {
	t.Parallel()
	var mu sync.Mutex
	inFlight, high := 0, 0

	res, err := RunBounded(t.Context(), 0, 30, func(_ context.Context, i int) (int, error) {
		mu.Lock()
		inFlight++
		if inFlight > high {
			high = inFlight
		}
		mu.Unlock()
		time.Sleep(2 * time.Millisecond)
		mu.Lock()
		inFlight--
		mu.Unlock()
		return i, nil
	})
	if err != nil {
		t.Fatalf("RunBounded: %v", err)
	}
	if high > MaxCoroutinesDefault {
		t.Errorf("high-water mark %d exceeds the fallback limit %d", high, MaxCoroutinesDefault)
	}
	if len(res) != 30 {
		t.Errorf("got %d results, want 30", len(res))
	}
}
