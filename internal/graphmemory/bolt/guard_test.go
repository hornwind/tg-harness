package bolt

import (
	"fmt"
	"sync"
	"testing"
	"time"
)

// guardDeadline bounds every guard test: work that the guard must let
// through still reports a failure instead of hanging the test binary.
const guardDeadline = 5 * time.Second

// guardWait fails the test when done does not close within the deadline.
func guardWait(t *testing.T, done <-chan struct{}, what string) {
	t.Helper()
	select {
	case <-done:
	case <-time.After(guardDeadline):
		t.Fatalf("%s did not finish within %v: the guard blocked work it must let through", what, guardDeadline)
	}
}

func TestGuardSameKeyExcludes(t *testing.T) {
	guard := newKeyedGuard()
	entered := make(chan struct{})
	release := make(chan struct{})
	firstDone := make(chan struct{})

	go func() {
		guard.Lock("k")
		close(entered)
		<-release
		guard.Unlock("k")
		close(firstDone)
	}()
	<-entered

	secondDone := make(chan struct{})
	go func() {
		guard.Lock("k")
		close(secondDone)
		guard.Unlock("k")
	}()

	select {
	case <-secondDone:
		t.Fatal("a second section entered while the key was held")
	case <-time.After(100 * time.Millisecond):
	}
	close(release)
	guardWait(t, secondDone, "the waiting section")
	guardWait(t, firstDone, "the holding section")
}

func TestGuardDistinctKeysOverlap(t *testing.T) {
	guard := newKeyedGuard()
	aIn := make(chan struct{})
	bIn := make(chan struct{})
	failure := make(chan string, 2)

	// Each section waits for the other to be inside, so a guard that
	// serialized distinct keys would time out instead of passing.
	hold := func(key string, own, other chan struct{}) {
		guard.Lock(key)
		defer guard.Unlock(key)
		close(own)
		select {
		case <-other:
		case <-time.After(guardDeadline):
			failure <- fmt.Sprintf("section %q stayed alone inside the guard: distinct keys must run concurrently", key)
		}
	}

	done := make(chan struct{})
	go func() {
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			hold("a", aIn, bIn)
		}()
		go func() {
			defer wg.Done()
			hold("b", bIn, aIn)
		}()
		wg.Wait()
		close(done)
	}()
	guardWait(t, done, "two sections on distinct keys")

	close(failure)
	for message := range failure {
		t.Error(message)
	}
}

func TestGuardOverlappingBatchesComplete(t *testing.T) {
	guard := newKeyedGuard()
	batches := [][]string{
		{"a", "b"},
		{"b", "c"},
		{"a", "b", "c"},
	}
	const rounds = 200

	done := make(chan struct{})
	go func() {
		var wg sync.WaitGroup
		for _, keys := range batches {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for range rounds {
					guard.Lock(keys...)
					guard.Unlock(keys...)
				}
			}()
		}
		wg.Wait()
		close(done)
	}()
	guardWait(t, done, "overlapping batch acquisition")
}

func TestGuardDuplicateKeys(t *testing.T) {
	guard := newKeyedGuard()
	done := make(chan struct{})
	go func() {
		guard.Lock("b", "a", "a", "b")
		guard.Unlock("b", "a", "a", "b")
		close(done)
	}()
	guardWait(t, done, "an acquisition with duplicated keys")

	guard.mu.Lock()
	remaining := len(guard.locks)
	guard.mu.Unlock()
	if remaining != 0 {
		t.Fatalf("%d guard entries survived their last release, so the map would grow without bound", remaining)
	}
}

func TestGuardEntryLifetime(t *testing.T) {
	guard := newKeyedGuard()
	guard.Lock("a", "b")
	guard.Unlock("a")

	guard.mu.Lock()
	_, aKept := guard.locks["a"]
	_, bKept := guard.locks["b"]
	guard.mu.Unlock()

	if aKept {
		t.Fatal("a fully released key kept its guard entry")
	}
	if !bKept {
		t.Fatal("a still-held key lost its guard entry")
	}
	guard.Unlock("b")
}
