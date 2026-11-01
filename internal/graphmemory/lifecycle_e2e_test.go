package graphmemory

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// Close under a mixed in-flight load: writers on unique groups (the
// same-group mutations stay caller-sequential by contract, so the mix
// spreads mutations across groups), searches and reads on the seeded
// group. The orchestrator's Close drains every whole operation - the
// drain assertion is that an outcome is observed for every worker, none
// missing or lost - and later dispatching calls are rejected with the
// sentinel. No goroutine outlives the completed Close.
func TestCloseUnderMixedLoadDrainsAndRejects(t *testing.T) {
	group := fmt.Sprintf("%sclose", uniqueGroup(t))
	goroutineBaseline := runtime.NumGoroutine()

	env := newHardeningEnv(t, group)
	env.seedEntity(group, "closeloadnode", "Close Load Node", nil, nil)

	const writers = 4
	const searchers = 4
	const readers = 2
	total := writers + searchers + readers

	started := make(chan struct{}, total)
	outcomes := make(chan error, total)
	var wg sync.WaitGroup

	run := func(op func() error) {
		wg.Go(func() {
			started <- struct{}{}
			outcomes <- op()
		})
	}

	for w := range writers {
		run(func() error {
			writerGroup := fmt.Sprintf("%sw%d", group, w)
			reference := time.Date(2026, 2, 1, 8, 30, 0, 0, time.UTC)
			_, err := env.g.AddEpisode(t.Context(), AddEpisodeRequest{
				Name:              "close-load episode",
				Content:           "an in-flight write while the orchestrator closes",
				Source:            models.SourceMessage,
				SourceDescription: "close load",
				ReferenceTime:     &reference,
				GroupID:           &writerGroup,
			})
			return err
		})
	}
	for range searchers {
		run(func() error {
			_, err := env.g.Search(t.Context(), search.SearchInput{
				Query:    "Close Load Node",
				GroupIDs: []string{group},
				Recipe:   &search.NodeHybridRRF,
			})
			return err
		})
	}
	for range readers {
		run(func() error {
			_, err := env.view(group).EntityNodes().GetByUUIDs(t.Context(), []string{"closeloadnode"})
			return err
		})
	}

	// Readiness wait: hold Close until every operation has begun.
	for range total {
		<-started
	}
	closeErr := env.g.Close()
	wg.Wait()

	if err := closeErr; err != nil {
		t.Fatalf("Close under load: %v", err)
	}
	// The drain assertion: an outcome for every operation, none missing -
	// the drain released them all before Close returned, so a missing
	// outcome means lost work.
	completed, canceled := 0, 0
	for i := range total {
		select {
		case err := <-outcomes:
			switch {
			case err == nil:
				completed++
			case isCancelledKind(err):
				// Interrupted mid-flight by the owned-context cancellation or
				// rejected at a closed admission gate; both carry the
				// Canceled kind.
				canceled++
			default:
				t.Fatalf("in-flight operation failed with neither completion nor a Canceled-kind outcome: %v", err)
			}
		default:
			t.Fatalf("outcome %d missing after Close returned", i)
		}
	}
	if completed == 0 {
		t.Fatal("the drain must let some in-flight operations complete, not preempt everything")
	}

	// Every dispatching call after Close is rejected with the sentinel.
	reference := time.Date(2026, 2, 1, 8, 30, 0, 0, time.UTC)
	post := []struct {
		name string
		call func() error
	}{
		{"add-episode", func() error {
			_, err := env.g.AddEpisode(t.Context(), AddEpisodeRequest{
				Name: "after close", Content: "rejected", Source: models.SourceMessage,
				ReferenceTime: &reference,
			})
			return err
		}},
		{"search", func() error {
			_, err := env.g.Search(t.Context(), search.SearchInput{Query: "anything", Recipe: &search.NodeHybridRRF})
			return err
		}},
		{"read", func() error {
			_, err := env.view(group).EntityNodes().GetByUUIDs(t.Context(), []string{"closeloadnode"})
			return err
		}},
		{"delete-group", func() error {
			return env.root.DeleteGroup(t.Context(), group)
		}},
		{"build-indexes", func() error {
			return env.root.BuildIndicesAndConstraints(t.Context(), group, false)
		}},
	}
	for _, op := range post {
		err := op.call()
		if !errors.Is(err, grapherr.ErrShutdown) {
			t.Fatalf("post-close %s = %v, want the shutdown sentinel", op.name, err)
		}
		gErr, ok := errors.AsType[*grapherr.Error](err)
		if !ok || gErr.Kind != grapherr.KindCancelled {
			t.Fatalf("post-close %s = %+v, want the Canceled kind carrying the sentinel", op.name, err)
		}
	}

	// Close is idempotent: the second call returns the first outcome.
	if err := env.g.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}

	// No goroutine outlives the completed Close: the count settles back to
	// the pre-test baseline (small slack for the test binary's own
	// scaffolding).
	deadline := time.Now().Add(5 * time.Second)
	for {
		current := runtime.NumGoroutine()
		if current <= goroutineBaseline+2 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("goroutines did not settle: baseline %d, now %d", goroutineBaseline, current)
		}
		time.Sleep(20 * time.Millisecond)
	}
}
