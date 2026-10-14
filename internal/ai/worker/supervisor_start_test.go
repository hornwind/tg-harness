package worker

import (
	"context"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Start refuses to spawn anything when the consumer configuration is
// missing: a consumer without its repository and handler would silently
// skip storage and dispatch, so refusing to start is the safe outcome.

// withStartConfig installs a consumer config for the duration of the test.
func withStartConfig(t *testing.T, cfg *ConsumerConfig) {
	t.Helper()
	prev := GetConsumerConfig()
	SetConsumerConfig(cfg)
	t.Cleanup(func() { SetConsumerConfig(prev) })
}

// startTestConfig returns a minimal valid config on a temp repository.
func startTestConfig(t *testing.T) *ConsumerConfig {
	t.Helper()
	repo, err := bboltstor.OpenOrCreateRepository(
		filepath.Join(t.TempDir(), "supervisor_start.db"), "contexts",
	)
	require.NoError(t, err)
	t.Cleanup(repo.Close)
	return &ConsumerConfig{
		Repository:             repo,
		Handler:                &fakeHandler{},
		RecoverAccumulationAck: func(context.Context, int64) error { return nil },
	}
}

// Pin 1: Start with no consumer config returns an error and leaves the
// supervisor inert - the later Stop is a clean no-op.
func TestStart_MissingConsumerConfig_Errors(t *testing.T) {
	withStartConfig(t, nil)

	s := NewSupervisor(t.Context(), SupervisorOptions{PoolMaxWorkers: 2, PoolQueueSize: 4, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})
	err := s.Start(0)

	require.Error(t, err, "no consumer config must abort Start")
	assert.Contains(t, err.Error(), "consumer configuration")
	s.Stop()
}

// Pin 2: a config missing any single capability is rejected independently.
func TestStart_MissingRepository_Errors(t *testing.T) {
	valid := startTestConfig(t)

	cases := []struct {
		name string
		cfg  *ConsumerConfig
		want string
	}{
		{
			name: "no repository",
			cfg:  &ConsumerConfig{Handler: valid.Handler, RecoverAccumulationAck: valid.RecoverAccumulationAck},
			want: "repository",
		},
		{
			name: "no handler",
			cfg:  &ConsumerConfig{Repository: valid.Repository, RecoverAccumulationAck: valid.RecoverAccumulationAck},
			want: "handler",
		},
		{
			name: "no recovery callback",
			cfg:  &ConsumerConfig{Repository: valid.Repository, Handler: valid.Handler},
			want: "recovery",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			withStartConfig(t, tc.cfg)

			s := NewSupervisor(t.Context(), SupervisorOptions{PoolMaxWorkers: 2, PoolQueueSize: 4, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})
			err := s.Start(0)

			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.want)
			s.Stop()
		})
	}
}

// Pin 3: with a minimal valid config Start succeeds and the supervisor
// stops cleanly (no goroutine leak; run under -race).
func TestStart_WithConfig_StartsAndStops(t *testing.T) {
	withStartConfig(t, startTestConfig(t))

	s := NewSupervisor(t.Context(), SupervisorOptions{PoolMaxWorkers: 2, PoolQueueSize: 4, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})
	require.NoError(t, s.Start(0))
	s.Stop()
}

// The configured tunables reach the runtime: a supervisor built for a pool
// of 2 with one queue place actually enforces both (held saturation probe:
// two turns run, the third queues, the fourth parks), and the configured
// idle timeout and suspend cooldown land on the actor and the manager.
func TestSupervisorOptions_ConsumedByRuntime(t *testing.T) {
	withStartConfig(t, startTestConfig(t))
	s := NewSupervisor(t.Context(), SupervisorOptions{
		PoolMaxWorkers:    2,
		PoolQueueSize:     1,
		IdleRetireTimeout: 50 * time.Millisecond,
		SuspendCooldown:   25 * time.Millisecond,
	})
	t.Cleanup(s.Stop)

	assert.Equal(t, 50*time.Millisecond, s.idleRetireTimeout,
		"the configured idle retirement timeout lands on the supervisor")
	assert.Equal(t, 25*time.Millisecond, s.manager.suspendCooldown,
		"the configured suspend cooldown lands on the manager")

	// The parked-admission log seam is swapped to observe episodes: with two
	// slots held and one queue place, only the fourth turn can park, so the
	// queue capacity's wiring into the pool becomes observable here.
	var epMu sync.Mutex
	var episodes []int64
	prevLog := logParkedEpisode
	logParkedEpisode = func(chatID int64, _ time.Duration) {
		epMu.Lock()
		episodes = append(episodes, chatID)
		epMu.Unlock()
	}
	t.Cleanup(func() { logParkedEpisode = prevLog })

	// Saturation probe on the supervisor's own pool: two gated turns hold
	// both worker slots, a third queues behind them, a fourth parks in the
	// blocking submit.
	entered := make(chan int64, 4)
	releaseCh := make(chan struct{})
	release := sync.OnceFunc(func() { close(releaseCh) })
	// Every exit path releases the gate so a failure cannot strand pool
	// workers and hang the supervisor teardown.
	defer release()
	var wg sync.WaitGroup
	dispatch := func(chatID int64) {
		a := newIdleTestActor(chatID, nil)
		a.pool = s.pool
		wg.Go(func() {
			_ = a.dispatchTurn(t.Context(), func() error {
				entered <- chatID
				<-releaseCh
				return nil
			})
		})
	}
	dispatch(-9920000001)
	dispatch(-9920000002)
	deadline := time.After(3 * time.Second)
	for range 2 {
		select {
		case <-entered:
		case <-deadline:
			t.Fatal("the two pool slots never ran")
		}
	}
	dispatch(-9920000003) // queue place

	// Wait until the third turn provably occupies the queue place before
	// dispatching the fourth: scheduling between the two dispatch goroutines
	// is unordered, and the parked episode must be attributable to the
	// fourth chat deterministically.
	queued := time.After(3 * time.Second)
	for s.pool.WaitingTasks() < 1 {
		select {
		case <-queued:
			t.Fatal("the third turn never occupied the queue place")
		default:
			time.Sleep(2 * time.Millisecond)
		}
	}

	dispatch(-9920000004) // parks in the blocking submit

	// Held beyond the parked-episode threshold: the fourth turn's admission
	// parks (both slots held, queue full), so exactly one episode fires and
	// it is attributed to the fourth chat. A queue wired larger than the
	// configured one swallows the fourth turn into the queue and yields no
	// episode at all.
	episode := time.After(3 * time.Second)
	for {
		epMu.Lock()
		seen := append([]int64(nil), episodes...)
		epMu.Unlock()
		if len(seen) == 1 {
			require.Equal(t, int64(-9920000004), seen[0],
				"only the fourth turn parks; the third occupies the queue place")
			break
		}
		if len(seen) > 1 {
			t.Fatalf("multiple parked episodes observed: %v", seen)
		}
		select {
		case <-episode:
			t.Fatal("no parked episode: the fourth turn never waited for capacity, so the configured queue capacity is not wired to the pool")
		default:
			time.Sleep(5 * time.Millisecond)
		}
	}

	// Quiescence while still saturated: no third run, no second episode.
	time.Sleep(300 * time.Millisecond)
	select {
	case <-entered:
		t.Fatal("a third turn ran with only two configured slots")
	default:
	}
	epMu.Lock()
	require.Len(t, episodes, 1, "exactly one parked episode while saturated")
	epMu.Unlock()

	// Freeing the slots lets the queued and parked turns proceed in order.
	release()
	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("queued and parked turns never completed after release")
	}
	// The first two entries were consumed by the wait-for-slots loop; the
	// remaining two are the queued and the parked turn, each run exactly
	// once.
	total := 0
	for range 2 {
		select {
		case <-entered:
			total++
		case <-time.After(2 * time.Second):
			t.Fatalf("only %d of the queued/parked turns ran", total)
		}
	}
	assert.Equal(t, 2, total, "the queued and parked turns each ran exactly once")
	select {
	case <-entered:
		t.Fatal("no turn may run twice")
	default:
	}
}

// Zero options cannot produce unbounded admission: the request channel and
// the pool are floored at one place each.
func TestSupervisorOptions_ZeroValues_FlooredBounded(t *testing.T) {
	withStartConfig(t, startTestConfig(t))
	s := NewSupervisor(t.Context(), SupervisorOptions{})
	assert.Equal(t, 1, cap(s.jobReqs), "the request channel is floored at one place")
}
