package tgrouter

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/worker"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
)

// Lifecycle identity served by the fake Bot API. Tests rely on the ID being
// distinct from every human sender ID used in dispatch tests.
const (
	fakeBotID       = 999
	fakeBotUsername = "testbot"
)

// newFakeBotAPIServer serves a minimal Bot API: getMe returns the bot
// identity above, every other method gets a generic success response. No
// state is kept; loopback only.
func newFakeBotAPIServer(t *testing.T) *httptest.Server {
	t.Helper()
	getMe := fmt.Sprintf(
		`{"ok":true,"result":{"id":%d,"is_bot":true,"first_name":"TestBot","username":"%s"}}`,
		fakeBotID, fakeBotUsername)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if strings.HasSuffix(r.URL.Path, "/getMe") {
			_, _ = w.Write([]byte(getMe))
			return
		}
		_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":1,"chat":{"id":1,"type":"private"},"date":1}}`))
	}))
	t.Cleanup(srv.Close)
	return srv
}

// blockPoller never delivers updates; Poll returns as soon as stop closes.
// Inner poller for lifecycle tests: updates would only add noise, the tests
// exercise Start/Stop mechanics.
type blockPoller struct{}

func (blockPoller) Poll(_ *tele.Bot, _ chan tele.Update, stop chan struct{}) {
	<-stop
}

// readyPoller wraps an inner poller and closes ready on the first Poll call,
// then delegates. Test-only: it tells the test that Start's loop has spawned
// the poller goroutine, so canceling the keeper ctx afterwards exercises
// the real cancellation path instead of racing startup.
type readyPoller struct {
	inner tele.Poller
	ready chan struct{}
	once  sync.Once
}

func (p *readyPoller) Poll(b *tele.Bot, dest chan tele.Update, stop chan struct{}) {
	p.once.Do(func() { close(p.ready) })
	p.inner.Poll(b, dest, stop)
}

// newLifecycleRouter wires a routerOptions far enough for botKeeper: a real
// bot against the fake API with the ready poller, a capture queue, a real
// album buffer, and allow-lists that let ChatWhitelist pass.
func newLifecycleRouter(t *testing.T) (*routerOptions, chan struct{}) {
	t.Helper()
	srv := newFakeBotAPIServer(t)
	ready := make(chan struct{})
	bot, err := tele.NewBot(tele.Settings{
		URL:         srv.URL,
		Token:       "test",
		Synchronous: true,
		Poller:      &readyPoller{inner: blockPoller{}, ready: ready},
	})
	require.NoError(t, err)

	cap := &albumCapture{}
	qi := &QueueIntegration{
		sendFunc: func(_ context.Context, c *models.Carriage) error {
			cap.record(c)
			return nil
		},
	}
	o := &routerOptions{
		Bot:              bot,
		queueIntegration: qi,
		allowUserMap:     map[int64]struct{}{},
		allowChatMap:     map[int64]struct{}{},
	}
	o.albumBuffer = newAlbumBuffer(o)
	withMenuInventoryPath(t)
	return o, ready
}

// TestBotKeeper_CtxCancelAfterStart_ReturnsAndStopsPoller pins the shutdown
// contract: once the poller is live, canceling the keeper context must make
// botKeeper stop the bot (Start runs in a goroutine; Stop joins the poller
// loop) and return, so the router teardown after it always runs.
func TestBotKeeper_CtxCancelAfterStart_ReturnsAndStopsPoller(t *testing.T) {
	o, ready := newLifecycleRouter(t)
	// botKeeper owns exactly one supervisor.Stop call; no cleanup duplicate.
	injectConsumerConfig(t)
	supervisor := worker.NewSupervisor(context.Background(), worker.SupervisorOptions{PoolMaxWorkers: 1, PoolQueueSize: 1, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})
	require.NoError(t, supervisor.Start(0))

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- o.botKeeper(ctx, supervisor) }()

	select {
	case <-ready:
	case <-time.After(5 * time.Second):
		t.Fatal("poller never became ready")
	}

	cancel()

	select {
	case err := <-done:
		require.NoError(t, err)
	case <-time.After(5 * time.Second):
		t.Fatal("botKeeper did not return within 5s of ctx cancel")
	}
}

// TestBotKeeper_PreCancelledCtx_Returns pins the startup edge: a keeper
// given an already-canceled context must still start the bot (so Stop has a
// loop to talk to), stop it, and return.
func TestBotKeeper_PreCancelledCtx_Returns(t *testing.T) {
	o, _ := newLifecycleRouter(t)
	injectConsumerConfig(t)
	supervisor := worker.NewSupervisor(context.Background(), worker.SupervisorOptions{PoolMaxWorkers: 1, PoolQueueSize: 1, IdleRetireTimeout: time.Minute, SuspendCooldown: time.Minute})
	require.NoError(t, supervisor.Start(0))

	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	done := make(chan error, 1)
	go func() { done <- o.botKeeper(ctx, supervisor) }()

	select {
	case err := <-done:
		require.NoError(t, err)
	case <-time.After(5 * time.Second):
		t.Fatal("botKeeper did not return on a pre-canceled ctx")
	}
}

// noopHandler satisfies the worker's unexported handler seam structurally;
// lifecycle tests never dispatch messages through it.
type noopHandler struct{}

func (noopHandler) HandleImmediateResponse(_ context.Context, _ int64, c *models.Carriage) (*models.Carriage, error) {
	return c, nil
}
func (noopHandler) HandleInternalThinking(context.Context, int64, *models.Carriage) error { return nil }
func (noopHandler) HandleReplyResponse(_ context.Context, _ int64, c *models.Carriage) (*models.Carriage, error) {
	return c, nil
}
func (noopHandler) CleanupAccumulation(context.Context, int64) error { return nil }
func (noopHandler) HandleAccumulationResponse(context.Context, int64) (*models.Carriage, error) {
	return nil, nil //nolint:nilnil // mirrors the real handler: empty accumulation is a nil carriage, not an error
}

// injectConsumerConfig installs the minimal config Start requires: a real
// temp bboltstor repository (smaller than wiring a mocks-repository stub
// into this package) plus the noop handler and a recovery callback.
func injectConsumerConfig(t *testing.T) {
	t.Helper()
	repo, err := bboltstor.OpenOrCreateRepository(
		filepath.Join(t.TempDir(), "lifecycle.db"), "contexts",
	)
	require.NoError(t, err)
	t.Cleanup(repo.Close)

	prev := worker.GetConsumerConfig()
	worker.SetConsumerConfig(&worker.ConsumerConfig{
		Repository:             repo,
		Handler:                noopHandler{},
		RecoverAccumulationAck: func(context.Context, int64) error { return nil },
	})
	t.Cleanup(func() { worker.SetConsumerConfig(prev) })
}
