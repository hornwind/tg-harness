package tgrouter

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.etcd.io/bbolt"
)

func TestRouterOptions_Initialization(t *testing.T) {
	// Create a temporary directory for testing
	tempDir := t.TempDir()

	// Test that we can initialize the repository
	path := filepath.Join(tempDir, "data.db")
	db, err := bboltstor.OpenOrCreateRepository(path, "contexts")
	assert.NoError(t, err)
	assert.NotNil(t, db)
	defer db.Close()

	// Test that we can initialize the context bucket
	contextBucket, err := db.GetCtxBucket("contexts")
	assert.NoError(t, err)
	assert.NotNil(t, contextBucket)

	// Verify the bucket structure
	err = db.DB.View(func(tx *bbolt.Tx) error {
		root := tx.Bucket([]byte("contexts"))
		assert.NotNil(t, root)

		// Check sub-buckets exist
		ctxA := root.Bucket([]byte("ctxA"))
		assert.NotNil(t, ctxA)
		ctxB := root.Bucket([]byte("ctxB"))
		assert.NotNil(t, ctxB)

		// Check "current" key points to "ctxA"
		current := root.Get([]byte("current"))
		assert.NotNil(t, current)
		assert.Equal(t, []byte("ctxA"), current)

		return nil
	})
	assert.NoError(t, err)

	// Test that we can store and retrieve messages
	testMessage := models.NewMessage(false, 0, "testuser", "user", "test message", "", "")
	err = contextBucket.StoreMessages("", []models.Message{*testMessage})
	assert.NoError(t, err)

	// Get the current context
	messages, err := contextBucket.GetCurrentContext("")
	assert.NoError(t, err)
	assert.Len(t, messages, 1)
	assert.Equal(t, "test message", messages[0].Text)

	// Test context rotation functionality
	err = contextBucket.ShrinkTo("", 1)
	assert.NoError(t, err)

	// Verify the context was shrunk
	messages, err = contextBucket.GetCurrentContext("")
	assert.NoError(t, err)
	assert.Len(t, messages, 1)
}

func TestRouterOptions_NewRouterOptions(t *testing.T) {
	router := NewRouterOptions()
	assert.NotNil(t, router)
}

// -------------------- Non-fatal metrics server lifecycle tests --------------------

// freeAddr grabs an ephemeral port and returns its address string. The
// listener is closed immediately so the caller can rebind via the metrics
// server's own ListenAndServe. There is a brief race window before rebind,
// which is the standard test pattern for HTTP servers whose Serve creates
// its own listener.
func freeAddr(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	addr := ln.Addr().String()
	require.NoError(t, ln.Close())
	return addr
}

// waitForListen polls the address until a TCP connection succeeds or the
// deadline passes. Needed because ListenAndServe runs in a goroutine and
// there is no callback for listener-ready.
func waitForListen(t *testing.T, addr string) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		conn, err := net.Dial("tcp", addr)
		if err == nil {
			_ = conn.Close()
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("server did not start listening on %s within 3s", addr)
}

func TestRunMetricsServer_ServesAndShutsDownOnCancel(t *testing.T) {
	addr := freeAddr(t)
	ms := metrics.NewMetricsServer(config.MetricsConfig{
		Enabled: true,
		Addr:    addr,
		Path:    "/metrics",
	})

	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() {
		done <- runMetricsServer(ctx, ms)
	}()

	waitForListen(t, addr)

	resp, err := http.Get(fmt.Sprintf("http://%s/metrics", addr))
	require.NoError(t, err)
	assert.Equal(t, http.StatusOK, resp.StatusCode)
	_ = resp.Body.Close()

	cancel()

	select {
	case err := <-done:
		assert.NoError(t, err, "runMetricsServer must return nil on cancel")
	case <-time.After(5 * time.Second):
		t.Fatal("runMetricsServer did not return within 5s after cancel")
	}
}

func TestRunMetricsServer_BindInUseReturnsNil(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	defer func() { _ = ln.Close() }()
	addr := ln.Addr().String()

	ms := metrics.NewMetricsServer(config.MetricsConfig{
		Enabled: true,
		Addr:    addr,
		Path:    "/metrics",
	})

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	err = runMetricsServer(ctx, ms)
	assert.NoError(t, err,
		"bind-in-use must return nil, not propagate the error to the errgroup")
}

func TestRunMetricsServer_CancelTriggersShutdown(t *testing.T) {
	addr := freeAddr(t)
	ms := metrics.NewMetricsServer(config.MetricsConfig{
		Enabled: true,
		Addr:    addr,
		Path:    "/metrics",
	})

	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() {
		done <- runMetricsServer(ctx, ms)
	}()

	waitForListen(t, addr)
	cancel()

	select {
	case err := <-done:
		require.NoError(t, err, "runMetricsServer must return nil on cancel")
	case <-time.After(5 * time.Second):
		t.Fatal("runMetricsServer did not return within 5s after cancel")
	}

	// After Shutdown completes the listener is closed; new connections
	// should be refused.
	time.Sleep(50 * time.Millisecond) // let the OS close the socket
	_, dialErr := net.Dial("tcp", addr)
	assert.Error(t, dialErr,
		"port should refuse new connections after shutdown")
}

func TestRunMetricsServer_NoGoroutineLeak(t *testing.T) {
	baseline := runtime.NumGoroutine()

	addr := freeAddr(t)
	ms := metrics.NewMetricsServer(config.MetricsConfig{
		Enabled: true,
		Addr:    addr,
		Path:    "/metrics",
	})

	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() {
		done <- runMetricsServer(ctx, ms)
	}()

	waitForListen(t, addr)
	cancel()

	select {
	case err := <-done:
		require.NoError(t, err)
	case <-time.After(5 * time.Second):
		t.Fatal("runMetricsServer did not return within 5s after cancel")
	}

	time.Sleep(100 * time.Millisecond) // allow goroutines to settle

	current := runtime.NumGoroutine()
	assert.LessOrEqual(t, current, baseline+2,
		"goroutine count should return to near baseline after shutdown")
}
