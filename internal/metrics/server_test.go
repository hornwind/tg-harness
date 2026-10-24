package metrics

import (
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestValidateMetricsPath covers every rejection path and the pass-through.
func TestValidateMetricsPath(t *testing.T) {
	tests := []struct {
		name string
		path string
		want string
	}{
		{"default path passes through", "/metrics", "/metrics"},
		{"empty falls back", "", "/metrics"},
		{"missing leading slash falls back", "metrics", "/metrics"},
		{"traversal segment falls back", "/foo/../bar", "/metrics"},
		{"bare traversal falls back", "..", "/metrics"},
		{"double traversal falls back", "/../../etc", "/metrics"},
		{"literal dotdot segment allowed", "/foo/..bar", "/foo/..bar"},
		{"triple-dot segment allowed", "/.../x", "/.../x"},
		{"custom valid path passes through", "/m", "/m"},
		{"deeper valid path passes through", "/observability/metrics", "/observability/metrics"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, validateMetricsPath(tc.path))
		})
	}
}

// TestContainsTraversal checks the exact-segment rule directly.
func TestContainsTraversal(t *testing.T) {
	tests := []struct {
		path string
		want bool
	}{
		{"/metrics", false},
		{"", false},
		{"/foo/../bar", true},
		{"..", true},
		{"/a/..", true},
		{"/foo/..bar", false},
		{"/.../x", false},
	}
	for _, tc := range tests {
		t.Run(tc.path, func(t *testing.T) {
			assert.Equal(t, tc.want, containsTraversal(tc.path))
		})
	}
}

func TestNewMetricsServer_Path(t *testing.T) {
	t.Run("valid custom path exposed via Path()", func(t *testing.T) {
		ms := NewMetricsServer(config.MetricsConfig{Path: "/m"})
		assert.Equal(t, "/m", ms.Path())
	})
	t.Run("invalid path falls back to /metrics in Path()", func(t *testing.T) {
		ms := NewMetricsServer(config.MetricsConfig{Path: "../evil"})
		assert.Equal(t, "/metrics", ms.Path())
	})
}

// TestServe_HTTPScrape drives the real Serve lifecycle: grabs an ephemeral
// port, starts ListenAndServe, GETs /metrics, asserts status and content,
// then shuts down and asserts Serve reports http.ErrServerClosed.
func TestServe_HTTPScrape(t *testing.T) {
	// Grab a free port, then release it so the server can bind it. This avoids
	// fixed-port races with concurrent tests or local services.
	l, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	addr := l.Addr().String()
	require.NoError(t, l.Close())

	ms := NewMetricsServer(config.MetricsConfig{
		Enabled: true,
		Addr:    addr,
		Path:    "/metrics",
	})

	// A CounterVec with no instantiated children emits nothing at scrape time,
	// so seed one sample to guarantee the custom metric appears in the output.
	MessagesTotal.WithLabelValues("test_chat", "unit").Inc()

	errCh := make(chan error, 1)
	go func() {
		errCh <- ms.Serve()
	}()

	// Wait until the server is accepting connections before scraping.
	require.Eventually(t, func() bool {
		c, derr := net.Dial("tcp", addr)
		if derr != nil {
			return false
		}
		_ = c.Close()
		return true
	}, 2*time.Second, 5*time.Millisecond, "server failed to start listening")

	resp, err := http.Get(fmt.Sprintf("http://%s/metrics", addr))
	require.NoError(t, err)
	t.Cleanup(func() { _ = resp.Body.Close() })

	body, err := io.ReadAll(resp.Body)
	require.NoError(t, err)

	assert.Equal(t, http.StatusOK, resp.StatusCode, "metrics endpoint should return 200")
	assert.Contains(t, string(body), "go_goroutines", "Go runtime collector should be present")
	assert.Contains(t, string(body), "bot_messages_total", "custom metric family should be present")
	assert.Contains(t, string(body),
		`bot_messages_total{chat_id="test_chat",msg_type="unit"}`,
		"labeled series line must appear in exposition, not just the family HELP/TYPE header")

	// Shut down and confirm Serve reports graceful closure.
	require.NoError(t, ms.Shutdown(t.Context()))
	require.ErrorIs(t, <-errCh, http.ErrServerClosed)
}

// TestNewMetricsServer_CustomPathServedViaMux verifies the mux binds the
// handler at the configured path (not a hardcoded one) and that no other path
// is registered. Uses httptest to drive the mux directly.
func TestNewMetricsServer_CustomPathServedViaMux(t *testing.T) {
	ms := NewMetricsServer(config.MetricsConfig{
		Enabled: true,
		Addr:    "127.0.0.1:0",
		Path:    "/custom",
	})
	ts := httptest.NewServer(ms.server.Handler)
	t.Cleanup(ts.Close)

	resp, err := http.Get(ts.URL + "/custom")
	require.NoError(t, err)
	t.Cleanup(func() { _ = resp.Body.Close() })
	assert.Equal(t, http.StatusOK, resp.StatusCode, "configured path should serve metrics")

	// Only the configured path should be registered; the default must 404.
	bad := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	w := httptest.NewRecorder()
	ms.server.Handler.ServeHTTP(w, bad)
	assert.Equal(t, http.StatusNotFound, w.Code, "unregistered paths should return 404")
}
