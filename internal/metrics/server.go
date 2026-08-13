package metrics

import (
	"context"
	"net/http"
	"strings"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/prometheus/client_golang/prometheus/promhttp"
)

// MetricsServer is the Prometheus scrape endpoint. It serves the default
// Prometheus registry (Go runtime, process, and all package-level custom
// collectors) over HTTP at the configured path.
type MetricsServer struct {
	server *http.Server
	path   string
}

// NewMetricsServer builds the scrape HTTP server. The path is validated up
// front: it must be non-empty, begin with "/", and contain no ".." segment.
// An invalid path falls back to "/metrics" with a warn log, so the endpoint
// always has a usable route rather than failing startup.
func NewMetricsServer(cfg config.MetricsConfig) *MetricsServer {
	path := validateMetricsPath(cfg.Path)

	mux := http.NewServeMux()
	mux.Handle(path, promhttp.Handler())

	return &MetricsServer{
		server: &http.Server{
			Addr:    cfg.Addr,
			Handler: mux,
		},
		path: path,
	}
}

// validateMetricsPath returns path when it is non-empty, starts with "/",
// and contains no ".." traversal segment. Any failure returns "/metrics".
func validateMetricsPath(path string) string {
	if path == "" || !strings.HasPrefix(path, "/") || containsTraversal(path) {
		logging.GetLogger().
			WithString("component", "metrics").
			WithString("path", path).
			Warn("invalid metrics path; falling back to /metrics")
		return "/metrics"
	}
	return path
}

// containsTraversal reports whether any path segment is exactly "..".
// A literal segment like "..bar" is not a traversal and is allowed.
func containsTraversal(path string) bool {
	for seg := range strings.SplitSeq(path, "/") {
		if seg == ".." {
			return true
		}
	}
	return false
}

// Serve starts the HTTP listener and blocks until the server stops or errors.
// It returns the error from ListenAndServe, including http.ErrServerClosed
// when the server was shut down gracefully via Shutdown.
func (ms *MetricsServer) Serve() error {
	return ms.server.ListenAndServe()
}

// Shutdown gracefully stops the server, draining in-flight scrapes. The caller
// must supply a fresh context; do not pass an already-cancelled context or nil.
func (ms *MetricsServer) Shutdown(ctx context.Context) error {
	return ms.server.Shutdown(ctx)
}

// Path returns the validated scrape path, for logging and diagnostics.
func (ms *MetricsServer) Path() string {
	return ms.path
}
