// Package embedder provides the graph memory embedding client: an
// OpenAI-compatible batch HTTP client configured independently from the
// generation LLM, client-side vector truncation, and the strict vector
// checks that reject wrong-dimension or non-finite vectors before any
// write or query.
//
// Each batch is embedded with exactly one POST request to the /embeddings
// route under the configured base URL. The request body carries only the
// model name and the input texts; the request struct has no dimensions
// field at all, so a configured client cannot ask the server for
// server-side dimension reduction. Returned vectors are truncated
// client-side to the first Config.Dimension floats, then validated.
package embedder

import (
	"context"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// Embedder converts text batches to vectors with one request per batch.
// Implementations must not retry; the caller owns retry policy.
type Embedder interface {
	EmbedBatch(ctx context.Context, texts []string) ([][]float32, error)
}

// DefaultDimension is the shared vector width for names, facts and queries.
const DefaultDimension = 1024

// defaultHTTPTimeout bounds one embeddings round trip when no HTTP client
// is injected; no request may hang forever by default.
const defaultHTTPTimeout = 30 * time.Second

// Config is fully independent from generation/LLM configuration.
type Config struct {
	BaseURL    string       // absolute base URL, e.g. https://api.example.com/v1
	APIKey     string       // sent as a bearer token; empty sends no auth header
	Model      string       // embedding model name sent on every request
	Dimension  int          // 0 means DefaultDimension; local truncation width only
	HTTPClient *http.Client // nil means a default client with a finite timeout
}

// New validates cfg and returns the production Embedder. The client reads
// nothing from the environment: endpoint, auth, model and dimension come
// from cfg alone, so embedding stays independent from generation config.
func New(cfg Config) (Embedder, error) {
	if cfg.BaseURL == "" {
		return nil, grapherr.NewValidationError("embedder-new", "BaseURL is empty: the embedding endpoint is required; pass the OpenAI-compatible base URL, e.g. https://api.example.com/v1")
	}
	if u, err := url.Parse(cfg.BaseURL); err != nil || !u.IsAbs() {
		return nil, grapherr.NewValidationError("embedder-new", fmt.Sprintf("BaseURL %q is not an absolute URL: pass a full URL with scheme and host, e.g. https://api.example.com/v1", cfg.BaseURL))
	}
	if cfg.Model == "" {
		return nil, grapherr.NewValidationError("embedder-new", "Model is empty: pass the embedding model name the endpoint serves, e.g. text-embedding-3-small")
	}
	if cfg.Dimension < 0 {
		return nil, grapherr.NewValidationError("embedder-new", fmt.Sprintf("Dimension %d is negative: pass 0 to use the default %d, or an explicit positive width", cfg.Dimension, DefaultDimension))
	}
	dim := cfg.Dimension
	if dim == 0 {
		dim = DefaultDimension
	}
	httpClient := cfg.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{Timeout: defaultHTTPTimeout}
	}
	return &client{
		endpoint:   fmt.Sprintf("%s/embeddings", strings.TrimSuffix(cfg.BaseURL, "/")),
		apiKey:     cfg.APIKey,
		model:      cfg.Model,
		dim:        dim,
		httpClient: httpClient,
	}, nil
}
