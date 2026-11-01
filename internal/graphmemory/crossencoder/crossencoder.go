// Package crossencoder holds the cross-encoder contract and the HTTP
// reranker adapter for the graph memory package: one query ranked against
// a list of passages through a TEI-compatible /rerank endpoint.
//
// The wire contract is frozen as the fixture pair
// features/graph-pkg/contracts/fixtures/rerank-request.json and
// rerank-response.json; the frozen fixtures are the protocol authority
// until the compatible TEI service/API version is pinned at the
// integration gate.
package crossencoder

import (
	"context"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// ScoredIndex pairs an input passage index with its endpoint score.
// Scores arrive on the endpoint's scale and are passed through
// unchanged: they are not OpenAI logits and are never normalized.
type ScoredIndex struct {
	Index int
	Score float64
}

// CrossEncoder reranks passages for a query. Implementations must not
// retry and must fail the whole operation on any protocol anomaly.
type CrossEncoder interface {
	Rerank(ctx context.Context, query string, texts []string) ([]ScoredIndex, error)
}

// Config is independent from generation and embedding configuration.
type Config struct {
	BaseURL string        // absolute base URL; the POST goes to <BaseURL>/rerank
	APIKey  string        // sent as a bearer token; empty sends no auth header
	Timeout time.Duration // finite and required; bounds one whole round trip
	HTTP    *http.Client  // nil means a plain default client; borrowed, never closed
}

// New validates cfg and returns the production CrossEncoder. The timeout
// is owned by the reranker: it applies as a per-call context deadline so
// it governs an injected HTTP client too, and it is never derived from
// generation or embedding timeouts.
func New(cfg Config) (CrossEncoder, error) {
	if cfg.BaseURL == "" {
		return nil, grapherr.NewValidationError("reranker-new", "BaseURL is empty: the reranker endpoint is required; pass the TEI-compatible base URL, e.g. http://tei.local:8080")
	}
	if u, err := url.Parse(cfg.BaseURL); err != nil || !u.IsAbs() {
		return nil, grapherr.NewValidationError("reranker-new", fmt.Sprintf("BaseURL %q is not an absolute URL: pass a full URL with scheme and host, e.g. http://tei.local:8080", cfg.BaseURL))
	}
	if cfg.Timeout <= 0 {
		return nil, grapherr.NewValidationError("reranker-new", fmt.Sprintf("Timeout %s is not a positive duration: the reranker requires its own finite timeout, independent from generation and embedding; pass e.g. 30s", cfg.Timeout))
	}
	httpClient := cfg.HTTP
	if httpClient == nil {
		httpClient = &http.Client{}
	}
	return &teiClient{
		endpoint:   fmt.Sprintf("%s/rerank", strings.TrimSuffix(cfg.BaseURL, "/")),
		apiKey:     cfg.APIKey,
		timeout:    cfg.Timeout,
		httpClient: httpClient,
	}, nil
}
