// Package crossencoder holds the cross-encoder contract and the HTTP
// reranker adapters for the graph memory package: one query ranked against
// a list of passages through a /rerank endpoint. Two wire protocols are
// supported: TEI (the default) and llama.cpp (--reranking).
//
// The TEI wire contract is frozen as the fixture pair
// features/graph-pkg/contracts/fixtures/rerank-request.json and
// rerank-response.json; the frozen fixtures are the protocol authority
// until the compatible TEI service/API version is pinned at the
// integration gate. The llama.cpp wire contract is frozen as the fixture
// pairs in testdata/, derived verbatim from the live captures in
// features/graphmemory-reranker-wiring/contracts/live-probes-2026-11-11.json.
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

// ScoredIndex pairs an input passage index with its score. TEI passes
// endpoint scores through unchanged; llama.cpp scores are raw logits
// sigmoid-normalized IN THE CLIENT. Downstream never normalizes.
type ScoredIndex struct {
	Index int
	Score float64
}

// CrossEncoder reranks passages for a query. Implementations must not
// retry and must fail the whole operation on any protocol anomaly.
type CrossEncoder interface {
	Rerank(ctx context.Context, query string, texts []string) ([]ScoredIndex, error)
}

// ProtocolTEI and ProtocolLlamaCpp are the supported rerank wire
// protocols. The zero value (empty string) means ProtocolTEI, so existing
// callers keep the TEI client unchanged.
const (
	ProtocolTEI      = "tei"
	ProtocolLlamaCpp = "llamacpp"
)

// Config is independent from generation and embedding configuration.
type Config struct {
	BaseURL  string        // absolute base URL; the POST goes to <BaseURL>/rerank
	APIKey   string        // sent as a bearer token; empty sends no auth header
	Model    string        // model id sent to the endpoint; required by the llama.cpp protocol
	Protocol string        // "tei" (default when empty) or "llamacpp"
	Timeout  time.Duration // finite and required; bounds one whole round trip
	HTTP     *http.Client  // nil means a plain default client; borrowed, never closed
}

// New validates cfg and returns the production CrossEncoder for the
// selected protocol. The timeout is owned by the reranker: it applies as
// a per-call context deadline so it governs an injected HTTP client too,
// and it is never derived from generation or embedding timeouts.
func New(cfg Config) (CrossEncoder, error) {
	if cfg.BaseURL == "" {
		return nil, grapherr.NewValidationError("reranker-new", "BaseURL is empty: the reranker endpoint is required; pass the reranker base URL, e.g. http://tei.local:8080")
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
	endpoint := fmt.Sprintf("%s/rerank", strings.TrimSuffix(cfg.BaseURL, "/"))
	switch cfg.Protocol {
	case "", ProtocolTEI:
		return &teiClient{
			endpoint:   endpoint,
			apiKey:     cfg.APIKey,
			timeout:    cfg.Timeout,
			httpClient: httpClient,
		}, nil
	case ProtocolLlamaCpp:
		if cfg.Model == "" {
			return nil, grapherr.NewValidationError("reranker-new", "Model is empty: the llama.cpp rerank protocol sends the model id with every request; pass the served model, e.g. bge-reranker-v2-m3-q8_0")
		}
		return &llamacppClient{
			endpoint:   endpoint,
			apiKey:     cfg.APIKey,
			model:      cfg.Model,
			timeout:    cfg.Timeout,
			httpClient: httpClient,
		}, nil
	default:
		return nil, grapherr.NewValidationError("reranker-new", fmt.Sprintf("Protocol %q is not supported: use exactly \"tei\" or \"llamacpp\", or leave it empty for \"tei\"", cfg.Protocol))
	}
}
