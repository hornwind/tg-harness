package crossencoder

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// llamacppRequest is the whole request body of the llama.cpp rerank
// protocol: the model id, the query, and every document to rank. The
// absence of a top-n field is the contract: every document is ranked.
type llamacppRequest struct {
	Model     string   `json:"model"`
	Query     string   `json:"query"`
	Documents []string `json:"documents"`
}

// llamacppResponseEntry keeps one endpoint entry. Index and RelevanceScore
// are pointers: an omitted field is an incomplete response that must fail,
// not a silent zero. RelevanceScore carries a RAW LOGIT.
type llamacppResponseEntry struct {
	Index          *int     `json:"index"`
	RelevanceScore *float64 `json:"relevance_score"`
}

// llamacppResponse is the response envelope; the model, object, and usage
// metadata fields are optional and ignored.
type llamacppResponse struct {
	Results []llamacppResponseEntry `json:"results"`
}

type llamacppClient struct {
	endpoint   string
	apiKey     string
	model      string
	timeout    time.Duration
	httpClient *http.Client
}

var _ CrossEncoder = (*llamacppClient)(nil)

// Rerank implements CrossEncoder. An empty passage list returns an empty
// ranking without any HTTP request.
func (c *llamacppClient) Rerank(ctx context.Context, query string, texts []string) ([]ScoredIndex, error) {
	if len(texts) == 0 {
		return []ScoredIndex{}, nil
	}
	return c.rerank(ctx, query, texts)
}

// rerank posts the llama.cpp field set, validates coverage, normalizes the
// raw logits, then sorts. The per-call deadline makes the configured
// timeout bound the whole round trip, including through an injected HTTP
// client.
func (c *llamacppClient) rerank(ctx context.Context, query string, texts []string) ([]ScoredIndex, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opRerank, err)
	}
	body, err := json.Marshal(llamacppRequest{Model: c.model, Query: query, Documents: texts})
	if err != nil {
		return nil, grapherr.QueryError(opRerank, err)
	}
	callCtx, cancel := context.WithTimeout(ctx, c.timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(callCtx, http.MethodPost, c.endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, grapherr.QueryError(opRerank, err)
	}
	req.Header.Set("Content-Type", "application/json")
	if c.apiKey != "" {
		req.Header.Set("Authorization", fmt.Sprintf("Bearer %s", c.apiKey))
	}
	resp, err := c.httpClient.Do(req)
	if err != nil {
		// A canceled caller context wins over the wrapped transport
		// failure so callers see cancellation, not a retryable error;
		// the reranker's own deadline stays timeout-class Transport.
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, grapherr.NewCancelledError(opRerank, ctxErr)
		}
		return nil, grapherr.NewTransportError(opRerank, err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		snippet, readErr := io.ReadAll(io.LimitReader(resp.Body, errorSnippetLimit))
		// A failed snippet read must not silently downgrade the status
		// classification: a cancellation or connection failure under a
		// non-2xx status is still that failure, not the status answer.
		if readErr != nil {
			if ge := classifyBodyFailure(opRerank, ctx, readErr); ge != nil {
				return nil, ge
			}
		}
		cause := fmt.Errorf("rerank endpoint answered HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(snippet)))
		// 5xx is a server-side failure a retry may fix; anything below
		// is the server rejecting this request itself (overlong input,
		// bad auth, bad shape), which no retry of the same request can fix.
		if resp.StatusCode >= http.StatusInternalServerError {
			return nil, grapherr.NewTransportError(opRerank, cause)
		}
		return nil, grapherr.QueryError(opRerank, cause)
	}
	var payload llamacppResponse
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		// The read can fail for cancellation or connection-class causes
		// after the headers arrived; classify those before reporting a
		// payload problem. The caller context, not the per-call deadline,
		// decides cancellation so the reranker's own timeout stays
		// timeout-class Transport.
		if ge := classifyBodyFailure(opRerank, ctx, err); ge != nil {
			return nil, ge
		}
		return nil, grapherr.NewValidationErrorWithCause(opRerank, "the response body is not a decodable rerank result object; verify BaseURL points at a llama.cpp server started with --reranking serving /rerank", err)
	}
	// Coverage validation is shared with the TEI client: exactly one
	// finite score per input document, mapped by index.
	entries := make([]teiResponseEntry, len(payload.Results))
	for i, entry := range payload.Results {
		entries[i] = teiResponseEntry{Index: entry.Index, Score: entry.RelevanceScore}
	}
	scored, err := mapCoverage(entries, len(texts))
	if err != nil {
		return nil, err
	}
	// The endpoint reports raw logits; the sigmoid maps them to
	// probabilities so both protocols share one score unit downstream.
	for i := range scored {
		scored[i].Score = sigmoid(scored[i].Score)
	}
	// The endpoint array order carries no meaning; sort descending by
	// score, stable so equal scores keep input passage order.
	slices.SortStableFunc(scored, func(a, b ScoredIndex) int {
		return cmp.Compare(b.Score, a.Score)
	})
	return scored, nil
}

// sigmoid maps a raw logit to a probability in (0,1) without overflow:
// the negative-argument form keeps exp from ever seeing a large positive
// value. Extreme logits saturate to the nearest representable bound.
func sigmoid(logit float64) float64 {
	if logit >= 0 {
		return 1 / (1 + math.Exp(-logit))
	}
	exponential := math.Exp(logit)
	return exponential / (1 + exponential)
}
