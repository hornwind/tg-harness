package crossencoder

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"slices"
	"strings"
	"syscall"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

const opRerank = "rerank"

// errorSnippetLimit bounds how much of an error response body is quoted
// into the failure message, so a huge error page cannot flood it.
const errorSnippetLimit = 512

// teiRequest is the whole request body. The absence of a top_n field is
// the contract: every passage is ranked, so a configured client cannot
// ask the endpoint for a truncated ranking. truncate stays false because
// overlong input must fail, never truncate.
type teiRequest struct {
	Query      string   `json:"query"`
	Texts      []string `json:"texts"`
	RawScores  bool     `json:"raw_scores"`
	ReturnText bool     `json:"return_text"`
	Truncate   bool     `json:"truncate"`
}

// teiResponseEntry keeps one endpoint entry. Index and Score are
// pointers: an omitted field is an incomplete response that must fail,
// not a silent zero. Text is optional and ignored.
type teiResponseEntry struct {
	Index *int     `json:"index"`
	Score *float64 `json:"score"`
	Text  *string  `json:"text"`
}

type teiClient struct {
	endpoint   string
	apiKey     string
	timeout    time.Duration
	httpClient *http.Client
}

var _ CrossEncoder = (*teiClient)(nil)

// Rerank implements CrossEncoder. An empty passage list returns an empty
// ranking without any HTTP request.
func (c *teiClient) Rerank(ctx context.Context, query string, texts []string) ([]ScoredIndex, error) {
	if len(texts) == 0 {
		return []ScoredIndex{}, nil
	}
	return c.rerank(ctx, query, texts)
}

// rerank posts the exact TEI field set, validates coverage, then sorts.
// The per-call deadline makes the configured timeout bound the whole
// round trip, including through an injected HTTP client.
func (c *teiClient) rerank(ctx context.Context, query string, texts []string) ([]ScoredIndex, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opRerank, err)
	}
	body, err := json.Marshal(teiRequest{Query: query, Texts: texts})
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
			if ge := classifyBodyFailure(ctx, readErr); ge != nil {
				return nil, ge
			}
		}
		cause := fmt.Errorf("rerank endpoint answered HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(snippet)))
		// 5xx is a server-side failure a retry may fix; anything below
		// is the server rejecting this request itself (overlong input
		// under truncate:false, bad auth, bad shape), which no retry of
		// the same request can fix.
		if resp.StatusCode >= http.StatusInternalServerError {
			return nil, grapherr.NewTransportError(opRerank, cause)
		}
		return nil, grapherr.QueryError(opRerank, cause)
	}
	var entries []teiResponseEntry
	if err := json.NewDecoder(resp.Body).Decode(&entries); err != nil {
		// The read can fail for cancellation or connection-class causes
		// after the headers arrived; classify those before reporting a
		// payload problem. The caller context, not the per-call deadline,
		// decides cancellation so the reranker's own timeout stays
		// timeout-class Transport.
		if ge := classifyBodyFailure(ctx, err); ge != nil {
			return nil, ge
		}
		return nil, grapherr.NewValidationErrorWithCause(opRerank, "the response body is not a decodable rerank result array; verify BaseURL points at a TEI-compatible service serving /rerank", err)
	}
	scored, err := mapCoverage(entries, len(texts))
	if err != nil {
		return nil, err
	}
	// The endpoint array order carries no meaning; sort descending by
	// score, stable so equal scores keep input passage order.
	slices.SortStableFunc(scored, func(a, b ScoredIndex) int {
		return cmp.Compare(b.Score, a.Score)
	})
	return scored, nil
}

// mapCoverage maps each entry's score back to the input passage at its
// index and rejects any response that is not exactly one finite score
// per input passage.
func mapCoverage(entries []teiResponseEntry, n int) ([]ScoredIndex, error) {
	scored := make([]ScoredIndex, n)
	seen := make([]bool, n)
	for pos, entry := range entries {
		if entry.Index == nil {
			return nil, grapherr.NewValidationError(opRerank, fmt.Sprintf("response entry %d omits the index field: an incomplete rerank result must fail, not pass as index 0; fix the endpoint or its configuration", pos))
		}
		idx := *entry.Index
		if idx < 0 || idx >= n {
			return nil, grapherr.NewValidationError(opRerank, fmt.Sprintf("response entry %d carries index %d outside the input range [0,%d): the endpoint scored a passage that was not sent; fix the endpoint or its configuration", pos, idx, n))
		}
		if seen[idx] {
			return nil, grapherr.NewValidationError(opRerank, fmt.Sprintf("input passage %d is scored twice: the result is not one score per passage; fix the endpoint or its configuration", idx))
		}
		if entry.Score == nil {
			return nil, grapherr.NewValidationError(opRerank, fmt.Sprintf("response entry %d (index %d) omits the score field: an incomplete rerank result must fail, not pass as score 0; fix the endpoint or its configuration", pos, idx))
		}
		if math.IsNaN(*entry.Score) || math.IsInf(*entry.Score, 0) {
			return nil, grapherr.NewValidationError(opRerank, fmt.Sprintf("input passage %d carries a non-finite score (%v): a NaN or infinite score cannot be ranked or thresholded; fix the endpoint or its configuration", idx, *entry.Score))
		}
		seen[idx] = true
		scored[idx] = ScoredIndex{Index: idx, Score: *entry.Score}
	}
	for idx, ok := range seen {
		if !ok {
			return nil, grapherr.NewValidationError(opRerank, fmt.Sprintf("input passage %d has no score in the response: the result does not cover every passage and must fail, not partially rank; fix the endpoint or its configuration", idx))
		}
	}
	return scored, nil
}

// classifyBodyFailure classifies a rerank response-body failure hit while
// reading or decoding the body after the status line has already arrived,
// where the Do-error branch no longer applies: caller cancellation stays
// KindCancelled, deadline and connection-class failures stay Transport with
// their cause wrapped, and the returned error names the rerank operation. A
// nil return means the failure is not cancellation or transport shaped and
// the caller reports it as a payload problem.
func classifyBodyFailure(ctx context.Context, err error) *grapherr.Error {
	// A canceled or expired caller context wins over the wrapped read
	// failure so callers see cancellation, not a retryable error; the
	// reranker's own per-call deadline is not in ctx and stays
	// timeout-class Transport below.
	if ctxErr := ctx.Err(); ctxErr != nil {
		return grapherr.NewCancelledError(opRerank, ctxErr)
	}
	var opErr *net.OpError
	if errors.Is(err, context.DeadlineExceeded) ||
		errors.Is(err, syscall.ECONNRESET) ||
		errors.Is(err, syscall.EPIPE) ||
		errors.As(err, &opErr) {
		return grapherr.NewTransportError(opRerank, err)
	}
	return nil
}
