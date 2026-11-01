package embedder

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"syscall"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

const opEmbedBatch = "embed-batch"

// errorSnippetLimit bounds how much of an error response body is quoted
// into the failure message, so a huge error page cannot flood it.
const errorSnippetLimit = 512

// embedRequest is the whole request body. The absence of a dimensions
// field is the contract: server-side dimension reduction cannot be
// requested by construction, only done client-side by Truncate.
type embedRequest struct {
	Model string   `json:"model"`
	Input []string `json:"input"`
}

// embedResponse keeps only the fields the client consumes. Vectors map
// to inputs by array order, exactly like upstream's order-preserving
// list comprehension.
type embedResponse struct {
	Data []struct {
		Embedding []float32 `json:"embedding"`
	} `json:"data"`
}

type client struct {
	endpoint   string
	apiKey     string
	model      string
	dim        int
	httpClient *http.Client
}

// Dimension reports the configured vector width the client truncates to.
// It is intentionally not part of the Embedder interface: only the
// composition root needs the width, and it reads the method through an
// optional interface assertion to agree the embedder with the driver's
// dimension at construction time.
func (c *client) Dimension() int { return c.dim }

// EmbedBatch embeds the whole batch with a single POST /embeddings
// request and returns one vector per input, positionally aligned and
// truncated to the configured dimension. The caller owns retries: a
// failed call must be reissued in full, never partially.
func (c *client) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	// Deliberate local guard, not upstream parity: upstream would POST an
	// empty input list; here an empty batch returns without any HTTP.
	if len(texts) == 0 {
		return [][]float32{}, nil
	}
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(opEmbedBatch, err)
	}
	body, err := json.Marshal(embedRequest{Model: c.model, Input: texts})
	if err != nil {
		return nil, grapherr.QueryError(opEmbedBatch, err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, grapherr.QueryError(opEmbedBatch, err)
	}
	req.Header.Set("Content-Type", "application/json")
	if c.apiKey != "" {
		req.Header.Set("Authorization", fmt.Sprintf("Bearer %s", c.apiKey))
	}
	resp, err := c.httpClient.Do(req)
	if err != nil {
		// A canceled caller context wins over the wrapped transport
		// failure so callers see cancellation, not a retryable error.
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, grapherr.NewCancelledError(opEmbedBatch, ctxErr)
		}
		return nil, grapherr.NewTransportError(opEmbedBatch, err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		snippet, readErr := io.ReadAll(io.LimitReader(resp.Body, errorSnippetLimit))
		// A failed snippet read must not silently downgrade the status
		// classification: a cancellation or connection failure under a
		// non-2xx status is still that failure, not the status answer.
		if readErr != nil {
			if ge := classifyBodyFailure(opEmbedBatch, ctx, readErr); ge != nil {
				return nil, ge
			}
		}
		cause := fmt.Errorf("embeddings endpoint answered HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(snippet)))
		// 5xx is a server-side failure a retry may fix; anything below
		// is the server rejecting this request itself (bad auth, bad
		// model name, malformed batch), which no retry of the same
		// request can fix.
		if resp.StatusCode >= http.StatusInternalServerError {
			return nil, grapherr.NewTransportError(opEmbedBatch, cause)
		}
		return nil, grapherr.QueryError(opEmbedBatch, cause)
	}
	var decoded embedResponse
	if err := json.NewDecoder(resp.Body).Decode(&decoded); err != nil {
		// The read can fail for cancellation or connection-class causes
		// after the headers arrived; classify those before reporting a
		// payload problem.
		if ge := classifyBodyFailure(opEmbedBatch, ctx, err); ge != nil {
			return nil, ge
		}
		return nil, grapherr.NewValidationErrorWithCause(opEmbedBatch, "the response body is not a decodable embeddings payload; verify BaseURL points at an OpenAI-compatible base URL serving /embeddings", err)
	}
	if len(decoded.Data) != len(texts) {
		return nil, grapherr.NewValidationError(opEmbedBatch, fmt.Sprintf("the endpoint returned %d embeddings for %d inputs; a partial mapping must not be stored, reissue the whole batch", len(decoded.Data), len(texts)))
	}
	vectors := make([][]float32, len(texts))
	for i := range texts {
		vec := Truncate(decoded.Data[i].Embedding, c.dim)
		if err := Check(vec, c.dim, fmt.Sprintf("embedding %d of the response", i)); err != nil {
			return nil, err
		}
		vectors[i] = vec
	}
	return vectors, nil
}

// classifyBodyFailure classifies a failure hit while reading or decoding
// the response body after the status line has already arrived, where the
// Do-error branch no longer applies: caller cancellation stays KindCancelled,
// deadline and connection-class failures stay Transport with their cause
// wrapped. A nil return means the failure is not cancellation or
// transport shaped and the caller reports it as a payload problem.
func classifyBodyFailure(op string, ctx context.Context, err error) *grapherr.Error {
	// A canceled or expired caller context wins over the wrapped read
	// failure so callers see cancellation, not a retryable error.
	if ctxErr := ctx.Err(); ctxErr != nil {
		return grapherr.NewCancelledError(op, ctxErr)
	}
	var opErr *net.OpError
	if errors.Is(err, context.DeadlineExceeded) ||
		errors.Is(err, syscall.ECONNRESET) ||
		errors.Is(err, syscall.EPIPE) ||
		errors.As(err, &opErr) {
		return grapherr.NewTransportError(op, err)
	}
	return nil
}
