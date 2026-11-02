package openaiclient

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
)

const (
	defaultEmbeddingModel = "text-embedding-ada-002"
)

type embeddingPayload struct {
	Model      string   `json:"model"`
	Input      []string `json:"input"`
	Dimensions int      `json:"dimensions,omitempty"`
}

type embeddingResponsePayload struct {
	Object string `json:"object"`
	Data   []struct {
		Object    string    `json:"object"`
		Embedding []float32 `json:"embedding"`
		Index     int       `json:"index"`
	} `json:"data"`
	Model string `json:"model"`
	Usage struct {
		PromptTokens int `json:"prompt_tokens"`
		TotalTokens  int `json:"total_tokens"`
	} `json:"usage"`
}

// nolint:lll
func (c *Client) createEmbedding(ctx context.Context, payload *embeddingPayload) (*embeddingResponsePayload, error) {
	if c.baseURL == "" {
		c.baseURL = defaultBaseURL
	}

	payloadBytes, err := json.Marshal(payload)
	if err != nil {
		return nil, fmt.Errorf("marshal payload: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.buildURL("/embeddings", c.EmbeddingModel), bytes.NewReader(payloadBytes))
	if err != nil {
		return nil, fmt.Errorf("create request: %w", err)
	}
	c.setHeaders(req)

	r, err := c.httpClient.Do(req)
	if err != nil {
		return nil, sanitizeHTTPError(err)
	}
	defer r.Body.Close()

	if r.StatusCode != http.StatusOK {
		// No need to check the error here: if it fails, we'll just return the
		// status code.
		var errResp errorMessage
		if err := json.NewDecoder(r.Body).Decode(&errResp); err != nil {
			return nil, &APIStatusError{StatusCode: r.StatusCode}
		}

		return nil, &APIStatusError{StatusCode: r.StatusCode, Message: errResp.Error.Message}
	}

	var response embeddingResponsePayload

	if err := json.NewDecoder(r.Body).Decode(&response); err != nil {
		return nil, fmt.Errorf("decode response: %w", err)
	}

	if err := validateAndReorderEmbeddingData(&response, len(payload.Input)); err != nil {
		return nil, err
	}

	return &response, nil
}

// validateAndReorderEmbeddingData checks the response index metadata
// against the request inputs: every embedding must carry an index inside
// the input range, no index may repeat, and every input index must be
// present exactly once. On success the data slice is reordered into input
// order, so callers can pair result position with request position.
// Empty inputs with empty data pass through untouched (the caller keeps
// returning ErrEmptyResponse for that case).
func validateAndReorderEmbeddingData(resp *embeddingResponsePayload, inputLen int) error {
	seen := make([]bool, inputLen)
	for _, item := range resp.Data {
		if item.Index < 0 || item.Index >= inputLen {
			return fmt.Errorf("%w: response contains index %d outside the %d input item(s) sent; retry the request", ErrInvalidEmbeddingIndex, item.Index, inputLen)
		}
		if seen[item.Index] {
			return fmt.Errorf("%w: response contains duplicate index %d; retry the request", ErrInvalidEmbeddingIndex, item.Index)
		}
		seen[item.Index] = true
	}
	missing := 0
	for _, present := range seen {
		if !present {
			missing++
		}
	}
	if missing > 0 {
		return fmt.Errorf("%w: response contains %d embedding(s) for %d input item(s), %d input index(es) uncovered; retry the request", ErrInvalidEmbeddingIndex, len(resp.Data), inputLen, missing)
	}
	// Indexes are now a permutation of [0, len(Data)): swap each item into
	// the slot matching its own index; every swap places one item permanently.
	for i := range resp.Data {
		for resp.Data[i].Index != i {
			j := resp.Data[i].Index
			resp.Data[i], resp.Data[j] = resp.Data[j], resp.Data[i]
		}
	}
	return nil
}
