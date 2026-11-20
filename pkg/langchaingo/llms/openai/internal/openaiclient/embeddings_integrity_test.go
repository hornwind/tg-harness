package openaiclient

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type wireEmbedding struct {
	Object    string    `json:"object"`
	Embedding []float32 `json:"embedding"`
	Index     int       `json:"index"`
}

// embeddingBody builds a wire-format embedding response carrying the given
// items in the order provided.
func embeddingBody(t *testing.T, items ...wireEmbedding) string {
	t.Helper()
	payload := struct {
		Object string          `json:"object"`
		Model  string          `json:"model"`
		Data   []wireEmbedding `json:"data"`
		Usage  struct {
			PromptTokens int `json:"prompt_tokens"`
			TotalTokens  int `json:"total_tokens"`
		} `json:"usage"`
	}{
		Object: "list",
		Model:  "text-embedding-test",
		Data:   items,
	}
	b, err := json.Marshal(payload)
	require.NoError(t, err)
	return string(b)
}

func newEmbeddingTestClient(t *testing.T, handler http.HandlerFunc) *Client {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	c, err := New(
		"test-token", "gpt-4", srv.URL, "",
		APITypeOpenAI, "", &http.Client{}, "text-embedding-test", nil,
	)
	require.NoError(t, err)
	return c
}

func TestEmbeddingIndexReorderAndReject(t *testing.T) {
	t.Parallel()

	t.Run("reordered indexes restored to input order", func(t *testing.T) {
		t.Parallel()
		body := embeddingBody(t,
			wireEmbedding{Object: "embedding", Index: 2, Embedding: []float32{3, 3, 3}},
			wireEmbedding{Object: "embedding", Index: 0, Embedding: []float32{1, 1, 1}},
			wireEmbedding{Object: "embedding", Index: 1, Embedding: []float32{2, 2, 2}},
		)
		client := newEmbeddingTestClient(t, func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(body))
		})

		got, err := client.CreateEmbedding(t.Context(), &EmbeddingRequest{Input: []string{"a", "b", "c"}})
		require.NoError(t, err)
		assert.Equal(t, [][]float32{{1, 1, 1}, {2, 2, 2}, {3, 3, 3}}, got)
	})

	rejectCases := []struct {
		name  string
		input []string
		items []wireEmbedding
	}{
		{
			name:  "duplicate index",
			input: []string{"a", "b", "c"},
			items: []wireEmbedding{
				{Object: "embedding", Index: 0, Embedding: []float32{1}},
				{Object: "embedding", Index: 0, Embedding: []float32{2}},
				{Object: "embedding", Index: 1, Embedding: []float32{3}},
			},
		},
		{
			name:  "out-of-range index",
			input: []string{"a", "b", "c"},
			items: []wireEmbedding{
				{Object: "embedding", Index: 0, Embedding: []float32{1}},
				{Object: "embedding", Index: 1, Embedding: []float32{2}},
				{Object: "embedding", Index: 5, Embedding: []float32{3}},
			},
		},
		{
			name:  "missing index",
			input: []string{"a", "b", "c"},
			items: []wireEmbedding{
				{Object: "embedding", Index: 0, Embedding: []float32{1}},
				{Object: "embedding", Index: 1, Embedding: []float32{2}},
			},
		},
		{
			name:  "non-empty input with zero data",
			input: []string{"a", "b"},
		},
	}

	for _, tc := range rejectCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			body := embeddingBody(t, tc.items...)
			client := newEmbeddingTestClient(t, func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(body))
			})

			got, err := client.CreateEmbedding(t.Context(), &EmbeddingRequest{Input: tc.input})
			require.Error(t, err)
			assert.Nil(t, got, "no partial embedding slice may escape")
			assert.True(t, errors.Is(err, ErrInvalidEmbeddingIndex), "expected ErrInvalidEmbeddingIndex, got: %v", err)
		})
	}

	t.Run("empty input with zero data keeps ErrEmptyResponse", func(t *testing.T) {
		t.Parallel()
		body := embeddingBody(t)
		client := newEmbeddingTestClient(t, func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(body))
		})

		got, err := client.CreateEmbedding(t.Context(), &EmbeddingRequest{Input: []string{}})
		require.Error(t, err)
		assert.Nil(t, got)
		assert.True(t, errors.Is(err, ErrEmptyResponse), "expected ErrEmptyResponse, got: %v", err)
	})
}

func TestEmbeddingTypedStatus(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name        string
		status      int
		body        string
		wantCode    int
		wantMessage string
	}{
		{
			name:        "429 with decoded message",
			status:      http.StatusTooManyRequests,
			body:        `{"error":{"message":"rate limited","type":"requests"}}`,
			wantCode:    429,
			wantMessage: "API returned unexpected status code: 429: rate limited",
		},
		{
			name:        "408 with undecodable body",
			status:      http.StatusRequestTimeout,
			body:        `gateway timeout`,
			wantCode:    408,
			wantMessage: "API returned unexpected status code: 408",
		},
		{
			name:        "500 with decoded message",
			status:      http.StatusInternalServerError,
			body:        `{"error":{"message":"provider unavailable"}}`,
			wantCode:    500,
			wantMessage: "API returned unexpected status code: 500: provider unavailable",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			client := newEmbeddingTestClient(t, func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte(tc.body))
			})

			got, err := client.CreateEmbedding(t.Context(), &EmbeddingRequest{Input: []string{"a"}})
			require.Error(t, err)
			assert.Nil(t, got)

			se, ok := errors.AsType[*APIStatusError](err)
			require.True(t, ok, "expected *APIStatusError, got %T", err)
			assert.Equal(t, tc.wantCode, se.HTTPStatusCode())
			assert.Equal(t, tc.wantMessage, se.Error())
		})
	}
}
