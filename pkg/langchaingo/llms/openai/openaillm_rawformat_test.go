package openai

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

const chatOKBody = `{"id":"1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`

const rawSchemaFormat = `{"type":"json_schema","json_schema":{"name":"extract","strict":true,"schema":{"type":"object"}}}`

// bodyRecorder captures every request body a test server receives and
// answers with a minimal valid chat completion.
type bodyRecorder struct {
	mu     sync.Mutex
	bodies []string
	hits   atomic.Int32
}

func (rec *bodyRecorder) serveChatOK(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(r.Body)
	if err == nil {
		rec.mu.Lock()
		rec.hits.Add(1)
		rec.bodies = append(rec.bodies, string(body))
		rec.mu.Unlock()
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(chatOKBody))
}

func (rec *bodyRecorder) snapshot() ([]string, int) {
	rec.mu.Lock()
	defer rec.mu.Unlock()
	out := make([]string, len(rec.bodies))
	copy(out, rec.bodies)
	return out, int(rec.hits.Load())
}

// responseFormatRaw returns the verbatim JSON bytes of the request's
// response_format value and whether the key was present.
func responseFormatRaw(t *testing.T, body string) (string, bool) {
	t.Helper()
	var req struct {
		ResponseFormat json.RawMessage `json:"response_format"`
	}
	require.NoError(t, json.Unmarshal([]byte(body), &req))
	return string(req.ResponseFormat), len(req.ResponseFormat) > 0
}

func newTestLLM(t *testing.T, handler http.HandlerFunc, opts ...Option) *LLM {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	base := []Option{
		WithToken("test-token"),
		WithBaseURL(srv.URL),
		WithModel("gpt-4"),
		WithHTTPClient(&http.Client{}),
	}
	base = append(base, opts...)
	llm, err := New(base...)
	require.NoError(t, err)
	return llm
}

func humanMsg(text string) llms.MessageContent {
	return llms.MessageContent{
		Role:  llms.ChatMessageTypeHuman,
		Parts: []llms.ContentPart{llms.TextContent{Text: text}},
	}
}

func TestResponseFormatLegacyWireUnchanged(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		opts     []Option
		callOpts []llms.CallOption
		want     string // exact response_format JSON bytes, "" means key absent
	}{
		{
			name: "nothing set omits the key",
			want: "",
		},
		{
			name:     "json mode sends json_object",
			callOpts: []llms.CallOption{llms.WithJSONMode()},
			want:     `{"type":"json_object"}`,
		},
		{
			name:     "construction format overrides json mode",
			opts:     []Option{WithResponseFormat(&ResponseFormat{Type: "text"})},
			callOpts: []llms.CallOption{llms.WithJSONMode()},
			want:     `{"type":"text"}`,
		},
		{
			name:     "empty raw payload behaves as unset",
			callOpts: []llms.CallOption{WithRawResponseFormat(json.RawMessage(nil)), llms.WithJSONMode()},
			want:     `{"type":"json_object"}`,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			rec := &bodyRecorder{}
			llm := newTestLLM(t, rec.serveChatOK, tc.opts...)

			_, err := llm.GenerateContent(t.Context(), []llms.MessageContent{humanMsg("hi")}, tc.callOpts...)
			require.NoError(t, err)

			bodies, hits := rec.snapshot()
			require.Len(t, bodies, 1)
			assert.Equal(t, 1, hits)
			got, present := responseFormatRaw(t, bodies[0])
			if tc.want == "" {
				assert.False(t, present, "response_format must be absent, got %q", got)
				var whole map[string]any
				require.NoError(t, json.Unmarshal([]byte(bodies[0]), &whole))
				_, hasKey := whole["response_format"]
				assert.False(t, hasKey)
				return
			}
			assert.True(t, present, "response_format must be present")
			assert.Equal(t, tc.want, got)
		})
	}
}

func TestRawResponseFormatPrecedence(t *testing.T) {
	t.Parallel()

	t.Run("raw beats construction-time format", func(t *testing.T) {
		t.Parallel()
		rec := &bodyRecorder{}
		llm := newTestLLM(t, rec.serveChatOK, WithResponseFormat(&ResponseFormat{Type: "text"}))

		_, err := llm.GenerateContent(
			t.Context(),
			[]llms.MessageContent{humanMsg("hi")},
			WithRawResponseFormat(json.RawMessage(rawSchemaFormat)),
		)
		require.NoError(t, err)

		bodies, _ := rec.snapshot()
		require.Len(t, bodies, 1)
		got, present := responseFormatRaw(t, bodies[0])
		require.True(t, present)
		assert.Equal(t, rawSchemaFormat, got)
	})

	t.Run("raw with json mode is rejected before http", func(t *testing.T) {
		t.Parallel()
		rec := &bodyRecorder{}
		llm := newTestLLM(t, rec.serveChatOK)

		_, err := llm.GenerateContent(
			t.Context(),
			[]llms.MessageContent{humanMsg("hi")},
			WithRawResponseFormat(json.RawMessage(rawSchemaFormat)),
			llms.WithJSONMode(),
		)
		require.Error(t, err)
		assert.ErrorContains(t, err, "mutually exclusive")

		_, hits := rec.snapshot()
		assert.Zero(t, hits, "server must record zero requests")
	})
}

func TestRawResponseFormatValidation(t *testing.T) {
	t.Parallel()

	invalidPayloads := map[string]string{
		"array":                 `[1,2,3]`,
		"scalar":                `42`,
		"string scalar":         `"json_object"`,
		"null":                  `null`,
		"trailing second value": `{"type":"text"}{"type":"json_object"}`,
		"truncated object":      `{"type":`,
	}

	for name, payload := range invalidPayloads {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			rec := &bodyRecorder{}
			llm := newTestLLM(t, rec.serveChatOK)

			_, err := llm.GenerateContent(
				t.Context(),
				[]llms.MessageContent{humanMsg("hi")},
				WithRawResponseFormat(json.RawMessage(payload)),
			)
			require.Error(t, err)
			assert.ErrorContains(t, err, "invalid raw response format")

			_, hits := rec.snapshot()
			assert.Zero(t, hits, "server must record zero requests")
		})
	}
}

func TestRawFormatConcurrentIsolation(t *testing.T) {
	t.Parallel()

	const rounds = 10

	rec := &bodyRecorder{}
	llm := newTestLLM(t, rec.serveChatOK)

	errs := make(chan error, 2*rounds)
	var wg sync.WaitGroup
	wg.Go(func() {
		for range rounds {
			_, err := llm.GenerateContent(
				t.Context(),
				[]llms.MessageContent{humanMsg("structured")},
				WithRawResponseFormat(json.RawMessage(rawSchemaFormat)),
			)
			errs <- err
		}
	})
	wg.Go(func() {
		for range rounds {
			_, err := llm.GenerateContent(t.Context(), []llms.MessageContent{humanMsg("plain")})
			errs <- err
		}
	})
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}

	bodies, hits := rec.snapshot()
	assert.Equal(t, 2*rounds, hits)
	assert.Len(t, bodies, 2*rounds)

	withFormat := 0
	for _, body := range bodies {
		got, present := responseFormatRaw(t, body)
		if !present {
			continue
		}
		withFormat++
		assert.Equal(t, rawSchemaFormat, got, "a plain call leaked a response format or a raw call leaked foreign bytes: %s", got)
	}
	assert.Equal(t, rounds, withFormat)
}

func TestTypedStatusErrorChat(t *testing.T) {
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
			name:        "500 with undecodable body",
			status:      http.StatusInternalServerError,
			body:        `<html>internal server error</html>`,
			wantCode:    500,
			wantMessage: "API returned unexpected status code: 500",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			handler := func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte(tc.body))
			}
			llm := newTestLLM(t, handler)

			_, err := llm.GenerateContent(t.Context(), []llms.MessageContent{humanMsg("hi")})
			require.Error(t, err)

			se, ok := errors.AsType[*APIStatusError](err)
			require.True(t, ok, "expected *APIStatusError, got %T", err)
			assert.Equal(t, tc.wantCode, se.HTTPStatusCode())
			assert.Equal(t, tc.wantMessage, se.Error())
		})
	}
}

func TestTransportErrorClassification(t *testing.T) {
	t.Parallel()

	slowHandler := func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(150 * time.Millisecond)
		_, _ = w.Write([]byte(chatOKBody))
	}

	t.Run("cancelled context", func(t *testing.T) {
		t.Parallel()
		llm := newTestLLM(t, func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte(chatOKBody))
		})
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		_, err := llm.GenerateContent(ctx, []llms.MessageContent{humanMsg("hi")})
		require.Error(t, err)

		te, ok := errors.AsType[*TransportError](err)
		require.True(t, ok, "expected *TransportError, got %T", err)
		assert.False(t, te.Timeout())
		assert.True(t, errors.Is(err, context.Canceled))
		assert.Equal(t, "request cancelled", te.Error())
	})

	t.Run("context deadline", func(t *testing.T) {
		t.Parallel()
		llm := newTestLLM(t, slowHandler)
		ctx, cancel := context.WithTimeout(t.Context(), 20*time.Millisecond)
		defer cancel()

		_, err := llm.GenerateContent(ctx, []llms.MessageContent{humanMsg("hi")})
		require.Error(t, err)

		te, ok := errors.AsType[*TransportError](err)
		require.True(t, ok, "expected *TransportError, got %T", err)
		assert.True(t, te.Timeout())
		assert.True(t, errors.Is(err, context.DeadlineExceeded))
		assert.Equal(t, "request timeout: API call exceeded deadline", te.Error())
	})

	t.Run("network timeout with live context", func(t *testing.T) {
		t.Parallel()
		// The http client timeout, not the request context, must fire.
		llm := newTestLLM(t, slowHandler, WithHTTPClient(&http.Client{Timeout: 30 * time.Millisecond}))

		_, err := llm.GenerateContent(t.Context(), []llms.MessageContent{humanMsg("hi")})
		require.Error(t, err)

		te, ok := errors.AsType[*TransportError](err)
		require.True(t, ok, "expected *TransportError, got %T", err)
		assert.True(t, te.Timeout())
		assert.False(t, errors.Is(err, context.Canceled))
	})
}

func TestCreateEmbeddingOrderRestored(t *testing.T) {
	t.Parallel()

	// Vectors arrive out of input order; index metadata must restore input
	// pairing and the count check must stay coherent (no
	// ErrUnexpectedResponseLength on a complete response).
	const embeddingBody = `{"object":"list","model":"text-embedding-test","data":[
		{"object":"embedding","index":2,"embedding":[3,3,3]},
		{"object":"embedding","index":0,"embedding":[1,1,1]},
		{"object":"embedding","index":1,"embedding":[2,2,2]}],
		"usage":{"prompt_tokens":3,"total_tokens":3}}`
	llm := newTestLLM(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(embeddingBody))
	}, WithEmbeddingModel("text-embedding-test"))

	embeddings, err := llm.CreateEmbedding(t.Context(), []string{"a", "b", "c"})
	require.NoError(t, err)
	require.Len(t, embeddings, 3)
	assert.Equal(t, []float32{1, 1, 1}, embeddings[0])
	assert.Equal(t, []float32{2, 2, 2}, embeddings[1])
	assert.Equal(t, []float32{3, 3, 3}, embeddings[2])
}
