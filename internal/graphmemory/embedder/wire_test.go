package embedder_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// capturedRequest is one recorded inbound request at the fake endpoint.
type capturedRequest struct {
	method        string
	path          string
	authorization string
	contentType   string
	body          string
}

// recorder collects requests from the server goroutine.
type recorder struct {
	mu       sync.Mutex
	requests []capturedRequest
}

func (rec *recorder) add(req capturedRequest) {
	rec.mu.Lock()
	defer rec.mu.Unlock()
	rec.requests = append(rec.requests, req)
}

func (rec *recorder) count() int {
	rec.mu.Lock()
	defer rec.mu.Unlock()
	return len(rec.requests)
}

func (rec *recorder) only(t *testing.T) capturedRequest {
	t.Helper()
	rec.mu.Lock()
	defer rec.mu.Unlock()
	if len(rec.requests) != 1 {
		t.Fatalf("expected exactly one recorded request, got %d", len(rec.requests))
	}
	return rec.requests[0]
}

// newEmbedServer spins up a fake embeddings endpoint that records every
// inbound request and delegates the response to respond.
func newEmbedServer(t *testing.T, respond func(w http.ResponseWriter, r *http.Request)) (*httptest.Server, *recorder) {
	t.Helper()
	rec := &recorder{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("reading request body failed: %v", err)
		}
		rec.add(capturedRequest{
			method:        r.Method,
			path:          r.URL.Path,
			authorization: r.Header.Get("Authorization"),
			contentType:   r.Header.Get("Content-Type"),
			body:          string(body),
		})
		respond(w, r)
	}))
	t.Cleanup(srv.Close)
	return srv, rec
}

// writeVectors responds with count vectors of width dim; value supplies
// position-dependent floats so tests can assert truncation and the
// positional input-to-vector mapping.
func writeVectors(t *testing.T, w http.ResponseWriter, count, dim int, value func(i, j int) float32) {
	type item struct {
		Embedding []float32 `json:"embedding"`
	}
	items := make([]item, count)
	for i := range count {
		vec := make([]float32, dim)
		for j := range dim {
			vec[j] = value(i, j)
		}
		items[i] = item{Embedding: vec}
	}
	resp := struct {
		Data []item `json:"data"`
	}{Data: items}
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(resp); err != nil {
		t.Errorf("encoding vectors failed: %v", err)
	}
}

// transportFunc counts RoundTrip calls to prove the injected HTTP client
// is the one used.
type transportFunc func(*http.Request) (*http.Response, error)

func (f transportFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func requestBody(t *testing.T, req capturedRequest) map[string]any {
	t.Helper()
	var body map[string]any
	if err := json.Unmarshal([]byte(req.body), &body); err != nil {
		t.Fatalf("request body is not JSON: %v (%q)", err, req.body)
	}
	return body
}

func wantKind(t *testing.T, err error, want grapherr.Kind) *grapherr.Error {
	t.Helper()
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok {
		t.Fatalf("error is not a *grapherr.Error: %v", err)
	}
	if ge.Kind != want {
		t.Fatalf("kind = %v, want %v (error: %v)", ge.Kind, want, err)
	}
	return ge
}

func TestEmbedBatchSingleRequestPerBatch(t *testing.T) {
	t.Parallel()
	srv, rec := newEmbedServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeVectors(t, w, 3, 3, func(i, j int) float32 { return float32(i) })
	})
	emb, err := embedder.New(embedder.Config{BaseURL: srv.URL, Model: "m", Dimension: 3})
	if err != nil {
		t.Fatal(err)
	}
	vecs, err := emb.EmbedBatch(t.Context(), []string{"a", "b", "c"})
	if err != nil {
		t.Fatal(err)
	}
	req := rec.only(t)
	if req.method != http.MethodPost {
		t.Errorf("method = %q, want POST", req.method)
	}
	if req.path != "/embeddings" {
		t.Errorf("path = %q, want /embeddings", req.path)
	}
	if req.contentType != "application/json" {
		t.Errorf("content type = %q, want application/json", req.contentType)
	}
	body := requestBody(t, req)
	if got := body["model"]; got != "m" {
		t.Errorf("model = %v, want %q", got, "m")
	}
	input, ok := body["input"].([]any)
	if !ok {
		t.Fatalf("input is missing or not an array: %v", body["input"])
	}
	want := []string{"a", "b", "c"}
	if len(input) != len(want) {
		t.Fatalf("input has %d items, want %d", len(input), len(want))
	}
	for i, w := range want {
		if input[i] != w {
			t.Errorf("input[%d] = %v, want %q: order is positional", i, input[i], w)
		}
	}
	if len(vecs) != 3 {
		t.Fatalf("got %d vectors, want 3", len(vecs))
	}
}

func TestEmbedBatchNoDimensionsField(t *testing.T) {
	t.Parallel()
	srv, rec := newEmbedServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeVectors(t, w, 2, 1200, func(i, j int) float32 { return float32(j) })
	})
	emb, err := embedder.New(embedder.Config{BaseURL: srv.URL, Model: "m", Dimension: 1024})
	if err != nil {
		t.Fatal(err)
	}
	vecs, err := emb.EmbedBatch(t.Context(), []string{"a", "b"})
	if err != nil {
		t.Fatal(err)
	}
	body := requestBody(t, rec.only(t))
	if _, present := body["dimensions"]; present {
		t.Fatal("dimensions field must never be sent")
	}
	if len(body) != 2 {
		t.Errorf("request body must carry exactly model and input, got keys %v", body)
	}
	for i, vec := range vecs {
		if len(vec) != 1024 {
			t.Fatalf("vector %d has %d floats, want 1024 after client-side truncation", i, len(vec))
		}
		if vec[0] != 0 || vec[1] != 1 || vec[1023] != 1023 {
			t.Errorf("vector %d is not the first 1024 floats of the server vector", i)
		}
	}
}

func TestEmbedBatchCardinalityMismatchErrors(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name    string
		sent    int
		returne int
	}{
		{"fewer than sent", 3, 2},
		{"more than sent", 1, 2},
		{"none returned", 2, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			srv, _ := newEmbedServer(t, func(w http.ResponseWriter, _ *http.Request) {
				writeVectors(t, w, tc.returne, 2, func(i, j int) float32 { return 0 })
			})
			emb, err := embedder.New(embedder.Config{BaseURL: srv.URL, Model: "m", Dimension: 2})
			if err != nil {
				t.Fatal(err)
			}
			texts := make([]string, tc.sent)
			for i := range texts {
				texts[i] = fmt.Sprintf("t%d", i)
			}
			vecs, err := emb.EmbedBatch(t.Context(), texts)
			if err == nil {
				t.Fatalf("expected a cardinality error, got %v", vecs)
			}
			_ = wantKind(t, err, grapherr.KindValidation)
			for _, want := range []int{tc.sent, tc.returne} {
				if !strings.Contains(err.Error(), strconv.Itoa(want)) {
					t.Errorf("message %q must name the count %d", err.Error(), want)
				}
			}
		})
	}
}

func TestTruncateFirstNLongVectorsValid(t *testing.T) {
	t.Parallel()
	long := make([]float32, 1200)
	for i := range long {
		long[i] = float32(i)
	}
	got := embedder.Truncate(long, 1024)
	if len(got) != 1024 {
		t.Fatalf("truncated length = %d, want 1024", len(got))
	}
	for i := range 1024 {
		if got[i] != float32(i) {
			t.Fatalf("truncated vector diverges at index %d: got %v, want %v; the first N floats must be kept", i, got[i], float32(i))
		}
	}
	exact := []float32{1, 2, 3}
	if got := embedder.Truncate(exact, 3); !slices.Equal(got, exact) {
		t.Errorf("exact-length input must pass through unchanged, got %v", got)
	}
	short := []float32{7}
	if got := embedder.Truncate(short, 1024); !slices.Equal(got, short) {
		t.Errorf("short input passes through; shortness is Check's error condition, got %v", got)
	}
}

func TestCheckRejectsShortWrongDimNonFinite(t *testing.T) {
	t.Parallel()
	valid := []float32{0, 1, 2, 3}
	nonFinite := func(pos int, v float64) []float32 {
		out := slices.Clone(valid)
		out[pos] = float32(v)
		return out
	}
	cases := []struct {
		name    string
		vec     []float32
		wantSub string
	}{
		{"short", valid[:3], "got 3 floats, want 4"},
		{"long", append(slices.Clone(valid), 9), "got 5 floats, want 4"},
		{"NaN", nonFinite(2, math.NaN()), "index 2 (NaN)"},
		{"positive infinity", nonFinite(2, math.Inf(1)), "index 2 (+Inf)"},
		{"negative infinity", nonFinite(2, math.Inf(-1)), "index 2 (-Inf)"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			err := embedder.Check(tc.vec, 4, "stored vector")
			if err == nil {
				t.Fatal("Check accepted an invalid vector")
			}
			_ = wantKind(t, err, grapherr.KindValidation)
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Errorf("message %q must contain %q", err.Error(), tc.wantSub)
			}
		})
	}
	if err := embedder.Check(valid, 4, "stored vector"); err != nil {
		t.Errorf("valid vector rejected: %v", err)
	}
	if err := embedder.CheckStored([]float32{1}, 4); err == nil {
		t.Error("CheckStored must reject a short vector")
	} else if !strings.Contains(err.Error(), "stored vector") {
		t.Errorf("message %q must name the stored vector", err.Error())
	}
	if err := embedder.CheckQuery([]float32{float32(math.NaN())}, 1); err == nil {
		t.Error("CheckQuery must reject a non-finite vector")
	} else if !strings.Contains(err.Error(), "query vector") {
		t.Errorf("message %q must name the query vector", err.Error())
	}
}

func TestPrepareSingleNewlineAsymmetry(t *testing.T) {
	t.Parallel()
	single := []struct {
		in   string
		want string
	}{
		{"a\nb\nc", "a b c"},
		{"", ""},
		{"no newlines", "no newlines"},
		{"a\r\nb", "a\r b"},
	}
	for _, tc := range single {
		if got := embedder.PrepareSingle(tc.in); got != tc.want {
			t.Errorf("PrepareSingle(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
	batch := []string{"a\nb", "", "x"}
	for _, in := range batch {
		if got := embedder.PrepareBatchItem(in); got != in {
			t.Errorf("PrepareBatchItem(%q) = %q, want the text unchanged", in, got)
		}
	}
}

func TestEmbedBatchIndependentEndpointAuth(t *testing.T) {
	t.Parallel()
	srvA, recA := newEmbedServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeVectors(t, w, 1, 2, func(i, j int) float32 { return 0 })
	})
	// The decoy endpoint stays up solely to prove no request reaches it.
	_, recB := newEmbedServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeVectors(t, w, 1, 2, func(i, j int) float32 { return 0 })
	})
	doCalls := 0
	injected := &http.Client{Transport: transportFunc(func(r *http.Request) (*http.Response, error) {
		doCalls++
		return http.DefaultTransport.RoundTrip(r)
	})}
	emb, err := embedder.New(embedder.Config{
		BaseURL:    srvA.URL,
		APIKey:     "secret-key",
		Model:      "m",
		Dimension:  2,
		HTTPClient: injected,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := emb.EmbedBatch(t.Context(), []string{"x"}); err != nil {
		t.Fatal(err)
	}
	if recA.count() != 1 || recB.count() != 0 {
		t.Errorf("requests must go to the configured endpoint only: A got %d, B got %d", recA.count(), recB.count())
	}
	if got := recA.only(t).authorization; got != "Bearer secret-key" {
		t.Errorf("authorization = %q, want %q", got, "Bearer secret-key")
	}
	if doCalls != 1 {
		t.Errorf("injected HTTP client round trips = %d, want 1", doCalls)
	}

	t.Run("empty API key sends no auth header", func(t *testing.T) {
		t.Parallel()
		srv, rec := newEmbedServer(t, func(w http.ResponseWriter, _ *http.Request) {
			writeVectors(t, w, 1, 2, func(i, j int) float32 { return 0 })
		})
		emb, err := embedder.New(embedder.Config{BaseURL: srv.URL, Model: "m", Dimension: 2})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := emb.EmbedBatch(t.Context(), []string{"x"}); err != nil {
			t.Fatal(err)
		}
		if got := rec.only(t).authorization; got != "" {
			t.Errorf("no auth header expected with an empty API key, got %q", got)
		}
	})
}

func TestEmbedBatchEmptyBatchSkipsHTTP(t *testing.T) {
	t.Parallel()
	srv, rec := newEmbedServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeVectors(t, w, 0, 2, func(i, j int) float32 { return 0 })
	})
	emb, err := embedder.New(embedder.Config{BaseURL: srv.URL, Model: "m", Dimension: 2})
	if err != nil {
		t.Fatal(err)
	}
	vecs, err := emb.EmbedBatch(t.Context(), nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(vecs) != 0 {
		t.Errorf("want an empty result, got %d vectors", len(vecs))
	}
	if rec.count() != 0 {
		t.Errorf("an empty batch must not reach the endpoint, got %d requests", rec.count())
	}
}

func TestEmbedBatchContextCancelled(t *testing.T) {
	t.Run("canceled before the call", func(t *testing.T) {
		t.Parallel()
		srv, rec := newEmbedServer(t, func(w http.ResponseWriter, _ *http.Request) {
			writeVectors(t, w, 1, 2, func(i, j int) float32 { return 0 })
		})
		emb, err := embedder.New(embedder.Config{BaseURL: srv.URL, Model: "m", Dimension: 2})
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		_, err = emb.EmbedBatch(ctx, []string{"x"})
		if err == nil {
			t.Fatal("want a cancellation error")
		}
		_ = wantKind(t, err, grapherr.KindCancelled)
		if !errors.Is(err, context.Canceled) {
			t.Errorf("the error must preserve ctx.Err(), got %v", err)
		}
		if rec.count() != 0 {
			t.Errorf("a pre-canceled context must not reach the endpoint, got %d requests", rec.count())
		}
	})
	t.Run("canceled mid-request", func(t *testing.T) {
		t.Parallel()
		srv, rec := newEmbedServer(t, func(w http.ResponseWriter, r *http.Request) {
			<-r.Context().Done()
			writeVectors(t, w, 1, 2, func(i, j int) float32 { return 0 })
		})
		emb, err := embedder.New(embedder.Config{BaseURL: srv.URL, Model: "m", Dimension: 2})
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		errCh := make(chan error, 1)
		go func() {
			_, err := emb.EmbedBatch(ctx, []string{"x"})
			errCh <- err
		}()
		deadline := time.Now().Add(5 * time.Second)
		for rec.count() == 0 && time.Now().Before(deadline) {
			time.Sleep(time.Millisecond)
		}
		if rec.count() == 0 {
			t.Fatal("the test server never received the request")
		}
		cancel()
		select {
		case err := <-errCh:
			if err == nil {
				t.Fatal("want a cancellation error")
			}
			_ = wantKind(t, err, grapherr.KindCancelled)
			if !errors.Is(err, context.Canceled) {
				t.Errorf("the error must preserve ctx.Err(), got %v", err)
			}
		case <-time.After(5 * time.Second):
			t.Fatal("EmbedBatch did not return after cancellation")
		}
	})
}

func TestEmbedBatchNon2xxKindSplit(t *testing.T) {
	t.Parallel()
	cases := []struct {
		status int
		want   grapherr.Kind
	}{
		{http.StatusBadRequest, grapherr.KindQuery},
		{http.StatusUnauthorized, grapherr.KindQuery},
		{http.StatusInternalServerError, grapherr.KindTransport},
		{http.StatusBadGateway, grapherr.KindTransport},
		{http.StatusServiceUnavailable, grapherr.KindTransport},
	}
	for _, tc := range cases {
		t.Run(fmt.Sprintf("HTTP %d", tc.status), func(t *testing.T) {
			t.Parallel()
			srv, _ := newEmbedServer(t, func(w http.ResponseWriter, _ *http.Request) {
				http.Error(w, fmt.Sprintf("boom %d", tc.status), tc.status)
			})
			emb, err := embedder.New(embedder.Config{BaseURL: srv.URL, Model: "m", Dimension: 2})
			if err != nil {
				t.Fatal(err)
			}
			vecs, err := emb.EmbedBatch(t.Context(), []string{"x"})
			if err == nil {
				t.Fatalf("want an error for HTTP %d, got %v", tc.status, vecs)
			}
			_ = wantKind(t, err, tc.want)
			if !strings.Contains(err.Error(), strconv.Itoa(tc.status)) {
				t.Errorf("message %q must name the HTTP status %d", err.Error(), tc.status)
			}
		})
	}
}

func TestEmbedBatchRejectsNonFiniteResponseVectors(t *testing.T) {
	t.Parallel()
	bodies := []struct {
		name string
		body string
	}{
		{"bare NaN literal", `{"data":[{"embedding":[NaN,1.0]}]}`},
		{"bare Infinity literal", `{"data":[{"embedding":[Infinity,1.0]}]}`},
		{"float32 overflow", `{"data":[{"embedding":[1e50,1.0]}]}`},
	}
	for _, tc := range bodies {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			srv, _ := newEmbedServer(t, func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, tc.body)
			})
			emb, err := embedder.New(embedder.Config{BaseURL: srv.URL, Model: "m", Dimension: 2})
			if err != nil {
				t.Fatal(err)
			}
			vecs, err := emb.EmbedBatch(t.Context(), []string{"x"})
			if err == nil {
				t.Fatalf("a non-finite embedding must be rejected, got %v", vecs)
			}
			_ = wantKind(t, err, grapherr.KindValidation)
		})
	}
}

func TestEmbedBatchRejectsShortReturnedVectors(t *testing.T) {
	t.Parallel()
	srv, _ := newEmbedServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeVectors(t, w, 2, 512, func(i, j int) float32 { return 0 })
	})
	emb, err := embedder.New(embedder.Config{BaseURL: srv.URL, Model: "m", Dimension: 1024})
	if err != nil {
		t.Fatal(err)
	}
	_, err = emb.EmbedBatch(t.Context(), []string{"a", "b"})
	if err == nil {
		t.Fatal("a short returned vector must be rejected")
	}
	_ = wantKind(t, err, grapherr.KindValidation)
	for _, want := range []string{"512", "1024"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("message %q must name %q", err.Error(), want)
		}
	}
}

func TestEmbedBatchEmptyStringsPassThroughPositionally(t *testing.T) {
	t.Parallel()
	srv, rec := newEmbedServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeVectors(t, w, 2, 2, func(i, j int) float32 { return float32(i + 100) })
	})
	emb, err := embedder.New(embedder.Config{BaseURL: srv.URL, Model: "m", Dimension: 2})
	if err != nil {
		t.Fatal(err)
	}
	vecs, err := emb.EmbedBatch(t.Context(), []string{"", "x"})
	if err != nil {
		t.Fatal(err)
	}
	input, ok := requestBody(t, rec.only(t))["input"].([]any)
	if !ok || len(input) != 2 || input[0] != "" {
		t.Fatalf("empty-string input must be sent as supplied and kept first, got %v", input)
	}
	if vecs[0][0] != 100 || vecs[0][1] != 100 {
		t.Errorf("vector 0 = %v, want the endpoint answer for input 0", vecs[0])
	}
	if vecs[1][0] != 101 || vecs[1][1] != 101 {
		t.Errorf("vector 1 = %v, want the endpoint answer for input 1", vecs[1])
	}
}

func TestNewRejectsInvalidConfig(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name    string
		cfg     embedder.Config
		wantSub string
	}{
		{"empty base URL", embedder.Config{Model: "m"}, "BaseURL"},
		{"relative base URL", embedder.Config{BaseURL: "api.example.com/v1", Model: "m"}, "absolute URL"},
		{"unparseable base URL", embedder.Config{BaseURL: "http://exa mple.com", Model: "m"}, "absolute URL"},
		{"empty model", embedder.Config{BaseURL: "https://api.example.com/v1"}, "Model"},
		{"negative dimension", embedder.Config{BaseURL: "https://api.example.com/v1", Model: "m", Dimension: -1}, "negative"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			emb, err := embedder.New(tc.cfg)
			if err == nil {
				t.Fatalf("config must be rejected, got %T", emb)
			}
			_ = wantKind(t, err, grapherr.KindValidation)
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Errorf("message %q must contain %q", err.Error(), tc.wantSub)
			}
		})
	}
}

func TestNewDefaultsDimensionAndClient(t *testing.T) {
	t.Parallel()
	srv, _ := newEmbedServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeVectors(t, w, 1, 1200, func(i, j int) float32 { return float32(j) })
	})
	emb, err := embedder.New(embedder.Config{BaseURL: srv.URL, Model: "m"})
	if err != nil {
		t.Fatal(err)
	}
	vecs, err := emb.EmbedBatch(t.Context(), []string{"x"})
	if err != nil {
		t.Fatal(err)
	}
	if len(vecs[0]) != embedder.DefaultDimension {
		t.Errorf("Dimension 0 must default to %d, got %d floats", embedder.DefaultDimension, len(vecs[0]))
	}
}
