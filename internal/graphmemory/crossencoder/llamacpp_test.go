package crossencoder

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// loadLlamaFixture reads a frozen fixture derived verbatim from the live
// llama.cpp captures (the protocol authority for this variant).
func loadLlamaFixture(t *testing.T, name string) []byte {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatalf("reading frozen llama.cpp fixture %s failed: %v", name, err)
	}
	return raw
}

func mustLlamaCE(t *testing.T, baseURL string) CrossEncoder {
	t.Helper()
	ce, err := New(Config{BaseURL: baseURL, Model: "bge-reranker-v2-m3-q8_0", Protocol: ProtocolLlamaCpp, Timeout: 10 * time.Second})
	if err != nil {
		t.Fatal(err)
	}
	return ce
}

// wantScore pins one sigmoid-mapped score against the independent
// positive-argument form 1/(1+exp(-x)), so the assertion does not mirror
// the client's negative-branch computation.
func wantScore(t *testing.T, got, logit float64) {
	t.Helper()
	want := 1 / (1 + math.Exp(-logit))
	if math.Abs(got-want) > 1e-12 {
		t.Errorf("score for logit %v = %v, want sigmoid %v", logit, got, want)
	}
}

// The frozen fixture pair derived from the live ru_feeding_query capture
// is the protocol authority: the request must equal the frozen request
// semantically, and the frozen raw-logit response must produce the
// sigmoid-normalized ranking in descending order.
func TestLlamaCppFrozenFixturePair(t *testing.T) {
	t.Parallel()
	var frozenReq llamacppRequest
	if err := json.Unmarshal(loadLlamaFixture(t, "llamacpp-rerank-request.json"), &frozenReq); err != nil {
		t.Fatal(err)
	}
	frozenResp := loadLlamaFixture(t, "llamacpp-rerank-response.json")

	var captured map[string]any
	srv, _ := newRerankServer(t, func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("reading request body failed: %v", err)
		}
		if err := json.Unmarshal(raw, &captured); err != nil {
			t.Errorf("request body is not JSON: %v", err)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(frozenResp)
	})
	got, err := mustLlamaCE(t, srv.URL).Rerank(t.Context(), frozenReq.Query, frozenReq.Documents)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("ranking = %v, want two entries", got)
	}
	if got[0].Index != 0 || got[1].Index != 1 {
		t.Fatalf("ranking order = %v, want index 0 above index 1", got)
	}
	wantScore(t, got[0].Score, -5.325409889221191)
	wantScore(t, got[1].Score, -5.7206878662109375)

	var want map[string]any
	if err := json.Unmarshal(loadLlamaFixture(t, "llamacpp-rerank-request.json"), &want); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(captured, want) {
		t.Errorf("request body = %v, want the frozen fixture body %v", captured, want)
	}
}

// The long-document capture proves ~1100-char documents round-trip
// without truncation and that a strong topical match scores positive
// before normalization.
func TestLlamaCppLongDocumentFixture(t *testing.T) {
	t.Parallel()
	var frozenReq llamacppRequest
	if err := json.Unmarshal(loadLlamaFixture(t, "llamacpp-longdoc-request.json"), &frozenReq); err != nil {
		t.Fatal(err)
	}
	frozenResp := loadLlamaFixture(t, "llamacpp-longdoc-response.json")
	srv, _ := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(frozenResp)
	})
	got, err := mustLlamaCE(t, srv.URL).Rerank(t.Context(), frozenReq.Query, frozenReq.Documents)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0].Index != 0 {
		t.Fatalf("ranking = %v, want the long document first", got)
	}
	wantScore(t, got[0].Score, 2.9301111698150635)
	wantScore(t, got[1].Score, -11.029936790466309)
	if got[0].Score <= 0.9 || got[0].Score >= 1 {
		t.Errorf("strong-match score = %v, want a high probability below one", got[0].Score)
	}
}

func TestLlamaCppSigmoidMapping(t *testing.T) {
	t.Parallel()
	cases := []struct {
		logit float64
		want  float64
		delta float64
	}{
		{logit: 0, want: 0.5, delta: 1e-12},
		{logit: 2.93, want: 0.949310, delta: 1e-5},
		{logit: -11.03, want: 1.6207e-5, delta: 1e-8},
		{logit: -6.9, want: 0.001, delta: 1e-5},
	}
	for _, tc := range cases {
		t.Run(fmt.Sprintf("logit_%v", tc.logit), func(t *testing.T) {
			t.Parallel()
			got := sigmoid(tc.logit)
			if math.Abs(got-tc.want) > tc.delta {
				t.Errorf("sigmoid(%v) = %v, want %v (delta %v)", tc.logit, got, tc.want, tc.delta)
			}
		})
	}

	t.Run("extreme logits stay finite and ordered", func(t *testing.T) {
		t.Parallel()
		logits := []float64{40, 2.93, -11.03, -40}
		var previous float64 = 2
		for _, logit := range logits {
			got := sigmoid(logit)
			if math.IsNaN(got) || math.IsInf(got, 0) {
				t.Fatalf("sigmoid(%v) = %v, want a finite value", logit, got)
			}
			if got < 0 || got > 1 {
				t.Fatalf("sigmoid(%v) = %v, want a probability in [0,1]", logit, got)
			}
			if got > previous {
				t.Fatalf("sigmoid(%v) = %v breaks descending order after %v", logit, got, previous)
			}
			previous = got
		}
		if sigmoid(-40) <= 0 {
			t.Error("sigmoid(-40) must stay strictly above zero")
		}
	})
}

func TestLlamaCppRequestShapeExactFields(t *testing.T) {
	t.Parallel()
	var body map[string]any
	srv, _ := newRerankServer(t, captureAndRespondLlama(t, &body, 3))
	ce := mustLlamaCE(t, srv.URL)
	if _, err := ce.Rerank(t.Context(), "annual revenue by region", []string{"EMEA revenue grew", "cafeteria reopened", "APAC revenue declined"}); err != nil {
		t.Fatal(err)
	}
	keys := map[string]bool{}
	for k := range body {
		keys[k] = true
	}
	for _, k := range []string{"model", "query", "documents"} {
		if !keys[k] {
			t.Errorf("missing field %q", k)
		}
	}
	if len(keys) != 3 {
		t.Errorf("unexpected extra fields: %v", keys)
	}
	if body["model"] != "bge-reranker-v2-m3-q8_0" {
		t.Errorf("model = %v, want the configured model id", body["model"])
	}
	if body["query"] != "annual revenue by region" {
		t.Errorf("query = %v, want the caller query verbatim", body["query"])
	}
	documents, ok := body["documents"].([]any)
	if !ok || len(documents) != 3 || documents[1] != "cafeteria reopened" {
		t.Errorf("documents = %v, want the caller passages verbatim", body["documents"])
	}
}

// captureAndRespondLlama records the request body and answers with a
// full-coverage llama.cpp results array of distinct raw logits.
func captureAndRespondLlama(t *testing.T, body *map[string]any, n int) func(w http.ResponseWriter, r *http.Request) {
	t.Helper()
	return func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("reading request body failed: %v", err)
			return
		}
		if err := json.Unmarshal(raw, body); err != nil {
			t.Errorf("request body is not JSON: %v (%q)", err, raw)
		}
		results := make([]map[string]any, n)
		for i := range n {
			results[i] = map[string]any{"index": n - 1 - i, "relevance_score": float64(i) - 5}
		}
		w.Header().Set("Content-Type", "application/json")
		if err := json.NewEncoder(w).Encode(map[string]any{"results": results}); err != nil {
			t.Errorf("encoding results failed: %v", err)
		}
	}
}

func TestLlamaCppMethodPathAndAuthHeaders(t *testing.T) {
	t.Parallel()
	srv, rec := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeLlamaResults(t, w, []llamacppResponseEntry{{Index: new(0), RelevanceScore: new(0.5)}})
	})
	ce, err := New(Config{BaseURL: srv.URL, APIKey: "secret-key", Model: "m", Protocol: ProtocolLlamaCpp, Timeout: 10 * time.Second})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ce.Rerank(t.Context(), "q", []string{"a"}); err != nil {
		t.Fatal(err)
	}
	req := rec.only(t)
	if req.method != http.MethodPost {
		t.Errorf("method = %q, want POST", req.method)
	}
	if req.path != "/rerank" {
		t.Errorf("path = %q, want /rerank", req.path)
	}
	if req.authorization != "Bearer secret-key" {
		t.Errorf("authorization = %q, want the configured API key as a bearer token", req.authorization)
	}
	if req.contentType != "application/json" {
		t.Errorf("content type = %q, want application/json", req.contentType)
	}

	// Without a configured key no auth header is sent; a trailing slash
	// still targets /rerank exactly once.
	srv2, rec2 := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeLlamaResults(t, w, []llamacppResponseEntry{{Index: new(0), RelevanceScore: new(0.5)}})
	})
	ce2, err := New(Config{BaseURL: fmt.Sprintf("%s/", srv2.URL), Model: "m", Protocol: ProtocolLlamaCpp, Timeout: 10 * time.Second})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ce2.Rerank(t.Context(), "q", []string{"a"}); err != nil {
		t.Fatal(err)
	}
	req2 := rec2.only(t)
	if req2.authorization != "" {
		t.Errorf("authorization = %q, want none without a configured API key", req2.authorization)
	}
	if req2.path != "/rerank" {
		t.Errorf("path = %q, want /rerank exactly once", req2.path)
	}
}

func writeLlamaResults(t *testing.T, w http.ResponseWriter, entries []llamacppResponseEntry) {
	t.Helper()
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(llamacppResponse{Results: entries}); err != nil {
		t.Errorf("encoding results failed: %v", err)
	}
}

func TestLlamaCppCoverageValidation(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name    string
		body    string
		message string
	}{
		{
			name:    "duplicate index",
			body:    `{"results": [{"index": 0, "relevance_score": 0.1}, {"index": 0, "relevance_score": 0.2}]}`,
			message: "scored twice",
		},
		{
			name:    "index outside the input range",
			body:    `{"results": [{"index": 0, "relevance_score": 0.1}, {"index": 5, "relevance_score": 0.2}]}`,
			message: "outside the input range",
		},
		{
			name:    "passage never scored",
			body:    `{"results": [{"index": 0, "relevance_score": 0.1}]}`,
			message: "has no score in the response",
		},
		{
			name:    "omitted index",
			body:    `{"results": [{"relevance_score": 0.5}, {"index": 1, "relevance_score": 0.4}]}`,
			message: "omits the index field",
		},
		{
			name:    "omitted relevance score",
			body:    `{"results": [{"index": 0}, {"index": 1, "relevance_score": 0.4}]}`,
			message: "omits the score field",
		},
		{
			name:    "missing results array",
			body:    `{"model": "m", "object": "list"}`,
			message: "has no score in the response",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			srv, _ := newRerankServer(t, respondBody(tc.body))
			ce := mustLlamaCE(t, srv.URL)
			_, err := ce.Rerank(t.Context(), "q", []string{"a", "b"})
			ge := wantKind(t, err, grapherr.KindValidation)
			if !strings.Contains(ge.Error(), tc.message) {
				t.Errorf("error %q does not explain the failure", ge.Error())
			}
		})
	}
}

func TestLlamaCppIndexMappingAndSort(t *testing.T) {
	t.Parallel()
	// Scrambled endpoint order with one tie: entries map by index, the
	// ranking sorts descending on the normalized score, ties keep input
	// passage order.
	entries := []llamacppResponseEntry{
		{Index: new(2), RelevanceScore: new(-1.0)},
		{Index: new(0), RelevanceScore: new(2.0)},
		{Index: new(1), RelevanceScore: new(2.0)},
	}
	srv, _ := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeLlamaResults(t, w, entries)
	})
	got, err := mustLlamaCE(t, srv.URL).Rerank(t.Context(), "q", []string{"a", "b", "c"})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 3 || got[0].Index != 0 || got[1].Index != 1 || got[2].Index != 2 {
		t.Fatalf("ranking = %v, want indexes 0,1,2 with the tie in input order", got)
	}
	wantScore(t, got[0].Score, 2)
	wantScore(t, got[2].Score, -1)
	if !slices.IsSortedFunc(got, func(a, b ScoredIndex) int {
		switch {
		case a.Score > b.Score:
			return -1
		case a.Score < b.Score:
			return 1
		default:
			return 0
		}
	}) {
		t.Errorf("ranking = %v, want descending scores", got)
	}
}

func TestLlamaCppNon2xxFails(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		code int
		kind grapherr.Kind
	}{
		{name: "internal server error", code: http.StatusInternalServerError, kind: grapherr.KindTransport},
		{name: "service unavailable", code: http.StatusServiceUnavailable, kind: grapherr.KindTransport},
		{name: "bad request", code: http.StatusBadRequest, kind: grapherr.KindQuery},
		{name: "unprocessable entity", code: http.StatusUnprocessableEntity, kind: grapherr.KindQuery},
		{name: "unauthorized", code: http.StatusUnauthorized, kind: grapherr.KindQuery},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			srv, _ := newRerankServer(t, respondStatus(tc.code, `{"error": "boom"}`))
			ce := mustLlamaCE(t, srv.URL)
			_, err := ce.Rerank(t.Context(), "q", []string{"a", "b"})
			ge := wantKind(t, err, tc.kind)
			if ge.Cause == nil {
				t.Error("the status failure cause must be preserved")
			}
			if !strings.Contains(ge.Error(), fmt.Sprintf("HTTP %d", tc.code)) {
				t.Errorf("error %q does not name the status", ge.Error())
			}
		})
	}
}

func TestLlamaCppMalformedResponseFails(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		body string
	}{
		{name: "not json", body: `rerank later`},
		{name: "json array instead of object", body: `[{"index": 0, "relevance_score": 0.5}]`},
		{name: "truncated json", body: `{"results": [{"index": 0, "relevance_score": 0.5`},
		{name: "empty body", body: ``},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			srv, _ := newRerankServer(t, respondBody(tc.body))
			ce := mustLlamaCE(t, srv.URL)
			_, err := ce.Rerank(t.Context(), "q", []string{"a", "b"})
			_ = wantKind(t, err, grapherr.KindValidation)
		})
	}
}

func TestLlamaCppEmptyInputNoHTTP(t *testing.T) {
	t.Parallel()
	srv, rec := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		t.Error("an empty passage list must not reach the endpoint")
		writeLlamaResults(t, w, nil)
	})
	ce := mustLlamaCE(t, srv.URL)
	got, err := ce.Rerank(t.Context(), "q", nil)
	if err != nil {
		t.Fatal(err)
	}
	if got == nil || len(got) != 0 {
		t.Errorf("result = %v, want an empty non-nil ranking", got)
	}
	if rec.count() != 0 {
		t.Errorf("%d requests were sent; want none", rec.count())
	}
}

func TestLlamaCppTimeoutFails(t *testing.T) {
	t.Parallel()
	srv, _ := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		time.Sleep(300 * time.Millisecond)
		writeLlamaResults(t, w, []llamacppResponseEntry{{Index: new(0), RelevanceScore: new(0.5)}})
	})
	ce, err := New(Config{BaseURL: srv.URL, Model: "m", Protocol: ProtocolLlamaCpp, Timeout: 50 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	_, err = ce.Rerank(t.Context(), "q", []string{"a"})
	ge := wantKind(t, err, grapherr.KindTransport)
	if ge.Cause == nil {
		t.Error("the timeout cause must be preserved")
	}
}

func TestLlamaCppContextCancelledBeforeSend(t *testing.T) {
	t.Parallel()
	srv, rec := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		t.Error("a canceled context must not reach the endpoint")
		writeLlamaResults(t, w, nil)
	})
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	_, err := mustLlamaCE(t, srv.URL).Rerank(ctx, "q", []string{"a"})
	_ = wantKind(t, err, grapherr.KindCancelled)
	if rec.count() != 0 {
		t.Errorf("%d requests were sent; want none", rec.count())
	}
}

func TestNewProtocolSelection(t *testing.T) {
	t.Parallel()
	base := Config{BaseURL: "http://reranker.local:8181", Model: "m", Timeout: time.Second}

	t.Run("zero value means tei", func(t *testing.T) {
		t.Parallel()
		ce, err := New(base)
		if err != nil {
			t.Fatal(err)
		}
		if _, ok := ce.(*teiClient); !ok {
			t.Errorf("client type %T, want the TEI client for the zero-value protocol", ce)
		}
	})
	t.Run("explicit tei", func(t *testing.T) {
		t.Parallel()
		cfg := base
		cfg.Protocol = ProtocolTEI
		ce, err := New(cfg)
		if err != nil {
			t.Fatal(err)
		}
		if _, ok := ce.(*teiClient); !ok {
			t.Errorf("client type %T, want the TEI client", ce)
		}
	})
	t.Run("llamacpp", func(t *testing.T) {
		t.Parallel()
		cfg := base
		cfg.Protocol = ProtocolLlamaCpp
		ce, err := New(cfg)
		if err != nil {
			t.Fatal(err)
		}
		if _, ok := ce.(*llamacppClient); !ok {
			t.Errorf("client type %T, want the llama.cpp client", ce)
		}
	})
	t.Run("unknown protocol rejected", func(t *testing.T) {
		t.Parallel()
		cfg := base
		cfg.Protocol = "openai"
		_, err := New(cfg)
		ge := wantKind(t, err, grapherr.KindValidation)
		if !strings.Contains(ge.Error(), "openai") {
			t.Errorf("error %q does not name the rejected protocol", ge.Error())
		}
	})
	t.Run("llamacpp requires a model", func(t *testing.T) {
		t.Parallel()
		cfg := base
		cfg.Protocol = ProtocolLlamaCpp
		cfg.Model = ""
		_, err := New(cfg)
		_ = wantKind(t, err, grapherr.KindValidation)
	})
}
