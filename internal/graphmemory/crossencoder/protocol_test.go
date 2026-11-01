package crossencoder

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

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

// newRerankServer spins up a fake rerank endpoint that records every
// inbound request and delegates the response to respond.
func newRerankServer(t *testing.T, respond func(w http.ResponseWriter, r *http.Request)) (*httptest.Server, *recorder) {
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
		// Re-arm the body so the respond delegate can read it too.
		r.Body = io.NopCloser(bytes.NewReader(body))
		respond(w, r)
	}))
	t.Cleanup(srv.Close)
	return srv, rec
}

// captureAndRespond records the request body into body and answers with
// the given entries.
func captureAndRespond(t *testing.T, body *map[string]any, entries []teiResponseEntry) func(w http.ResponseWriter, r *http.Request) {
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
		writeEntries(t, w, entries)
	}
}

// respondBody answers with a raw prebuilt body, for responses that must
// omit fields the typed entry struct cannot omit.
func respondBody(raw string) func(w http.ResponseWriter, r *http.Request) {
	return func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, raw)
	}
}

func writeEntries(t *testing.T, w http.ResponseWriter, entries []teiResponseEntry) {
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(entries); err != nil {
		t.Errorf("encoding entries failed: %v", err)
	}
}

// fullCoverage covers n passages with distinct scores, in reverse input
// order so passing requires mapping by index, not by position.
func fullCoverage(n int) []teiResponseEntry {
	entries := make([]teiResponseEntry, n)
	for i := range n {
		entries[i] = teiResponseEntry{Index: new(n - 1 - i), Score: new(float64(i) + 0.5)}
	}
	slices.Reverse(entries)
	return entries
}

func mustCE(t *testing.T, baseURL string) CrossEncoder {
	t.Helper()
	ce, err := New(Config{BaseURL: baseURL, Timeout: 10 * time.Second})
	if err != nil {
		t.Fatal(err)
	}
	return ce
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

func wantRanking(t *testing.T, got []ScoredIndex, want []ScoredIndex) {
	t.Helper()
	if !slices.Equal(got, want) {
		t.Fatalf("ranking = %v, want %v", got, want)
	}
}

func loadFixture(t *testing.T, name string) []byte {
	t.Helper()
	path := filepath.Join("..", "..", "..", "features", "graph-pkg", "contracts", "fixtures", name)
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("reading frozen fixture %s failed: %v", name, err)
	}
	return raw
}

func TestRerankRequestShapeExactFields(t *testing.T) {
	t.Parallel()
	var body map[string]any
	srv, _ := newRerankServer(t, captureAndRespond(t, &body, fullCoverage(3)))
	ce := mustCE(t, srv.URL)
	if _, err := ce.Rerank(t.Context(), "annual revenue by region", []string{"EMEA revenue grew", "cafeteria reopened", "APAC revenue declined"}); err != nil {
		t.Fatal(err)
	}
	keys := map[string]bool{}
	for k := range body {
		keys[k] = true
	}
	for _, k := range []string{"query", "texts", "raw_scores", "return_text", "truncate"} {
		if !keys[k] {
			t.Errorf("missing field %q", k)
		}
	}
	if len(keys) != 5 {
		t.Errorf("unexpected extra fields: %v", keys)
	}
	if body["raw_scores"] != false || body["return_text"] != false || body["truncate"] != false {
		t.Error("boolean flags must all be false")
	}
	// Only the query and the candidate passage strings are sent; no
	// identifiers or metadata ride along.
	if body["query"] != "annual revenue by region" {
		t.Errorf("query = %v, want the caller query verbatim", body["query"])
	}
	texts, ok := body["texts"].([]any)
	if !ok || len(texts) != 3 || texts[1] != "cafeteria reopened" {
		t.Errorf("texts = %v, want the caller passages verbatim", body["texts"])
	}
}

func TestRerankNoTopNField(t *testing.T) {
	t.Parallel()
	var body map[string]any
	srv, _ := newRerankServer(t, captureAndRespond(t, &body, fullCoverage(2)))
	ce := mustCE(t, srv.URL)
	if _, err := ce.Rerank(t.Context(), "q", []string{"a", "b"}); err != nil {
		t.Fatal(err)
	}
	if _, ok := body["top_n"]; ok {
		t.Error("top_n must never be sent: the adapter ranks every passage")
	}
	if _, ok := body["topn"]; ok {
		t.Error("topn must never be sent: the adapter ranks every passage")
	}
}

func TestRerankMethodPathAndAuthHeaders(t *testing.T) {
	t.Parallel()
	srv, rec := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeEntries(t, w, fullCoverage(1))
	})
	ce, err := New(Config{BaseURL: srv.URL, APIKey: "secret-key", Timeout: 10 * time.Second})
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

	// Without a configured key no auth header is sent.
	srv2, rec2 := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeEntries(t, w, fullCoverage(1))
	})
	ce2 := mustCE(t, srv2.URL)
	if _, err := ce2.Rerank(t.Context(), "q", []string{"a"}); err != nil {
		t.Fatal(err)
	}
	if auth := rec2.only(t).authorization; auth != "" {
		t.Errorf("authorization = %q, want none without a configured API key", auth)
	}
}

func TestRerankResponseIndexMapping(t *testing.T) {
	t.Parallel()
	// Endpoint order is scrambled and unrelated to score order: entries
	// map back to passages by their index field, not their position.
	entries := []teiResponseEntry{
		{Index: new(2), Score: new(0.1)},
		{Index: new(0), Score: new(0.9)},
		{Index: new(1), Score: new(0.5)},
	}
	srv, _ := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeEntries(t, w, entries)
	})
	ce := mustCE(t, srv.URL)
	got, err := ce.Rerank(t.Context(), "q", []string{"a", "b", "c"})
	if err != nil {
		t.Fatal(err)
	}
	wantRanking(t, got, []ScoredIndex{{0, 0.9}, {1, 0.5}, {2, 0.1}})
}

func TestRerankCoverageCompleteUniqueInRange(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name    string
		entries []teiResponseEntry
		n       int
		message string
	}{
		{
			name:    "duplicate index",
			entries: []teiResponseEntry{{Index: new(0), Score: new(0.1)}, {Index: new(0), Score: new(0.2)}, {Index: new(1), Score: new(0.3)}, {Index: new(2), Score: new(0.4)}},
			n:       3,
			message: "scored twice",
		},
		{
			name:    "negative index",
			entries: []teiResponseEntry{{Index: new(-1), Score: new(0.1)}, {Index: new(1), Score: new(0.2)}, {Index: new(2), Score: new(0.3)}},
			n:       3,
			message: "outside the input range",
		},
		{
			name:    "index past the last passage",
			entries: []teiResponseEntry{{Index: new(0), Score: new(0.1)}, {Index: new(1), Score: new(0.2)}, {Index: new(3), Score: new(0.3)}},
			n:       3,
			message: "outside the input range",
		},
		{
			name:    "passage never scored",
			entries: []teiResponseEntry{{Index: new(0), Score: new(0.1)}, {Index: new(1), Score: new(0.2)}},
			n:       3,
			message: "has no score in the response",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			entries := tc.entries
			srv, _ := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
				writeEntries(t, w, entries)
			})
			ce := mustCE(t, srv.URL)
			texts := make([]string, tc.n)
			for i := range texts {
				texts[i] = fmt.Sprintf("passage %d", i)
			}
			_, err := ce.Rerank(t.Context(), "q", texts)
			ge := wantKind(t, err, grapherr.KindValidation)
			if !strings.Contains(ge.Error(), tc.message) {
				t.Errorf("error %q does not explain the failure", ge.Error())
			}
		})
	}

	// Every coverage failure mode carries its own wording so a caller
	// can tell them apart without parsing positions.
	messages := map[string]string{}
	add := func(name string, entries []teiResponseEntry, n int) {
		t.Helper()
		_, err := mapCoverage(entries, n)
		if err == nil {
			t.Fatalf("%s: expected a failure", name)
		}
		messages[name] = err.Error()
		if !strings.Contains(messages[name], "graphmemory") {
			t.Errorf("%s: error %q is not self-contained", name, messages[name])
		}
	}
	add("duplicate", []teiResponseEntry{{Index: new(0), Score: new(0.1)}, {Index: new(0), Score: new(0.2)}}, 2)
	add("out-of-range", []teiResponseEntry{{Index: new(5), Score: new(0.1)}}, 2)
	add("uncovered", []teiResponseEntry{{Index: new(0), Score: new(0.1)}}, 2)
	add("omitted score", []teiResponseEntry{{Index: new(0)}}, 2)
	names := slices.Collect(maps.Keys(messages))
	slices.Sort(names)
	for i := range names {
		for j := i + 1; j < len(names); j++ {
			if messages[names[i]] == messages[names[j]] {
				t.Errorf("failure modes %q and %q share one message: %q", names[i], names[j], messages[names[i]])
			}
		}
	}
}

func TestRerankMissingIndexOrScoreFails(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name    string
		body    string
		message string
	}{
		{
			name:    "omitted index",
			body:    `[{"score": 0.5}, {"index": 1, "score": 0.4}]`,
			message: "omits the index field",
		},
		{
			name:    "omitted score",
			body:    `[{"index": 0}, {"index": 1, "score": 0.4}]`,
			message: "omits the score field",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			srv, _ := newRerankServer(t, respondBody(tc.body))
			ce := mustCE(t, srv.URL)
			_, err := ce.Rerank(t.Context(), "q", []string{"a", "b"})
			ge := wantKind(t, err, grapherr.KindValidation)
			if !strings.Contains(ge.Error(), tc.message) {
				t.Errorf("error %q does not explain the omission", ge.Error())
			}
		})
	}
}

// The wire format cannot carry NaN or infinity (JSON has no such
// literals and decoding rejects them), so the finite check is pinned by
// driving the coverage mapper directly.
func TestRerankFiniteScoresRequired(t *testing.T) {
	t.Parallel()
	for _, score := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		_, err := mapCoverage([]teiResponseEntry{{Index: new(0), Score: new(score)}, {Index: new(1), Score: new(0.5)}}, 2)
		ge := wantKind(t, err, grapherr.KindValidation)
		if !strings.Contains(ge.Error(), "non-finite") {
			t.Errorf("error %q does not name the non-finite score", ge.Error())
		}
	}
	if _, err := mapCoverage([]teiResponseEntry{{Index: new(0), Score: new(math.Copysign(0, -1))}}, 1); err != nil {
		t.Errorf("negative zero is finite and must pass: %v", err)
	}
}

func TestRerankSortDescendingStableTies(t *testing.T) {
	t.Parallel()
	// All scores equal: input order must survive the sort.
	entries := make([]teiResponseEntry, 4)
	for i := range entries {
		entries[i] = teiResponseEntry{Index: new(3 - i), Score: new(0.25)}
	}
	srv, _ := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeEntries(t, w, entries)
	})
	ce := mustCE(t, srv.URL)
	got, err := ce.Rerank(t.Context(), "q", []string{"a", "b", "c", "d"})
	if err != nil {
		t.Fatal(err)
	}
	wantRanking(t, got, []ScoredIndex{{0, 0.25}, {1, 0.25}, {2, 0.25}, {3, 0.25}})

	// Mixed scores with one tie: descending, tie keeps input order.
	mixed := []teiResponseEntry{
		{Index: new(0), Score: new(0.3)},
		{Index: new(1), Score: new(0.9)},
		{Index: new(2), Score: new(0.9)},
		{Index: new(3), Score: new(-1.0)},
	}
	srv2, _ := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeEntries(t, w, mixed)
	})
	got2, err := mustCE(t, srv2.URL).Rerank(t.Context(), "q", []string{"a", "b", "c", "d"})
	if err != nil {
		t.Fatal(err)
	}
	wantRanking(t, got2, []ScoredIndex{{1, 0.9}, {2, 0.9}, {0, 0.3}, {3, -1.0}})
}

func TestRerankEmptyInputNoHTTP(t *testing.T) {
	t.Parallel()
	srv, rec := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		t.Error("an empty passage list must not reach the endpoint")
		writeEntries(t, w, nil)
	})
	ce := mustCE(t, srv.URL)
	got, err := ce.Rerank(t.Context(), "q", nil)
	if err != nil {
		t.Fatal(err)
	}
	if got == nil {
		t.Error("result must be an empty ranking, not nil")
	}
	if len(got) != 0 {
		t.Errorf("result = %v, want empty", got)
	}
	if got, err := ce.Rerank(t.Context(), "q", []string{}); err != nil || len(got) != 0 {
		t.Errorf("explicit empty slice: got %v, err %v; want empty, nil", got, err)
	}
	if rec.count() != 0 {
		t.Errorf("%d requests were sent; want none", rec.count())
	}
}

// respondStatus answers with a fixed status code and body.
func respondStatus(code int, body string) func(w http.ResponseWriter, r *http.Request) {
	return func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(code)
		_, _ = io.WriteString(w, body)
	}
}

func TestRerankOverlongInputFails(t *testing.T) {
	t.Parallel()
	// truncate:false means the endpoint rejects overlong input instead
	// of silently cutting it; that rejection fails the whole operation.
	srv, rec := newRerankServer(t, respondStatus(http.StatusUnprocessableEntity, `{"error": "input is too long for the model context window and truncate is disabled"}`))
	ce := mustCE(t, srv.URL)
	_, err := ce.Rerank(t.Context(), "q", []string{"an overlong passage"})
	ge := wantKind(t, err, grapherr.KindQuery)
	if ge.Cause == nil {
		t.Error("the endpoint rejection cause must be preserved")
	}
	if !strings.Contains(ge.Error(), "422") {
		t.Errorf("error %q does not name the endpoint status", ge.Error())
	}
	var body map[string]any
	if err := json.Unmarshal([]byte(rec.only(t).body), &body); err != nil {
		t.Fatal(err)
	}
	if body["truncate"] != false {
		t.Error("truncate must stay false: overlong input fails, never truncates")
	}
}

func TestRerankTimeoutFails(t *testing.T) {
	t.Parallel()
	srv, _ := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		time.Sleep(300 * time.Millisecond)
		writeEntries(t, w, fullCoverage(1))
	})
	ce, err := New(Config{BaseURL: srv.URL, Timeout: 50 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	_, err = ce.Rerank(t.Context(), "q", []string{"a"})
	ge := wantKind(t, err, grapherr.KindTransport)
	if ge.Cause == nil {
		t.Error("the timeout cause must be preserved")
	}
}

func TestRerankNon2xxFails(t *testing.T) {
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
			ce := mustCE(t, srv.URL)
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

func TestRerankMalformedResponseFails(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		body string
	}{
		{name: "not json", body: `rerank later`},
		{name: "json object instead of array", body: `{"error": true}`},
		{name: "truncated json", body: `[{"index": 0, "score": 0.5`},
		{name: "empty body", body: ``},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			srv, _ := newRerankServer(t, respondBody(tc.body))
			ce := mustCE(t, srv.URL)
			_, err := ce.Rerank(t.Context(), "q", []string{"a", "b"})
			_ = wantKind(t, err, grapherr.KindValidation)
		})
	}
}

func TestRerankIgnoresOptionalText(t *testing.T) {
	t.Parallel()
	// The frozen response fixture carries text on two of three entries;
	// presence and absence must both be tolerated and change nothing.
	withText := new("EMEA revenue grew 12% year over year")
	entries := []teiResponseEntry{
		{Index: new(0), Score: new(0.98214), Text: withText},
		{Index: new(2), Score: new(0.00192), Text: new("APAC revenue declined 3% quarter over quarter")},
		{Index: new(1), Score: new(0.00192)},
	}
	srv, _ := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeEntries(t, w, entries)
	})
	got, err := mustCE(t, srv.URL).Rerank(t.Context(), "annual revenue by region", []string{"EMEA revenue grew 12% year over year", "The cafeteria reopened on Monday", "APAC revenue declined 3% quarter over quarter"})
	if err != nil {
		t.Fatal(err)
	}
	wantRanking(t, got, []ScoredIndex{{0, 0.98214}, {1, 0.00192}, {2, 0.00192}})
}

func TestRerankScoresUnchanged(t *testing.T) {
	t.Parallel()
	// Endpoint-scale scores pass through verbatim: negative values,
	// values above one and tiny fractions survive without normalization.
	entries := []teiResponseEntry{
		{Index: new(0), Score: new(-8.25)},
		{Index: new(1), Score: new(12.5)},
		{Index: new(2), Score: new(0.000012349)},
	}
	srv, _ := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeEntries(t, w, entries)
	})
	got, err := mustCE(t, srv.URL).Rerank(t.Context(), "q", []string{"a", "b", "c"})
	if err != nil {
		t.Fatal(err)
	}
	wantRanking(t, got, []ScoredIndex{{1, 12.5}, {2, 0.000012349}, {0, -8.25}})
}

// The frozen fixture pair is the protocol authority: the adapter's
// request must equal the frozen request semantically, and the frozen
// response - a tie listed out of input order, text present on two
// entries and absent on one - must produce the stable input-order
// ranking.
func TestRerankFrozenFixturePair(t *testing.T) {
	t.Parallel()
	var frozenReq teiRequest
	if err := json.Unmarshal(loadFixture(t, "rerank-request.json"), &frozenReq); err != nil {
		t.Fatal(err)
	}
	frozenResp := loadFixture(t, "rerank-response.json")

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
	got, err := mustCE(t, srv.URL).Rerank(t.Context(), frozenReq.Query, frozenReq.Texts)
	if err != nil {
		t.Fatal(err)
	}
	// The frozen response lists the tied entry for passage 2 before
	// passage 1; the tie must still resolve in input order.
	wantRanking(t, got, []ScoredIndex{{0, 0.98214}, {1, 0.00192}, {2, 0.00192}})

	var want map[string]any
	if err := json.Unmarshal(loadFixture(t, "rerank-request.json"), &want); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(captured, want) {
		t.Errorf("request body = %v, want the frozen fixture body %v", captured, want)
	}
}

func TestRerankSinglePassage(t *testing.T) {
	t.Parallel()
	srv, _ := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeEntries(t, w, []teiResponseEntry{{Index: new(0), Score: new(0.42)}})
	})
	got, err := mustCE(t, srv.URL).Rerank(t.Context(), "q", []string{"only passage"})
	if err != nil {
		t.Fatal(err)
	}
	wantRanking(t, got, []ScoredIndex{{0, 0.42}})
}

func TestRerankContextCancelledBeforeSend(t *testing.T) {
	t.Parallel()
	srv, rec := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		t.Error("a canceled context must not reach the endpoint")
		writeEntries(t, w, nil)
	})
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	_, err := mustCE(t, srv.URL).Rerank(ctx, "q", []string{"a"})
	ge := wantKind(t, err, grapherr.KindCancelled)
	if !errors.Is(ge.Cause, context.Canceled) {
		t.Errorf("cause = %v, want the caller context error", ge.Cause)
	}
	if rec.count() != 0 {
		t.Errorf("%d requests were sent; want none", rec.count())
	}
}

func TestRerankJSONMetacharactersEscaped(t *testing.T) {
	t.Parallel()
	query := "quote\" back\\slash\nnewline\ttab unicode→ snowman ☃"
	texts := []string{"passage with \"quotes\" and a \\ backslash", "passage with\nnewline and <html> & ampersand"}
	srv, rec := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeEntries(t, w, fullCoverage(2))
	})
	if _, err := mustCE(t, srv.URL).Rerank(t.Context(), query, texts); err != nil {
		t.Fatal(err)
	}
	var sent teiRequest
	if err := json.Unmarshal([]byte(rec.only(t).body), &sent); err != nil {
		t.Fatalf("request body did not survive the round trip: %v", err)
	}
	if sent.Query != query {
		t.Errorf("query = %q, want %q", sent.Query, query)
	}
	if !slices.Equal(sent.Texts, texts) {
		t.Errorf("texts = %q, want %q", sent.Texts, texts)
	}
}

func TestNewValidatesConfig(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		cfg  Config
	}{
		{name: "empty base URL", cfg: Config{Timeout: time.Second}},
		{name: "relative base URL", cfg: Config{BaseURL: "tei.local/v1", Timeout: time.Second}},
		{name: "path only", cfg: Config{BaseURL: "/rerank", Timeout: time.Second}},
		{name: "zero timeout", cfg: Config{BaseURL: "http://tei.local:8080"}},
		{name: "negative timeout", cfg: Config{BaseURL: "http://tei.local:8080", Timeout: -time.Second}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := New(tc.cfg)
			_ = wantKind(t, err, grapherr.KindValidation)
		})
	}
	srv, _ := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeEntries(t, w, fullCoverage(1))
	})
	if _, err := New(Config{BaseURL: srv.URL, Timeout: time.Second}); err != nil {
		t.Errorf("valid config rejected: %v", err)
	}
	// A base URL with a trailing slash still targets /rerank exactly once.
	slash, _ := newRerankServer(t, func(w http.ResponseWriter, _ *http.Request) {
		writeEntries(t, w, fullCoverage(1))
	})
	ce, err := New(Config{BaseURL: fmt.Sprintf("%s/", slash.URL), Timeout: time.Second})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ce.Rerank(t.Context(), "q", []string{"a"}); err != nil {
		t.Fatal(err)
	}
}
