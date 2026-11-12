// TASK-004 offline tests (erratum E1): pass-through behavior, header
// exclusion, both R1 body-read-failure halves, sequencing, and the JSONL
// writers, all against fake round-trippers. No network, credentials, model,
// or container.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"
)

// fakeRoundTripper returns a canned response and records what it received.
//
// RACE GUARD (F1): every mutable field is guarded by mu, and every read goes
// through a snapshot accessor. TestConcurrentRoundTripsAreRaceFreeAndSequenced
// drives 32 goroutines through ONE transport and therefore ONE fake; an
// unguarded calls++/gotBody/gotAuth races in the HELPER and produces a false
// red that says nothing about the transport. The canned fields (status, body,
// err, respBody) are set at construction and never written again.
type fakeRoundTripper struct {
	status int
	body   string
	err    error

	// respBody, when non-nil, replaces body as the returned response body.
	// Set at construction only: tests use it to hand the transport a reader
	// that fails mid-read.
	respBody io.ReadCloser

	mu      sync.Mutex
	gotBody string
	gotAuth string
	calls   int
}

func (f *fakeRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	var gotBody string
	if req.Body != nil {
		b, _ := io.ReadAll(req.Body)
		gotBody = string(b)
	}
	gotAuth := req.Header.Get("Authorization")

	f.mu.Lock()
	f.calls++
	f.gotBody = gotBody
	f.gotAuth = gotAuth
	f.mu.Unlock()

	if f.err != nil {
		return nil, f.err
	}
	body := f.respBody
	if body == nil {
		body = io.NopCloser(strings.NewReader(f.body))
	}
	return &http.Response{
		StatusCode: f.status,
		Body:       body,
		Header:     make(http.Header),
	}, nil
}

// snapshot returns the recorded fields under the lock. Assertions read this,
// never the fields directly.
func (f *fakeRoundTripper) snapshot() (calls int, gotBody, gotAuth string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.calls, f.gotBody, f.gotAuth
}

// roundTripperFunc adapts a function to http.RoundTripper for one-off canned
// bases that the shared fake cannot express.
type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

// failingReader yields prefix bytes across however many reads the caller
// makes, then fails forever with err. Close is a no-op: none of these tests
// rely on close propagation.
type failingReader struct {
	prefix []byte
	err    error
}

func (r *failingReader) Read(p []byte) (int, error) {
	if len(r.prefix) > 0 {
		n := copy(p, r.prefix)
		r.prefix = r.prefix[n:]
		return n, nil
	}
	return 0, r.err
}

func (r *failingReader) Close() error { return nil }

type failingWriter struct{}

func (failingWriter) Write(p []byte) (int, error) {
	return 0, errors.New("simulated evidence-write failure")
}

func mustPost(t *testing.T, rawURL string, body io.Reader) *http.Request {
	t.Helper()
	req, err := http.NewRequestWithContext(context.TODO(), http.MethodPost, rawURL, body)
	if err != nil {
		t.Fatalf("building the request failed: %v", err)
	}
	return req
}

// roundTripOK drives one exchange that must succeed and returns the response
// with its body fully drained and closed.
func roundTripOK(t *testing.T, tr *recordingTransport, req *http.Request) (*http.Response, string) {
	t.Helper()
	resp, err := tr.RoundTrip(req)
	if err != nil {
		t.Fatalf("RoundTrip returned an unexpected error: %v", err)
	}
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("reading the returned response body failed: %v", err)
	}
	if closeErr := resp.Body.Close(); closeErr != nil {
		t.Fatalf("closing the returned response body failed: %v", closeErr)
	}
	return resp, string(b)
}

func singleEntry(t *testing.T, log *trafficLog) trafficEntry {
	t.Helper()
	entries := log.Entries()
	if len(entries) != 1 {
		t.Fatalf("expected exactly 1 traffic entry, got %d", len(entries))
	}
	return entries[0]
}

func TestRoundTripPreservesStatusBodyAndError(t *testing.T) {
	fake := &fakeRoundTripper{status: 200, body: "hello completion"}
	log := &trafficLog{}
	tr := newRecordingTransport(fake, log, directionChat)

	req := mustPost(t, "http://127.0.0.1:9/v1/chat/completions", strings.NewReader(`{"prompt":"hi"}`))
	resp, body := roundTripOK(t, tr, req)

	if resp.StatusCode != 200 {
		t.Fatalf("returned status = %d, want 200", resp.StatusCode)
	}
	if body != "hello completion" {
		t.Fatalf("returned body = %q, want %q", body, "hello completion")
	}
}

func TestRoundTripPreservesNon200Status(t *testing.T) {
	fake := &fakeRoundTripper{status: 429, body: `{"error":"rate limited"}`}
	log := &trafficLog{}
	tr := newRecordingTransport(fake, log, directionChat)

	req := mustPost(t, "http://127.0.0.1:9/v1/chat/completions", strings.NewReader(`{}`))
	resp, body := roundTripOK(t, tr, req)

	if resp.StatusCode != 429 {
		t.Fatalf("returned status = %d, want 429", resp.StatusCode)
	}
	if body != `{"error":"rate limited"}` {
		t.Fatalf("returned body = %q, want the fake 429 body", body)
	}
	entry := singleEntry(t, log)
	if entry.Status != 429 {
		t.Fatalf("entry status = %d, want 429", entry.Status)
	}
	if entry.ResponseBody != `{"error":"rate limited"}` {
		t.Fatalf("entry response body = %q, want the captured 429 body", entry.ResponseBody)
	}
}

func TestRoundTripPassesErrorThroughUnchanged(t *testing.T) {
	sentinel := errors.New("base transport exploded")
	fake := &fakeRoundTripper{err: sentinel}
	log := &trafficLog{}
	tr := newRecordingTransport(fake, log, directionChat)

	req := mustPost(t, "http://127.0.0.1:9/v1/chat/completions", strings.NewReader(`{}`))
	resp, err := tr.RoundTrip(req)

	if !errors.Is(err, sentinel) {
		t.Fatalf("returned error = %v, want the sentinel wrapped or verbatim", err)
	}
	if resp != nil {
		t.Fatalf("returned response = %+v, want nil alongside the base error", resp)
	}
	entry := singleEntry(t, log)
	if entry.Status != 0 {
		t.Fatalf("entry status = %d, want 0 on a base error", entry.Status)
	}
	if entry.ResponseBody != "" {
		t.Fatalf("entry response body = %q, want empty on a base error", entry.ResponseBody)
	}
	if entry.Error != err.Error() {
		t.Fatalf("entry error = %q, want the base error text %q", entry.Error, err.Error())
	}
}

func TestRoundTripRestoresRequestBodyForBase(t *testing.T) {
	fake := &fakeRoundTripper{status: 200, body: "ok"}
	log := &trafficLog{}
	tr := newRecordingTransport(fake, log, directionChat)

	payload := `{"model":"m","input":["a","b"]}`
	req := mustPost(t, "http://127.0.0.1:9/v1/rerank", strings.NewReader(payload))
	roundTripOK(t, tr, req)

	_, gotBody, _ := fake.snapshot()
	if gotBody != payload {
		t.Fatalf("base received body %q, want the original payload %q", gotBody, payload)
	}
}

func TestRoundTripCapturesFullBodies(t *testing.T) {
	fake := &fakeRoundTripper{status: 200, body: `{"ok":true}`}
	log := &trafficLog{}
	tr := newRecordingTransport(fake, log, directionChat)

	start := time.Now().UTC()
	req := mustPost(t, "http://127.0.0.1:9/v1/chat/completions", strings.NewReader(`{"prompt":"hi"}`))
	roundTripOK(t, tr, req)
	end := time.Now().UTC()

	entry := singleEntry(t, log)
	if entry.Seq != 1 {
		t.Fatalf("entry seq = %d, want 1", entry.Seq)
	}
	if entry.Direction != directionChat {
		t.Fatalf("entry direction = %q, want %q", entry.Direction, directionChat)
	}
	if entry.Method != http.MethodPost {
		t.Fatalf("entry method = %q, want POST", entry.Method)
	}
	if entry.RequestBody != `{"prompt":"hi"}` {
		t.Fatalf("entry request body = %q, want the sent body", entry.RequestBody)
	}
	if entry.ResponseBody != `{"ok":true}` {
		t.Fatalf("entry response body = %q, want the received body", entry.ResponseBody)
	}
	if entry.Status != 200 {
		t.Fatalf("entry status = %d, want 200", entry.Status)
	}
	if entry.DurationMS < 0 {
		t.Fatalf("entry duration = %d, want >= 0", entry.DurationMS)
	}
	if entry.Timestamp.Before(start) || entry.Timestamp.After(end) {
		t.Fatalf("entry timestamp %v outside [%v, %v]", entry.Timestamp, start, end)
	}
	if entry.URL != "http://127.0.0.1:9/v1/chat/completions" {
		t.Fatalf("entry URL = %q, want the sanitized request URL", entry.URL)
	}
}

func TestPlantedAuthorizationHeaderIsNotCaptured(t *testing.T) {
	const planted = "Bearer PLANTED-SECRET-DO-NOT-CAPTURE-0123456789"
	fake := &fakeRoundTripper{status: 200, body: `{"ok":true}`}
	log := &trafficLog{}
	tr := newRecordingTransport(fake, log, directionChat)

	req := mustPost(t, "http://127.0.0.1:9/v1/chat/completions", strings.NewReader(`{"prompt":"hi"}`))
	req.Header.Set("Authorization", planted)
	roundTripOK(t, tr, req)

	// Half one: the live request kept its header.
	_, _, gotAuth := fake.snapshot()
	if gotAuth != planted {
		t.Fatalf("base received Authorization %q, want the planted value", gotAuth)
	}

	// Half two: no serialized form of the log contains it.
	entries := log.Entries()
	if len(entries) != 1 {
		t.Fatalf("expected exactly 1 traffic entry, got %d", len(entries))
	}
	entryBytes, err := json.Marshal(entries[0])
	if err != nil {
		t.Fatalf("marshaling the entry failed: %v", err)
	}
	if strings.Contains(string(entryBytes), planted) {
		t.Fatalf("the marshaled entry contains the planted credential: %s", entryBytes)
	}
	logBytes, err := json.Marshal(entries)
	if err != nil {
		t.Fatalf("marshaling the whole log failed: %v", err)
	}
	if strings.Contains(string(logBytes), planted) {
		t.Fatalf("the marshaled log contains the planted credential: %s", logBytes)
	}

	if entries[0].RequestBody != `{"prompt":"hi"}` {
		t.Fatalf("entry request body = %q, want the sent body", entries[0].RequestBody)
	}
	if entries[0].ResponseBody != `{"ok":true}` {
		t.Fatalf("entry response body = %q, want the received body", entries[0].ResponseBody)
	}
}

func TestEveryAttemptIsRecorded(t *testing.T) {
	fake := &fakeRoundTripper{status: 200, body: "ok"}
	log := &trafficLog{}
	tr := newRecordingTransport(fake, log, directionChat)

	payloads := []string{`{"n":1}`, `{"n":2}`, `{"n":3}`}
	for _, p := range payloads {
		roundTripOK(t, tr, mustPost(t, "http://127.0.0.1:9/v1/chat/completions", strings.NewReader(p)))
	}

	entries := log.Entries()
	if len(entries) != 3 {
		t.Fatalf("expected 3 entries after 3 attempts, got %d", len(entries))
	}
	for i, e := range entries {
		wantSeq := int64(i + 1)
		if e.Seq != wantSeq {
			t.Fatalf("entry %d seq = %d, want %d", i, e.Seq, wantSeq)
		}
		if e.RequestBody != payloads[i] {
			t.Fatalf("entry %d request body = %q, want %q", i, e.RequestBody, payloads[i])
		}
	}
	calls, _, _ := fake.snapshot()
	if calls != 3 {
		t.Fatalf("base calls = %d, want 3", calls)
	}
}

func TestConcurrentRoundTripsAreRaceFreeAndSequenced(t *testing.T) {
	const goroutines = 32
	fake := &fakeRoundTripper{status: 200, body: `{"ok":true}`}
	log := &trafficLog{}
	tr := newRecordingTransport(fake, log, directionChat)

	// Requests are built before launch so the goroutine bodies never call
	// t.Fatalf (FailNow from a non-test goroutine is a misuse). Each request
	// owns its body reader; a single shared *http.Request would race, since
	// the transport replaces req.Body per exchange.
	reqs := make([]*http.Request, goroutines)
	for i := range goroutines {
		reqs[i] = mustPost(t, "http://127.0.0.1:9/v1/chat/completions", strings.NewReader(`{"n":1}`))
	}

	var wg sync.WaitGroup
	errs := make(chan error, goroutines)
	for _, req := range reqs {
		wg.Go(func() {
			resp, err := tr.RoundTrip(req)
			if err != nil {
				errs <- err
				return
			}
			if _, readErr := io.Copy(io.Discard, resp.Body); readErr != nil {
				errs <- readErr
				return
			}
			if closeErr := resp.Body.Close(); closeErr != nil {
				errs <- closeErr
			}
		})
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("a concurrent RoundTrip failed: %v", err)
	}

	entries := log.Entries()
	if len(entries) != goroutines {
		t.Fatalf("expected %d entries, got %d", goroutines, len(entries))
	}
	// Entries() returns append order, and seq is assigned inside the same
	// lock as the append, so contiguity here proves uniqueness too.
	for i, e := range entries {
		wantSeq := int64(i + 1)
		if e.Seq != wantSeq {
			t.Fatalf("entry %d seq = %d, want %d", i, e.Seq, wantSeq)
		}
	}
	calls, _, _ := fake.snapshot()
	if calls != goroutines {
		t.Fatalf("base calls = %d, want %d", calls, goroutines)
	}
}

func TestNilAndNoBodyAreHandled(t *testing.T) {
	t.Run("nil request body", func(t *testing.T) {
		fake := &fakeRoundTripper{status: 200, body: "ok"}
		log := &trafficLog{}
		tr := newRecordingTransport(fake, log, directionChat)

		req := mustPost(t, "http://127.0.0.1:9/v1/chat/completions", nil)
		roundTripOK(t, tr, req)

		entry := singleEntry(t, log)
		if entry.RequestBody != "" {
			t.Fatalf("entry request body = %q, want empty", entry.RequestBody)
		}
	})

	t.Run("http.NoBody request body", func(t *testing.T) {
		fake := &fakeRoundTripper{status: 200, body: "ok"}
		log := &trafficLog{}
		tr := newRecordingTransport(fake, log, directionChat)

		req := mustPost(t, "http://127.0.0.1:9/v1/chat/completions", nil)
		req.Body = http.NoBody
		roundTripOK(t, tr, req)

		entry := singleEntry(t, log)
		if entry.RequestBody != "" {
			t.Fatalf("entry request body = %q, want empty", entry.RequestBody)
		}
	})

	t.Run("nil response body", func(t *testing.T) {
		base := roundTripperFunc(func(*http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: 204, Body: nil, Header: make(http.Header)}, nil
		})
		log := &trafficLog{}
		tr := newRecordingTransport(base, log, directionReranker)

		req := mustPost(t, "http://127.0.0.1:9/v1/rerank", nil)
		resp, err := tr.RoundTrip(req)
		if err != nil {
			t.Fatalf("RoundTrip returned an unexpected error: %v", err)
		}
		if resp.Body != nil {
			t.Fatalf("returned response body = %v, want still nil", resp.Body)
		}

		entry := singleEntry(t, log)
		if entry.Status != 204 {
			t.Fatalf("entry status = %d, want 204", entry.Status)
		}
		if entry.ResponseBody != "" {
			t.Fatalf("entry response body = %q, want empty", entry.ResponseBody)
		}
	})
}

func TestRequestBodyReadFailureSkipsBase(t *testing.T) {
	readErr := errors.New("simulated request-body read failure")
	fake := &fakeRoundTripper{status: 200, body: "never reached"}
	log := &trafficLog{}
	tr := newRecordingTransport(fake, log, directionChat)

	req := mustPost(t, "http://127.0.0.1:9/v1/chat/completions",
		io.NopCloser(&failingReader{prefix: []byte(`{"partial`), err: readErr}))
	resp, err := tr.RoundTrip(req)

	if resp != nil {
		t.Fatalf("returned response = %+v, want nil", resp)
	}
	if err == nil {
		t.Fatal("expected a self-contained error, got nil")
	}
	if !strings.Contains(err.Error(), directionChat) {
		t.Fatalf("error %q does not name the direction %q", err.Error(), directionChat)
	}
	if !strings.Contains(err.Error(), "request body") {
		t.Fatalf("error %q does not name the failed operation", err.Error())
	}

	// The base must never have been called.
	calls, _, _ := fake.snapshot()
	if calls != 0 {
		t.Fatalf("base calls = %d, want 0: a partially consumed body must not be sent", calls)
	}

	entry := singleEntry(t, log)
	if entry.Status != 0 {
		t.Fatalf("entry status = %d, want 0", entry.Status)
	}
	if entry.ResponseBody != "" {
		t.Fatalf("entry response body = %q, want empty", entry.ResponseBody)
	}
	if !strings.Contains(entry.Error, readErr.Error()) {
		t.Fatalf("entry error %q does not carry the read error text %q", entry.Error, readErr.Error())
	}
	if entry.RequestBody != `{"partial` {
		t.Fatalf("entry request body = %q, want the partial bytes read so far", entry.RequestBody)
	}
}

func TestResponseBodyReadFailureRestoresPartial(t *testing.T) {
	readErr := errors.New("simulated response-body read failure")
	fake := &fakeRoundTripper{
		status:   200,
		respBody: io.NopCloser(&failingReader{prefix: []byte("partial-response"), err: readErr}),
	}
	log := &trafficLog{}
	tr := newRecordingTransport(fake, log, directionReranker)

	req := mustPost(t, "http://127.0.0.1:9/v1/rerank", strings.NewReader(`{"q":"x"}`))
	resp, err := tr.RoundTrip(req)

	if err == nil {
		t.Fatal("expected the read error to be returned, got nil")
	}
	if !errors.Is(err, readErr) {
		t.Fatalf("returned error = %v, want the read error", err)
	}
	calls, _, _ := fake.snapshot()
	if calls != 1 {
		t.Fatalf("base calls = %d, want 1: the base already ran", calls)
	}
	if resp == nil {
		t.Fatal("expected the response alongside the error, got nil")
	}
	b, readAgain := io.ReadAll(resp.Body)
	if readAgain != nil {
		t.Fatalf("reading the restored body failed: %v", readAgain)
	}
	if string(b) != "partial-response" {
		t.Fatalf("restored body = %q, want exactly the partial bytes", b)
	}
	if closeErr := resp.Body.Close(); closeErr != nil {
		t.Fatalf("closing the restored body failed: %v", closeErr)
	}

	entry := singleEntry(t, log)
	if entry.Status != 200 {
		t.Fatalf("entry status = %d, want the real status 200", entry.Status)
	}
	if entry.ResponseBody != "partial-response" {
		t.Fatalf("entry response body = %q, want the partial bytes", entry.ResponseBody)
	}
	if !strings.Contains(entry.Error, readErr.Error()) {
		t.Fatalf("entry error %q does not carry the read error text %q", entry.Error, readErr.Error())
	}
}

func TestURLIsRecordedWithoutUserinfoOrQuery(t *testing.T) {
	fake := &fakeRoundTripper{status: 200, body: "ok"}
	log := &trafficLog{}
	tr := newRecordingTransport(fake, log, directionChat)

	raw := "http://user:pass%40word@127.0.0.1:9/v1/chat/completions?api_key=QUERY-SECRET&x=1"
	req := mustPost(t, raw, strings.NewReader(`{}`))
	roundTripOK(t, tr, req)

	entry := singleEntry(t, log)
	const want = "http://127.0.0.1:9/v1/chat/completions"
	if entry.URL != want {
		t.Fatalf("entry URL = %q, want %q", entry.URL, want)
	}
	if strings.Contains(entry.URL, "QUERY-SECRET") {
		t.Fatalf("entry URL %q leaks the query credential", entry.URL)
	}
	if strings.Contains(entry.URL, "user:") {
		t.Fatalf("entry URL %q leaks userinfo", entry.URL)
	}
}

func TestWriteJSONLForSeparatesDirections(t *testing.T) {
	log := &trafficLog{}
	chatTr := newRecordingTransport(&fakeRoundTripper{status: 200, body: `{"c":1}`}, log, directionChat)
	rerankTr := newRecordingTransport(&fakeRoundTripper{status: 200, body: `{"r":1}`}, log, directionReranker)

	roundTripOK(t, chatTr, mustPost(t, "http://127.0.0.1:9/v1/chat/completions", strings.NewReader(`{"c":"req"}`)))
	roundTripOK(t, rerankTr, mustPost(t, "http://127.0.0.1:9/v1/rerank", strings.NewReader(`{"r":"req"}`)))

	var chatBuf bytes.Buffer
	if err := log.WriteJSONLFor(&chatBuf, directionChat); err != nil {
		t.Fatalf("WriteJSONLFor(chat) failed: %v", err)
	}
	chatLines := strings.Split(strings.TrimSuffix(chatBuf.String(), "\n"), "\n")
	if len(chatLines) != 1 {
		t.Fatalf("chat artifact lines = %d, want 1: %q", len(chatLines), chatBuf.String())
	}
	var chatEntry trafficEntry
	if err := json.Unmarshal([]byte(chatLines[0]), &chatEntry); err != nil {
		t.Fatalf("chat artifact is not valid JSON: %v", err)
	}
	if chatEntry.Direction != directionChat || chatEntry.Seq != 1 {
		t.Fatalf("chat artifact entry = %+v, want direction chat and seq 1", chatEntry)
	}

	var rerankBuf bytes.Buffer
	if err := log.WriteJSONLFor(&rerankBuf, directionReranker); err != nil {
		t.Fatalf("WriteJSONLFor(reranker) failed: %v", err)
	}
	rerankLines := strings.Split(strings.TrimSuffix(rerankBuf.String(), "\n"), "\n")
	if len(rerankLines) != 1 {
		t.Fatalf("reranker artifact lines = %d, want 1: %q", len(rerankLines), rerankBuf.String())
	}
	var rerankEntry trafficEntry
	if err := json.Unmarshal([]byte(rerankLines[0]), &rerankEntry); err != nil {
		t.Fatalf("reranker artifact is not valid JSON: %v", err)
	}
	if rerankEntry.Direction != directionReranker || rerankEntry.Seq != 2 {
		t.Fatalf("reranker artifact entry = %+v, want direction reranker and seq 2", rerankEntry)
	}

	// The empty direction writes every entry, in sequence order.
	var allBuf bytes.Buffer
	if err := log.WriteJSONL(&allBuf); err != nil {
		t.Fatalf("WriteJSONL failed: %v", err)
	}
	allLines := strings.Split(strings.TrimSuffix(allBuf.String(), "\n"), "\n")
	if len(allLines) != 2 {
		t.Fatalf("all-directions artifact lines = %d, want 2: %q", len(allLines), allBuf.String())
	}
	var first, second trafficEntry
	if err := json.Unmarshal([]byte(allLines[0]), &first); err != nil {
		t.Fatalf("all-directions artifact line 1 is not valid JSON: %v", err)
	}
	if err := json.Unmarshal([]byte(allLines[1]), &second); err != nil {
		t.Fatalf("all-directions artifact line 2 is not valid JSON: %v", err)
	}
	if first.Direction != directionChat || second.Direction != directionReranker {
		t.Fatalf("all-directions artifact order = [%s, %s], want [chat, reranker] in sequence order",
			first.Direction, second.Direction)
	}

	// A failing writer surfaces an error naming the operation and direction.
	err := log.WriteJSONLFor(failingWriter{}, directionChat)
	if err == nil {
		t.Fatal("expected an error from a failing writer, got nil")
	}
	if !strings.Contains(err.Error(), directionChat) {
		t.Fatalf("error %q does not name the direction %q", err.Error(), directionChat)
	}
	if !strings.Contains(err.Error(), "JSONL") {
		t.Fatalf("error %q does not name the failed operation", err.Error())
	}
}

func TestCountByDirection(t *testing.T) {
	log := &trafficLog{}
	chatTr := newRecordingTransport(&fakeRoundTripper{status: 200, body: "ok"}, log, directionChat)
	rerankTr := newRecordingTransport(&fakeRoundTripper{status: 200, body: "ok"}, log, directionReranker)

	roundTripOK(t, chatTr, mustPost(t, "http://127.0.0.1:9/v1/chat/completions", strings.NewReader(`{}`)))
	roundTripOK(t, chatTr, mustPost(t, "http://127.0.0.1:9/v1/chat/completions", strings.NewReader(`{}`)))
	roundTripOK(t, rerankTr, mustPost(t, "http://127.0.0.1:9/v1/rerank", strings.NewReader(`{}`)))

	if got := log.CountByDirection(directionChat); got != 2 {
		t.Fatalf("chat count = %d, want 2", got)
	}
	if got := log.CountByDirection(directionReranker); got != 1 {
		t.Fatalf("reranker count = %d, want 1", got)
	}
	if got := log.CountByDirection("embedder"); got != 0 {
		t.Fatalf("embedder count = %d, want 0", got)
	}
}
