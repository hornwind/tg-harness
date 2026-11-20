// TASK-004: the pass-through HTTP recording transport and the traffic-log
// writers for chat and reranker traffic. This is the only faithful capture
// point for real model prompts and completions, including every retry and
// correction attempt. Headers are excluded by construction: trafficEntry has
// no header field and no code here reads or writes one (SEC-1). The URL field
// is recorded as scheme://host/path only — userinfo and query are stripped —
// but that guarantee covers the URL field alone; the Error field carries raw
// driver text and is covered by TASK-017's in-process needle scan.
package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"sync"
	"time"
)

const (
	directionChat     = "chat"
	directionReranker = "reranker"
)

// trafficEntry is one recorded exchange. There is deliberately NO header field:
// header capture is not implemented at all (SEC-1, by construction).
type trafficEntry struct {
	Seq          int64     `json:"seq"`
	Timestamp    time.Time `json:"timestamp"`
	Direction    string    `json:"direction"`
	Method       string    `json:"method"`
	URL          string    `json:"url"` // scheme://host/path only
	RequestBody  string    `json:"request_body"`
	ResponseBody string    `json:"response_body"`
	Status       int       `json:"status"`
	DurationMS   int64     `json:"duration_ms"`
	Error        string    `json:"error,omitempty"`
}

// trafficLog is the in-memory source of truth. TASK-015 joins from Entries(),
// never by re-parsing an artifact; TASK-017 writes the artifacts.
type trafficLog struct {
	mu      sync.Mutex
	nextSeq int64
	entries []trafficEntry
}

// newRecordingTransport wraps base with pass-through recording. A nil base
// selects http.DefaultTransport. direction is directionChat or directionReranker.
func newRecordingTransport(base http.RoundTripper, log *trafficLog, direction string) *recordingTransport {
	if base == nil {
		base = http.DefaultTransport
	}
	return &recordingTransport{base: base, log: log, direction: direction}
}

type recordingTransport struct {
	base      http.RoundTripper
	log       *trafficLog
	direction string
}

// RoundTrip records the exchange and passes the request and response through
// unchanged. It never reads a header.
func (t *recordingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	// Request half. A partially consumed body cannot be replayed faithfully,
	// so a read failure aborts BEFORE the base: the request is never sent
	// (R1, request half).
	reqBody, restoredReq, reqErr := captureBody(req.Body)
	if reqErr != nil {
		t.log.append(trafficEntry{
			Timestamp:   time.Now().UTC(),
			Direction:   t.direction,
			Method:      req.Method,
			URL:         sanitizeURL(req.URL),
			RequestBody: string(reqBody),
			Status:      0,
			Error:       reqErr.Error(),
		})
		return nil, fmt.Errorf(
			"recording transport (%s): reading the request body failed before the request was sent (%s); the request was NOT sent. Fix or replace the request body reader and issue the request again",
			t.direction, reqErr.Error(),
		)
	}
	if restoredReq != nil {
		req.Body = restoredReq
	}

	start := time.Now()
	resp, err := t.base.RoundTrip(req)
	if err != nil {
		t.log.append(trafficEntry{
			Timestamp:   time.Now().UTC(),
			Direction:   t.direction,
			Method:      req.Method,
			URL:         sanitizeURL(req.URL),
			RequestBody: string(reqBody),
			Status:      0,
			DurationMS:  time.Since(start).Milliseconds(),
			Error:       err.Error(),
		})
		return resp, err
	}

	// Response half. The base already ran, so a read failure still hands the
	// caller the partial bytes it received, alongside the read error (R1,
	// response half).
	respBody, restoredResp, respErr := captureBody(resp.Body)
	if restoredResp != nil {
		resp.Body = restoredResp
	}
	if respErr != nil {
		t.log.append(trafficEntry{
			Timestamp:    time.Now().UTC(),
			Direction:    t.direction,
			Method:       req.Method,
			URL:          sanitizeURL(req.URL),
			RequestBody:  string(reqBody),
			ResponseBody: string(respBody),
			Status:       resp.StatusCode,
			DurationMS:   time.Since(start).Milliseconds(),
			Error:        respErr.Error(),
		})
		return resp, respErr
	}

	t.log.append(trafficEntry{
		Timestamp:    time.Now().UTC(),
		Direction:    t.direction,
		Method:       req.Method,
		URL:          sanitizeURL(req.URL),
		RequestBody:  string(reqBody),
		ResponseBody: string(respBody),
		Status:       resp.StatusCode,
		DurationMS:   time.Since(start).Milliseconds(),
	})
	return resp, nil
}

// captureBody reads a body fully and returns the bytes read, a replacement
// reader over exactly those bytes, and any read error. On a partial read it
// returns the bytes it DID read alongside the error, so the caller can restore
// them rather than dropping data. A nil body or http.NoBody yields no bytes and
// a nil replacement.
func captureBody(body io.ReadCloser) ([]byte, io.ReadCloser, error) {
	if body == nil || body == http.NoBody {
		return nil, nil, nil
	}
	buf, err := io.ReadAll(body)
	if err != nil {
		return buf, io.NopCloser(bytes.NewReader(buf)), err
	}
	return buf, io.NopCloser(bytes.NewReader(buf)), nil
}

// sanitizeURL renders scheme://host/path, dropping userinfo and query so a
// credential in either cannot reach an artifact THROUGH THE URL FIELD. It does
// not sanitize the Error field, which carries raw driver text; that path is
// covered by TASK-017's in-process needle scan (R2).
func sanitizeURL(u *url.URL) string {
	if u == nil {
		return ""
	}
	return fmt.Sprintf("%s://%s%s", u.Scheme, u.Host, u.Path)
}

func (l *trafficLog) append(e trafficEntry) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.nextSeq++
	e.Seq = l.nextSeq
	l.entries = append(l.entries, e)
}

// Entries returns a copy in sequence order. TASK-015's margin join reads this.
func (l *trafficLog) Entries() []trafficEntry {
	l.mu.Lock()
	defer l.mu.Unlock()
	out := make([]trafficEntry, len(l.entries))
	copy(out, l.entries)
	return out
}

// CountByDirection is TASK-009's observable for "no model call in this phase".
func (l *trafficLog) CountByDirection(direction string) int {
	l.mu.Lock()
	defer l.mu.Unlock()
	n := 0
	for _, e := range l.entries {
		if e.Direction == direction {
			n++
		}
	}
	return n
}

// WriteJSONL writes every entry as one JSON object per line, in sequence order.
func (l *trafficLog) WriteJSONL(w io.Writer) error {
	return l.writeJSONL(w, "")
}

// WriteJSONLFor writes one direction's entries; TASK-017 uses it to produce the
// separate chat and reranker artifacts. An empty direction writes all entries.
func (l *trafficLog) WriteJSONLFor(w io.Writer, direction string) error {
	return l.writeJSONL(w, direction)
}

func (l *trafficLog) writeJSONL(w io.Writer, direction string) error {
	l.mu.Lock()
	snapshot := make([]trafficEntry, 0, len(l.entries))
	for _, e := range l.entries {
		if direction == "" || e.Direction == direction {
			snapshot = append(snapshot, e)
		}
	}
	l.mu.Unlock()

	label := direction
	if label == "" {
		label = "all directions"
	}
	enc := json.NewEncoder(w)
	for _, e := range snapshot {
		if err := enc.Encode(e); err != nil {
			return fmt.Errorf(
				"writing %s traffic log entries as JSONL failed (%s); check the evidence destination is writable and has space, then retry the evidence write",
				label, err.Error(),
			)
		}
	}
	return nil
}
