// TASK-005 offline tests: journal duration parsing, the three reranker
// outcomes, model-config passthrough through the backend registry, ordered
// tool collection, concurrent score capture, and journal path verification.
// Everything is construction-only: no container, credentials, model, or
// network. The backend-registry test writes the PROCESS-GLOBAL registry, so
// it registers under names unique to this file and asserts only through its
// own names, never through the full backend list.
package main

import (
	"context"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/rerankers"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// nopTransport answers any request with an empty 200 response. No test
// below issues a real request through it; it exists so construction paths
// receive a non-nil injected transport.
type nopTransport struct{}

func (nopTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	return &http.Response{
		StatusCode: http.StatusOK,
		Body:       io.NopCloser(strings.NewReader("{}")),
		Header:     make(http.Header),
		Request:    req,
	}, nil
}

func TestParseJournalDurations(t *testing.T) {
	tests := []struct {
		name    string
		journal config.GraphMemoryJournalConfig
		want    journalDurations
		wantErr string // empty means success
	}{
		{
			name: "deployed defaults parse",
			journal: config.GraphMemoryJournalConfig{
				RetryBase: "30s", RetryCap: "10m", JobTimeout: "15m", DrainGrace: "30s",
			},
			want: journalDurations{
				retryBase: 30 * time.Second, retryCap: 10 * time.Minute,
				jobTimeout: 15 * time.Minute, drainGrace: 30 * time.Second,
			},
		},
		{
			name: "overridden values parse",
			journal: config.GraphMemoryJournalConfig{
				RetryBase: "2s", RetryCap: "20s", JobTimeout: "5m", DrainGrace: "30s",
			},
			want: journalDurations{
				retryBase: 2 * time.Second, retryCap: 20 * time.Second,
				jobTimeout: 5 * time.Minute, drainGrace: 30 * time.Second,
			},
		},
		{
			name: "invalid retry base names the field",
			journal: config.GraphMemoryJournalConfig{
				RetryBase: "soon", RetryCap: "20s", JobTimeout: "5m", DrainGrace: "30s",
			},
			wantErr: "journal.retry_base",
		},
		{
			name: "invalid retry cap names the field",
			journal: config.GraphMemoryJournalConfig{
				RetryBase: "2s", RetryCap: "later", JobTimeout: "5m", DrainGrace: "30s",
			},
			wantErr: "journal.retry_cap",
		},
		{
			name: "invalid job timeout names the field",
			journal: config.GraphMemoryJournalConfig{
				RetryBase: "2s", RetryCap: "20s", JobTimeout: "forever", DrainGrace: "30s",
			},
			wantErr: "journal.job_timeout",
		},
		{
			name: "invalid drain grace names the field",
			journal: config.GraphMemoryJournalConfig{
				RetryBase: "2s", RetryCap: "20s", JobTimeout: "5m", DrainGrace: "eventually",
			},
			wantErr: "journal.drain_grace",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parseJournalDurations(tt.journal)
			if tt.wantErr != "" {
				if err == nil {
					t.Fatalf("parseJournalDurations succeeded, want an error naming %s", tt.wantErr)
				}
				if !strings.Contains(err.Error(), tt.wantErr) {
					t.Errorf("error %q does not name the offending config field %s", err.Error(), tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("parseJournalDurations failed: %v", err)
			}
			if got != tt.want {
				t.Errorf("parsed durations %+v, want %+v", got, tt.want)
			}
		})
	}
}

func TestResolveRecordingRerankerOutcomes(t *testing.T) {
	reg := rerankers.NewRegistry()
	err := reg.Register(rerankers.Entry{
		Name:     "r",
		BaseURL:  "http://127.0.0.1:1",
		Model:    "m",
		Protocol: "tei",
		Timeout:  time.Second,
	})
	if err != nil {
		t.Fatalf("registering the offline reranker entry failed: %v", err)
	}
	log := logging.GetLogger().WithString("component", "graphtools-e2e-assembly-test")
	floor := 0.5

	t.Run("empty name with floor warns and disables", func(t *testing.T) {
		g := &config.GraphMemoryConfig{Search: config.GraphMemorySearchConfig{RerankerMinScore: &floor}}
		client, entry, err := resolveRecordingReranker(g, reg, nopTransport{}, log)
		if client != nil || entry != nil || err != nil {
			t.Errorf("got client=%v entry=%v err=%v, want all three nil for an empty reranker name", client, entry, err)
		}
	})

	t.Run("empty name without floor disables silently", func(t *testing.T) {
		g := &config.GraphMemoryConfig{}
		client, entry, err := resolveRecordingReranker(g, reg, nopTransport{}, log)
		if client != nil || entry != nil || err != nil {
			t.Errorf("got client=%v entry=%v err=%v, want all three nil for an empty reranker name with no floor", client, entry, err)
		}
	})

	t.Run("unresolvable name is a hard error", func(t *testing.T) {
		g := &config.GraphMemoryConfig{RerankerName: "absent"}
		client, entry, err := resolveRecordingReranker(g, reg, nopTransport{}, log)
		if err == nil {
			t.Fatalf("an unresolvable reranker name must return a NON-NIL error, got nil; treating it as a warning would silently disable the cross-encoder recipe")
		}
		if client != nil || entry != nil {
			t.Errorf("got client=%v entry=%v alongside the error, want both nil", client, entry)
		}
		if !strings.Contains(err.Error(), "absent") {
			t.Errorf("error %q does not name the configured value %q", err.Error(), "absent")
		}
	})

	t.Run("resolvable name builds the recording client and copies the entry", func(t *testing.T) {
		g := &config.GraphMemoryConfig{RerankerName: "r"}
		client, entry, err := resolveRecordingReranker(g, reg, nopTransport{}, log)
		if err != nil {
			t.Fatalf("resolveRecordingReranker failed: %v", err)
		}
		if client == nil {
			t.Fatalf("got a nil client for a resolvable reranker name, want the recording client")
		}
		if entry == nil {
			t.Fatalf("got a nil entry, want the resolved entry copied field for field")
		}
		want := rerankers.Entry{Name: "r", BaseURL: "http://127.0.0.1:1", Model: "m", Protocol: "tei", Timeout: time.Second}
		if *entry != want {
			t.Errorf("entry %+v, want %+v", *entry, want)
		}
	})
}

func TestRegisterRecordingBackendsPreservesModelConfig(t *testing.T) {
	registry := core.GetBackendRegistry()

	t.Run("both tiers on one entry keep the full model config", func(t *testing.T) {
		name := "asmprov-medium"
		cfg := &config.Config{Models: []config.ModelConfig{{
			Name:                     name,
			Model:                    "wire-medium",
			URL:                      "http://127.0.0.1:1",
			APIKey:                   "offline-placeholder",
			Temperature:              0,
			ThinkingMode:             "medium",
			JSONSchemaResponseFormat: false,
		}}}
		g := &config.GraphMemoryConfig{LLMBackends: config.GraphMemoryBackends{Default: name, Small: name}}

		tiers, err := registerRecordingBackends(cfg, g, nopTransport{})
		if err != nil {
			t.Fatalf("registerRecordingBackends failed: %v", err)
		}
		if len(tiers) != 2 {
			t.Fatalf("got %d tier provenance rows, want 2 (one per tier over one shared backend)", len(tiers))
		}
		for i, tier := range []string{"default", "small"} {
			if tiers[i].Tier != tier {
				t.Errorf("row %d tier %q, want %q", i, tiers[i].Tier, tier)
			}
			if tiers[i].BackendName != name {
				t.Errorf("row %d backend %q, want the single shared entry %q", i, tiers[i].BackendName, name)
			}
		}
		b, err := registry.GetBackend(name)
		if err != nil {
			t.Fatalf("reading back %q from the registry failed: %v", name, err)
		}
		if got := b.GetTemperature(); got != 0 {
			t.Errorf("effective temperature %v, want 0", got)
		}
		if got := string(b.GetThinkingMode()); got != "medium" {
			t.Errorf("effective thinking mode %q, want the deployed %q", got, "medium")
		}
		if b.SupportsJSONSchemaResponseFormat() {
			t.Error("effective schema framing is native json_schema, want schema-as-prompt for an entry without the flag")
		}
		for i := range tiers {
			if tiers[i].Model != "wire-medium" {
				t.Errorf("row %d wire model %q, want %q", i, tiers[i].Model, "wire-medium")
			}
			if tiers[i].Temperature != b.GetTemperature() ||
				tiers[i].ThinkingMode != string(b.GetThinkingMode()) ||
				tiers[i].JSONSchema != b.SupportsJSONSchemaResponseFormat() {
				t.Errorf("row %d provenance %+v does not match the registry-effective values", i, tiers[i])
			}
		}
	})

	t.Run("empty thinking mode registers as xhigh", func(t *testing.T) {
		name := "asmprov-xhigh"
		cfg := &config.Config{Models: []config.ModelConfig{{
			Name:         name,
			Model:        "wire-xhigh",
			URL:          "http://127.0.0.1:1",
			APIKey:       "offline-placeholder",
			Temperature:  0,
			ThinkingMode: "",
		}}}
		g := &config.GraphMemoryConfig{LLMBackends: config.GraphMemoryBackends{Default: name, Small: name}}

		tiers, err := registerRecordingBackends(cfg, g, nopTransport{})
		if err != nil {
			t.Fatalf("registerRecordingBackends failed: %v", err)
		}
		b, err := registry.GetBackend(name)
		if err != nil {
			t.Fatalf("reading back %q from the registry failed: %v", name, err)
		}
		if got := string(b.GetThinkingMode()); got != "xhigh" {
			t.Errorf("effective thinking mode %q, want the registration default %q pinned as the drift hazard", got, "xhigh")
		}
		if tiers[0].ThinkingMode != "xhigh" {
			t.Errorf("provenance thinking mode %q, want the effective %q so the drift is visible", tiers[0].ThinkingMode, "xhigh")
		}
	})

	t.Run("tier naming no model entry is a construction error", func(t *testing.T) {
		cfg := &config.Config{Models: []config.ModelConfig{{
			Name: "asmprov-present", Model: "wire", URL: "http://127.0.0.1:1",
		}}}
		g := &config.GraphMemoryConfig{LLMBackends: config.GraphMemoryBackends{
			Default: "asmprov-present",
			Small:   "asmprov-absent",
		}}
		_, err := registerRecordingBackends(cfg, g, nopTransport{})
		if err == nil {
			t.Fatalf("a tier naming no models[] entry must be a construction error, got nil")
		}
		if !strings.Contains(err.Error(), "small") || !strings.Contains(err.Error(), "asmprov-absent") {
			t.Errorf("error %q does not name the tier field and the configured model name", err.Error())
		}
	})
}

// fakeGraphTool implements the six registration-surface methods; only the
// scripted name matters here.
type fakeGraphTool struct {
	name string
}

func (f fakeGraphTool) Name() string                                 { return f.name }
func (f fakeGraphTool) Description() string                          { return "fake graph tool" }
func (f fakeGraphTool) Call(context.Context, string) (string, error) { return "", nil }
func (f fakeGraphTool) GetOpenAISchema() llms.Tool                   { return llms.Tool{} }
func (f fakeGraphTool) ValidateParameters(map[string]any) error      { return nil }
func (f fakeGraphTool) HasRequestScopedState() bool                  { return false }

func TestToolSetRegisterRecordsOrder(t *testing.T) {
	s := &toolSet{}
	for _, name := range []string{"t-a", "t-b", "t-c"} {
		if err := s.register(fakeGraphTool{name: name}); err != nil {
			t.Fatalf("registering %q failed: %v", name, err)
		}
	}
	want := []string{"t-a", "t-b", "t-c"}
	if !slices.Equal(s.order, want) {
		t.Errorf("registration order %v, want the registration sequence %v", s.order, want)
	}
	lookup, ok := s.byName["t-b"]
	if !ok {
		t.Fatalf("byName has no entry for %q", "t-b")
	}
	if lookup.Name() != "t-b" {
		t.Errorf("byName[%q] holds %q, want the registered tool", "t-b", lookup.Name())
	}
	if err := s.register(fakeGraphTool{name: "t-a"}); err == nil {
		t.Fatalf("a duplicate name must be rejected, got nil; a duplicate would make the order observable ambiguous")
	}
	if len(s.order) != len(want) {
		t.Errorf("order length %d after the rejected duplicate, want %d unchanged", len(s.order), len(want))
	}
}

func TestScoreCaptureConcurrent(t *testing.T) {
	const goroutines = 8
	const perGoroutine = 50

	c := &scoreCapture{}
	var wg sync.WaitGroup
	for g := range goroutines {
		wg.Add(1)
		go func(method search.Method) {
			defer wg.Done()
			for i := range perGoroutine {
				c.record("nodes", "12345", search.ScoreObservation{
					Method: method,
					Count:  1,
					Min:    float64(i),
					Max:    float64(i),
				})
			}
		}(search.Method(g))
	}
	wg.Wait()

	rows := c.snapshot()
	if len(rows) != goroutines*perGoroutine {
		t.Fatalf("captured %d rows, want all %d", len(rows), goroutines*perGoroutine)
	}
	perMethod := make(map[string]int, goroutines)
	for _, row := range rows {
		perMethod[row.Method]++
	}
	for g := range goroutines {
		method := search.Method(g).String()
		if perMethod[method] != perGoroutine {
			t.Errorf("method %q captured %d rows, want %d", method, perMethod[method], perGoroutine)
		}
	}

	// snapshot returns a copy: recording after a snapshot must not change
	// the snapshot a consumer already holds.
	c.record("nodes", "12345", search.ScoreObservation{Method: search.MethodBM25, Count: 0})
	if len(rows) != goroutines*perGoroutine {
		t.Errorf("the earlier snapshot now has %d rows, want the unchanged %d", len(rows), goroutines*perGoroutine)
	}
	if got := len(c.snapshot()); got != goroutines*perGoroutine+1 {
		t.Errorf("the capture now holds %d rows, want %d", got, goroutines*perGoroutine+1)
	}

	// A write THROUGH the held snapshot must not reach the capture either:
	// the concurrent-delta consumer slices after[len(before):], which
	// corrupts silently if before aliases the live rows.
	rows[0].Count = -1
	if got := c.snapshot()[0].Count; got != 1 {
		t.Errorf("writing through the held snapshot changed the capture's first row Count to %d, want the unchanged 1: snapshot must return a copy, not the live slice", got)
	}
}

func TestScoreCaptureCandidateRows(t *testing.T) {
	c := &scoreCapture{}
	c.record("nodes", "12345", search.ScoreObservation{
		Method: search.MethodBM25,
		Count:  2,
		Min:    0.5,
		Max:    1.25,
		Candidates: []search.CandidateObservation{
			{Method: search.MethodBM25, UUID: "cand-00", Score: 1.25, Admitted: true},
			{Method: search.MethodBM25, UUID: "cand-01", Score: 0.5, Admitted: false},
		},
	})

	rows := c.snapshot()
	if len(rows) != 1 {
		t.Fatalf("captured %d rows, want 1", len(rows))
	}
	row := rows[0]
	if row.Tool != "nodes" || row.Group != "12345" {
		t.Errorf("row identity = (%q, %q), want (nodes, 12345)", row.Tool, row.Group)
	}
	if len(row.Candidates) != 2 {
		t.Fatalf("captured %d candidates, want 2", len(row.Candidates))
	}
	if row.Candidates[0].Method != search.MethodBM25.String() {
		t.Errorf("first candidate method = %q, want %q", row.Candidates[0].Method, search.MethodBM25.String())
	}
	if row.Candidates[0].UUID != "cand-00" || !row.Candidates[0].Admitted {
		t.Errorf("first candidate = %+v, want cand-00 admitted", row.Candidates[0])
	}
	if row.Candidates[1].UUID != "cand-01" || row.Candidates[1].Admitted {
		t.Errorf("second candidate = %+v, want cand-01 rejected", row.Candidates[1])
	}

	// Deep-copy proof: a write through the held snapshot must not reach the
	// capture's candidate slice either.
	rows[0].Candidates[0].UUID = "mutated"
	rows[0].Candidates[0].Admitted = false
	held := c.snapshot()
	if held[0].Candidates[0].UUID != "cand-00" {
		t.Errorf("writing through the held snapshot changed the captured candidate UUID to %q, want the unchanged cand-00: snapshot must deep-copy candidates", held[0].Candidates[0].UUID)
	}
	if !held[0].Candidates[0].Admitted {
		t.Error("writing through the held snapshot changed the captured candidate verdict, want the unchanged admitted=true")
	}
}

func TestOpenJournalRepositoryPath(t *testing.T) {
	dir := t.TempDir()
	cfg := &config.Config{DBPath: dir}

	repo, abs, err := openJournalRepository(cfg)
	if err != nil {
		t.Fatalf("openJournalRepository failed: %v", err)
	}
	t.Cleanup(repo.Close)

	expected := filepath.Join(dir, journalFileName)
	info, err := os.Stat(expected)
	if err != nil {
		t.Fatalf("the journal file does not exist at the joined path %q: %v", expected, err)
	}
	if info.IsDir() {
		t.Errorf("the journal path %q is a directory, want the database file", expected)
	}
	if !filepath.IsAbs(abs) {
		t.Errorf("the returned path %q is not absolute", abs)
	}
	wantAbs, err := filepath.Abs(expected)
	if err != nil {
		t.Fatalf("resolving the expected absolute path failed: %v", err)
	}
	if abs != wantAbs {
		t.Errorf("the returned path %q does not match the journal file's absolute path %q", abs, wantAbs)
	}
}

// TestOpenJournalRepositoryRelativeDbPath covers the deployed dbPath shape: the
// command overrides dbPath with a path relative to the working directory, so
// the location guard must compare the joined and the absolute forms after both
// are absolute. The relative path points into a temp directory, never into the
// repository tree.
func TestOpenJournalRepositoryRelativeDbPath(t *testing.T) {
	dir := t.TempDir()
	cwd, err := os.Getwd()
	if err != nil {
		t.Fatalf("reading the working directory failed: %v", err)
	}
	rel, err := filepath.Rel(cwd, dir)
	if err != nil {
		t.Fatalf("deriving a relative db_path for %q failed: %v", dir, err)
	}
	if filepath.IsAbs(rel) {
		t.Fatalf("the derived db_path %q is absolute, want the relative form this test covers", rel)
	}

	repo, abs, err := openJournalRepository(&config.Config{DBPath: rel})
	if err != nil {
		t.Fatalf("openJournalRepository failed for the relative db_path %q: %v", rel, err)
	}
	t.Cleanup(repo.Close)

	expected := filepath.Join(rel, journalFileName)
	if _, err := os.Stat(expected); err != nil {
		t.Fatalf("the journal file does not exist at the joined path %q: %v", expected, err)
	}
	wantAbs, err := filepath.Abs(expected)
	if err != nil {
		t.Fatalf("resolving the expected absolute path failed: %v", err)
	}
	if !filepath.IsAbs(abs) {
		t.Errorf("the returned path %q is not absolute", abs)
	}
	if abs != wantAbs {
		t.Errorf("the returned path %q does not match the journal file's absolute path %q", abs, wantAbs)
	}

	// The working directory itself may be reached through a symlink, in which
	// case the logical absolute form keeps the symlink while symlink
	// resolution yields the physical path. The location guard must compare two
	// fully resolved forms and open the journal instead of falsely aborting.
	t.Run("symlinked working directory", func(t *testing.T) {
		base := t.TempDir()
		physical := filepath.Join(base, "physical")
		if err := os.MkdirAll(filepath.Join(physical, "sub"), 0o755); err != nil {
			t.Fatalf("creating the physical working directory failed: %v", err)
		}
		linked := filepath.Join(base, "linked")
		if err := os.Symlink(physical, linked); err != nil {
			t.Fatalf("creating the symlink to the working directory failed: %v", err)
		}
		t.Chdir(linked)

		repo, abs, err := openJournalRepository(&config.Config{DBPath: "sub"})
		if err != nil {
			t.Fatalf("openJournalRepository failed from a symlinked working directory: %v", err)
		}
		t.Cleanup(repo.Close)

		if !filepath.IsAbs(abs) {
			t.Errorf("the returned path %q is not absolute", abs)
		}
		if _, err := os.Stat(abs); err != nil {
			t.Errorf("the returned path %q does not exist: %v", abs, err)
		}
	})
}

// TestStackTeardownStepsKeepData proves the keep-data composition offline: a
// zero-value stack is enough because teardownSteps only captures handles. The
// default keeps the wipe and the post-wipe emptiness assertion; keep-data
// drops BOTH together (the assertion would fail on preserved data) while every
// close, starting with service-close, still runs.
func TestStackTeardownStepsKeepData(t *testing.T) {
	tests := []struct {
		name     string
		keepData bool
		want     []string
	}{
		{
			name:     "default wipes and asserts emptiness",
			keepData: false,
			want:     teardownOrder,
		},
		{
			name:     "keep-data skips the wipe and the emptiness assertion",
			keepData: true,
			want: []string{
				"service-close",
				"verification-close",
				"repository-close",
				"tmpbolt-remove",
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := &stack{keepData: tt.keepData}
			steps := s.teardownSteps(t.Context())

			got := make([]string, 0, len(steps))
			for _, step := range steps {
				got = append(got, step.name)
			}
			if !slices.Equal(got, tt.want) {
				t.Fatalf("teardown steps = %v, want %v", got, tt.want)
			}
		})
	}
}
