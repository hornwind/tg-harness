package driver_test

import (
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	falkordb "github.com/FalkorDB/falkordb-go/v2"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

func ptr[T any](v T) *T { return &v }

func deref(p *string) string {
	if p == nil {
		return "<nil>"
	}
	return *p
}

func mustRootAt(t *testing.T, addr string) *driver.Root {
	t.Helper()
	root, err := driver.New(driver.Config{
		Addr:            addr,
		VectorDimension: 1024,
		Metric:          "cosine",
		ConnectTimeout:  500 * time.Millisecond,
		ReadTimeout:     time.Second,
		WriteTimeout:    time.Second,
		QueryTimeout:    5 * time.Second,
	})
	if err != nil {
		t.Fatalf("driver.New: %v", err)
	}
	return root
}

func mustRoot(t *testing.T) *driver.Root {
	t.Helper()
	return mustRootAt(t, "localhost:6379")
}

// 192.0.2.1 is RFC 5737 TEST-NET-1: packets to it are blackholed, so a
// constructor that dialed synchronously would block for its full connect
// timeout. Pure construction must return long before that.
func TestNewPureNoNetwork(t *testing.T) {
	t.Parallel()
	start := time.Now()
	root, err := driver.New(driver.Config{
		Addr:            "192.0.2.1:6379",
		VectorDimension: 1024,
		Metric:          "cosine",
		ConnectTimeout:  time.Second,
		ReadTimeout:     time.Second,
		WriteTimeout:    time.Second,
		QueryTimeout:    5 * time.Second,
	})
	if err != nil {
		t.Fatalf("New with unreachable address must not fail: %v", err)
	}
	if root == nil {
		t.Fatal("New returned nil root")
	}
	if elapsed := time.Since(start); elapsed >= time.Second {
		t.Fatalf("New blocked for %v, at or past the connect timeout: construction must not dial", elapsed)
	}
}

func TestNewRejectsInvalidConfig(t *testing.T) {
	t.Parallel()
	valid := driver.Config{
		Addr:            "localhost:6379",
		VectorDimension: 1024,
		Metric:          "cosine",
		ConnectTimeout:  time.Second,
		ReadTimeout:     time.Second,
		WriteTimeout:    time.Second,
		QueryTimeout:    time.Second,
	}
	if _, err := driver.New(valid); err != nil {
		t.Fatalf("valid config rejected: %v", err)
	}

	cases := []struct {
		name   string
		mutate func(*driver.Config)
		assert func(t *testing.T, err error)
	}{
		{"empty address", func(c *driver.Config) { c.Addr = "" }, nil},
		{"zero connect timeout", func(c *driver.Config) { c.ConnectTimeout = 0 },
			func(t *testing.T, err error) { wantField(t, err, "ConnectTimeout") }},
		{"zero read timeout", func(c *driver.Config) { c.ReadTimeout = 0 },
			func(t *testing.T, err error) { wantField(t, err, "ReadTimeout") }},
		{"zero write timeout", func(c *driver.Config) { c.WriteTimeout = 0 },
			func(t *testing.T, err error) { wantField(t, err, "WriteTimeout") }},
		{"zero query timeout", func(c *driver.Config) { c.QueryTimeout = 0 },
			func(t *testing.T, err error) { wantField(t, err, "QueryTimeout") }},
		{"sub-millisecond query timeout", func(c *driver.Config) { c.QueryTimeout = 500 * time.Microsecond },
			func(t *testing.T, err error) { wantField(t, err, "QueryTimeout") }},
		{"negative timeout", func(c *driver.Config) { c.QueryTimeout = -time.Second },
			func(t *testing.T, err error) { wantField(t, err, "QueryTimeout") }},
		{"zero vector dimension", func(c *driver.Config) { c.VectorDimension = 0 }, nil},
		{"empty metric", func(c *driver.Config) { c.Metric = "" }, nil},
		{"non-cosine metric", func(c *driver.Config) { c.Metric = "euclidean" }, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			cfg := valid
			tc.mutate(&cfg)
			_, err := driver.New(cfg)
			if err == nil {
				t.Fatal("invalid config accepted")
			}
			ge, ok := errors.AsType[*grapherr.Error](err)
			if !ok || ge.Kind != grapherr.KindValidation {
				t.Fatalf("rejection must be Validation-kind, got %v", err)
			}
			if tc.assert != nil {
				tc.assert(t, err)
			}
		})
	}
}

func wantField(t *testing.T, err error, field string) {
	t.Helper()
	if !strings.Contains(err.Error(), field) {
		t.Errorf("error must name the offending field %q: %v", field, err)
	}
}

func TestGraphKeyRouting(t *testing.T) {
	t.Parallel()
	root := mustRoot(t)
	cases := []struct {
		in   *string
		want string
	}{
		{nil, "default_db"},
		{ptr("_"), "default_db"},
		{ptr("chat-123"), "chat-123"},
		{ptr(""), ""},
	}
	for _, tc := range cases {
		if got := root.View(tc.in).GraphKey(); got != tc.want {
			t.Errorf("View(%q).GraphKey() = %q, want %q", deref(tc.in), got, tc.want)
		}
	}
}

func TestGroupIDPropertyResolution(t *testing.T) {
	t.Parallel()
	root := mustRoot(t)
	cases := []struct {
		in        *string
		wantGroup string
		wantKey   string
	}{
		{nil, "_", "default_db"},
		{ptr("_"), "_", "default_db"},
		{ptr("chat-123"), "chat-123", "chat-123"},
		{ptr(""), "", ""},
	}
	for _, tc := range cases {
		view := root.View(tc.in)
		if got := view.GroupID(); got != tc.wantGroup {
			t.Errorf("View(%q).GroupID() = %q, want %q", deref(tc.in), got, tc.wantGroup)
		}
		if got := view.GraphKey(); got != tc.wantKey {
			t.Errorf("View(%q).GraphKey() = %q, want %q", deref(tc.in), got, tc.wantKey)
		}
	}
}

// A fresh Root holds no client handle at all (the pinned client's
// constructors dial during construction, so creation is deferred to
// readiness initialization), so View has no channel through which I/O or
// DDL could happen. What remains observable is pinned here: views are
// cheap values resolved at creation, they borrow the root, and taking
// them concurrently never mutates the root (checked under -race).
func TestViewPureNoDDL(t *testing.T) {
	t.Parallel()
	root := mustRoot(t)

	view := root.View(ptr("chat-1"))
	if view.GroupID() != "chat-1" || view.GraphKey() != "chat-1" {
		t.Fatalf("view resolved wrong identity: group %q key %q", view.GroupID(), view.GraphKey())
	}
	if root.View(ptr("chat-2")) == nil || root.View(nil) == nil {
		t.Fatal("View returned nil")
	}

	var wg sync.WaitGroup
	for worker := range 4 {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for i := range 50 {
				key := fmt.Sprintf("chat-%d-%d", worker, i)
				if got := root.View(ptr(key)).GraphKey(); got != key {
					t.Errorf("concurrent View(%q).GraphKey() = %q", key, got)
				}
				if got := root.View(nil).GraphKey(); got != "default_db" {
					t.Errorf("concurrent View(nil).GraphKey() = %q", got)
				}
			}
		}(worker)
	}
	wg.Wait()
}

// Environment guard for the live-server smoke. The address points at a
// locally started pinned-image container and the digest documents which
// image is running, matching the convention the hardening task composes.
const (
	envTestAddr   = "GRAPHMEMORY_TEST_ADDR"
	envTestDigest = "GRAPHMEMORY_TEST_DIGEST"

	pinnedImageDigest = "sha256:725b74d400124862c9e0f318c56bfb3c55b97cd7f301d9dfe8685980fb3c8195"
)

// TestIntegrationViewPropertyRoundTrip writes and reads one property
// through each routed view graph key (including the preserved empty key)
// against the pinned server, with values crossing the ToParams boundary.
// It is a routing smoke only; the parameter-boundary proof itself is owned
// by the fuzz and pinned-image integration tasks. Evidence for every
// server behavior exercised here: features/graph-pkg/evidence/capability-gate.md.
func TestIntegrationViewPropertyRoundTrip(t *testing.T) {
	addr := os.Getenv(envTestAddr)
	digest := os.Getenv(envTestDigest)
	if addr == "" || digest == "" {
		t.Skipf("needs %s and %s pointing at a pinned-image server (see features/graph-pkg/evidence/capability-gate.md); got addr=%q digest=%q",
			envTestAddr, envTestDigest, addr, digest)
	}
	if digest != pinnedImageDigest {
		t.Skipf("server digest %q is not the pinned %s; refusing to smoke-test an unpinned server", digest, pinnedImageDigest)
	}

	root := mustRootAt(t, addr)
	client, err := falkordb.FalkorDBNew(&falkordb.ConnectionOption{
		Addr:         addr,
		DialTimeout:  2 * time.Second,
		ReadTimeout:  5 * time.Second,
		WriteTimeout: 5 * time.Second,
	})
	if err != nil {
		t.Fatalf("FalkorDBNew: %v", err)
	}

	// GRAPH.QUERY auto-creates every key it touches, so each dispatching
	// key registers itself for teardown here.
	touched := []string{"default_db", "smoke-010", ""}
	t.Cleanup(func() {
		for _, key := range touched {
			if err := client.SelectGraph(key).Delete(); err != nil {
				t.Errorf("teardown delete of graph %q: %v", key, err)
			}
		}
		remaining, err := client.ListGraphs()
		if err != nil {
			t.Errorf("GRAPH.LIST: %v", err)
		}
		for _, key := range touched {
			if slices.Contains(remaining, key) {
				t.Errorf("graph %q still present after teardown: %v", key, remaining)
			}
		}
	})

	tricky := "write \"quote\" `tick` \\ back\nnewline\ttab"
	routed := []struct {
		view *driver.GraphView
	}{
		{root.View(nil)},
		{root.View(ptr("smoke-010"))},
		{root.View(ptr(""))},
	}
	for i, tc := range routed {
		graph := client.SelectGraph(tc.view.GraphKey())
		uuid := fmt.Sprintf("smoke-%d", i)
		params, err := driver.ToParams(map[string]any{
			"uuid": uuid,
			"name": tricky,
			"emb":  []float32{0.5, -0.25},
			"tags": []string{"a", "b"},
		})
		if err != nil {
			t.Fatalf("ToParams: %v", err)
		}
		if _, err := graph.Query(
			"MERGE (n:SMOKE {uuid: $uuid}) SET n.name = $name, n.emb = vecf32($emb), n.tags = $tags",
			params, nil); err != nil {
			t.Fatalf("write through key %q: %v", tc.view.GraphKey(), err)
		}
		readParams, err := driver.ToParams(map[string]any{"uuid": uuid})
		if err != nil {
			t.Fatalf("ToParams: %v", err)
		}
		res, err := graph.Query("MATCH (n:SMOKE {uuid: $uuid}) RETURN n.name", readParams, nil)
		if err != nil {
			t.Fatalf("read through key %q: %v", tc.view.GraphKey(), err)
		}
		if !res.Next() {
			t.Fatalf("read through key %q returned no records", tc.view.GraphKey())
		}
		value, err := res.Record().GetByIndex(0)
		if err != nil {
			t.Fatalf("read through key %q: %v", tc.view.GraphKey(), err)
		}
		if got, ok := value.(string); !ok || got != tricky {
			t.Errorf("key %q: property round trip got %#v, want %q", tc.view.GraphKey(), value, tricky)
		}
	}
}
