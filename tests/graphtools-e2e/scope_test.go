// TASK-008 offline tests: the guard-acceptance matrix for the scope context
// against a REAL SearchNodesTool built with fake seams (no database, no
// model), and the verification session-config shape. Everything here is
// offline: no container, no credentials, no model, no network.
package main

import (
	"context"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/neo4j/neo4j-go-driver/v5/neo4j"
)

// fakeLifecycle satisfies graphtools.ToolLifecycle for the offline guard
// test: BeginCall admits every caller, and OpContext is a live background
// context so the derived seam context never cancels before the searcher
// runs.
type fakeLifecycle struct{}

func (fakeLifecycle) BeginCall() error           { return nil }
func (fakeLifecycle) EndCall()                   {}
func (fakeLifecycle) OpContext() context.Context { return context.Background() }

// fakeNodeSearcher satisfies graphtools.NodeSearcher and records the group
// it was handed. The group is the observable proving the guard derived it
// from the trusted chat ID inside the request ID, never from tool
// arguments.
type fakeNodeSearcher struct{ gotGroup string }

func (f *fakeNodeSearcher) SearchNodes(_ context.Context, group, _ string) (string, error) {
	f.gotGroup = group
	return `{"results":[]}`, nil
}

// TestScopeContextSatisfiesGuard drives a real SearchNodesTool through its
// guard with four context shapes: the full scopeContext product (accepted,
// exact decimal group), each marker missing (rejected), and a zero chat ID
// (rejected: a parseable request ID is not enough, the guard requires a
// nonzero chat ID). The negative-chat-ID case pins that Telegram group IDs
// round-trip with their minus sign; the group is never absolute-valued.
// A rejected call must not reach the searcher at all.
func TestScopeContextSatisfiesGuard(t *testing.T) {
	const chatID int64 = 123456789
	limits := config.GraphMemoryToolLimitsConfig{
		MaxRawArgsBytes:           64 * 1024,
		MaxNameBytes:              256,
		MaxTextBytes:              32 * 1024,
		MaxSourceDescriptionBytes: 2 * 1024,
		MaxQueryBytes:             2 * 1024,
	}
	tests := []struct {
		name      string
		ctx       func() context.Context
		wantGroup string
		wantErr   bool
	}{
		{name: "full context passes", ctx: func() context.Context {
			return scopeContext(context.Background(), chatID)
		}, wantGroup: "123456789"},
		{name: "negative chat ID keeps its minus sign", ctx: func() context.Context {
			return scopeContext(context.Background(), -100200300)
		}, wantGroup: "-100200300"},
		{name: "missing scope marker rejected", ctx: func() context.Context {
			return requeststate.SetRequestIDInContext(context.Background(),
				requeststate.GenerateRequestID(chatID))
		}, wantErr: true},
		{name: "missing request ID rejected", ctx: func() context.Context {
			return requeststate.WithToolScope(context.Background(), requeststate.ScopeMain)
		}, wantErr: true},
		{name: "zero chat ID rejected", ctx: func() context.Context {
			return scopeContext(context.Background(), 0)
		}, wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			searcher := &fakeNodeSearcher{}
			tool := graphtools.NewSearchNodesTool(fakeLifecycle{}, searcher, limits)
			_, err := tool.Call(tt.ctx(), `{"query":"probe"}`)
			if tt.wantErr {
				if err == nil {
					t.Fatalf("Call succeeded, want a guard rejection")
				}
				if searcher.gotGroup != "" {
					t.Errorf("the rejected call still reached the searcher with group %q; the guard must reject before any seam access", searcher.gotGroup)
				}
				return
			}
			if err != nil {
				t.Fatalf("Call failed: %v", err)
			}
			if searcher.gotGroup != tt.wantGroup {
				t.Errorf("searcher received group %q, want the exact decimal chat ID %q with no prefix", searcher.gotGroup, tt.wantGroup)
			}
		})
	}
}

// TestVerificationSessionConfig proves the resolution and the one session
// shape every verification statement uses: an empty configured database
// resolves to the memgraph provider default, and the session is always
// write-mode and database-scoped, because the same connection performs the
// teardown wipe.
func TestVerificationSessionConfig(t *testing.T) {
	tests := []struct {
		name     string
		database string // configured graph_memory.bolt.database
		want     string
	}{
		{name: "configured memgraph name passes through", database: "memgraph", want: "memgraph"},
		{name: "empty configured name resolves to the memgraph default", database: "", want: "memgraph"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g := &config.GraphMemoryConfig{
				Bolt: config.GraphMemoryBoltConfig{Database: tt.database},
			}
			resolved := verificationDatabaseName(g)
			if resolved != tt.want {
				t.Errorf("verificationDatabaseName resolved %q, want %q", resolved, tt.want)
			}
			session := verificationSessionConfig(resolved)
			if session.DatabaseName != tt.want {
				t.Errorf("session DatabaseName %q, want the resolved name %q", session.DatabaseName, tt.want)
			}
			if session.AccessMode != neo4j.AccessModeWrite {
				t.Errorf("session AccessMode %v, want neo4j.AccessModeWrite: the connection performs the teardown wipe", session.AccessMode)
			}
		})
	}
}
