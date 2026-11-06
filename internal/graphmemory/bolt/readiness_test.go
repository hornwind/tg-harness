package bolt

import "testing"

// TestBoltGroupScopeInvariant pins the group-scope rule structurally: the root
// holds exactly one readiness record, so there is nothing per group to reset
// and a group-scoped invalidation cannot reach it.
func TestBoltGroupScopeInvariant(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t, readyDialect())
	if err := h.root.EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}
	installs, _ := h.dialect.probe.snapshot()
	if installs != 1 {
		t.Fatalf("installations = %d, want 1", installs)
	}

	// The readiness state is one record on the root, not a per-group map:
	// the field's type is the structural guarantee.
	h.root.mu.Lock()
	only := h.root.readiness
	h.root.mu.Unlock()
	if only == nil {
		t.Fatal("no readiness record was stored")
	}

	// A second first use observes the same record and re-runs nothing, and no
	// group-scoped operation exists that could have reset it.
	if err := h.root.EnsureReady(t.Context()); err != nil {
		t.Fatalf("second EnsureReady: %v", err)
	}
	if installs, _ := h.dialect.probe.snapshot(); installs != 1 {
		t.Fatalf("installations = %d after a second first use, want 1", installs)
	}
	if state := recordedState(t, h.root); state != stateReady {
		t.Fatalf("readiness = %s, want ready", state)
	}
}
