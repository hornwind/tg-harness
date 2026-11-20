package graphmemory

// Pinned-server integration gate for the graph-tools engine surfaces. The
// file rides the in-package hardening harness (hardeningGuard,
// newHardeningEnv, uniqueGroup, scriptedLLM, fakeEmbedder) against the
// server pin recorded in features/graph-pkg/evidence/capability-gate.md:
// the guard skips with both env names when the environment is absent and
// hard-fails on a digest mismatch. Generation stays scripted from the
// committed parity corpus, so the gate never needs an API key; what it
// pins is real server semantics only. Tests share one container and a
// drop-all teardown, so nothing here calls t.Parallel.

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// liveEpisodeUUIDs are caller-supplied episode UUIDs for the gate roster.
// The charset keeps every raw-read literal inline-safe.
const (
	liveReconnectUUID = "aaaa0000000040008000000000000001"
	liveHookUUID      = "aaaa0000000040008000000000000004"
	liveCancelUUID    = "aaaa0000000040008000000000000005"
)

// liveEpisodeReq builds one scripted add request for the group, carrying
// the caller's episode UUID, mirroring the hardening fixture content the
// corpus fixtures were recorded against.
func liveEpisodeReq(group, uuid string) AddEpisodeRequest {
	reference := time.Date(2026, 2, 1, 8, 30, 0, 123456000, time.UTC)
	return AddEpisodeRequest{
		Name:              "live-gate-episode",
		Content:           "Lin: I parked my bicycle at Vondelpark last Tuesday.",
		Source:            models.SourceMessage,
		SourceDescription: "fixture conversation",
		ReferenceTime:     &reference,
		EpisodeUUID:       &uuid,
		GroupID:           &group,
	}
}

// liveEpisodeRows counts the episodes carrying one UUID under a group's
// graph key, through a raw read after readiness.
func liveEpisodeRows(t *testing.T, env *hardeningEnv, group, uuid string) int {
	t.Helper()
	rows := env.raw(group, fmt.Sprintf("MATCH (e:Episodic {uuid: '%s'}) RETURN e.uuid AS uuid", uuid))
	return len(rows)
}

// liveHook stands in for the journal's marker callback at the engine
// level: it counts fires and can observe real server state at fire time.
type liveHook struct {
	calls  int
	atFire func()
}

func (h *liveHook) call(_ context.Context) error {
	h.calls++
	if h.atFire != nil {
		h.atFire()
	}
	return nil
}

// A supplied UUID truly persists server-side: a second root (fresh
// connection) reads the episode back with its stored content, and a
// re-add of the same UUID through that second root returns the stored
// name and content (the get half of get-or-create against real MERGE
// state) with the UUID unchanged.
func TestIntegration_GraphToolsSuppliedUUIDPersistsAcrossReconnect(t *testing.T) {
	group := uniqueGroup(t)
	env := newHardeningEnv(t, group)

	req := liveEpisodeReq(group, liveReconnectUUID)
	res, err := env.g.AddEpisode(t.Context(), req)
	if err != nil {
		t.Fatalf("AddEpisode: %v", err)
	}
	if res.Episode.UUID != liveReconnectUUID {
		t.Fatalf("episode UUID = %q, want the caller's %q unchanged", res.Episode.UUID, liveReconnectUUID)
	}

	root2, err := driver.New(driver.Config{
		Addr: env.addr, VectorDimension: hardeningDim, Metric: "cosine",
		ConnectTimeout: 5 * time.Second, ReadTimeout: 5 * time.Second,
		WriteTimeout: 5 * time.Second, QueryTimeout: 10 * time.Second,
	})
	if err != nil {
		t.Fatalf("second root: %v", err)
	}
	// Close the second root before the harness teardown client verifies
	// the server ends empty, or the verify step races an open connection.
	t.Cleanup(func() { _ = root2.Close() })
	g2, err := New(falkorStorageFor(root2), &scriptedLLM{responses: map[string]string{
		"ExtractedEntities":  corpusResponse(t, corpusModels, "nodes_valid"),
		"ExtractedEdges":     corpusResponse(t, corpusModels, "edges_valid"),
		"EdgeTimestamps":     corpusResponse(t, corpusModels, "ts_naive"),
		"NodeResolutions":    corpusResponse(t, corpusModels, "dedupe_nodes_no_duplicates"),
		"EdgeDuplicate":      corpusResponse(t, corpusModels, "dedupe_edges_none"),
		"SummarizedEntities": corpusResponse(t, corpusModels, "summaries_valid"),
	}}, &fakeEmbedder{}, nil, Config{
		GroupID:                group,
		StoreRawEpisodeContent: true,
		Clock:                  fixedClock{at: time.Date(2026, 3, 1, 12, 0, 0, 0, time.UTC)},
		UUIDs:                  &sequenceUUIDs{},
	})
	if err != nil {
		t.Fatalf("New over the second root: %v", err)
	}

	stored, err := root2.View(&group).Episodes().GetByUUID(t.Context(), liveReconnectUUID)
	if err != nil {
		t.Fatalf("read through the second root: %v", err)
	}
	if stored.UUID != liveReconnectUUID || stored.Content != req.Content {
		t.Fatalf("stored episode = %q/%q, want the caller UUID with stored content %q", stored.UUID, stored.Content, req.Content)
	}

	renamed := liveEpisodeReq(group, liveReconnectUUID)
	renamed.Name = "caller-renamed"
	renamed.Content = "caller-rewritten content"
	res2, err := g2.AddEpisode(t.Context(), renamed)
	if err != nil {
		t.Fatalf("re-add through the second root: %v", err)
	}
	if res2.Episode.UUID != liveReconnectUUID {
		t.Fatalf("re-add UUID = %q, want the caller's %q", res2.Episode.UUID, liveReconnectUUID)
	}
	if res2.Episode.Name != req.Name || res2.Episode.Content != req.Content {
		t.Fatalf("re-add adopted caller name/content (%q/%q), want the stored %q/%q",
			res2.Episode.Name, res2.Episode.Content, req.Name, req.Content)
	}
}

// Resolve-then-delete against the server: the raw row is gone after
// Deleted=1, a repeat call answers the idempotent Deleted=0 miss, and a
// UUID owned by another group answers Deleted=0 while that group's raw
// query still observes the edge (physical scoping, not a query
// predicate).
func TestIntegration_GraphToolsScopedEdgeDeleteReal(t *testing.T) {
	groupA := uniqueGroup(t)
	groupB := fmt.Sprintf("%sb", groupA)
	env := newHardeningEnv(t, groupA)

	if _, err := env.add(groupA); err != nil {
		t.Fatalf("add A: %v", err)
	}
	if _, err := env.add(groupB); err != nil {
		t.Fatalf("add B: %v", err)
	}

	edgeMatch := "MATCH ()-[e:RELATES_TO]->() RETURN e.uuid AS uuid"
	rowsA := env.raw(groupA, edgeMatch)
	if len(rowsA) == 0 {
		t.Fatal("the scripted add must persist RELATES_TO edges in group A")
	}
	edgeUUID, _ := rowsA[0]["uuid"].(string)
	if edgeUUID == "" {
		t.Fatalf("edge row carries no uuid: %v", rowsA[0])
	}

	edgeByUUID := "MATCH ()-[e:RELATES_TO {uuid: '%s'}]->() RETURN e.uuid AS uuid"
	res, err := env.g.DeleteEntityEdge(t.Context(), &groupA, edgeUUID)
	if err != nil {
		t.Fatalf("DeleteEntityEdge: %v", err)
	}
	if res.Deleted != 1 {
		t.Fatalf("first delete Deleted = %d, want 1", res.Deleted)
	}
	// The fixture creates several edges; exactly the deleted UUID's row
	// must be gone.
	if rows := env.raw(groupA, fmt.Sprintf(edgeByUUID, edgeUUID)); len(rows) != 0 {
		t.Fatalf("the deleted edge row is still observable in group A: %v", rows)
	}

	again, err := env.g.DeleteEntityEdge(t.Context(), &groupA, edgeUUID)
	if err != nil {
		t.Fatalf("repeat DeleteEntityEdge: %v", err)
	}
	if again.Deleted != 0 {
		t.Fatalf("repeat delete Deleted = %d, want the idempotent 0 miss", again.Deleted)
	}

	rowsB := env.raw(groupB, edgeMatch)
	if len(rowsB) == 0 {
		t.Fatal("group B must hold its own RELATES_TO edge")
	}
	otherUUID, _ := rowsB[0]["uuid"].(string)
	if otherUUID == "" {
		t.Fatalf("group B edge row carries no uuid: %v", rowsB[0])
	}

	cross, err := env.g.DeleteEntityEdge(t.Context(), &groupA, otherUUID)
	if err != nil {
		t.Fatalf("cross-scope DeleteEntityEdge: %v", err)
	}
	if cross.Deleted != 0 {
		t.Fatalf("cross-scope delete Deleted = %d, want 0 for another group's edge", cross.Deleted)
	}
	if rows := env.raw(groupB, edgeMatch); len(rows) == 0 {
		t.Fatal("the cross-scope call must leave group B's edge row in place")
	}
}

// Nodes exist physically under two graph keys; hydrating by UUID inside
// group A returns only A's nodes, never B's, and the absent B node is the
// missing-node signal against a real index-backed read while a raw query
// proves the server holds it under B's key.
func TestIntegration_GraphToolsScopedHydrationReal(t *testing.T) {
	groupA := uniqueGroup(t)
	groupB := fmt.Sprintf("%sb", groupA)
	env := newHardeningEnv(t, groupA)

	if _, err := env.add(groupA); err != nil {
		t.Fatalf("add A: %v", err)
	}
	if _, err := env.add(groupB); err != nil {
		t.Fatalf("add B: %v", err)
	}

	entityUUIDs := func(group string) []string {
		rows := env.raw(group, "MATCH (n:Entity) RETURN n.uuid AS uuid")
		uuids := make([]string, 0, len(rows))
		for _, row := range rows {
			uuids = append(uuids, row["uuid"].(string))
		}
		return uuids
	}
	uuidsA := entityUUIDs(groupA)
	uuidsB := entityUUIDs(groupB)
	if len(uuidsA) == 0 || len(uuidsB) == 0 {
		t.Fatalf("both groups must hold Entity nodes, got %d and %d", len(uuidsA), len(uuidsB))
	}

	probe := append(slices.Clone(uuidsA), uuidsB[0])
	nodes, err := env.g.GetNodesByUUIDs(t.Context(), groupA, probe)
	if err != nil {
		t.Fatalf("GetNodesByUUIDs: %v", err)
	}
	for _, node := range nodes {
		if !slices.Contains(uuidsA, node.UUID) {
			t.Fatalf("hydration returned %q, which is not one of group A's nodes", node.UUID)
		}
	}
	if slices.ContainsFunc(nodes, func(n models.EntityNode) bool { return n.UUID == uuidsB[0] }) {
		t.Fatalf("hydration leaked group B's node %q into group A's result", uuidsB[0])
	}
	if len(nodes) == 0 {
		t.Fatal("hydration must answer group A's own nodes")
	}

	control := env.raw(groupB, fmt.Sprintf("MATCH (n:Entity {uuid: '%s'}) RETURN n.uuid AS uuid", uuidsB[0]))
	if len(control) != 1 {
		t.Fatalf("group B must provably hold the absent node under its own key, got %d rows", len(control))
	}
}

// At hook time a raw read observes zero Episodic nodes in the fresh graph
// key: no semantic write precedes the hook even though readiness and
// index setup have run (DDL creates indexes, not nodes). After success
// the episode exists and the hook fired exactly once.
func TestIntegration_GraphToolsHookBeforeFirstRealWrite(t *testing.T) {
	group := uniqueGroup(t)
	env := newHardeningEnv(t, group)

	hook := &liveHook{atFire: func() {
		if rows := env.raw(group, "MATCH (e:Episodic) RETURN e.uuid AS uuid"); len(rows) != 0 {
			t.Errorf("hook observed %d Episodic nodes before the first semantic write, want zero: %v", len(rows), rows)
		}
	}}
	req := liveEpisodeReq(group, liveHookUUID)
	req.BeforePersist = hook.call
	if _, err := env.g.AddEpisode(t.Context(), req); err != nil {
		t.Fatalf("AddEpisode: %v", err)
	}
	if hook.calls != 1 {
		t.Fatalf("hook fired %d times, want exactly once", hook.calls)
	}
	if rows := liveEpisodeRows(t, env, group, liveHookUUID); rows != 1 {
		t.Fatalf("episode rows after success = %d, want 1", rows)
	}
}

// The hook returns nil after canceling the job context: the surfaced
// error is cancellation-kind, the hook fired once, and two independent
// post-hoc reads (fresh context through the root, second connection
// through the teardown client) agree on what the server holds — the
// canceled write may or may not have committed, so the verdict comes
// only from rereading, never from asserting existence or absence.
func TestIntegration_GraphToolsCancelAfterBoundaryReal(t *testing.T) {
	group := uniqueGroup(t)
	env := newHardeningEnv(t, group)

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	hook := &liveHook{atFire: cancel}
	req := liveEpisodeReq(group, liveCancelUUID)
	req.BeforePersist = hook.call
	_, err := env.g.AddEpisode(ctx, req)
	if err == nil {
		t.Fatal("dispatch on an already-canceled context must surface an error")
	}
	if !errors.Is(err, context.Canceled) {
		gErr, ok := errors.AsType[*grapherr.Error](err)
		if !ok || gErr.Kind != grapherr.KindCancelled {
			t.Fatalf("error = %+v, want a cancellation-kind failure", err)
		}
	}
	if hook.calls != 1 {
		t.Fatalf("hook fired %d times, want exactly once", hook.calls)
	}

	match := fmt.Sprintf("MATCH (e:Episodic {uuid: '%s'}) RETURN e.uuid AS uuid", liveCancelUUID)
	first := liveEpisodeRows(t, env, group, liveCancelUUID)

	result, err := env.client.SelectGraph(env.view(group).GraphKey()).Query(match, nil, nil)
	if err != nil {
		t.Fatalf("independent client read: %v", err)
	}
	second := 0
	for result.Next() {
		second++
	}
	if first != second {
		t.Fatalf("the two post-hoc reads disagree: root saw %d rows, teardown client saw %d", first, second)
	}
}
