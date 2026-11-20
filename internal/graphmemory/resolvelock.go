package graphmemory

import (
	"context"
	"fmt"
	"slices"
	"sync"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// identityGuardEntry is one identity's lock plus the count of goroutines
// holding or waiting for it. The count is what lets the map drop an
// identity once nobody can observe it: a long-lived writer process sees an
// unbounded number of distinct names, so an entry per identity forever
// would grow the map without bound.
type identityGuardEntry struct {
	mu   sync.Mutex
	refs int
}

// identityGuard serializes the identity-re-read-then-save window of one
// entity identity inside this process. The window begins immediately
// before the entity batch save. Identity adoption can refresh an embedding
// when the final name or summary differs from the writer's prepared document.
// Entries are reference counted so the map does not grow unbounded, and
// multi-key acquisition sorts and de-duplicates first, so a write naming
// several entities takes shared keys in one global order and cannot
// deadlock against a single-name write.
//
// In-process serialization is complete protection because one writer
// process per storage target is the supported topology. The group is part
// of every key, so the same name in two groups never serializes.
// Acquisition is deliberately not context-aware: a writer queued behind
// another waits for the current holder to release, however long that takes.
type identityGuard struct {
	mu    sync.Mutex
	locks map[string]*identityGuardEntry
}

// newIdentityGuard builds an empty guard.
func newIdentityGuard() *identityGuard {
	return &identityGuard{locks: make(map[string]*identityGuardEntry)}
}

// lockIdentities acquires the guard for every one of names and returns the
// release function, which must run exactly once however the caller's
// critical section ends. Keys are built from groupID and
// normalizeNameExact, the function the resolver matches exact names with,
// so the guard and the resolution agree by construction; sorting and
// de-duplicating the keys keeps a multi-key acquisition deadlock-free and
// keeps a write whose source and target are the same name from taking one
// lock twice.
func (g *identityGuard) lockIdentities(groupID string, names []string) (release func()) {
	keys := make([]string, len(names))
	for i, name := range names {
		keys[i] = identityGuardKey(groupID, normalizeNameExact(name))
	}
	keys = sortedUniqueKeys(keys)
	entries := g.hold(keys)
	for _, entry := range entries {
		entry.mu.Lock()
	}
	return func() {
		for _, entry := range slices.Backward(entries) {
			entry.mu.Unlock()
		}
		g.drop(keys)
	}
}

// hold resolves every key's entry, creating missing ones, and registers one
// reference per key before any of them is locked. Holding a reference while
// waiting is what keeps a waiting goroutine's entry alive.
func (g *identityGuard) hold(keys []string) []*identityGuardEntry {
	g.mu.Lock()
	defer g.mu.Unlock()
	entries := make([]*identityGuardEntry, len(keys))
	for i, key := range keys {
		entry := g.locks[key]
		if entry == nil {
			entry = &identityGuardEntry{}
			g.locks[key] = entry
		}
		entry.refs++
		entries[i] = entry
	}
	return entries
}

// drop releases one reference per key and forgets every entry that no
// goroutine holds or waits for. Deleting under the map lock is what keeps
// that safe in both directions: a zero count means no goroutine can still
// reach the entry, and the map lock orders this goroutine's writes before
// the map acquisition of whoever creates the replacement entry, so a fresh
// entry hands out the same happens-before edge the old one would have.
func (g *identityGuard) drop(keys []string) {
	g.mu.Lock()
	defer g.mu.Unlock()
	for _, key := range keys {
		entry := g.locks[key]
		if entry == nil {
			continue
		}
		entry.refs--
		if entry.refs == 0 {
			delete(g.locks, key)
		}
	}
}

// identityGuardKey composes one identity key from the group and the
// normalized name, each prefixed with its byte length. The length prefix is
// what makes the composition collision free: a reader can always tell where
// one part ends, so no arrangement of group and name values reproduces the
// same string.
func identityGuardKey(groupID, normalizedName string) string {
	return fmt.Sprintf("%d:%s|%d:%s", len(groupID), groupID, len(normalizedName), normalizedName)
}

// sortedUniqueKeys returns a sorted copy of keys with duplicates removed.
// Sorting is what makes multi-key acquisition deadlock-free, because every
// caller takes shared keys in one global order; de-duplication keeps one
// goroutine from taking one mutex twice, which would self-deadlock, and
// from unlocking it twice, which would panic.
func sortedUniqueKeys(keys []string) []string {
	out := slices.Clone(keys)
	slices.Sort(out)
	return slices.Compact(out)
}

// adoptStoredIdentities takes the identity guard for every node name and,
// while it is held, re-reads the stored entities of those names. A node
// whose name now has exactly one stored counterpart is replaced in place by
// that record with the node's own payload merged back over it, so a
// concurrent writer's creation is adopted instead of duplicated and the
// stored summary, creation time and labels are not overwritten by the
// late writer.
//
// The returned release function ends the critical section and must run
// immediately after the caller's entity batch save. The returned map
// carries each replaced node's pre-adoption UUID, so the caller's edges and
// MENTIONS can follow the adopted identity.
//
// The re-read uses NodesByNames. Similarity resolution stays outside the
// window. A changed embedding document is refreshed before the caller saves,
// so another writer of the same identity can wait for that embedding call.
func (g *GraphMemory) adoptStoredIdentities(ctx context.Context, bound boundStorage, nodes []models.EntityNode) (map[string]string, func(), error) {
	names := make([]string, len(nodes))
	for i, node := range nodes {
		names[i] = node.Name
	}
	release := g.identities.lockIdentities(bound.group, names)
	prepared := false
	defer func() {
		if !prepared {
			release()
		}
	}()

	stored, err := bound.ops.queries.NodesByNames(ctx, names)
	if err != nil {
		return nil, nil, err
	}
	byName := make(map[string][]models.EntityNode, len(stored))
	for _, candidate := range stored {
		key := normalizeNameExact(candidate.Name)
		byName[key] = append(byName[key], candidate)
	}

	remap := make(map[string]string)
	for i, node := range nodes {
		matches := byName[normalizeNameExact(node.Name)]
		// An ambiguous name stays as resolved: choosing between several
		// stored identities needs the dedupe call, which cannot run inside
		// this window.
		if len(matches) != 1 || matches[0].UUID == node.UUID {
			continue
		}
		adopted := matches[0]
		// Reuse the prepared vector only if it describes the adopted payload.
		adopted.NameEmbedding = node.NameEmbedding
		mergeTripletPayload(&adopted, node)
		if nodeEmbeddingText(adopted) != nodeEmbeddingText(node) {
			adopted.NameEmbedding = nil
		}
		nodes[i] = adopted
		remap[node.UUID] = adopted.UUID
	}
	if err := g.ensureNodeEmbeddings(ctx, "adopt-stored-identities", nodes); err != nil {
		return nil, nil, err
	}
	prepared = true
	return remap, release, nil
}

// remapEdgeEndpoints rewrites every entity edge endpoint whose identity was
// replaced by an adopted stored entity.
func remapEdgeEndpoints(edges []models.EntityEdge, remap map[string]string) {
	if len(remap) == 0 {
		return
	}
	for i := range edges {
		if uuid, ok := remap[edges[i].SourceNodeUUID]; ok {
			edges[i].SourceNodeUUID = uuid
		}
		if uuid, ok := remap[edges[i].TargetNodeUUID]; ok {
			edges[i].TargetNodeUUID = uuid
		}
	}
}

// remapMentionTargets rewrites every MENTIONS target whose identity was
// replaced by an adopted stored entity.
func remapMentionTargets(edges []models.MentionsEdge, remap map[string]string) {
	if len(remap) == 0 {
		return
	}
	for i := range edges {
		if uuid, ok := remap[edges[i].TargetNodeUUID]; ok {
			edges[i].TargetNodeUUID = uuid
		}
	}
}
