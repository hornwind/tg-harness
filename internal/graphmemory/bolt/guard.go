package bolt

import (
	"fmt"
	"slices"
	"strings"
	"sync"
)

// guardEntry is one identity's lock plus the count of goroutines holding or
// waiting for it. The count is what lets the map drop an identity once
// nobody can observe it: a long-lived writer process sees an unbounded
// number of distinct identities, so an entry per identity forever would
// grow the map without bound.
type guardEntry struct {
	mu   sync.Mutex
	refs int
}

// keyedGuard serializes operations that share an identity key inside the
// one supported writer process: the load/merge/write window of a node or
// entity edge, and the stored-endpoint-check/write window of any
// relationship. In-process serialization is complete protection because one
// writer process per storage target is the supported topology; no
// distributed coordination is needed or permitted. Distinct keys never
// block each other.
//
// Deadlock freedom: every acquisition sorts its keys before taking any
// entry lock, so all callers take any shared subset in one global order. A
// wait cycle would require one caller to hold a larger key while waiting
// for a smaller one, which sorted acquisition never does.
type keyedGuard struct {
	mu    sync.Mutex
	locks map[string]*guardEntry
}

// newKeyedGuard builds an empty guard.
func newKeyedGuard() *keyedGuard {
	return &keyedGuard{locks: make(map[string]*guardEntry)}
}

// guardKey composes one identity key from its parts, each prefixed with its
// byte length. The length prefix is what makes the composition collision
// free: a reader can always tell where one part ends, so no arrangement of
// other parts reproduces the same string. A plain separator would not be
// safe, because a UUID is not charset-checked at this layer and could carry
// the separator itself.
func guardKey(parts ...string) string {
	encoded := make([]string, len(parts))
	for i, part := range parts {
		encoded[i] = fmt.Sprintf("%d:%s", len(part), part)
	}
	return strings.Join(encoded, "|")
}

// Lock acquires every key's lock in sorted key order.
func (g *keyedGuard) Lock(keys ...string) {
	for _, entry := range g.hold(sortedUniqueKeys(keys)) {
		entry.mu.Lock()
	}
}

// Unlock releases every key's lock, in the reverse of the order Lock takes
// them.
func (g *keyedGuard) Unlock(keys ...string) {
	entries := g.release(sortedUniqueKeys(keys))
	for i := len(entries) - 1; i >= 0; i-- {
		entries[i].mu.Unlock()
	}
}

// hold resolves every key's entry, creating missing ones, and registers one
// reference per key before any of them is locked. Holding a reference while
// waiting is what keeps a waiting goroutine's entry alive.
func (g *keyedGuard) hold(keys []string) []*guardEntry {
	g.mu.Lock()
	defer g.mu.Unlock()
	entries := make([]*guardEntry, len(keys))
	for i, key := range keys {
		entry := g.locks[key]
		if entry == nil {
			entry = &guardEntry{}
			g.locks[key] = entry
		}
		entry.refs++
		entries[i] = entry
	}
	return entries
}

// release drops one reference per key and forgets every entry that no
// goroutine holds or waits for. Deleting under the map lock is what keeps
// that safe in both directions: a zero count means no goroutine can still
// reach the entry, and the map lock orders this goroutine's writes before
// the map acquisition of whoever creates the replacement entry, so a fresh
// entry hands out the same happens-before edge the old one would have.
func (g *keyedGuard) release(keys []string) []*guardEntry {
	g.mu.Lock()
	defer g.mu.Unlock()
	entries := make([]*guardEntry, 0, len(keys))
	for _, key := range keys {
		entry := g.locks[key]
		if entry == nil {
			continue
		}
		entries = append(entries, entry)
		entry.refs--
		if entry.refs == 0 {
			delete(g.locks, key)
		}
	}
	return entries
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
