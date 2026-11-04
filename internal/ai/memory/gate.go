package memory

import (
	"context"
	"fmt"
	"sync"

	"github.com/hornwind/tg-harness/pkg/logging"
)

// MutationBlocklist is the shared blocked-chat source. The startup scan
// seeds it (needs-reconciliation and corrupt rows), runtime quarantine
// transitions add to it, and Submit admission and the mutation gate both
// consult it. Implemented by the scheduler's blocked-chat registry.
type MutationBlocklist interface {
	MutationsBlocked(chatID int64) bool
}

// The scheduler's blocked registry satisfies the blocklist seam directly.
var _ MutationBlocklist = (*scheduler)(nil)

// mutationGate serializes mutations per chat. Worker AddEpisode attempts
// and synchronous delete_entity_edge calls share one gate object; a held
// chat blocks every other mutation for that chat. Reads never touch this
// gate.
//
// The gate orders client calls only. It cannot revoke or order an
// already-dispatched remote graph command: after Release frees the chat,
// a command the engine already dispatched may still commit on the server.
// Callers that need an honest outcome for that window report it as
// unknown rather than assuming the release ordered the server.
//
// Concurrency map — every shared field and its happens-before edge:
//   - mu guards closed and entries; both blocked checks — admission and
//     the post-acquire recheck — also run under mu so a blocked chat is
//     refused even when its token is momentarily free (lock order is
//     one-way: gate mu before the blocklist's lock; the blocklist
//     implementation never calls back into the gate).
//   - entries[chatID] is the per-chat cap-1 token channel: one buffered
//     token means free; a goroutine blocked on receive is a queued waiter
//     and Go channels serve blocked receivers FIFO, so a queued delete
//     does not starve behind later worker attempts.
//   - chatClaim.mu guards its released flag; its callbacks WaitGroup
//     pairs Add (TrackCallback, strictly before Release) with Done and
//     the Wait inside Release.
type mutationGate struct {
	mu      sync.Mutex
	closed  bool
	entries map[int64]chan struct{} // per-chat cap-1 token channel; one buffered token = free
	blocked MutationBlocklist
}

// newMutationGate builds the gate over the service's blocked-chat source.
// A nil blocklist is a programming error: the constructor returns nil and
// logs, because the signature carries no error — callers must pass the
// service's real blocked registry, never a nil interface.
func newMutationGate(blocked MutationBlocklist) *mutationGate {
	if blocked == nil {
		logging.GetLogger().
			WithString("component", "graphmemory-gate").
			Error("mutation gate construction failed: the blocked-chat source is nil; pass the scheduler's blocked-chat registry")
		return nil
	}
	return &mutationGate{
		entries: make(map[int64]chan struct{}),
		blocked: blocked,
	}
}

// Acquire blocks until the chat is free, the context is done, or
// admission is refused. Refusal (blocked chat or closed gate) is checked
// under the gate mutex before waiting, so a needs-reconciliation or
// corrupt chat never admits a delete or a new worker attempt even when
// the chat is momentarily free.
//
// The blocked state is checked again after the token is received: a
// runtime quarantine transition or a startup-installed block can land
// while a waiter is parked on the token, and without the recheck that
// waiter would proceed to an engine call on a chat that must refuse
// mutations. Admission refusal stops new entrants; the recheck catches
// the ones already waiting, and a waiter it refuses hands the token to
// the next waiter before failing, so no engine call can happen and
// nobody starves. Gate closure is deliberately not rechecked after
// admission: a caller already admitted keeps its drain semantics across
// a close that happens while it waits.
func (g *mutationGate) Acquire(ctx context.Context, chatID int64) (*chatClaim, error) {
	if ctx == nil {
		ctx = context.TODO()
	}
	g.mu.Lock()
	if g.closed {
		g.mu.Unlock()
		return nil, fmt.Errorf("mutation gate: the memory service is shutting down; chat %d mutations are refused, retry after the service restarts", chatID)
	}
	if g.blocked.MutationsBlocked(chatID) {
		g.mu.Unlock()
		logging.GetLogger().
			WithString("component", "graphmemory-gate").
			WithInt64("chat_id", chatID).
			Warn("mutation refused: chat is blocked pending journal reconciliation")
		return nil, fmt.Errorf("mutation gate: chat %d is blocked by a needs-reconciliation or corrupt journal row; mutations and new submissions are refused until an operator reconciles the journal", chatID)
	}
	token, ok := g.entries[chatID]
	if !ok {
		token = make(chan struct{}, 1)
		token <- struct{}{}
		g.entries[chatID] = token
	}
	g.mu.Unlock()
	select {
	case <-token:
	case <-ctx.Done():
		// The canceled waiter never consumed the token, so the next
		// waiter is not starved by an aborted acquisition.
		return nil, fmt.Errorf("mutation gate: gave up waiting for chat %d to become free: %w", chatID, ctx.Err())
	}
	// The chat may have become blocked while this caller waited: a
	// runtime quarantine transition lands while a worker holds the chat's
	// token, and a startup-blocked chat can appear between the admission
	// check and the token handoff. Recheck under the gate mutex (same
	// one-way lock order) and, on refusal, hand the token straight to the
	// next waiter so nobody starves. Only the blocked state is rechecked:
	// a caller already admitted keeps its drain semantics across a close
	// that happens while it waits.
	g.mu.Lock()
	blockedNow := g.blocked.MutationsBlocked(chatID)
	g.mu.Unlock()
	if blockedNow {
		token <- struct{}{}
		logging.GetLogger().
			WithString("component", "graphmemory-gate").
			WithInt64("chat_id", chatID).
			Warn("mutation refused: chat is blocked pending journal reconciliation")
		return nil, fmt.Errorf("mutation gate: chat %d is blocked by a needs-reconciliation or corrupt journal row; mutations and new submissions are refused until an operator reconciles the journal", chatID)
	}
	logging.GetLogger().
		WithString("component", "graphmemory-gate").
		WithInt64("chat_id", chatID).
		Debug("mutation gate claim acquired")
	return &chatClaim{chatID: chatID, token: token}, nil
}

// Close refuses new acquisitions. Held claims still Release normally so
// the service close path can drain them. Idempotent.
func (g *mutationGate) Close() {
	g.mu.Lock()
	g.closed = true
	g.mu.Unlock()
	logging.GetLogger().
		WithString("component", "graphmemory-gate").
		Info("mutation gate closed: new mutations are refused, held claims still release")
}

// shuttingDown reports whether the gate has stopped admitting; the
// scheduler uses it to classify a refused acquisition raised before any
// engine call was made.
func (g *mutationGate) shuttingDown() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.closed
}

// chatClaim is one held per-chat mutation ticket. Exactly one holder per
// chat at any time.
type chatClaim struct {
	chatID    int64
	token     chan struct{}
	callbacks sync.WaitGroup
	mu        sync.Mutex
	released  bool
}

// TrackCallback brackets one engine-invoked callback (the journal
// BeforePersist marker commit). Call it when dispatching the engine call
// and invoke the returned done function when the call has fully returned.
// Release waits for every tracked callback before freeing the chat, so
// tracking after Release has started is a programming error (the WaitGroup
// would be reused before its Wait returned).
func (c *chatClaim) TrackCallback() (done func()) {
	c.callbacks.Add(1)
	return c.callbacks.Done
}

// Release frees the chat for the next mutation. It first waits for every
// tracked callback to quiesce — community writes and the marker hook run
// inside the engine call, and a claim is only safe to hand over once no
// old callback can later dispatch — then returns the token. Release does
// not cancel an already-dispatched remote command; that command may
// complete on the server after the gate is free. Double release panics
// (programmer error).
func (c *chatClaim) Release() {
	c.mu.Lock()
	if c.released {
		c.mu.Unlock()
		panic(fmt.Sprintf("mutation gate: chat %d claim released twice; exactly one Release per Acquire", c.chatID))
	}
	c.released = true
	c.mu.Unlock()
	c.callbacks.Wait()
	// The slot is guaranteed free because this claim held the only
	// token; a plain send can never block and hands the token to the
	// longest-queued waiter (or the buffer) in FIFO order.
	c.token <- struct{}{}
}
