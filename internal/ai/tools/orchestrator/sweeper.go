package orchestrator

import (
	"time"
)

// startCleanup begins the periodic sweep for leaked semaphore entries.
// Semaphore slots are released by the session's deferred cleanup on every
// end path; the sweeper exists only for entries leaked by process crashes.
func (t *Tool) startCleanup() {
	t.wg.Go(func() {
		ticker := time.NewTicker(cleanupInterval)
		defer ticker.Stop()

		for {
			select {
			case <-ticker.C:
				t.doCleanup()
			case <-t.stopCleanup:
				return
			}
		}
	})
}

// doCleanup removes semaphore entries that are both idle and older than
// cleanupAge. An active session holds its channel, so the non-blocking
// acquire test fails and the entry is skipped; the map deletion runs under
// cleanupMu so it cannot race semaphore creation.
func (t *Tool) doCleanup() {
	var toDelete []int64
	var entriesToRelease []*semaphoreEntry

	t.cleanupMu.Lock()
	t.semaphores.Range(func(key, value any) bool {
		entry := value.(*semaphoreEntry)
		if time.Since(entry.createdAt) > cleanupAge {
			select {
			case entry.ch <- struct{}{}:
				// Idle and old: reclaim it.
				toDelete = append(toDelete, key.(int64))
				entriesToRelease = append(entriesToRelease, entry)
			default:
				// Held by an active session: skip.
			}
		}
		return true
	})

	for _, key := range toDelete {
		t.semaphores.Delete(key)
	}
	t.cleanupMu.Unlock()

	// Release after unlocking so the slot is immediately reusable.
	for _, entry := range entriesToRelease {
		<-entry.ch
	}
}
