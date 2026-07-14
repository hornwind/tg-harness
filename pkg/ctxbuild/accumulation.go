package ctxbuild

import (
	"context"
	"fmt"
	"strconv"
)

// CleanupAccumulation clears the accumulation prefix for the given chat.
// Honors context cancellation. Does NOT acquire the per-chat
// lock (not in D3's lock-holding list; StoreAndSwitchContext is atomic per
// bbolt transaction).
func (m *manager) CleanupAccumulation(ctx context.Context, chatID int64) error {
	if ctx.Err() != nil {
		return ctx.Err()
	}

	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := m.repo.GetCtxBucket(bucketName)
	if err != nil {
		return bucketError("cleanup accumulation", chatID, err)
	}
	if ctxBkt == nil {
		return bucketError("cleanup accumulation", chatID,
			fmt.Errorf("context bucket for chat %d is nil; the chat bucket %q does not exist yet, so there is nothing to clean up", chatID, bucketName))
	}

	// nil is equivalent to []*models.Message{} here: StoreAndSwitchContext
	// checks len(ctxMsgs) > 0, and len(nil) == 0 in Go.
	if err := ctxBkt.StoreAndSwitchContext(KeyAccumulationPrefix, nil); err != nil {
		return storeError("cleanup accumulation", chatID,
			fmt.Sprintf("StoreAndSwitchContext %s", KeyAccumulationPrefix), err.Error())
	}

	return nil
}
