package tgrouter

import (
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/queuepool"
)

// queueDepthSnapshot translates the queue pool's state into the depth
// snapshot consumed by the chat_queue_length collector. It is read-only:
// GetMap returns a shallow copy under the pool's read lock and each Size
// read is lock-protected in the queue library, so a scrape never mutates
// queue state and never blocks beyond those O(1) lock windows.
func queueDepthSnapshot() (map[int64]metrics.QueueDepths, error) {
	result := make(map[int64]metrics.QueueDepths)
	for chatID, chatQueue := range queuepool.GetQueuePool().GetMap() {
		result[chatID] = metrics.QueueDepths{
			Inputs:  chatQueue.Inputs.Size(),
			Outputs: chatQueue.Outputs.Size(),
		}
	}
	return result, nil
}
