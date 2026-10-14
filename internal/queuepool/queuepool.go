package queuepool

import (
	"maps"
	"sync"

	"github.com/adrianbrad/queue"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Initialize logger for this package
var log = logging.GetLogger()

const (
	defaultCapacity = 128
)

var defaultQueuePool *QueuePool

func init() {
	defaultQueuePool = &QueuePool{
		defaultCapacity: defaultCapacity,
	}
}

// ChatQueue represents a chat-specific queue with inputs and outputs
type ChatQueue struct {
	Inputs  queue.Queue[*models.Carriage]
	Outputs queue.Queue[*models.Carriage]
}

type QueuePool struct {
	mu              sync.RWMutex
	defaultCapacity int
	ChatQueues      map[int64]*ChatQueue
}

func GetQueuePool() *QueuePool {
	return defaultQueuePool
}

func (qp *QueuePool) GetChatQueue(chatID int64) *ChatQueue {
	qp.mu.Lock()
	defer qp.mu.Unlock()

	if qp.ChatQueues == nil {
		qp.ChatQueues = make(map[int64]*ChatQueue)
		log.Debugf("initialized ChatQueues map")
	}
	if _, ok := qp.ChatQueues[chatID]; !ok {
		qp.ChatQueues[chatID] = &ChatQueue{
			Inputs:  queue.NewBlocking([]*models.Carriage{}, queue.WithCapacity(qp.defaultCapacity)),
			Outputs: queue.NewBlocking([]*models.Carriage{}, queue.WithCapacity(qp.defaultCapacity)),
		}
		log.Infof("created new chat queue for chat %d with capacity %d", chatID, qp.defaultCapacity)
	}
	return qp.ChatQueues[chatID]
}

// removeChatQueue deletes a chat's queue. Deletion is not part of the
// supported surface: it exists for internal lifecycle use only.
func (qp *QueuePool) removeChatQueue(chatID int64) {
	qp.mu.Lock()
	defer qp.mu.Unlock()

	if _, exists := qp.ChatQueues[chatID]; exists {
		delete(qp.ChatQueues, chatID)
		log.Infof("removed chat queue for chat %d", chatID)
	} else {
		log.Debugf("attempted to remove non-existent chat queue for chat %d", chatID)
	}
}

func (qp *QueuePool) GetMap() map[int64]*ChatQueue {
	qp.mu.RLock()
	defer qp.mu.RUnlock()
	result := make(map[int64]*ChatQueue, len(qp.ChatQueues))
	maps.Copy(result, qp.ChatQueues)
	// log.Debugf("retrieved map of %d chat queues", len(result))
	return result
}

// LookupChatQueue returns the chat's queue only if it already exists. Unlike
// GetChatQueue it never creates anything, so callers probing for existence
// cannot resurrect a removed queue as a side effect.
func (qp *QueuePool) LookupChatQueue(chatID int64) (*ChatQueue, bool) {
	qp.mu.RLock()
	defer qp.mu.RUnlock()
	q, ok := qp.ChatQueues[chatID]
	return q, ok
}
