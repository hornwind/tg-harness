package queuepool

import (
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The read-only lookup must never create: probing for a queue's existence
// must not resurrect a removed queue as a side effect.

// P1: a lookup on an absent chat returns not-present and leaves the pool
// untouched.
func TestLookupChatQueue_Absent_NeverCreates(t *testing.T) {
	const chatID = int64(-9200000001)

	before := len(GetQueuePool().GetMap())
	q, ok := GetQueuePool().LookupChatQueue(chatID)

	assert.False(t, ok, "an absent chat must report not-present")
	assert.Nil(t, q)
	assert.Equal(t, before, len(GetQueuePool().GetMap()),
		"the lookup must not create the queue it was probing for")
}

// P2: a lookup on an existing chat returns the exact same queue the
// get-or-create producer returned.
func TestLookupChatQueue_Existing_ReturnsSameQueue(t *testing.T) {
	const chatID = int64(-9200000002)

	created := GetQueuePool().GetChatQueue(chatID)
	q, ok := GetQueuePool().LookupChatQueue(chatID)

	require.True(t, ok, "an existing chat must be found")
	assert.Same(t, created, q, "the lookup must return the same queue instance")
}

// P3: parallel lookups on absent chats create nothing and never panic.
func TestLookupChatQueue_Concurrent_NeverCreates(t *testing.T) {
	base := int64(-9200010000)
	before := len(GetQueuePool().GetMap())

	var wg sync.WaitGroup
	for i := range 16 {
		wg.Add(1)
		go func(chatID int64) {
			defer wg.Done()
			q, ok := GetQueuePool().LookupChatQueue(chatID)
			assert.False(t, ok)
			assert.Nil(t, q)
		}(base + int64(i))
	}
	wg.Wait()

	assert.Equal(t, before, len(GetQueuePool().GetMap()),
		"no concurrent lookup may create a queue")
}
