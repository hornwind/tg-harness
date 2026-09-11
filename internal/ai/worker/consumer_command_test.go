package worker

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/adrianbrad/queue"
	"github.com/hornwind/tg-harness/internal/commands"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// stubCommand is a registry fixture for the dispatch tests. The real
// compact command is deliberately never dispatched here: its lazy
// production default would call msghandler.GetMessageHandler(), which is
// nil in the worker test binary.
type stubCommand struct {
	mu      sync.Mutex
	called  int
	gotReq  commands.Request
	reply   string
	execErr error
}

func (s *stubCommand) Name() string        { return testStubName }
func (s *stubCommand) Description() string { return "stub for dispatch tests" }

func (s *stubCommand) Execute(_ context.Context, req commands.Request) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.called++
	s.gotReq = req
	return s.reply, s.execErr
}

const testStubName = "dispatchtest"

var testStub = &stubCommand{reply: "stub says hi"}

// The registry is frozen after init, so test registration is also init-time.
func init() { commands.Register(testStub) }

func TestMsgRuler_Command_DispatchesAndReplies(t *testing.T) {
	const chatID = int64(880111)
	carriage := &models.Carriage{
		MsgType:   models.MsgTypeCommand,
		ChatID:    chatID,
		Recipient: "rcpt-1",
		Msg:       models.NewMessage(false, 7, "alice", "user", testStubName, "extra words", ""),
	}
	mr := &MessageRuler{
		chatID:          chatID,
		accumulationLim: new(int64),
		lastAnswer:      new(time.Time),
		triggerCh:       make(chan struct{}, 1),
		queue: &queuepool.ChatQueue{
			Inputs:  queue.NewBlocking([]*models.Carriage{carriage}, queue.WithCapacity(1)),
			Outputs: &fakeQueue{},
		},
	}

	require.NoError(t, mr.msgRuler(t.Context()))

	// Command saw the request built from the carriage
	testStub.mu.Lock()
	assert.Equal(t, 1, testStub.called)
	assert.Equal(t, chatID, testStub.gotReq.ChatID)
	assert.Equal(t, "alice", testStub.gotReq.Username)
	assert.Equal(t, "extra words", testStub.gotReq.Payload)
	testStub.mu.Unlock()

	// Reply carriage shape
	out := mr.queue.Outputs.(*fakeQueue)
	require.Equal(t, 1, out.offerCalled)
	got := out.offered[0]
	assert.Equal(t, models.MsgTypeIntervalResponse, got.MsgType)
	assert.Equal(t, chatID, got.ChatID)
	assert.Equal(t, "rcpt-1", got.Recipient)
	require.NotNil(t, got.Msg, "nil Msg is silently dropped by handleQueueResponse")
	assert.Equal(t, "assistant", got.Msg.Role)
	assert.Equal(t, "stub says hi", got.Msg.Text)

	// No fall-through: trigger channel not signaled, accumulation untouched
	assert.Len(t, mr.triggerCh, 0)
}

func TestMsgRuler_Command_ExecuteErrorBecomesReply(t *testing.T) {
	const chatID = int64(880112)
	carriage := &models.Carriage{
		MsgType:   models.MsgTypeCommand,
		ChatID:    chatID,
		Recipient: "rcpt-2",
		Msg:       models.NewMessage(false, 8, "bob", "user", testStubName, "", ""),
	}
	mr := &MessageRuler{
		chatID:          chatID,
		accumulationLim: new(int64),
		lastAnswer:      new(time.Time),
		triggerCh:       make(chan struct{}, 1),
		queue: &queuepool.ChatQueue{
			Inputs:  queue.NewBlocking([]*models.Carriage{carriage}, queue.WithCapacity(1)),
			Outputs: &fakeQueue{},
		},
	}

	testStub.mu.Lock()
	testStub.execErr = errors.New("boom")
	testStub.mu.Unlock()
	defer func() {
		testStub.mu.Lock()
		testStub.execErr = nil
		testStub.mu.Unlock()
	}()

	// The Execute error is consumed into the reply; msgRuler returns nil.
	require.NoError(t, mr.msgRuler(t.Context()))

	out := mr.queue.Outputs.(*fakeQueue)
	require.Equal(t, 1, out.offerCalled)
	got := out.offered[0]
	assert.Equal(t, models.MsgTypeIntervalResponse, got.MsgType)
	require.NotNil(t, got.Msg)
	assert.Equal(t, "boom", got.Msg.Text)
	assert.Len(t, mr.triggerCh, 0)
}

func TestMsgRuler_Command_RegistryMiss_DropsSilently(t *testing.T) {
	const chatID = int64(880113)
	carriages := []*models.Carriage{
		{
			MsgType:   models.MsgTypeCommand,
			ChatID:    chatID,
			Recipient: "rcpt-3",
			Msg:       models.NewMessage(false, 9, "carol", "user", "nosuchcmd", "", ""),
		},
		// Nil Msg must not panic: the empty name misses the lookup.
		{
			MsgType:   models.MsgTypeCommand,
			ChatID:    chatID,
			Recipient: "rcpt-3",
		},
	}
	mr := &MessageRuler{
		chatID:          chatID,
		accumulationLim: new(int64),
		lastAnswer:      new(time.Time),
		triggerCh:       make(chan struct{}, 2),
		queue: &queuepool.ChatQueue{
			Inputs:  queue.NewBlocking(carriages, queue.WithCapacity(2)),
			Outputs: &fakeQueue{},
		},
	}

	for range 2 {
		require.NoError(t, mr.msgRuler(t.Context()))
	}

	out := mr.queue.Outputs.(*fakeQueue)
	assert.Equal(t, 0, out.offerCalled)
	assert.Len(t, mr.triggerCh, 0)
}
