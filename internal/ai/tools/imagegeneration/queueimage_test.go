package imagegeneration

import (
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/adrianbrad/queue"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// testQueueSource returns real blocking queues for each chat.
type testQueueSource struct {
	mu       sync.Mutex
	capacity int
	queues   map[int64]*queuepool.ChatQueue
}

func newTestQueueSource(capacity int) *testQueueSource {
	return &testQueueSource{
		capacity: capacity,
		queues:   make(map[int64]*queuepool.ChatQueue),
	}
}

func (s *testQueueSource) GetChatQueue(chatID int64) *queuepool.ChatQueue {
	s.mu.Lock()
	defer s.mu.Unlock()
	if chatQueue, ok := s.queues[chatID]; ok {
		return chatQueue
	}
	chatQueue := &queuepool.ChatQueue{
		Inputs:  queue.NewBlocking([]*models.Carriage{}, queue.WithCapacity(s.capacity)),
		Outputs: queue.NewBlocking([]*models.Carriage{}, queue.WithCapacity(s.capacity)),
	}
	s.queues[chatID] = chatQueue
	return chatQueue
}

// nilChatQueueSource simulates a source that cannot resolve a queue.
type nilChatQueueSource struct{}

func (nilChatQueueSource) GetChatQueue(int64) *queuepool.ChatQueue { return nil }

// drainQueue removes and returns every element currently in a queue.
func drainQueue[T comparable](t *testing.T, q queue.Queue[T]) []T {
	t.Helper()
	var items []T
	for !q.IsEmpty() {
		item, err := q.Get()
		require.NoError(t, err)
		items = append(items, item)
	}
	return items
}

// waitForQueueSize waits until a queue reaches the expected size.
func waitForQueueSize[T comparable](t *testing.T, q queue.Queue[T], want int) {
	t.Helper()
	require.Eventually(t, func() bool {
		return q.Size() == want
	}, 3*time.Second, 5*time.Millisecond, "queue did not reach size %d", want)
}

func TestEnqueueImageDelivery_Success(t *testing.T) {
	source := newTestQueueSource(8)
	chatID := int64(42)
	paths := []string{"/images/a.png", "/images/b.png", "/images/c.webp"}

	err := enqueueImageDelivery(source, chatID, paths)
	require.NoError(t, err)

	chatQueue := source.GetChatQueue(chatID)
	require.Equal(t, 1, chatQueue.Outputs.Size())
	require.Equal(t, 1, chatQueue.Inputs.Size())

	outputs := drainQueue(t, chatQueue.Outputs)
	require.Len(t, outputs, 1)
	output := outputs[0]
	assert.Equal(t, chatID, output.ChatID)
	assert.Equal(t, models.MsgType("output_images"), output.MsgType)
	assert.Equal(t, paths, output.Images)
	require.NotNil(t, output.Msg)
	assert.Equal(t, "assistant", output.Msg.Role)
	assert.Equal(t, ImageGeneratorIdentity, output.Msg.Username)
	assert.Equal(t, "Image generation successful: 3 images delivered. Saved files: /images/a.png, /images/b.png, /images/c.webp.", output.Msg.Text)
	assert.Empty(t, output.Files)

	inputs := drainQueue(t, chatQueue.Inputs)
	require.Len(t, inputs, 1)
	note := inputs[0]
	assert.Equal(t, chatID, note.ChatID)
	assert.Equal(t, models.MsgType("mention"), note.MsgType)
	require.NotNil(t, note.Msg)
	assert.Equal(t, "assistant", note.Msg.Role)
	assert.Equal(t, output.Msg.Text, note.Msg.Text)
	for _, path := range paths {
		assert.Contains(t, output.Msg.Text, path)
		assert.Contains(t, note.Msg.Text, path)
	}
	assert.Empty(t, note.Images)
}

func TestEnqueueImageDelivery_SingleImageUsesSingularText(t *testing.T) {
	source := newTestQueueSource(8)

	err := enqueueImageDelivery(source, 43, []string{"/images/a.png"})
	require.NoError(t, err)

	outputs := drainQueue(t, source.GetChatQueue(43).Outputs)
	require.Len(t, outputs, 1)
	assert.Equal(t, "Image generation successful: 1 image delivered. Saved files: /images/a.png.", outputs[0].Msg.Text)
	assert.NotContains(t, outputs[0].Msg.Text, "1 images")
}

// TestEnqueueImageDelivery_OutputBeforeSuccessNote proves ordering: when the
// output queue is full, the success note is never written.
func TestEnqueueImageDelivery_OutputBeforeSuccessNote(t *testing.T) {
	source := newTestQueueSource(1)
	chatID := int64(44)
	chatQueue := source.GetChatQueue(chatID)
	require.NoError(t, chatQueue.Outputs.Offer(&models.Carriage{ChatID: chatID}))

	err := enqueueImageDelivery(source, chatID, []string{"/images/a.png"})
	require.Error(t, err)
	assert.ErrorIs(t, err, queue.ErrQueueIsFull)
	assert.Equal(t, 0, chatQueue.Inputs.Size(), "success note must not be written before output delivery succeeds")
	assert.Equal(t, 1, chatQueue.Outputs.Size())

	chatQueue.Outputs.Reset()
	err = enqueueImageDelivery(source, chatID, []string{"/images/a.png"})
	require.NoError(t, err)
	assert.Equal(t, 1, chatQueue.Outputs.Size())
	assert.Equal(t, 1, chatQueue.Inputs.Size())
}

func TestEnqueueImageDelivery_RoutesByExactChatID(t *testing.T) {
	source := newTestQueueSource(8)

	require.NoError(t, enqueueImageDelivery(source, 45, []string{"/images/a.png"}))

	assert.Equal(t, 1, source.GetChatQueue(45).Outputs.Size())
	assert.Equal(t, 1, source.GetChatQueue(45).Inputs.Size())
	assert.Equal(t, 0, source.GetChatQueue(46).Outputs.Size())
	assert.Equal(t, 0, source.GetChatQueue(46).Inputs.Size())
}

func TestEnqueueToolNotice_WireContract(t *testing.T) {
	source := newTestQueueSource(8)
	chatID := int64(47)

	err := EnqueueToolNotice(source, chatID, "image_generator: image generation failed (unknown).")
	require.NoError(t, err)

	chatQueue := source.GetChatQueue(chatID)
	assert.Equal(t, 0, chatQueue.Outputs.Size(), "a failure notice must not create an output carriage")

	notices := drainQueue(t, chatQueue.Inputs)
	require.Len(t, notices, 1)
	notice := notices[0]
	assert.Equal(t, models.MsgType("tool_notice"), notice.MsgType)
	assert.Equal(t, "tool_notice", string(notice.MsgType))
	assert.Equal(t, chatID, notice.ChatID)
	require.NotNil(t, notice.Msg)
	assert.Equal(t, "assistant", notice.Msg.Role)
	assert.Equal(t, ImageGeneratorIdentity, notice.Msg.Username)
	assert.Contains(t, notice.Msg.Text, "image_generator")
	assert.Empty(t, notice.Images)
}

func TestEnqueueToolNotice_InputFullReturnsSentinel(t *testing.T) {
	source := newTestQueueSource(1)
	chatID := int64(48)
	chatQueue := source.GetChatQueue(chatID)
	require.NoError(t, chatQueue.Inputs.Offer(&models.Carriage{ChatID: chatID}))

	err := EnqueueToolNotice(source, chatID, "notice")
	require.Error(t, err)
	assert.ErrorIs(t, err, queue.ErrQueueIsFull)
}

func TestNoticeHelpers_LimitsAndTruncation(t *testing.T) {
	assert.Equal(t, "image_generator", ImageGeneratorIdentity)
	assert.Equal(t, 1000, MaxNoticeRunes)
	assert.Equal(t, 300, MaxNoticeDetailRunes)

	assert.Equal(t, "abc", TruncateRunes("abc", 3))
	assert.Equal(t, "abc...", TruncateRunes("abcdef", 3))
	assert.Equal(t, "éé...", TruncateRunes("éééé", 2), "truncation must count runes, not bytes")

	detail := TruncateRunes(longString(MaxNoticeDetailRunes+200), MaxNoticeDetailRunes)
	assert.Equal(t, MaxNoticeDetailRunes+3, utf8.RuneCountInString(detail))
	assert.True(t, strings.HasSuffix(detail, "..."))

	notice := TruncateRunes(longString(MaxNoticeRunes+200), MaxNoticeRunes)
	assert.Equal(t, MaxNoticeRunes+3, utf8.RuneCountInString(notice))
	assert.True(t, strings.HasSuffix(notice, "..."))
}

func TestChatQueueSourceUnavailable(t *testing.T) {
	t.Run("nil source", func(t *testing.T) {
		err := EnqueueToolNotice(nil, 49, "notice")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "no chat queue source")
	})

	t.Run("nil chat queue", func(t *testing.T) {
		err := enqueueImageDelivery(nilChatQueueSource{}, 49, []string{"/images/a.png"})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "no queue exists for chat 49")
	})
}

func TestBuildNoticeText_OutcomeClasses(t *testing.T) {
	tests := []struct {
		name       string
		report     failureReport
		wantPhrase []string
	}{
		{
			name:       "rejected",
			report:     failureReport{outcome: OutcomeRejected},
			wantPhrase: []string{"rejected", "adjust the prompt", "retry"},
		},
		{
			name:       "rate limited",
			report:     failureReport{outcome: OutcomeRateLimited},
			wantPhrase: []string{"rate-limited", "wait", "trying again"},
		},
		{
			name:       "unknown",
			report:     failureReport{outcome: OutcomeUnknown},
			wantPhrase: []string{"unknown", "outcome is unknown", "check before retrying"},
		},
		{
			name:       "billed undelivered",
			report:     failureReport{outcome: OutcomeBilledUndelivered},
			wantPhrase: []string{"billed-undelivered", "may already be billed", "check before regenerating"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			text := buildNoticeText(tt.report)
			assert.Contains(t, text, ImageGeneratorIdentity)
			assert.Contains(t, text, string(tt.report.outcome))
			for _, phrase := range tt.wantPhrase {
				assert.Contains(t, text, phrase)
			}
			assert.NotContains(t, text, "regenerate immediately")
		})
	}
}

func TestBuildNoticeText_BilledIncludesSavedPaths(t *testing.T) {
	report := failureReport{
		outcome:    OutcomeBilledUndelivered,
		savedPaths: []string{"/images/a.png", "/images/b.png"},
	}

	text := buildNoticeText(report)
	assert.Contains(t, text, "/images/a.png")
	assert.Contains(t, text, "/images/b.png")
	assert.Contains(t, text, "Saved files:")
	assert.Contains(t, text, "Regenerating may duplicate a billed request")
}

func TestBuildNoticeText_LengthBounded(t *testing.T) {
	text := buildNoticeText(failureReport{
		outcome:    OutcomeBilledUndelivered,
		detail:     fmt.Sprintf("detail %s", longString(5000)),
		savedPaths: []string{"/images/a.png"},
	})

	assert.LessOrEqual(t, utf8.RuneCountInString(text), MaxNoticeRunes+3)
	assert.Contains(t, text, "...")
	assert.Contains(t, text, "/images/a.png", "saved path must survive provider-detail truncation")
	assert.Contains(t, text, "Regenerating may duplicate a billed request")
	savedIndex := strings.Index(text, "Saved files:")
	detailIndex := strings.Index(text, "Detail:")
	require.NotEqual(t, -1, savedIndex)
	require.NotEqual(t, -1, detailIndex)
	assert.Less(t, savedIndex, detailIndex, "saved paths must be composed before provider detail")
}

// longString returns a repeated ASCII string.
func longString(size int) string {
	repeated := make([]byte, size)
	for i := range repeated {
		repeated[i] = 'x'
	}
	return string(repeated)
}
