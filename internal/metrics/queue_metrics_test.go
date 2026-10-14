package metrics

import (
	"errors"
	"strings"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// wantExposition is the full expected text for the mixed-chats scenario;
// build every other expected text as a single raw literal the same way.
const wantExposition = `# HELP chat_queue_length Current carriages pending in a chat's queue (inputs: pending AI-turn backlog; outputs: pending delivery carriages, includes typing refreshes)
# TYPE chat_queue_length gauge
chat_queue_length{chat_id="123",queue="inputs"} 3
chat_queue_length{chat_id="123",queue="outputs"} 1
chat_queue_length{chat_id="456",queue="inputs"} 7
chat_queue_length{chat_id="-100200300400",queue="outputs"} 2
`

// The HELP and TYPE header lines are mandatory in expected texts: the
// gathered metric's help is non-empty, while a parsed-empty help
// normalizes to "" and fails the comparison.
const wantInputsOnlyExposition = `# HELP chat_queue_length Current carriages pending in a chat's queue (inputs: pending AI-turn backlog; outputs: pending delivery carriages, includes typing refreshes)
# TYPE chat_queue_length gauge
chat_queue_length{chat_id="123",queue="inputs"} 4
`

const wantBothQueuesExposition = `# HELP chat_queue_length Current carriages pending in a chat's queue (inputs: pending AI-turn backlog; outputs: pending delivery carriages, includes typing refreshes)
# TYPE chat_queue_length gauge
chat_queue_length{chat_id="123",queue="inputs"} 3
chat_queue_length{chat_id="123",queue="outputs"} 1
`

func staticProvider(snapshot map[int64]QueueDepths) QueueDepthProvider {
	return func() (map[int64]QueueDepths, error) {
		return snapshot, nil
	}
}

// An empty or nil snapshot yields zero series.
func TestQueueLengthCollect_EmptySnapshot_ZeroSeries(t *testing.T) {
	c := NewQueueLengthCollector(staticProvider(map[int64]QueueDepths{}))
	assert.Equal(t, 0, testutil.CollectAndCount(c, "chat_queue_length"))

	nilMapC := NewQueueLengthCollector(staticProvider(nil))
	assert.Equal(t, 0, testutil.CollectAndCount(nilMapC, "chat_queue_length"))
}

// A chat with only inputs depth yields exactly one series with
// correct labels and value.
func TestQueueLengthCollect_InputsOnlyDepth_SingleSeries(t *testing.T) {
	c := NewQueueLengthCollector(staticProvider(map[int64]QueueDepths{
		123: {Inputs: 4, Outputs: 0},
	}))
	assert.Equal(t, 1, testutil.CollectAndCount(c, "chat_queue_length"))
	require.NoError(t,
		testutil.CollectAndCompare(c, strings.NewReader(wantInputsOnlyExposition), "chat_queue_length"))
}

// A chat with both depths non-zero yields two series.
func TestQueueLengthCollect_BothQueuesNonZero_TwoSeries(t *testing.T) {
	c := NewQueueLengthCollector(staticProvider(map[int64]QueueDepths{
		123: {Inputs: 3, Outputs: 1},
	}))
	assert.Equal(t, 2, testutil.CollectAndCount(c, "chat_queue_length"))
	require.NoError(t,
		testutil.CollectAndCompare(c, strings.NewReader(wantBothQueuesExposition), "chat_queue_length"))
}

// A chat present with both depths zero is omitted entirely.
func TestQueueLengthCollect_ZeroDepths_ChatOmitted(t *testing.T) {
	c := NewQueueLengthCollector(staticProvider(map[int64]QueueDepths{
		123: {},
	}))
	assert.Equal(t, 0, testutil.CollectAndCount(c, "chat_queue_length"))
}

// Multiple chats with mixed depths, negative IDs included, match the
// exposition text exactly.
func TestQueueLengthCollect_MixedChats_ExpositionMatch(t *testing.T) {
	snapshot := map[int64]QueueDepths{
		123:           {Inputs: 3, Outputs: 1},
		456:           {Inputs: 7, Outputs: 0},
		-100200300400: {Inputs: 0, Outputs: 2},
		789:           {}, // present but idle: emits nothing
	}
	c := NewQueueLengthCollector(staticProvider(snapshot))
	require.NoError(t,
		testutil.CollectAndCompare(c, strings.NewReader(wantExposition), "chat_queue_length"))
}

// A provider error yields zero series without panicking and without
// duplicate side effects. Behavior-only: pkg/logging has no capture seam;
// the single Warn line is review-verified, not asserted here. Do NOT add
// a capture seam.
func TestQueueLengthCollect_ProviderError_ZeroSeriesNoPanic(t *testing.T) {
	provider := func() (map[int64]QueueDepths, error) {
		return nil, errors.New("snapshot unavailable")
	}
	c := NewQueueLengthCollector(provider)
	assert.NotPanics(t, func() {
		assert.Equal(t, 0, testutil.CollectAndCount(c, "chat_queue_length"))
	})
	// Second scrape after error also stays at zero and does not panic:
	assert.Equal(t, 0, testutil.CollectAndCount(c, "chat_queue_length"))
}

// Registering the same collector twice panics: fail-fast on wiring
// bugs, pinned on a fresh registry.
func TestQueueLengthRegister_DuplicateRegistration_Panics(t *testing.T) {
	c := NewQueueLengthCollector(staticProvider(nil))
	reg := prometheus.NewPedanticRegistry()
	reg.MustRegister(c)
	assert.Panics(t, func() {
		reg.MustRegister(c)
	})
}

// A nil provider at construction panics.
func TestNewQueueLengthCollector_NilProvider_Panics(t *testing.T) {
	assert.Panics(t, func() {
		NewQueueLengthCollector(nil)
	})
}
