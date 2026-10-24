package worker

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// fakeQueue is a minimal queue.Queue[*models.Carriage] fake that records
// Offer calls. It exists because the production cron/summarization branches
// reach the global msghandler singleton (a concrete type, not an interface)
// which cannot be mocked without refactoring msghandler - explicitly out of
// scope per the silent-output spec. The extracted methods offerCronAnswer and
// sendSummaryAnswer depend only on mr.queue.Outputs plus reset state, so the
// fake lets the tests exercise the real production guard code in isolation.
type fakeQueue struct {
	mu          sync.Mutex
	offered     []*models.Carriage
	offerErr    error
	offerCalled int
}

func (f *fakeQueue) Offer(item *models.Carriage) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.offerCalled++
	if f.offerErr != nil {
		return f.offerErr
	}
	f.offered = append(f.offered, item)
	return nil
}

func (f *fakeQueue) offers() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.offerCalled
}

// The remaining Queue[T] methods are unused by the suppression tests; they
// panic to surface accidental coupling.
func (f *fakeQueue) Get() (*models.Carriage, error)    { panic("unused") }
func (f *fakeQueue) Reset()                            { panic("unused") }
func (f *fakeQueue) Contains(*models.Carriage) bool    { panic("unused") }
func (f *fakeQueue) Peek() (*models.Carriage, error)   { panic("unused") }
func (f *fakeQueue) Size() int                         { return 0 }
func (f *fakeQueue) IsEmpty() bool                     { return true }
func (f *fakeQueue) Iterator() <-chan *models.Carriage { panic("unused") }
func (f *fakeQueue) Clear() []*models.Carriage         { panic("unused") }

// newTestMR builds a MessageRuler whose queue.Outputs is the supplied fake,
// with fresh, distinctly-dirty reset state so resets are observable.
func newTestMR(t *testing.T, fq *fakeQueue) *MessageRuler {
	t.Helper()
	lim := new(int64)
	*lim = minWordAccumulation // dirty: production reset target is maxWordAccumulation
	la := new(time.Time)
	*la = time.Now().Add(-2 * time.Hour) // dirty: production reset is time.Now()
	return &MessageRuler{
		chatID:          42,
		accumulationLim: lim,
		lastAnswer:      la,
		queue: &queuepool.ChatQueue{
			Outputs: fq,
		},
	}
}

// -------------------- Helper unit tests (FR-4, FR-5) --------------------

func TestIsSilentAnswer_ExactToken(t *testing.T) {
	c := &models.Carriage{Msg: &models.Message{Text: "SILENT_OUTPUT"}}
	assert.True(t, isSilentAnswer(c), "exact canonical token must match")
}

func TestIsSilentAnswer_LeadingTrailingWhitespace(t *testing.T) {
	c := &models.Carriage{Msg: &models.Message{Text: "  SILENT_OUTPUT  "}}
	assert.True(t, isSilentAnswer(c), "whitespace-padded token must match after trim")
}

func TestIsSilentAnswer_Newline(t *testing.T) {
	c := &models.Carriage{Msg: &models.Message{Text: "SILENT_OUTPUT\n"}}
	assert.True(t, isSilentAnswer(c), "trailing newline must match after trim")
}

func TestIsSilentAnswer_Lowercase(t *testing.T) {
	c := &models.Carriage{Msg: &models.Message{Text: "silent_output"}}
	assert.True(t, isSilentAnswer(c), "case-insensitive: lowercase must match")
}

func TestIsSilentAnswer_MixedCase(t *testing.T) {
	c := &models.Carriage{Msg: &models.Message{Text: "Silent_Output"}}
	assert.True(t, isSilentAnswer(c), "case-insensitive: mixed case must match")
}

func TestIsSilentAnswer_EmptyString(t *testing.T) {
	c := &models.Carriage{Msg: &models.Message{Text: ""}}
	assert.False(t, isSilentAnswer(c), "empty string must not match")
}

func TestIsSilentAnswer_SubstringContainment(t *testing.T) {
	c := &models.Carriage{Msg: &models.Message{Text: "Result: SILENT_OUTPUT"}}
	assert.False(t, isSilentAnswer(c), "substring containment must not match (full-token only)")
}

func TestIsSilentAnswer_NilCarriage(t *testing.T) {
	assert.False(t, isSilentAnswer(nil), "nil carriage must not panic and must not match")
}

func TestIsSilentAnswer_NilMessage(t *testing.T) {
	c := &models.Carriage{Msg: nil}
	assert.False(t, isSilentAnswer(c), "nil Msg must not panic and must not match")
}

func TestIsSilentAnswer_EmptyTextAfterTrim(t *testing.T) {
	c := &models.Carriage{Msg: &models.Message{Text: "   \t\n  "}}
	assert.False(t, isSilentAnswer(c), "whitespace-only text trims to empty and must not match")
}

// Sentinel value cross-check: guards against accidental drift between the
// package var and the agent instruction prompt (out of scope, by convention).
func TestSilentOutputTokenValue(t *testing.T) {
	assert.Equal(t, "SILENT_OUTPUT", silentOutputToken,
		"sentinel value must be exactly SILENT_OUTPUT; if this changes the agent "+
			"instruction prompt must change in lockstep")
}

// -------------------- Cron branch guard (FR-2, FR-6) --------------------

func TestOfferCronAnswer_SentinelSuppressesOfferAndRunsResets(t *testing.T) {
	fq := &fakeQueue{}
	mr := newTestMR(t, fq)
	beforeLA := *mr.lastAnswer

	inCarriage := &models.Carriage{MsgType: models.MsgTypeCron}
	answer := &models.Carriage{MsgType: models.MsgTypeResponse, Msg: &models.Message{Text: "SILENT_OUTPUT"}}

	err := mr.offerCronAnswer(t.Context(), inCarriage, answer)
	require.NoError(t, err, "suppression must return nil")
	assert.Equal(t, 0, fq.offers(), "Offer must NOT be called on sentinel answer")
	assert.Equal(t, maxWordAccumulation, *mr.accumulationLim, "accumulationLim reset must run on suppression")
	assert.True(t, mr.lastAnswer.After(beforeLA), "lastAnswer reset must run on suppression")
}

func TestOfferCronAnswer_NormalTextIsOfferedOnce(t *testing.T) {
	fq := &fakeQueue{}
	mr := newTestMR(t, fq)

	inCarriage := &models.Carriage{MsgType: models.MsgTypeCron}
	answer := &models.Carriage{MsgType: models.MsgTypeResponse, Msg: &models.Message{Text: "hello world"}}

	err := mr.offerCronAnswer(t.Context(), inCarriage, answer)
	require.NoError(t, err)
	assert.Equal(t, 1, fq.offers(), "non-sentinel answer must be Offered exactly once")
	require.Len(t, fq.offered, 1)
	assert.Same(t, answer, fq.offered[0], "the exact carriage must be offered")
}

// A cron turn whose handler returns no carriage is classified as a failed
// turn at the dispatch branch: error surfaced, zero offers, no resets. The
// old direct offerCronAnswer(nil) pin covered the nil-offer path that the
// dispatch restructure deleted; this branch-level pin replaces it because
// the branch, not the helper, now owns the nil classification.
func TestOfferCronAnswer_NilAnswerClassifiedAsFailure(t *testing.T) {
	const chatID = int64(880214)
	withFakeHandler(t, &fakeHandler{replyFunc: func(_ context.Context, _ int64, _ *models.Carriage) (*models.Carriage, error) {
		return nil, nil //nolint:nilnil // the case under test: a nil handler return is a failed turn
	}})

	fq := &fakeQueue{}
	mr := newDispatchMR(t, chatID, dispatchCarriage(chatID, models.MsgTypeCron), fq)
	before := *mr.lastAnswer

	err := mr.msgRuler(t.Context())

	require.Error(t, err, "a (nil, nil) handler return is a failed turn, not a success")
	assert.Contains(t, err.Error(), "no carriage")
	assert.Equal(t, 0, fq.offers(), "no carriage means nothing to offer")
	assert.Equal(t, minWordAccumulation, *mr.accumulationLim, "no success reset")
	assert.Equal(t, before, *mr.lastAnswer)
}

func TestOfferCronAnswer_CaseInsensitiveSentinel(t *testing.T) {
	fq := &fakeQueue{}
	mr := newTestMR(t, fq)

	inCarriage := &models.Carriage{MsgType: models.MsgTypeCron}
	answer := &models.Carriage{Msg: &models.Message{Text: "  Silent_Output \n"}}

	err := mr.offerCronAnswer(t.Context(), inCarriage, answer)
	require.NoError(t, err)
	assert.Equal(t, 0, fq.offers(), "case-insensitive full-token match after trim must suppress")
}

// -------------------- Summarization branch guard (FR-3, FR-5, FR-6) --------------------

func TestSendSummaryAnswer_SentinelSuppressesSend(t *testing.T) {
	fq := &fakeQueue{}
	mr := newTestMR(t, fq)

	sumAnswer := &models.Carriage{MsgType: models.MsgTypeSummary, Msg: &models.Message{Text: "  silent_output  "}}

	err := mr.sendSummaryAnswer(t.Context(), sumAnswer)
	require.NoError(t, err, "suppression must return nil (resets then run in checkAccumulation)")
	assert.Equal(t, 0, fq.offers(), "send must NOT happen on sentinel summary")
}

func TestSendSummaryAnswer_NormalTextIsSentOnce(t *testing.T) {
	fq := &fakeQueue{}
	mr := newTestMR(t, fq)

	sumAnswer := &models.Carriage{MsgType: models.MsgTypeSummary, Msg: &models.Message{Text: "daily digest"}}

	err := mr.sendSummaryAnswer(t.Context(), sumAnswer)
	require.NoError(t, err)
	assert.Equal(t, 1, fq.offers(), "non-sentinel summary must be sent exactly once")
	require.Len(t, fq.offered, 1)
	assert.Same(t, sumAnswer, fq.offered[0])
}

func TestSendSummaryAnswer_SendErrorPropagates(t *testing.T) {
	// Decision 3 reset-semantics note: a send error on a non-sentinel answer
	// must propagate so checkAccumulation's resets do NOT run (existing error
	// path, unchanged by suppression).
	fq := &fakeQueue{offerErr: errors.New("queue full")}
	mr := newTestMR(t, fq)

	sumAnswer := &models.Carriage{MsgType: models.MsgTypeSummary, Msg: &models.Message{Text: "real digest"}}

	err := mr.sendSummaryAnswer(t.Context(), sumAnswer)
	require.Error(t, err, "send error must propagate")
	assert.Equal(t, 1, fq.offers(), "send must be attempted once on non-sentinel")
	assert.Contains(t, err.Error(), "failed to send response to queue",
		"error must be wrapped with the existing message so checkAccumulation's error path is unchanged")
}

func TestSendSummaryAnswer_NilSumAnswerNotSuppressed(t *testing.T) {
	// FR-5 TOCTOU: HandleAccumulationResponse can return (nil, nil) after its
	// independent re-read of the accumulation bucket. sendSummaryAnswer must not
	// panic and must not send anything: a nil carriage is neither a silent
	// answer nor a real answer, so the correct behavior is a no-op (return nil
	// with no suppression log and no Offer). This guard executes before
	// isSilentAnswer and before sendResponseToQueue, so a nil sumAnswer can no
	// longer reach the nil-deref in sendResponseToQueue's success log.
	//
	// This test intentionally does NOT call recover(): a panic must fail the
	// test, not be swallowed. If the early-return is removed, the runtime panic
	// from sendResponseToQueue(nil) will surface as a test failure.
	fq := &fakeQueue{}
	mr := newTestMR(t, fq)

	// Sanity-check the guard's classification of nil: not silent. The nil
	// early-return above isSilentAnswer means this path is now dead for nil
	// inputs in production, but the classification is still asserted here to
	// pin the semantics that motivated the early-return (nil != silent).
	assert.False(t, isSilentAnswer(nil), "nil carriage must not be classified as silent")

	err := mr.sendSummaryAnswer(t.Context(), nil)
	require.NoError(t, err,
		"nil sumAnswer must be a no-op: return nil without sending or suppressing")
	assert.Equal(t, 0, fq.offers(),
		"nil sumAnswer must not reach the send branch; Offer must not be called")
}

// -------------------- Regression: helper never fires on ordinary text --------------------

// The user-initiated branches (MsgTypePrivate, MsgTypeMention, MsgTypeReply)
// have no suppression guard by design (Decision 2). This regression test
// asserts the helper returns false for realistic non-sentinel user text, so
// that even if a future edit accidentally wires the guard into those branches,
// it would not fire on ordinary messages.
func TestIsSilentAnswer_Regression_UserMessagesNotSilent(t *testing.T) {
	cases := []string{
		"hello",
		"What is the weather?",
		"SILENT_OUTPUT is a weird thing to say but here we are", // contains, not equals
		"silent output",       // two words, not the token
		"SILENT_OUTPUT.",      // punctuation breaks full-token equality
		"SILENT_OUTPUT\nrest", // additional non-whitespace content
	}
	for _, txt := range cases {
		c := &models.Carriage{Msg: &models.Message{Text: txt}}
		assert.Falsef(t, isSilentAnswer(c), "user text %q must not be silent", txt)
	}
}

func TestIsSilentAnswer_UnicodeWhitespaceTrimmed(t *testing.T) {
	// strings.TrimSpace uses unicode.IsSpace, which includes NBSP (U+00A0),
	// so a token surrounded by NBSP trims to the canonical token and matches.
	// This pins the detector to stdlib semantics.
	c := &models.Carriage{Msg: &models.Message{Text: " SILENT_OUTPUT "}}
	assert.True(t, isSilentAnswer(c),
		"NBSP is Unicode whitespace per unicode.IsSpace; TrimSpace removes it -> matches")
}

// keep imports stable if the file grows
var _ = time.Now
