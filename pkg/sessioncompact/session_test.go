package sessioncompact

import (
	"context"
	"errors"
	"fmt"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/contextestimator"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

type rewriteFunc func(ctx context.Context, input RewriteInput) (RewriteResult, error)

func (f rewriteFunc) Rewrite(ctx context.Context, input RewriteInput) (RewriteResult, error) {
	return f(ctx, input)
}

func sessionTestLimits(t *testing.T) Limits {
	t.Helper()
	return mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 2000,
		TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 200,
	})
}

func newSessionForTest(
	t *testing.T,
	limits Limits,
	state contextestimator.State,
	layout Layout,
	rewriter Rewriter,
) *Session {
	t.Helper()
	session, err := NewSession(SessionConfig{
		Limits:      limits,
		Calibration: state,
		Layout:      layout,
		Shape:       RequestShape{},
		Rewriter:    rewriter,
		Identity:    "test",
		ChatID:      7,
	})
	require.NoError(t, err)
	return session
}

func historyAtSafe(
	t *testing.T,
	planner *Planner,
	want int64,
) ([]llms.MessageContent, Layout) {
	t.Helper()
	history, layout := findProjectedSafe(t, planner, want)
	return history, layout
}

func historyAtTotalBytes(
	t *testing.T,
	planner *Planner,
	want int64,
) ([]llms.MessageContent, Layout) {
	t.Helper()
	project := func(filler int) Projection {
		history, layout := fillerHistory(filler)
		projection, err := planner.Project(ProjectionInput{
			History: history, Layout: layout, UnseenStart: len(history),
		})
		require.NoError(t, err)
		return projection
	}
	high := 1
	for project(high).TotalBytes < want {
		high *= 2
		require.Less(t, high, 1<<30)
	}
	low := 0
	for low < high {
		mid := low + (high-low)/2
		if project(mid).TotalBytes >= want {
			high = mid
		} else {
			low = mid + 1
		}
	}
	history, layout := fillerHistory(low)
	require.Equal(t, want, project(low).TotalBytes)
	return history, layout
}

func resultFromHistory(history []llms.MessageContent, layout Layout) RewriteResult {
	return RewriteResult{
		History:     history,
		Layout:      layout,
		UnseenStart: len(history),
	}
}

func TestSession_StateTransitionTable(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	trigger := int64(limits.EffectiveTriggerTokens)
	inputLimit := int64(limits.InputLimitTokens)
	softTarget := int64(limits.TargetTokens)

	cases := []struct {
		name string
		run  func(t *testing.T)
	}{
		{
			name: "below trigger does no work",
			run: func(t *testing.T) {
				history, layout := historyAtSafe(t, planner, trigger-1)
				original := cloneMessages(history)
				calls := 0
				session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
					calls++
					return RewriteResult{}, nil
				}))
				require.NoError(t, session.BeforeRequest(t.Context(), &history))
				assert.Equal(t, 0, calls)
				assert.False(t, session.suppressed)
				assert.Zero(t, session.ineffective)
				assert.Equal(t, original, history)
				assert.True(t, session.pending.valid)
			},
		},
		{
			name: "exact effective trigger attempts once",
			run: func(t *testing.T) {
				history, layout := historyAtSafe(t, planner, trigger)
				original := cloneMessages(history)
				calls := 0
				session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
					calls++
					return RewriteResult{}, nil
				}))
				require.NoError(t, session.BeforeRequest(t.Context(), &history))
				assert.Equal(t, 1, calls)
				assert.Zero(t, session.ineffective)
				assert.Equal(t, original, history)
				assert.True(t, session.pending.valid)
			},
		},
		{
			name: "exact input limit still fits",
			run: func(t *testing.T) {
				history, layout := historyAtSafe(t, planner, inputLimit)
				calls := 0
				session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
					calls++
					return RewriteResult{}, nil
				}))
				require.NoError(t, session.BeforeRequest(t.Context(), &history))
				assert.Equal(t, 1, calls)
				assert.Zero(t, session.ineffective)
				assert.True(t, session.pending.valid)
			},
		},
		{
			name: "partial success commits and resets",
			run: func(t *testing.T) {
				history, layout := historyAtSafe(t, planner, trigger+150)
				candidate, candidateLayout := historyAtSafe(t, planner, trigger-200)
				original := cloneMessages(history)
				calls := 0
				session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
					calls++
					return resultFromHistory(candidate, candidateLayout), nil
				}))
				require.NoError(t, session.BeforeRequest(t.Context(), &history))
				assert.Equal(t, 1, calls)
				assert.Equal(t, candidate, history)
				assert.NotEqual(t, original, history)
				assert.Zero(t, session.ineffective)
				assert.False(t, session.suppressed)
				assert.False(t, session.coldStart)
				assert.True(t, session.pending.valid)
				assert.False(t, session.estimator.State().HasAnchor)
			},
		},
		{
			name: "suppressed repeat does no work",
			run: func(t *testing.T) {
				history, layout := historyAtSafe(t, planner, trigger+10)
				growth, growthLayout := historyAtSafe(t, planner, inputLimit)
				original := cloneMessages(history)
				calls := 0
				session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
					calls++
					return resultFromHistory(growth, growthLayout), nil
				}))
				require.NoError(t, session.BeforeRequest(t.Context(), &history))
				assert.Equal(t, 1, calls)
				assert.Equal(t, 1, session.ineffective)
				assert.True(t, session.suppressed)
				assert.Equal(t, original, history)

				require.NoError(t, session.ObserveResponse(t.Context(), lightweight.ResponseObservation{
					SubmittedLen: len(history),
				}))
				require.NoError(t, session.BeforeRequest(t.Context(), &history))
				assert.Equal(t, 1, calls, "unchanged suppressed decision must not retry work")
				assert.Equal(t, 1, session.ineffective, "suppression alone must not increment the streak")
				assert.Equal(t, original, history)
			},
		},
		{
			name: "hard overflow during suppression re-evaluates before budget failure",
			run: func(t *testing.T) {
				history, layout := historyAtSafe(t, planner, trigger+10)
				growth, growthLayout := historyAtSafe(t, planner, inputLimit)
				calls := 0
				session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
					calls++
					if calls == 1 {
						return resultFromHistory(growth, growthLayout), nil
					}
					return RewriteResult{}, nil
				}))
				require.NoError(t, session.BeforeRequest(t.Context(), &history))
				require.Equal(t, 1, calls)
				assert.Equal(t, 1, session.ineffective)
				assert.True(t, session.suppressed)
				require.NoError(t, session.ObserveResponse(t.Context(), lightweight.ResponseObservation{
					SubmittedLen: len(history),
				}))
				history = append(history,
					aiToolCalls("huge", "read"),
					toolResp("huge-0", "read", fixedWidth("HUGE-RESULT", 2400)),
				)
				before := cloneMessages(history)

				err := session.BeforeRequest(t.Context(), &history)
				require.ErrorIs(t, err, lightweight.ErrMandatoryBudgetExceeded)
				assert.Contains(t, err.Error(), "input remains above the limit after ordinary compaction")
				assert.Equal(t, 2, calls, "hard overflow must reach the normal rewriter feasibility decision")
				assert.Equal(t, 1, session.ineffective, "budget impossibility stays outside the storm streak")
				assert.Equal(t, before, history)
				assert.False(t, session.pending.valid)
			},
		},
		{
			name: "newly eligible group lifts suppression",
			run: func(t *testing.T) {
				history, layout := historyAtSafe(t, planner, trigger+10)
				growth, growthLayout := historyAtSafe(t, planner, inputLimit)
				targetHistory, targetLayout := historyAtSafe(t, planner, softTarget-200)
				calls := 0
				var secondInput RewriteInput
				session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(ctx context.Context, input RewriteInput) (RewriteResult, error) {
					calls++
					if calls == 1 {
						return resultFromHistory(growth, growthLayout), nil
					}
					secondInput = input
					return resultFromHistory(targetHistory, targetLayout), nil
				}))
				require.NoError(t, session.BeforeRequest(t.Context(), &history))
				require.Equal(t, 1, calls)
				require.Equal(t, 1, session.ineffective)
				require.NoError(t, session.ObserveResponse(t.Context(), lightweight.ResponseObservation{
					SubmittedLen: len(history),
				}))

				history = append(history,
					aiToolCalls("new", "read"),
					toolResp("new-0", "read", fixedWidth("NEW-RESULT", 40)),
				)
				require.NoError(t, session.BeforeRequest(t.Context(), &history))
				assert.Equal(t, 1, calls, "an unseen group must not lift suppression")
				assert.Equal(t, 1, session.ineffective, "fresh unseen data alone must not increment the streak")
				submittedLen := len(history)
				require.NoError(t, session.ObserveResponse(t.Context(), lightweight.ResponseObservation{
					SubmittedLen: submittedLen,
				}))

				require.NoError(t, session.BeforeRequest(t.Context(), &history))
				assert.Equal(t, 2, calls, "a newly eligible complete group must permit another attempt")
				assert.Equal(t, submittedLen, secondInput.UnseenStart)
				assert.Equal(t, targetHistory, history)
				assert.Zero(t, session.ineffective)
				assert.False(t, session.suppressed)
			},
		},
		{
			name: "two genuine no-progress attempts storm",
			run: func(t *testing.T) {
				history, layout := historyAtSafe(t, planner, trigger+10)
				growth, growthLayout := historyAtSafe(t, planner, inputLimit)
				calls := 0
				session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
					calls++
					return resultFromHistory(growth, growthLayout), nil
				}))
				require.NoError(t, session.BeforeRequest(t.Context(), &history))
				require.Equal(t, 1, calls)
				require.Equal(t, 1, session.ineffective)
				require.NoError(t, session.ObserveResponse(t.Context(), lightweight.ResponseObservation{
					SubmittedLen: len(history),
				}))
				history = append(history,
					aiToolCalls("new", "read"),
					toolResp("new-0", "read", fixedWidth("NEW-RESULT", 40)),
				)
				require.NoError(t, session.BeforeRequest(t.Context(), &history))
				require.Equal(t, 1, calls)
				submittedLen := len(history)
				require.NoError(t, session.ObserveResponse(t.Context(), lightweight.ResponseObservation{
					SubmittedLen: submittedLen,
				}))
				beforeSecond := cloneMessages(history)

				err := session.BeforeRequest(t.Context(), &history)
				require.ErrorIs(t, err, lightweight.ErrCompactionStorm)
				assert.Equal(t, 2, calls)
				assert.Equal(t, 2, session.ineffective)
				assert.Equal(t, beforeSecond, history)
			},
		},
		{
			name: "successful reset clears streak",
			run: func(t *testing.T) {
				history, layout := historyAtSafe(t, planner, trigger+10)
				growth, growthLayout := historyAtSafe(t, planner, inputLimit)
				targetHistory, targetLayout := historyAtSafe(t, planner, softTarget-200)
				calls := 0
				session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
					calls++
					if calls == 1 {
						return resultFromHistory(growth, growthLayout), nil
					}
					return resultFromHistory(targetHistory, targetLayout), nil
				}))
				require.NoError(t, session.BeforeRequest(t.Context(), &history))
				require.Equal(t, 1, session.ineffective)
				require.True(t, session.suppressed)
				require.NoError(t, session.ObserveResponse(t.Context(), lightweight.ResponseObservation{
					SubmittedLen: len(history),
				}))
				history = append(history,
					aiToolCalls("new", "read"),
					toolResp("new-0", "read", fixedWidth("NEW-RESULT", 40)),
				)
				require.NoError(t, session.BeforeRequest(t.Context(), &history))
				submittedLen := len(history)
				require.NoError(t, session.ObserveResponse(t.Context(), lightweight.ResponseObservation{
					SubmittedLen: submittedLen,
				}))
				require.NoError(t, session.BeforeRequest(t.Context(), &history))

				assert.Equal(t, 2, calls)
				assert.Equal(t, targetHistory, history)
				assert.Zero(t, session.ineffective)
				assert.False(t, session.suppressed)
			},
		},
		{
			name: "unchanged history after rollback",
			run: func(t *testing.T) {
				history, layout := historyAtSafe(t, planner, trigger+10)
				growth, growthLayout := historyAtSafe(t, planner, inputLimit)
				original := cloneMessages(history)
				session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(_ context.Context, input RewriteInput) (RewriteResult, error) {
					input.History[0].Parts[0] = llms.TextContent{Text: "rewriter mutation"}
					return resultFromHistory(growth, growthLayout), nil
				}))
				require.NoError(t, session.BeforeRequest(t.Context(), &history))
				assert.Equal(t, original, history)
				assert.Equal(t, "protected-0", history[0].Parts[0].(llms.TextContent).Text)
				assert.Equal(t, 1, session.ineffective)
				assert.True(t, session.suppressed)
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, tc.run)
	}
}

func TestSession_RewriteInputCloneIsDetached(t *testing.T) {
	original := []llms.MessageContent{{
		Role: llms.ChatMessageTypeAI,
		Parts: []llms.ContentPart{
			llms.ToolCall{
				ID:           "call-1",
				Type:         "function",
				FunctionCall: &llms.FunctionCall{Name: "read", Arguments: "{}"},
			},
			llms.BinaryContent{MIMEType: "image/png", Data: []byte{1, 2, 3}},
		},
	}}
	cloned := cloneHistoryForRewrite(original)
	require.Len(t, cloned, 1)
	clonedTool := cloned[0].Parts[0].(llms.ToolCall)
	require.NotNil(t, clonedTool.FunctionCall)
	clonedTool.FunctionCall.Name = "write"
	clonedTool.FunctionCall.Arguments = `{"changed":true}`
	cloned[0].Parts[1].(llms.BinaryContent).Data[0] = 9

	originalTool := original[0].Parts[0].(llms.ToolCall)
	require.NotNil(t, originalTool.FunctionCall)
	assert.Equal(t, "read", originalTool.FunctionCall.Name)
	assert.Equal(t, "{}", originalTool.FunctionCall.Arguments)
	assert.Equal(t, []byte{1, 2, 3}, original[0].Parts[1].(llms.BinaryContent).Data)
}

func TestSession_ColdStartException(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	exactTotal := int64(math.Round(float64(limits.InputLimitTokens) / state.Density))

	t.Run("after ordinary reduction at exact central input limit", func(t *testing.T) {
		original, layout := historyAtTotalBytes(t, planner, exactTotal+500)
		candidate, _ := historyAtTotalBytes(t, planner, exactTotal)
		calls := 0
		session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			calls++
			if calls == 1 {
				return resultFromHistory(candidate, layout), nil
			}
			return RewriteResult{}, nil
		}))
		require.NoError(t, session.BeforeRequest(t.Context(), &original))
		assert.Equal(t, 1, calls)
		assert.Equal(t, candidate, original)
		assert.False(t, session.coldStart)
		assert.True(t, session.pending.valid)
		assert.Equal(t, len(candidate), session.pending.historyLen)
		assert.False(t, session.estimator.State().HasAnchor, "a rebuild clears the baseline anchor")

		err := session.BeforeRequest(t.Context(), &original)
		require.ErrorIs(t, err, lightweight.ErrMandatoryBudgetExceeded)
		assert.Equal(t, candidate, original, "a terminal refusal must not rewrite history")
	})

	t.Run("missing usage does not renew exception", func(t *testing.T) {
		history, layout := historyAtTotalBytes(t, planner, exactTotal)
		projection, err := planner.Project(ProjectionInput{
			History: history, Layout: layout, UnseenStart: len(history),
		})
		require.NoError(t, err)
		require.Equal(t, float64(limits.InputLimitTokens), projection.Forecast.CentralTokens)
		require.Greater(t, projection.Forecast.SafeTokens, int64(limits.InputLimitTokens))

		session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			return RewriteResult{}, nil
		}))
		require.NoError(t, session.BeforeRequest(t.Context(), &history))
		assert.True(t, session.pending.valid)
		assert.False(t, session.coldStart)

		require.NoError(t, session.ObserveResponse(t.Context(), lightweight.ResponseObservation{
			SubmittedLen: len(history),
		}))
		assert.False(t, session.estimator.State().HasAnchor)

		err = session.BeforeRequest(t.Context(), &history)
		require.ErrorIs(t, err, lightweight.ErrMandatoryBudgetExceeded)
		assert.False(t, session.pending.valid)
	})

	t.Run("central estimate above limit rejected", func(t *testing.T) {
		history, layout := historyAtTotalBytes(t, planner, exactTotal+200)
		projection, err := planner.Project(ProjectionInput{
			History: history, Layout: layout, UnseenStart: len(history),
		})
		require.NoError(t, err)
		require.Greater(t, projection.Forecast.CentralTokens, float64(limits.InputLimitTokens))

		session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			return RewriteResult{}, nil
		}))
		err = session.BeforeRequest(t.Context(), &history)
		require.ErrorIs(t, err, lightweight.ErrMandatoryBudgetExceeded)
		assert.False(t, session.pending.valid)
	})
}

func TestSession_ColdStartMandatoryBudgetRewriteFallback(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	exactTotal := int64(math.Round(float64(limits.InputLimitTokens) / state.Density))
	history, layout := historyAtTotalBytes(t, planner, exactTotal)
	projection, err := planner.Project(ProjectionInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.NoError(t, err)
	require.LessOrEqual(t, projection.Forecast.CentralTokens, float64(limits.InputLimitTokens))
	require.Greater(t, projection.Forecast.SafeTokens, int64(limits.InputLimitTokens))
	original := cloneMessages(history)

	rewriteCalls := 0
	wrapped := fmt.Errorf("offload metadata cannot fit mandatory content: %w", lightweight.ErrMandatoryBudgetExceeded)
	session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
		rewriteCalls++
		return RewriteResult{}, wrapped
	}))
	require.NoError(t, session.BeforeRequest(t.Context(), &history))
	assert.Equal(t, 1, rewriteCalls)
	assert.Equal(t, original, history)
	assert.True(t, session.pending.valid, "cold-start fallback must dispatch")
	assert.True(t, session.suppressed, "cold-start fallback must suppress unchanged retries")
	assert.False(t, session.coldStart, "dispatching consumes the cold-start exception")
	assert.False(t, session.estimator.State().HasAnchor)

	err = session.BeforeRequest(t.Context(), &history)
	require.ErrorIs(t, err, lightweight.ErrMandatoryBudgetExceeded)
	assert.Equal(t, 2, rewriteCalls)
	assert.Equal(t, original, history)
	assert.False(t, session.pending.valid, "second call must not dispatch again")
	assert.False(t, session.coldStart)
	assert.False(t, session.suppressed)
}

func TestSession_UsageAndUnseenTracking(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 100000,
		TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 1000,
	})
	state := coldState()
	shape := RequestShape{Tools: []llms.Tool{testToolDeclaration("read_file")}}
	layout := NewMinimalLayout(2)
	history := []llms.MessageContent{
		sys("S"), human("TASK"), human(fixedWidth("WORK", 100)),
	}
	planner := mustPlanner(t, limits, state, shape)
	expected, err := planner.Project(ProjectionInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.NoError(t, err)

	session, err := NewSession(SessionConfig{
		Limits: limits, Calibration: state, Layout: layout, Shape: shape,
		Rewriter: rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			return RewriteResult{}, nil
		}),
	})
	require.NoError(t, err)
	require.NoError(t, session.BeforeRequest(t.Context(), &history))
	require.True(t, session.pending.valid)
	assert.Equal(t, expected.TotalBytes, session.pending.size.TotalBytes)
	assert.Equal(t, expected.ProtectedBytes, session.pending.size.ProtectedBytes)

	err = session.ObserveResponse(t.Context(), lightweight.ResponseObservation{
		SubmittedLen:   len(history) + 1,
		GenerationInfo: map[string]any{"PromptTokens": 40},
	})
	require.Error(t, err, "mismatched response pairing must be rejected")
	assert.True(t, session.pending.valid)
	assert.False(t, session.estimator.State().HasAnchor)

	require.NoError(t, session.ObserveResponse(t.Context(), lightweight.ResponseObservation{
		SubmittedLen:   len(history),
		GenerationInfo: map[string]any{"PromptTokens": 40},
	}))
	estimatorState := session.estimator.State()
	assert.True(t, estimatorState.HasAnchor)
	assert.Equal(t, expected.TotalBytes, estimatorState.AnchorBytes)
	assert.Equal(t, int64(40), estimatorState.AnchorTokens)
	assert.Equal(t, len(history), session.unseenStart)
	assert.False(t, session.pending.valid)

	err = session.ObserveResponse(t.Context(), lightweight.ResponseObservation{SubmittedLen: len(history)})
	require.Error(t, err, "a response without a submitted request must be rejected")
}

func TestSession_NewSessionValidation(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	layout := NewMinimalLayout(2)

	_, err := NewSession(SessionConfig{})
	require.Error(t, err)
	_, err = NewSession(SessionConfig{Limits: limits, Calibration: contextestimator.State{}})
	require.Error(t, err)
	_, err = NewSession(SessionConfig{Limits: limits, Calibration: state})
	require.Error(t, err)
	_, err = NewSession(SessionConfig{
		Limits: limits, Calibration: state, Layout: layout, InheritedReminderBytes: -1,
	})
	require.Error(t, err)
	session, err := NewSession(SessionConfig{Limits: limits, Calibration: state, Layout: layout})
	require.NoError(t, err)
	require.NotNil(t, session)
}

func TestSession_TerminalStorageAndCancelErrorsPropagate(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	triggered := int64(limits.EffectiveTriggerTokens) + 150

	t.Run("storage failure keeps history and is not storm", func(t *testing.T) {
		history, layout := historyAtSafe(t, planner, triggered)
		original := cloneMessages(history)
		session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			return RewriteResult{}, errors.Join(lightweight.ErrCompactionStorageFailed, errors.New("disk full"))
		}))
		err := session.BeforeRequest(t.Context(), &history)
		require.ErrorIs(t, err, lightweight.ErrCompactionStorageFailed)
		assert.NotErrorIs(t, err, lightweight.ErrCompactionStorm)
		assert.Equal(t, original, history)
		assert.Zero(t, session.ineffective)
		assert.False(t, session.pending.valid)
	})

	t.Run("canceled context is not swallowed", func(t *testing.T) {
		history, layout := historyAtSafe(t, planner, triggered)
		original := cloneMessages(history)
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			return RewriteResult{}, nil
		}))
		err := session.BeforeRequest(ctx, &history)
		require.ErrorIs(t, err, context.Canceled)
		require.ErrorIs(t, err, lightweight.ErrContextCancelled)
		assert.Equal(t, original, history)
		assert.Zero(t, session.ineffective)
	})

	t.Run("canceled during rewrite prevents commit", func(t *testing.T) {
		history, layout := historyAtSafe(t, planner, triggered)
		target, targetLayout := historyAtSafe(t, planner, 300)
		original := cloneMessages(history)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			cancel()
			return resultFromHistory(target, targetLayout), nil
		}))
		err := session.BeforeRequest(ctx, &history)
		require.ErrorIs(t, err, context.Canceled)
		assert.Equal(t, original, history)
		assert.Zero(t, session.ineffective)
	})
}

func TestSession_DefaultNoRewriterPaths(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	history, layout := historyAtSafe(t, planner, 800)
	original := cloneMessages(history)
	session := newSessionForTest(t, limits, state, layout, nil)
	require.NoError(t, session.BeforeRequest(t.Context(), &history))
	assert.Equal(t, original, history)
	assert.True(t, session.pending.valid)
	assert.Zero(t, session.ineffective)
	assert.False(t, session.suppressed)

	// A fitting request with no rewrite capability advances, while an
	// over-limit request without a cold-start exception terminates.
	over, overLayout := historyAtSafe(t, planner, int64(limits.InputLimitTokens)+100)
	session2 := newSessionForTest(t, limits, state, overLayout, nil)
	session2.coldStart = false
	err := session2.BeforeRequest(t.Context(), &over)
	require.ErrorIs(t, err, lightweight.ErrMandatoryBudgetExceeded)
	assert.False(t, session2.pending.valid)
}

func TestSession_PartialCandidateAboveLimitWithoutException(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	inputLimit := int64(limits.InputLimitTokens)
	history, layout := historyAtSafe(t, planner, inputLimit+300)
	// Build a candidate just above the input limit that releases more than
	// five percent, but the session has already dispatched a request.
	candidate, candidateLayout := historyAtSafe(t, planner, inputLimit+60)
	original := cloneMessages(history)
	session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
		return resultFromHistory(candidate, candidateLayout), nil
	}))
	session.coldStart = false
	err := session.BeforeRequest(t.Context(), &history)
	require.ErrorIs(t, err, lightweight.ErrMandatoryBudgetExceeded)
	assert.Equal(t, original, history)
	assert.Zero(t, session.ineffective, "budget impossibility stays outside the storm streak")
}

func TestSession_NonTerminalRewriteFailureUsesBoundedGuard(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)+10)
	original := cloneMessages(history)
	calls := 0
	session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
		calls++
		return RewriteResult{}, errors.New("summary backend unavailable")
	}))
	assert.Equal(t, 2, session.WorkingStart())
	require.NoError(t, session.BeforeRequest(t.Context(), &history))
	assert.Equal(t, 2, session.WorkingStart())
	assert.Equal(t, 1, calls)
	assert.Equal(t, 1, session.ineffective)
	assert.True(t, session.suppressed)
	assert.Equal(t, original, history)

	require.NoError(t, session.ObserveResponse(t.Context(), lightweight.ResponseObservation{
		SubmittedLen: len(history),
	}))
	require.NoError(t, session.BeforeRequest(t.Context(), &history))
	assert.Equal(t, 1, calls, "suppressed repeat does not retry failed rewrite")
	assert.Equal(t, 1, session.ineffective)

	history = append(history,
		aiToolCalls("new", "read"),
		toolResp("new-0", "read", fixedWidth("NEW-RESULT", 40)),
	)
	require.NoError(t, session.BeforeRequest(t.Context(), &history))
	assert.Equal(t, 1, calls, "unseen group does not enable a new attempt")
	assert.Equal(t, 1, session.ineffective)
	submittedLen := len(history)
	require.NoError(t, session.ObserveResponse(t.Context(), lightweight.ResponseObservation{
		SubmittedLen: submittedLen,
	}))

	beforeSecond := cloneMessages(history)
	err := session.BeforeRequest(t.Context(), &history)
	require.ErrorIs(t, err, lightweight.ErrCompactionStorm)
	assert.Equal(t, 2, calls)
	assert.Equal(t, 2, session.ineffective)
	assert.True(t, session.suppressed)
	assert.Equal(t, beforeSecond, history)
	assert.False(t, session.pending.valid)
	assert.Equal(t, 2, session.WorkingStart())
}

func TestSessionWorkingStartIgnoresOpenWorkingCount(t *testing.T) {
	layout := NewForkLayout(ForkCounts{ProtectedStatic: 8, EligibleInherited: 4, ProtectedTask: 2})
	layout.Segments[len(layout.Segments)-1].Count = 99
	session := newSessionForTest(t, sessionTestLimits(t), coldState(), layout, nil)
	assert.Equal(t, 14, session.WorkingStart())
}

func TestSessionWorkingStartSurvivesDeferredRewrite(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens))
	original := cloneMessages(history)
	session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
		return RewriteResult{}, &deferredAttemptError{reason: "pool_busy", message: "summary deferred"}
	}))
	assert.Equal(t, 2, session.WorkingStart())
	require.NoError(t, session.BeforeRequest(t.Context(), &history))
	assert.Equal(t, 1, session.deferredAttempts)
	assert.Equal(t, 2, session.WorkingStart())
	assert.Equal(t, original, history)
}
