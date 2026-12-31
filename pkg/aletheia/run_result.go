package aletheia

import (
	"fmt"

	"github.com/hornwind/tg-harness/pkg/graph"
)

// mapResult converts one finished graph run into the public result and error.
// Pass the exact error returned by Graph.Run before any other wrapping.
func mapResult(result graph.Result[runState], runErr error) (Result, error) {
	state := result.State
	out := Result{
		Candidate:      state.candidate,
		Verification:   state.verification,
		Steps:          result.Steps,
		ObserverErrors: result.ObserverErrors,
	}
	if state.usage != nil {
		out.Usage = *state.usage
	}
	if runErr == nil {
		out.Status = state.status
		out.Explanation = state.explanation
		return out, nil
	}
	if isStepLimitExhaustion(runErr) {
		out.Status = Exhausted
		out.Explanation = state.exhaustionExplanation()
		return out, nil
	}
	return out, fmt.Errorf("aletheia: run failed: %w", runErr)
}

func isStepLimitExhaustion(err error) bool {
	execution, ok := err.(*graph.ExecutionError)
	return ok && execution.Phase == graph.PhaseAdmission && execution.Err == graph.ErrMaxStepsExceeded
}
