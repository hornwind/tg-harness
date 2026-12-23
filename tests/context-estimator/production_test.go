package contextestimator

import (
	"errors"
	"fmt"
	"testing"

	ctxest "github.com/hornwind/tg-harness/pkg/contextestimator"
)

type traceRunner interface {
	Name() string
	Run(trace) (candidateRun, error)
}

type filterTraceRunner struct {
	filter densityFilter
}

func (r *filterTraceRunner) Name() string {
	return r.filter.Name()
}

func (r *filterTraceRunner) Run(tr trace) (candidateRun, error) {
	return runCandidateOnTrace(tr, r.filter)
}

type productionTraceRunner struct {
	estimator *ctxest.Estimator
}

func newProductionRunner() (traceRunner, error) {
	return &productionTraceRunner{estimator: ctxest.New()}, nil
}

func (r *productionTraceRunner) Name() string {
	return "scalar-kalman"
}

func (r *productionTraceRunner) Run(tr trace) (candidateRun, error) {
	return runProductionOnTrace(tr, r.estimator)
}

func productionRequestSize(view requestView) ctxest.RequestSize {
	return ctxest.RequestSize{
		TotalBytes:     view.totalBytes(),
		ProtectedBytes: view.protectedBytes(),
	}
}

func productionOutcome(outcome ctxest.Outcome) observationOutcome {
	switch outcome {
	case ctxest.OutcomeMissing:
		return observationMissing
	case ctxest.OutcomeInvalid:
		return observationInvalid
	case ctxest.OutcomeSampleRejected:
		return observationSampleRejected
	case ctxest.OutcomeAnchor:
		return observationAnchor
	case ctxest.OutcomeTrained:
		return observationTrained
	default:
		panic(fmt.Sprintf("unknown production outcome %d", int(outcome)))
	}
}

func runProductionOnTrace(tr trace, estimator *ctxest.Estimator) (candidateRun, error) {
	if estimator == nil {
		return candidateRun{}, errors.New("nil production estimator")
	}
	scores := make([]roundScore, 0, len(tr.rounds))
	for i, round := range tr.rounds {
		if round.rebuilt || round.schemaChanged {
			if err := estimator.Invalidate(); err != nil {
				return candidateRun{}, fmt.Errorf("round %d invalidate: %w", i, err)
			}
		}
		request := productionRequestSize(round.request)
		prediction, err := estimator.Forecast(request)
		if err != nil {
			return candidateRun{}, fmt.Errorf("round %d forecast: %w", i, err)
		}
		density := estimator.State().Density
		actual := round.trueTokens
		if actual <= 0 {
			return candidateRun{}, fmt.Errorf("round %d has nonpositive hidden token cost", i)
		}
		trigger := prediction.SafeTokens >= tr.thresholds.Trigger
		result, err := estimator.Observe(ctxest.Observation{
			Request: request,
			Usage:   ctxest.Usage(round.usage),
		})
		if err != nil {
			return candidateRun{}, fmt.Errorf("round %d observe: %w", i, err)
		}
		if result.PromptValid {
			if result.Diagnostic == nil || result.Diagnostic.Forecast != prediction ||
				result.Diagnostic.ActualPromptTokens != result.PromptTokens {
				return candidateRun{}, fmt.Errorf("round %d diagnostic mismatch: %+v for forecast %+v", i, result, prediction)
			}
		} else if result.Diagnostic != nil {
			return candidateRun{}, fmt.Errorf("round %d unexpected diagnostic for invalid prompt: %+v", i, result.Diagnostic)
		}
		scores = append(scores, roundScore{
			Round:                 i,
			Bytes:                 round.request.totalBytes(),
			ActualTokens:          actual,
			CentralTokens:         prediction.CentralTokens,
			SafeTokens:            prediction.SafeTokens,
			DensityMean:           density,
			TrueNewDataDensity:    round.newDataDensity,
			Trigger:               trigger,
			UnsafeAdmission:       !trigger && actual > tr.thresholds.InputLimit,
			MissedTrigger:         !trigger && actual >= tr.thresholds.Trigger,
			PrematureCompaction:   trigger && actual < tr.thresholds.Trigger,
			UnnecessaryCompaction: trigger && actual <= tr.thresholds.Target,
			Outcome:               productionOutcome(result.Outcome),
			AbruptShift:           round.abruptShift,
			Rebuilt:               round.rebuilt,
			SchemaChanged:         round.schemaChanged,
		})
	}
	state := estimator.State()
	if !isFinite(state.Density) || !isFinite(state.Variance) ||
		state.Density < minPlausibleDensity || state.Density > maxPlausibleDensity ||
		state.Variance < minFilterVariance || state.Variance > maxFilterVariance {
		return candidateRun{}, fmt.Errorf("final production state out of bounds: %+v", state)
	}
	if state.HasAnchor && (state.AnchorBytes <= 0 || state.AnchorTokens <= 0) {
		return candidateRun{}, fmt.Errorf("final production anchor invalid: %+v", state)
	}
	return candidateRun{
		Scenario:  tr.scenarioName,
		Seed:      tr.seed,
		Candidate: "scalar-kalman",
		Scores:    scores,
	}, nil
}

func checkProductionForecastPurity(t *testing.T) {
	t.Helper()
	estimator := ctxest.New()
	request := ctxest.RequestSize{TotalBytes: 41000, ProtectedBytes: 14000}
	first, err := estimator.Forecast(request)
	if err != nil {
		t.Fatalf("first Forecast error: %v", err)
	}
	before := estimator.State()
	second, err := estimator.Forecast(request)
	if err != nil {
		t.Fatalf("second Forecast error: %v", err)
	}
	after := estimator.State()
	if first != second {
		t.Fatalf("repeated Forecast changed: %+v vs %+v", first, second)
	}
	if before != after {
		t.Fatalf("Forecast mutated state: %+v vs %+v", before, after)
	}
	anchored, err := ctxest.NewFromState(ctxest.State{
		Density:      0.30,
		Variance:     0.0016,
		HasAnchor:    true,
		AnchorBytes:  30000,
		AnchorTokens: 9000,
	})
	if err != nil {
		t.Fatalf("NewFromState error: %v", err)
	}
	first, err = anchored.Forecast(request)
	if err != nil {
		t.Fatalf("first anchored Forecast error: %v", err)
	}
	anchoredBefore := anchored.State()
	second, err = anchored.Forecast(request)
	if err != nil {
		t.Fatalf("second anchored Forecast error: %v", err)
	}
	anchoredAfter := anchored.State()
	if first != second || anchoredBefore != anchoredAfter {
		t.Fatalf("anchored Forecast mutated state or changed result: %+v %+v %+v %+v",
			first, second, anchoredBefore, anchoredAfter)
	}
}
