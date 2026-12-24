package contextestimator

import (
	"fmt"
	"math"
	"reflect"
	"testing"
)

func TestExtractPromptTokens(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		raw  rawUsage
		want int64
		ok   bool
	}{
		{name: "nil usage", raw: nil, want: 0, ok: false},
		{name: "empty usage", raw: rawUsage{}, want: 0, ok: false},
		{name: "direct int", raw: rawUsage{"PromptTokens": 120}, want: 120, ok: true},
		{name: "direct int64", raw: rawUsage{"PromptTokens": int64(240)}, want: 240, ok: true},
		{name: "direct integral float", raw: rawUsage{"PromptTokens": float64(360)}, want: 360, ok: true},
		{name: "inferred from total and completion", raw: rawUsage{"TotalTokens": int64(900), "CompletionTokens": int64(300)}, want: 600, ok: true},
		{name: "inferred with zero completion", raw: rawUsage{"TotalTokens": int64(900), "CompletionTokens": int64(0)}, want: 900, ok: true},
		{name: "prefers prompt over total", raw: rawUsage{"PromptTokens": int64(500), "TotalTokens": int64(900), "CompletionTokens": int64(300)}, want: 500, ok: true},
		{name: "total alone is rejected", raw: rawUsage{"TotalTokens": int64(900)}, want: 0, ok: false},
		{name: "zero prompt", raw: rawUsage{"PromptTokens": int64(0), "TotalTokens": int64(300)}, want: 0, ok: false},
		{name: "negative prompt", raw: rawUsage{"PromptTokens": int64(-5)}, want: 0, ok: false},
		{name: "fractional prompt", raw: rawUsage{"PromptTokens": 12.5}, want: 0, ok: false},
		{name: "nan prompt", raw: rawUsage{"PromptTokens": math.NaN()}, want: 0, ok: false},
		{name: "inf prompt", raw: rawUsage{"PromptTokens": math.Inf(1)}, want: 0, ok: false},
		{name: "string prompt", raw: rawUsage{"PromptTokens": "12"}, want: 0, ok: false},
		{name: "invalid prompt does not infer", raw: rawUsage{"PromptTokens": int64(0), "TotalTokens": int64(900), "CompletionTokens": int64(300)}, want: 0, ok: false},
		{name: "total not greater than completion", raw: rawUsage{"TotalTokens": int64(300), "CompletionTokens": int64(300)}, want: 0, ok: false},
		{name: "negative completion", raw: rawUsage{"TotalTokens": int64(900), "CompletionTokens": int64(-1)}, want: 0, ok: false},
		{name: "uint overflow rejected", raw: rawUsage{"PromptTokens": uint64(math.MaxUint64)}, want: 0, ok: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := extractPromptTokens(tt.raw)
			if ok != tt.ok || got != tt.want {
				t.Fatalf("extractPromptTokens(%v) = (%d, %t), want (%d, %t)", tt.raw, got, ok, tt.want, tt.ok)
			}
		})
	}
}

func TestForecastRequestArithmetic(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name        string
		view        requestView
		anchor      *anchorState
		mean        float64
		sigma       float64
		wantCentral float64
		wantSafe    int64
	}{
		{
			name:        "cold estimate uses upper density",
			view:        requestView{prefixBytes: 4000, schemaBytes: 1000, historyBytes: 3000, newDataBytes: 2000},
			mean:        0.25,
			sigma:       0.05,
			wantCentral: 2500,
			wantSafe:    3500,
		},
		{
			name:        "anchored additions",
			view:        requestView{prefixBytes: 4000, schemaBytes: 1000, historyBytes: 8000, newDataBytes: 2000},
			anchor:      &anchorState{totalBytes: 10000, promptTokens: 2500},
			mean:        0.25,
			sigma:       0.05,
			wantCentral: 3750,
			wantSafe:    4250,
		},
		{
			name:        "anchored removal without floor",
			view:        requestView{prefixBytes: 4000, schemaBytes: 0, historyBytes: 2000, newDataBytes: 0},
			anchor:      &anchorState{totalBytes: 10000, promptTokens: 2500},
			mean:        0.25,
			sigma:       0.05,
			wantCentral: 1500,
			wantSafe:    1900,
		},
		{
			name:        "anchored removal credits lower density and protected floor",
			view:        requestView{prefixBytes: 2500, schemaBytes: 0, historyBytes: 500, newDataBytes: 0},
			anchor:      &anchorState{totalBytes: 10000, promptTokens: 1000},
			mean:        0.50,
			sigma:       0.10,
			wantCentral: 0,
			wantSafe:    750,
		},
		{
			name:        "safe estimate rounds up",
			view:        requestView{prefixBytes: 0, schemaBytes: 0, historyBytes: 0, newDataBytes: 17},
			mean:        0.25,
			sigma:       0.05,
			wantCentral: 4.25,
			wantSafe:    6,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := forecastRequest(tt.view, tt.anchor, tt.mean, tt.sigma)
			if err != nil {
				t.Fatalf("forecastRequest returned error: %v", err)
			}
			if math.Abs(got.centralTokens-tt.wantCentral) > 1e-9 {
				t.Fatalf("central = %v, want %v", got.centralTokens, tt.wantCentral)
			}
			if got.safeTokens != tt.wantSafe {
				t.Fatalf("safe = %d, want %d", got.safeTokens, tt.wantSafe)
			}
			if !isFinite(got.centralTokens) || !isFinite(got.marginTokens) {
				t.Fatalf("forecast returned non-finite values: %+v", got)
			}
		})
	}
}

func TestForecastRequestRejectsInvalidInputs(t *testing.T) {
	t.Parallel()
	validView := requestView{prefixBytes: 100, schemaBytes: 100, historyBytes: 100, newDataBytes: 100}
	validAnchor := &anchorState{totalBytes: 1000, promptTokens: 300}
	tests := []struct {
		name   string
		view   requestView
		anchor *anchorState
		mean   float64
		sigma  float64
	}{
		{name: "zero bytes", view: requestView{}, mean: 0.3, sigma: 0.05},
		{name: "negative bytes", view: requestView{newDataBytes: -1}, mean: 0.3, sigma: 0.05},
		{name: "byte overflow", view: requestView{prefixBytes: math.MaxInt64, schemaBytes: 1}, mean: 0.3, sigma: 0.05},
		{name: "nan mean", view: validView, mean: math.NaN(), sigma: 0.05},
		{name: "inf mean", view: validView, mean: math.Inf(1), sigma: 0.05},
		{name: "zero mean", view: validView, mean: 0, sigma: 0.05},
		{name: "mean above plausible bounds", view: validView, mean: 3, sigma: 0.05},
		{name: "nan sigma", view: validView, mean: 0.3, sigma: math.NaN()},
		{name: "negative sigma", view: validView, mean: 0.3, sigma: -0.1},
		{name: "invalid anchor bytes", view: validView, anchor: &anchorState{totalBytes: 0, promptTokens: 300}, mean: 0.3, sigma: 0.05},
		{name: "invalid anchor tokens", view: validView, anchor: &anchorState{totalBytes: 1000, promptTokens: 0}, mean: 0.3, sigma: 0.05},
		{
			name:  "token overflow",
			view:  requestView{newDataBytes: math.MaxInt64},
			mean:  2.0,
			sigma: 0.5,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got, err := forecastRequest(tt.view, tt.anchor, tt.mean, tt.sigma); err == nil {
				t.Fatalf("forecastRequest succeeded with %+v", got)
			}
		})
	}
	if _, err := forecastRequest(validView, validAnchor, 0.3, 0.05); err != nil {
		t.Fatalf("valid forecast failed: %v", err)
	}
}

type recordingFilter struct {
	calls      []string
	mean       float64
	sigma      float64
	lastDelta  int64
	lastHadZ   bool
	invalidErr error
}

func (f *recordingFilter) Name() string { return "recording" }

func (f *recordingFilter) Snapshot() (float64, float64, error) {
	f.calls = append(f.calls, "snapshot")
	return f.mean, f.sigma, nil
}

func (f *recordingFilter) Invalidate() error {
	f.calls = append(f.calls, "invalidate")
	return nil
}

func (f *recordingFilter) Advance(input filterInput) error {
	f.lastDelta = input.deltaBytes
	f.lastHadZ = input.z != nil
	f.calls = append(f.calls, fmt.Sprintf("advance:z=%t:delta=%d", input.z != nil, input.deltaBytes))
	return nil
}

func manualTrace(rounds []traceRound) trace {
	budget := experimentBudget()
	thresholds, _ := budget.thresholds()
	return trace{
		scenarioName: "manual",
		seed:         1,
		budget:       budget,
		thresholds:   thresholds,
		rounds:       rounds,
	}
}

func manualRound(bytes int64, promptTokens int64, mode usageMode, rebuilt, schemaChanged bool) traceRound {
	usage := rawUsage(nil)
	switch mode {
	case usagePromptDirect:
		usage = rawUsage{"PromptTokens": promptTokens}
	case usageMissing:
		usage = nil
	default:
		usage = rawUsage{"PromptTokens": promptTokens}
	}
	return traceRound{
		request:       requestView{newDataBytes: bytes},
		usage:         usage,
		rebuilt:       rebuilt,
		schemaChanged: schemaChanged,
		trueTokens:    promptTokens,
	}
}

func TestMeasurementLifecycleAndInvalidation(t *testing.T) {
	t.Parallel()
	rounds := []traceRound{
		manualRound(1000, 300, usagePromptDirect, false, false),
		manualRound(2000, 600, usageMissing, false, false),
		manualRound(3000, 900, usagePromptDirect, false, false),
		manualRound(4000, 1200, usagePromptDirect, true, false),
		manualRound(5000, 1500, usagePromptDirect, false, false),
		manualRound(6000, 1800, usagePromptDirect, false, true),
	}
	tr := manualTrace(rounds)
	filter := &recordingFilter{mean: 0.3, sigma: 0.05}
	run, err := runCandidateOnTrace(tr, filter)
	if err != nil {
		t.Fatalf("runCandidateOnTrace returned error: %v", err)
	}
	wantOutcomes := []observationOutcome{
		observationAnchor,
		observationMissing,
		observationTrained,
		observationAnchor,
		observationTrained,
		observationAnchor,
	}
	if len(run.Scores) != len(wantOutcomes) {
		t.Fatalf("got %d scores, want %d", len(run.Scores), len(wantOutcomes))
	}
	for i, want := range wantOutcomes {
		if run.Scores[i].Outcome != want {
			t.Fatalf("round %d outcome = %v, want %v", i, run.Scores[i].Outcome, want)
		}
	}
	wantCalls := []string{
		"snapshot", "advance:z=false:delta=0",
		"snapshot", "advance:z=false:delta=0",
		"snapshot", "advance:z=true:delta=2000",
		"invalidate", "snapshot", "advance:z=false:delta=0",
		"snapshot", "advance:z=true:delta=1000",
		"invalidate", "snapshot", "advance:z=false:delta=0",
		"snapshot",
	}
	if !reflect.DeepEqual(filter.calls, wantCalls) {
		t.Fatalf("filter calls = %v, want %v", filter.calls, wantCalls)
	}
}

func TestSampleRejectionReanchorsWithoutTraining(t *testing.T) {
	t.Parallel()
	rounds := []traceRound{
		manualRound(1000, 300, usagePromptDirect, false, false),
		manualRound(2000, 3000, usagePromptDirect, false, false),
		manualRound(3000, 3300, usagePromptDirect, false, false),
		manualRound(4000, 9000, usagePromptDirect, false, false),
		manualRound(5000, 3700, usagePromptDirect, false, false),
		manualRound(6500, 3600, usagePromptDirect, false, false),
		manualRound(7500, 4000, usagePromptDirect, false, false),
	}
	tr := manualTrace(rounds)
	filter := &recordingFilter{mean: 0.3, sigma: 0.05}
	run, err := runCandidateOnTrace(tr, filter)
	if err != nil {
		t.Fatalf("runCandidateOnTrace returned error: %v", err)
	}
	wantOutcomes := []observationOutcome{
		observationAnchor,
		observationSampleRejected,
		observationTrained,
		observationInvalid,
		observationTrained,
		observationSampleRejected,
		observationTrained,
	}
	for i, want := range wantOutcomes {
		if run.Scores[i].Outcome != want {
			t.Fatalf("round %d outcome = %v, want %v", i, run.Scores[i].Outcome, want)
		}
	}
	wantCalls := []string{
		"snapshot", "advance:z=false:delta=0",
		"snapshot", "advance:z=false:delta=0",
		"snapshot", "advance:z=true:delta=1000",
		"snapshot", "advance:z=false:delta=0",
		"snapshot", "advance:z=true:delta=2000",
		"snapshot", "advance:z=false:delta=0",
		"snapshot", "advance:z=true:delta=1000",
		"snapshot",
	}
	if !reflect.DeepEqual(filter.calls, wantCalls) {
		t.Fatalf("filter calls = %v, want %v", filter.calls, wantCalls)
	}
}

func TestCompactHistoryRejectsNonShrinkingRewrite(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name  string
		bytes int64
	}{
		{name: "larger", bytes: 200},
		{name: "equal", bytes: 400},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			groups := [][]block{{{kind: contentProse, bytes: tc.bytes}}}
			next, gotBytes, gotTokens, compacted := compactHistory(groups, 0)
			if compacted {
				t.Fatalf("compactHistory accepted non-shrinking rewrite for %d bytes", tc.bytes)
			}
			if gotBytes != tc.bytes || gotTokens != blocksTokens(groups[0]) {
				t.Fatalf("returned size = (%d,%d), want (%d,%d)", gotBytes, gotTokens, tc.bytes, blocksTokens(groups[0]))
			}
			if !reflect.DeepEqual(next, groups) {
				t.Fatalf("returned groups = %v, want original %v", next, groups)
			}
		})
	}
}

func TestSmallDeltaRecordsAnchorWithoutTraining(t *testing.T) {
	t.Parallel()
	rounds := []traceRound{
		manualRound(1000, 300, usagePromptDirect, false, false),
		manualRound(1100, 330, usagePromptDirect, false, false),
		manualRound(2000, 600, usagePromptDirect, false, false),
	}
	tr := manualTrace(rounds)
	filter := &recordingFilter{mean: 0.3, sigma: 0.05}
	run, err := runCandidateOnTrace(tr, filter)
	if err != nil {
		t.Fatalf("runCandidateOnTrace returned error: %v", err)
	}
	wantOutcomes := []observationOutcome{observationAnchor, observationAnchor, observationTrained}
	for i, want := range wantOutcomes {
		if run.Scores[i].Outcome != want {
			t.Fatalf("round %d outcome = %v, want %v", i, run.Scores[i].Outcome, want)
		}
	}
	if filter.lastDelta != 900 {
		t.Fatalf("trained delta = %d, want 900 from the updated anchor", filter.lastDelta)
	}
}

func TestCandidateForecastsArePure(t *testing.T) {
	t.Parallel()
	view := requestView{prefixBytes: 9000, schemaBytes: 5000, historyBytes: 20000, newDataBytes: 7000}
	anchor := &anchorState{totalBytes: 30000, promptTokens: 9000}
	for _, spec := range candidateSpecs() {
		t.Run(spec.name, func(t *testing.T) {
			if spec.newFilter == nil {
				checkProductionForecastPurity(t)
				return
			}
			filter, err := spec.newFilter()
			if err != nil {
				t.Fatalf("newFilter error: %v", err)
			}
			mean1, sigma1, err := filter.Snapshot()
			if err != nil {
				t.Fatalf("first Snapshot error: %v", err)
			}
			first, err := forecastRequest(view, anchor, mean1, sigma1)
			if err != nil {
				t.Fatalf("first forecast error: %v", err)
			}
			second, err := forecastRequest(view, anchor, mean1, sigma1)
			if err != nil {
				t.Fatalf("second forecast error: %v", err)
			}
			mean2, sigma2, err := filter.Snapshot()
			if err != nil {
				t.Fatalf("second Snapshot error: %v", err)
			}
			if first != second {
				t.Fatalf("repeated forecast changed: %+v vs %+v", first, second)
			}
			if mean1 != mean2 || sigma1 != sigma2 {
				t.Fatalf("Snapshot mutated state: (%v,%v) vs (%v,%v)", mean1, sigma1, mean2, sigma2)
			}
		})
	}
}

func copyTrace(tr trace) trace {
	copied := tr
	copied.rounds = make([]traceRound, len(tr.rounds))
	for i, round := range tr.rounds {
		copied.rounds[i] = round
		if round.usage != nil {
			usageCopy := make(rawUsage, len(round.usage))
			for k, v := range round.usage {
				usageCopy[k] = v
			}
			copied.rounds[i].usage = usageCopy
		}
	}
	return copied
}

func firstForecasts(run candidateRun, count int) ([]float64, []int64) {
	central := make([]float64, count)
	safe := make([]int64, count)
	for i := 0; i < count; i++ {
		central[i] = run.Scores[i].CentralTokens
		safe[i] = run.Scores[i].SafeTokens
	}
	return central, safe
}

func TestLookAheadDetection(t *testing.T) {
	t.Parallel()
	scenario := findScenario(t, "steady")
	tr, err := generateTrace(scenario, 2001)
	if err != nil {
		t.Fatalf("generateTrace error: %v", err)
	}
	const cutoff = 4
	for _, spec := range candidateSpecs() {
		t.Run(spec.name, func(t *testing.T) {
			fullRunner, err := spec.newRunner()
			if err != nil {
				t.Fatalf("newRunner error: %v", err)
			}
			fullRun, err := fullRunner.Run(tr)
			if err != nil {
				t.Fatalf("full run error: %v", err)
			}
			wantCentral, wantSafe := firstForecasts(fullRun, cutoff)

			prefix := copyTrace(tr)
			prefix.rounds = prefix.rounds[:cutoff]
			prefixRunner, err := spec.newRunner()
			if err != nil {
				t.Fatalf("newRunner error: %v", err)
			}
			prefixRun, err := prefixRunner.Run(prefix)
			if err != nil {
				t.Fatalf("prefix run error: %v", err)
			}
			gotCentral, gotSafe := firstForecasts(prefixRun, cutoff)
			if !reflect.DeepEqual(gotCentral, wantCentral) || !reflect.DeepEqual(gotSafe, wantSafe) {
				t.Fatalf("prefix predictions differ: safe %v vs %v", gotSafe, wantSafe)
			}

			mutated := copyTrace(tr)
			mutated.scenarioName = "poisoned-label"
			for i := range mutated.rounds {
				mutated.rounds[i].trueTokens = mutated.rounds[i].trueTokens*3 + 17
				mutated.rounds[i].abruptShift = !mutated.rounds[i].abruptShift
				if i >= cutoff-1 {
					mutated.rounds[i].usage = rawUsage{"PromptTokens": math.NaN()}
				}
			}
			mutatedRunner, err := spec.newRunner()
			if err != nil {
				t.Fatalf("newRunner error: %v", err)
			}
			mutatedRun, err := mutatedRunner.Run(mutated)
			if err != nil {
				t.Fatalf("mutated run error: %v", err)
			}
			gotCentral, gotSafe = firstForecasts(mutatedRun, cutoff)
			if !reflect.DeepEqual(gotCentral, wantCentral) || !reflect.DeepEqual(gotSafe, wantSafe) {
				t.Fatalf("future or hidden fields changed early predictions: safe %v vs %v", gotSafe, wantSafe)
			}

			pastChanged := copyTrace(tr)
			changedIndex := cutoff - 2
			round := pastChanged.rounds[changedIndex]
			bytesDelta := round.request.totalBytes() - pastChanged.rounds[changedIndex-1].request.totalBytes()
			spike := round.trueTokens + bytesDelta/2
			pastChanged.rounds[changedIndex].usage = rawUsage{"PromptTokens": spike}
			pastRunner, err := spec.newRunner()
			if err != nil {
				t.Fatalf("newRunner error: %v", err)
			}
			pastRun, err := pastRunner.Run(pastChanged)
			if err != nil {
				t.Fatalf("past-changed run error: %v", err)
			}
			if pastRun.Scores[cutoff-1].CentralTokens == wantCentral[cutoff-1] {
				t.Fatalf("mutating past observation did not change later prediction; look-ahead test is ineffective")
			}
		})
	}
}

func TestNonFiniteAndMalformedInputs(t *testing.T) {
	t.Parallel()
	ewmaCases := []struct {
		name   string
		mutate func(*ewmaParams)
	}{
		{name: "nan x0", mutate: func(p *ewmaParams) { p.X0 = math.NaN() }},
		{name: "inf v0", mutate: func(p *ewmaParams) { p.V0 = math.Inf(1) }},
		{name: "zero q", mutate: func(p *ewmaParams) { p.Q = 0 }},
		{name: "nan alpha", mutate: func(p *ewmaParams) { p.AlphaUp = math.NaN() }},
		{name: "beta above one", mutate: func(p *ewmaParams) { p.Beta = 1.5 }},
		{name: "negative reset", mutate: func(p *ewmaParams) { p.ResetPenalty = -1 }},
	}
	for _, tc := range ewmaCases {
		t.Run(tc.name, func(t *testing.T) {
			params := defaultEWMAParams()
			tc.mutate(&params)
			if _, err := newEWMA(params); err == nil {
				t.Fatal("newEWMA accepted invalid parameters")
			}
		})
	}
	adaptiveCases := []struct {
		name   string
		mutate func(*adaptiveKalmanParams)
	}{
		{name: "nan r", mutate: func(p *adaptiveKalmanParams) { p.R = math.NaN() }},
		{name: "zero ref delta", mutate: func(p *adaptiveKalmanParams) { p.RefDeltaBytes = 0 }},
		{name: "inverted r scale", mutate: func(p *adaptiveKalmanParams) { p.MinRScale = 5; p.MaxRScale = 1 }},
		{name: "inf surprise z", mutate: func(p *adaptiveKalmanParams) { p.SurpriseZ = math.Inf(1) }},
		{name: "nan surprise gain", mutate: func(p *adaptiveKalmanParams) { p.SurpriseGain = math.NaN() }},
	}
	for _, tc := range adaptiveCases {
		t.Run(tc.name, func(t *testing.T) {
			params := defaultAdaptiveKalmanParams()
			tc.mutate(&params)
			if _, err := newAdaptiveKalman(params); err == nil {
				t.Fatal("newAdaptiveKalman accepted invalid parameters")
			}
		})
	}

	badZ := []float64{math.NaN(), math.Inf(1), math.Inf(-1), 0, -0.2, maxPlausibleDensity + 1}
	for _, spec := range candidateSpecs() {
		if spec.newFilter == nil {
			continue
		}
		t.Run(spec.name, func(t *testing.T) {
			filter, err := spec.newFilter()
			if err != nil {
				t.Fatalf("newFilter error: %v", err)
			}
			meanBefore, sigmaBefore, err := filter.Snapshot()
			if err != nil {
				t.Fatalf("Snapshot error: %v", err)
			}
			for _, z := range badZ {
				value := z
				if err := filter.Advance(filterInput{z: &value, deltaBytes: 1000}); err == nil {
					t.Fatalf("Advance accepted invalid z %v", z)
				}
			}
			validZ := 0.3
			if err := filter.Advance(filterInput{z: &validZ, deltaBytes: 0}); err == nil {
				t.Fatal("Advance accepted zero delta bytes")
			}
			meanAfter, sigmaAfter, err := filter.Snapshot()
			if err != nil {
				t.Fatalf("Snapshot after invalid inputs error: %v", err)
			}
			if meanBefore != meanAfter || sigmaBefore != sigmaAfter {
				t.Fatalf("invalid inputs mutated state: (%v,%v) -> (%v,%v)", meanBefore, sigmaBefore, meanAfter, sigmaAfter)
			}
		})
	}
}

func findScenario(tb testing.TB, name string) scenario {
	tb.Helper()
	for _, sc := range scenarios() {
		if sc.name == name {
			return sc
		}
	}
	tb.Fatalf("scenario %q not found", name)
	return scenario{}
}

func TestTraceGenerationDeterministic(t *testing.T) {
	t.Parallel()
	scenario := findScenario(t, "steady")
	first, err := generateTrace(scenario, 2001)
	if err != nil {
		t.Fatalf("first generateTrace error: %v", err)
	}
	second, err := generateTrace(scenario, 2001)
	if err != nil {
		t.Fatalf("second generateTrace error: %v", err)
	}
	if !reflect.DeepEqual(first, second) {
		t.Fatal("same scenario and seed produced different traces")
	}
	other, err := generateTrace(scenario, 2002)
	if err != nil {
		t.Fatalf("other generateTrace error: %v", err)
	}
	if reflect.DeepEqual(first, other) {
		t.Fatal("different seeds produced identical traces")
	}
}

func TestScenariosCoverRequiredEvents(t *testing.T) {
	t.Parallel()
	rebuilds := map[string]int{}
	schemaChanges := map[string]int{}
	shifts := map[string]int{}
	for _, sc := range scenarios() {
		tr, err := generateTrace(sc, 2001)
		if err != nil {
			t.Fatalf("generateTrace(%q) error: %v", sc.name, err)
		}
		if len(tr.rounds) != sc.rounds {
			t.Fatalf("scenario %q produced %d rounds, want %d", sc.name, len(tr.rounds), sc.rounds)
		}
		for _, round := range tr.rounds {
			if round.request.totalBytes() <= 0 || round.trueTokens <= 0 {
				t.Fatalf("scenario %q produced nonpositive request metrics", sc.name)
			}
			if round.rebuilt {
				rebuilds[sc.name]++
			}
			if round.schemaChanged {
				schemaChanges[sc.name]++
			}
			if round.abruptShift {
				shifts[sc.name]++
			}
		}
	}
	if rebuilds["repeated_compaction"] < 2 {
		t.Fatalf("repeated_compaction rebuilds = %d, want at least 2", rebuilds["repeated_compaction"])
	}
	if schemaChanges["schema_changes"] != 3 {
		t.Fatalf("schema_changes schema changes = %d, want 3", schemaChanges["schema_changes"])
	}
	if shifts["abrupt_switches"] != 3 {
		t.Fatalf("abrupt_switches shift markers = %d, want 3", shifts["abrupt_switches"])
	}
	if shifts["long_stability_switch"] != 1 {
		t.Fatalf("long_stability_switch shift markers = %d, want 1", shifts["long_stability_switch"])
	}
}

func TestObservationOutcomesCoverage(t *testing.T) {
	t.Parallel()
	scenario := findScenario(t, "usage_anomalies")
	tr, err := generateTrace(scenario, 2001)
	if err != nil {
		t.Fatalf("generateTrace error: %v", err)
	}
	filter := &recordingFilter{mean: 0.3, sigma: 0.05}
	run, err := runCandidateOnTrace(tr, filter)
	if err != nil {
		t.Fatalf("runCandidateOnTrace error: %v", err)
	}
	counts := map[observationOutcome]int{}
	for _, score := range run.Scores {
		counts[score.Outcome]++
	}
	if counts[observationMissing] == 0 {
		t.Fatal("usage_anomalies produced no missing observations")
	}
	if counts[observationInvalid] == 0 {
		t.Fatal("usage_anomalies produced no invalid observations")
	}
	if counts[observationTrained] == 0 || counts[observationAnchor] == 0 {
		t.Fatal("usage_anomalies produced no trained or anchor observations")
	}
}

func TestPolicyOracleScoring(t *testing.T) {
	t.Parallel()
	budget := experimentBudget()
	thresholds, err := budget.thresholds()
	if err != nil {
		t.Fatalf("thresholds error: %v", err)
	}
	// Cold forecast: (0.30 + 2*0.05) * 300000 = 120000 triggers compaction,
	// while the hidden actual input is 60000 (at or below target 65536).
	triggerTrace := manualTrace([]traceRound{{
		request:    requestView{newDataBytes: 300000},
		usage:      nil,
		trueTokens: 60000,
	}})
	triggerFilter := &recordingFilter{mean: 0.30, sigma: 0.05}
	triggerRun, err := runCandidateOnTrace(triggerTrace, triggerFilter)
	if err != nil {
		t.Fatalf("trigger run error: %v", err)
	}
	score := triggerRun.Scores[0]
	if !score.Trigger || !score.PrematureCompaction || !score.UnnecessaryCompaction {
		t.Fatalf("expected trigger, premature and unnecessary compaction flags, got %+v", score)
	}
	if score.UnsafeAdmission || score.MissedTrigger {
		t.Fatalf("unexpected unsafe or missed flags: %+v", score)
	}
	// Cold forecast: (0.20 + 2*0.02) * 300000 = 72000 stays below the trigger,
	// while the hidden actual input is 120000 (above input limit 114688).
	unsafeTrace := manualTrace([]traceRound{{
		request:    requestView{newDataBytes: 300000},
		usage:      nil,
		trueTokens: 120000,
	}})
	unsafeFilter := &recordingFilter{mean: 0.20, sigma: 0.02}
	unsafeRun, err := runCandidateOnTrace(unsafeTrace, unsafeFilter)
	if err != nil {
		t.Fatalf("unsafe run error: %v", err)
	}
	score = unsafeRun.Scores[0]
	if score.Trigger || !score.UnsafeAdmission || !score.MissedTrigger {
		t.Fatalf("expected untriggered unsafe admission and missed trigger, got %+v", score)
	}
	if score.PrematureCompaction || score.UnnecessaryCompaction {
		t.Fatalf("unexpected compaction flags: %+v", score)
	}
	if score.SafeTokens >= thresholds.Trigger || score.ActualTokens <= thresholds.InputLimit {
		t.Fatalf("manual fixture did not straddle thresholds as intended: %+v", score)
	}
}

type nonFiniteFilter struct {
	mean  float64
	sigma float64
}

func (f *nonFiniteFilter) Name() string { return "non-finite" }

func (f *nonFiniteFilter) Snapshot() (float64, float64, error) {
	return f.mean, f.sigma, nil
}

func (f *nonFiniteFilter) Invalidate() error { return nil }

func (f *nonFiniteFilter) Advance(filterInput) error { return nil }

func TestRunRejectsNonFiniteEstimates(t *testing.T) {
	t.Parallel()
	tr := manualTrace([]traceRound{{
		request:    requestView{newDataBytes: 1000},
		usage:      rawUsage{"PromptTokens": 300},
		trueTokens: 300,
	}})
	cases := []struct {
		name   string
		filter densityFilter
	}{
		{name: "nan mean", filter: &nonFiniteFilter{mean: math.NaN(), sigma: 0.05}},
		{name: "inf mean", filter: &nonFiniteFilter{mean: math.Inf(1), sigma: 0.05}},
		{name: "nan sigma", filter: &nonFiniteFilter{mean: 0.3, sigma: math.NaN()}},
		{name: "negative sigma", filter: &nonFiniteFilter{mean: 0.3, sigma: -1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := runCandidateOnTrace(tr, tc.filter); err == nil {
				t.Fatal("runCandidateOnTrace accepted non-finite or invalid estimator state")
			}
		})
	}
}

func TestAbsentUsageScenarioStaysCold(t *testing.T) {
	t.Parallel()
	scenario := findScenario(t, "absent_usage")
	tr, err := generateTrace(scenario, evaluationSeeds[0])
	if err != nil {
		t.Fatalf("generateTrace error: %v", err)
	}
	runner, err := newProductionRunner()
	if err != nil {
		t.Fatalf("newProductionRunner error: %v", err)
	}
	run, err := runner.Run(tr)
	if err != nil {
		t.Fatalf("production run error: %v", err)
	}
	for i, score := range run.Scores {
		if score.Outcome != observationMissing {
			t.Fatalf("round %d outcome = %v, want missing", i, score.Outcome)
		}
		if !isFinite(score.CentralTokens) || score.SafeTokens <= 0 {
			t.Fatalf("round %d produced invalid forecast: %+v", i, score)
		}
	}
}
