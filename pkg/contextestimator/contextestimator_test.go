package contextestimator

import (
	"go/parser"
	"go/token"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"
	"testing"
)

func almostEqual(a, b, tolerance float64) bool {
	return math.Abs(a-b) <= tolerance
}

// TestNoInternalImports fails if any non-test file of this package imports an
// internal/ path or a non-standard-library package: numeric independence from
// the internal tree and external dependencies is a hard package requirement.
func TestNoInternalImports(t *testing.T) {
	t.Parallel()
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatalf("ReadDir error: %v", err)
	}
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".go") || strings.HasSuffix(entry.Name(), "_test.go") {
			continue
		}
		file, err := parser.ParseFile(token.NewFileSet(), entry.Name(), nil, parser.ImportsOnly)
		if err != nil {
			t.Fatalf("parse %s error: %v", entry.Name(), err)
		}
		for _, imp := range file.Imports {
			importPath, err := strconv.Unquote(imp.Path.Value)
			if err != nil {
				t.Fatalf("%s has invalid import literal %s: %v", entry.Name(), imp.Path.Value, err)
			}
			if strings.Contains(importPath, "tg-harness/internal/") {
				t.Errorf("%s must not import internal package %q", entry.Name(), importPath)
			}
			first, _, _ := strings.Cut(importPath, "/")
			if strings.Contains(first, ".") {
				t.Errorf("%s must import standard library packages only, got %q", entry.Name(), importPath)
			}
		}
	}
}

func TestApprovedConstants(t *testing.T) {
	t.Parallel()
	if initialDensity != 0.45 || initialVariance != 0.0016 ||
		processNoise != 0.0016 || measurementNoise != 0.0036 ||
		resetPenalty != 0.0016 || marginZ != 2.0 ||
		minDensity != 0.02 || maxDensity != 2.0 ||
		minVariance != 1e-9 || maxVariance != 0.25 ||
		maxForecastDensity != 4.0 || minInformativeDeltaBytes != 256 {
		t.Fatal("approved estimator constants changed")
	}
}

func TestNewStateAndRestoreValidation(t *testing.T) {
	t.Parallel()
	est := New()
	state := est.State()
	if state.Density != initialDensity || state.Variance != initialVariance ||
		state.HasAnchor || state.AnchorBytes != 0 || state.AnchorTokens != 0 {
		t.Fatalf("unexpected initial state: %+v", state)
	}
	valid := State{
		Density:      0.30,
		Variance:     0.0025,
		HasAnchor:    true,
		AnchorBytes:  10000,
		AnchorTokens: 3000,
	}
	restored, err := NewFromState(valid)
	if err != nil {
		t.Fatalf("NewFromState valid state error: %v", err)
	}
	if got := restored.State(); got != valid {
		t.Fatalf("restored state = %+v, want %+v", got, valid)
	}
	boundaries := []State{
		{Density: minDensity, Variance: minVariance},
		{Density: maxDensity, Variance: maxVariance},
	}
	for _, state := range boundaries {
		if _, err := NewFromState(state); err != nil {
			t.Fatalf("NewFromState boundary state %+v error: %v", state, err)
		}
	}
	invalid := []struct {
		name  string
		state State
	}{
		{name: "zero state", state: State{}},
		{name: "nan density", state: State{Density: math.NaN(), Variance: 0.0016}},
		{name: "inf density", state: State{Density: math.Inf(1), Variance: 0.0016}},
		{name: "density below min", state: State{Density: 0.019, Variance: 0.0016}},
		{name: "density above max", state: State{Density: 2.01, Variance: 0.0016}},
		{name: "nan variance", state: State{Density: 0.3, Variance: math.NaN()}},
		{name: "zero variance", state: State{Density: 0.3, Variance: 0}},
		{name: "variance above max", state: State{Density: 0.3, Variance: 0.251}},
		{name: "unanchored with anchor bytes", state: State{Density: 0.3, Variance: 0.0016, AnchorBytes: 1000}},
		{name: "unanchored with anchor tokens", state: State{Density: 0.3, Variance: 0.0016, AnchorTokens: 300}},
		{name: "zero anchor bytes", state: State{Density: 0.3, Variance: 0.0016, HasAnchor: true, AnchorTokens: 300}},
		{name: "zero anchor tokens", state: State{Density: 0.3, Variance: 0.0016, HasAnchor: true, AnchorBytes: 1000}},
		{
			name: "implausible anchor high",
			state: State{
				Density: 0.3, Variance: 0.0016, HasAnchor: true,
				AnchorBytes: 1000, AnchorTokens: 3000,
			},
		},
		{
			name: "implausible anchor low",
			state: State{
				Density: 0.3, Variance: 0.0016, HasAnchor: true,
				AnchorBytes: 100000, AnchorTokens: 1000,
			},
		},
	}
	for _, tc := range invalid {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := NewFromState(tc.state); err == nil {
				t.Fatalf("NewFromState accepted invalid state %+v", tc.state)
			}
		})
	}
	var nilEstimator *Estimator
	if nilEstimator.State() != (State{}) {
		t.Fatal("nil estimator State must return zero state")
	}
	if _, err := nilEstimator.Forecast(RequestSize{TotalBytes: 1000}); err == nil {
		t.Fatal("nil estimator Forecast must fail")
	}
	if _, err := nilEstimator.Observe(Observation{Request: RequestSize{TotalBytes: 1000}}); err == nil {
		t.Fatal("nil estimator Observe must fail")
	}
	if err := nilEstimator.Invalidate(); err == nil {
		t.Fatal("nil estimator Invalidate must fail")
	}
	var zero Estimator
	if _, err := zero.Forecast(RequestSize{TotalBytes: 1000}); err == nil {
		t.Fatal("zero estimator Forecast must fail")
	}
}

func TestForecastColdApproved(t *testing.T) {
	t.Parallel()
	est := New()
	request := RequestSize{TotalBytes: 10000, ProtectedBytes: 5000}
	first, err := est.Forecast(request)
	if err != nil {
		t.Fatalf("Forecast error: %v", err)
	}
	sigma := math.Sqrt(initialVariance + processNoise + measurementNoise)
	upper := initialDensity + marginZ*sigma
	central := initialDensity * float64(request.TotalBytes)
	conservative := upper * float64(request.TotalBytes)
	if !almostEqual(first.CentralTokens, central, 1e-9) {
		t.Fatalf("central = %v, want %v", first.CentralTokens, central)
	}
	if !almostEqual(first.MarginTokens, conservative-central, 1e-9) {
		t.Fatalf("margin = %v, want %v", first.MarginTokens, conservative-central)
	}
	if first.SafeTokens != int64(math.Ceil(conservative)) {
		t.Fatalf("safe = %d, want %d", first.SafeTokens, int64(math.Ceil(conservative)))
	}
	if first.SafeTokens < int64(math.Ceil(first.CentralTokens)) {
		t.Fatal("safe estimate must be at least the rounded-up central estimate")
	}
	before := est.State()
	second, err := est.Forecast(request)
	if err != nil {
		t.Fatalf("second Forecast error: %v", err)
	}
	after := est.State()
	if first != second {
		t.Fatalf("repeated Forecast changed: %+v vs %+v", first, second)
	}
	if before != after {
		t.Fatalf("Forecast mutated calibration state: %+v vs %+v", before, after)
	}
	rounded, err := est.Forecast(RequestSize{TotalBytes: 17})
	if err != nil {
		t.Fatalf("rounded Forecast error: %v", err)
	}
	if rounded.SafeTokens != int64(math.Ceil(rounded.CentralTokens+rounded.MarginTokens)) {
		t.Fatalf("safe rounding = %d, want ceil(central+margin)", rounded.SafeTokens)
	}
}

func TestForecastAnchoredArithmetic(t *testing.T) {
	t.Parallel()
	base := State{Density: 0.25, Variance: 0.0004, HasAnchor: true, AnchorBytes: 10000, AnchorTokens: 2500}
	est, err := NewFromState(base)
	if err != nil {
		t.Fatalf("NewFromState error: %v", err)
	}
	predictive := base.Variance + processNoise
	sigma := math.Sqrt(predictive + measurementNoise)
	upper := base.Density + marginZ*sigma
	lower := base.Density - marginZ*sigma

	same, err := est.Forecast(RequestSize{TotalBytes: 10000, ProtectedBytes: 5000})
	if err != nil {
		t.Fatalf("identical-anchor Forecast error: %v", err)
	}
	if same.CentralTokens != 2500 || same.MarginTokens != 0 || same.SafeTokens != 2500 {
		t.Fatalf("identical-anchor forecast = %+v, want prior prompt counted once", same)
	}

	addition, err := est.Forecast(RequestSize{TotalBytes: 12000, ProtectedBytes: 5000})
	if err != nil {
		t.Fatalf("addition Forecast error: %v", err)
	}
	wantCentral := 2500 + base.Density*2000
	wantConservative := 2500 + upper*2000
	if !almostEqual(addition.CentralTokens, wantCentral, 1e-9) {
		t.Fatalf("addition central = %v, want %v", addition.CentralTokens, wantCentral)
	}
	if addition.SafeTokens != int64(math.Ceil(wantConservative)) {
		t.Fatalf("addition safe = %d, want %d", addition.SafeTokens, int64(math.Ceil(wantConservative)))
	}

	removal, err := est.Forecast(RequestSize{TotalBytes: 6000, ProtectedBytes: 0})
	if err != nil {
		t.Fatalf("removal Forecast error: %v", err)
	}
	wantRemovalCentral := math.Max(0, 2500-base.Density*4000)
	wantRemovalConservative := math.Max(0, 2500-lower*4000)
	if !almostEqual(removal.CentralTokens, wantRemovalCentral, 1e-9) {
		t.Fatalf("removal central = %v, want %v", removal.CentralTokens, wantRemovalCentral)
	}
	if removal.SafeTokens != int64(math.Ceil(wantRemovalConservative)) {
		t.Fatalf("removal safe = %d, want %d", removal.SafeTokens, int64(math.Ceil(wantRemovalConservative)))
	}

	dense, err := NewFromState(State{
		Density: 1.0, Variance: 0.0036, HasAnchor: true, AnchorBytes: 10000, AnchorTokens: 10000,
	})
	if err != nil {
		t.Fatalf("NewFromState dense error: %v", err)
	}
	floorState, err := NewFromState(State{
		Density: 1.0, Variance: 0.0036, HasAnchor: true, AnchorBytes: 10000, AnchorTokens: 3000,
	})
	if err != nil {
		t.Fatalf("NewFromState floor error: %v", err)
	}
	sigma = math.Sqrt(0.0036 + processNoise + measurementNoise)
	lower = 1.0 - marginZ*sigma
	floorForecast, err := floorState.Forecast(RequestSize{TotalBytes: 1000, ProtectedBytes: 900})
	if err != nil {
		t.Fatalf("floor Forecast error: %v", err)
	}
	wantFloor := lower * 900
	if !almostEqual(floorForecast.CentralTokens, 0, 1e-9) {
		t.Fatalf("floor central = %v, want 0", floorForecast.CentralTokens)
	}
	if floorForecast.SafeTokens != int64(math.Ceil(wantFloor)) {
		t.Fatalf("floor safe = %d, want %d", floorForecast.SafeTokens, int64(math.Ceil(wantFloor)))
	}
	normal, err := dense.Forecast(RequestSize{TotalBytes: 2000, ProtectedBytes: 1000})
	if err != nil {
		t.Fatalf("normal removal Forecast error: %v", err)
	}
	wantNormalConservative := math.Max(10000-lower*8000, lower*1000)
	if normal.SafeTokens != int64(math.Ceil(wantNormalConservative)) {
		t.Fatalf("normal removal safe = %d, want %d", normal.SafeTokens, int64(math.Ceil(wantNormalConservative)))
	}
}

func TestForecastRejectsInvalidInputsAndOverflow(t *testing.T) {
	t.Parallel()
	est := New()
	badRequests := []RequestSize{
		{},
		{TotalBytes: -1},
		{TotalBytes: 1000, ProtectedBytes: -1},
		{TotalBytes: 1000, ProtectedBytes: 1001},
	}
	for _, request := range badRequests {
		before := est.State()
		if _, err := est.Forecast(request); err == nil {
			t.Fatalf("Forecast accepted invalid request %+v", request)
		}
		if est.State() != before {
			t.Fatalf("invalid Forecast mutated state: %+v vs %+v", est.State(), before)
		}
	}
	high, err := NewFromState(State{Density: maxDensity, Variance: maxVariance})
	if err != nil {
		t.Fatalf("NewFromState high error: %v", err)
	}
	if _, err := high.Forecast(RequestSize{TotalBytes: math.MaxInt64}); err == nil {
		t.Fatal("Forecast accepted an overflowing cold estimate")
	}
	low, err := NewFromState(State{Density: minDensity, Variance: minVariance})
	if err != nil {
		t.Fatalf("NewFromState low error: %v", err)
	}
	if large, err := low.Forecast(RequestSize{
		TotalBytes:     math.MaxInt64,
		ProtectedBytes: math.MaxInt64 / 2,
	}); err != nil || !isFinite(large.CentralTokens) || large.SafeTokens <= 0 {
		t.Fatalf("Forecast rejected a large finite estimate: %+v error=%v", large, err)
	}
	anchored, err := NewFromState(State{
		Density:      1.0,
		Variance:     0.0016,
		HasAnchor:    true,
		AnchorBytes:  1 << 62,
		AnchorTokens: math.MaxInt64 / 2,
	})
	if err != nil {
		t.Fatalf("NewFromState overflow error: %v", err)
	}
	if _, err := anchored.Forecast(RequestSize{TotalBytes: math.MaxInt64}); err == nil {
		t.Fatal("Forecast accepted an overflowing anchored addition")
	}
}

func TestExtractPromptTokens(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		raw  Usage
		want int64
		ok   bool
	}{
		{name: "nil usage", raw: nil, want: 0, ok: false},
		{name: "empty usage", raw: Usage{}, want: 0, ok: false},
		{name: "irrelevant key", raw: Usage{"Other": int64(5)}, want: 0, ok: false},
		{name: "direct int", raw: Usage{"PromptTokens": 120}, want: 120, ok: true},
		{name: "direct int64", raw: Usage{"PromptTokens": int64(240)}, want: 240, ok: true},
		{name: "direct int32", raw: Usage{"PromptTokens": int32(240)}, want: 240, ok: true},
		{name: "direct uint", raw: Usage{"PromptTokens": uint(240)}, want: 240, ok: true},
		{name: "direct integral float", raw: Usage{"PromptTokens": float64(360)}, want: 360, ok: true},
		{name: "direct integral float32", raw: Usage{"PromptTokens": float32(360)}, want: 360, ok: true},
		{name: "inferred from total and completion", raw: Usage{"TotalTokens": int64(900), "CompletionTokens": int64(300)}, want: 600, ok: true},
		{name: "inferred with zero completion", raw: Usage{"TotalTokens": int64(900), "CompletionTokens": int64(0)}, want: 900, ok: true},
		{name: "prefers prompt over total", raw: Usage{"PromptTokens": int64(500), "TotalTokens": int64(900), "CompletionTokens": int64(300)}, want: 500, ok: true},
		{name: "total alone is rejected", raw: Usage{"TotalTokens": int64(900)}, want: 0, ok: false},
		{name: "zero prompt", raw: Usage{"PromptTokens": int64(0), "TotalTokens": int64(300)}, want: 0, ok: false},
		{name: "negative prompt", raw: Usage{"PromptTokens": int64(-5)}, want: 0, ok: false},
		{name: "fractional prompt", raw: Usage{"PromptTokens": 12.5}, want: 0, ok: false},
		{name: "nan prompt", raw: Usage{"PromptTokens": math.NaN()}, want: 0, ok: false},
		{name: "inf prompt", raw: Usage{"PromptTokens": math.Inf(1)}, want: 0, ok: false},
		{name: "string prompt", raw: Usage{"PromptTokens": "12"}, want: 0, ok: false},
		{name: "bool prompt", raw: Usage{"PromptTokens": true}, want: 0, ok: false},
		{name: "invalid prompt does not infer", raw: Usage{"PromptTokens": int64(0), "TotalTokens": int64(900), "CompletionTokens": int64(300)}, want: 0, ok: false},
		{name: "total not greater than completion", raw: Usage{"TotalTokens": int64(300), "CompletionTokens": int64(300)}, want: 0, ok: false},
		{name: "negative completion", raw: Usage{"TotalTokens": int64(900), "CompletionTokens": int64(-1)}, want: 0, ok: false},
		{name: "fractional completion", raw: Usage{"TotalTokens": int64(900), "CompletionTokens": 1.5}, want: 0, ok: false},
		{name: "uint overflow rejected", raw: Usage{"PromptTokens": uint64(math.MaxUint64)}, want: 0, ok: false},
		{name: "max int64 accepted by parser", raw: Usage{"PromptTokens": int64(math.MaxInt64)}, want: math.MaxInt64, ok: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := extractPromptTokens(tc.raw)
			if ok != tc.ok || got != tc.want {
				t.Fatalf("extractPromptTokens(%v) = (%d, %t), want (%d, %t)", tc.raw, got, ok, tc.want, tc.ok)
			}
		})
	}
}

func TestObservationOutcomesAndReanchoring(t *testing.T) {
	t.Parallel()
	est := New()
	observe := func(bytes, promptTokens int64) ObservationResult {
		t.Helper()
		request := RequestSize{TotalBytes: bytes}
		if _, err := est.Forecast(request); err != nil {
			t.Fatalf("Forecast(%d) error: %v", bytes, err)
		}
		result, err := est.Observe(Observation{
			Request: request,
			Usage:   Usage{"PromptTokens": promptTokens},
		})
		if err != nil {
			t.Fatalf("Observe(%d, %d) error: %v", bytes, promptTokens, err)
		}
		if result.Diagnostic == nil {
			t.Fatalf("missing diagnostic after Forecast for (%d, %d)", bytes, promptTokens)
		}
		return result
	}

	first := observe(1000, 300)
	if first.Outcome != OutcomeAnchor || !first.PromptValid || first.PromptTokens != 300 {
		t.Fatalf("round 0 result = %+v", first)
	}
	state := est.State()
	if state.Density != initialDensity || !almostEqual(state.Variance, initialVariance+processNoise, 1e-12) ||
		!state.HasAnchor || state.AnchorBytes != 1000 || state.AnchorTokens != 300 {
		t.Fatalf("state after anchor = %+v", state)
	}

	rejected := observe(2000, 3000)
	if rejected.Outcome != OutcomeSampleRejected || rejected.PromptTokens != 3000 {
		t.Fatalf("rejected result = %+v", rejected)
	}
	if rejected.Diagnostic.ActualPromptTokens != 3000 ||
		!almostEqual(rejected.Diagnostic.CentralErrorTokens, 3000-rejected.Diagnostic.Forecast.CentralTokens, 1e-9) ||
		rejected.Diagnostic.SafeErrorTokens != 3000-rejected.Diagnostic.Forecast.SafeTokens {
		t.Fatalf("rejected diagnostic = %+v", rejected.Diagnostic)
	}
	state = est.State()
	if state.Density != initialDensity || !almostEqual(state.Variance, initialVariance+2*processNoise, 1e-12) ||
		state.AnchorBytes != 2000 || state.AnchorTokens != 3000 {
		t.Fatalf("state after rejected sample = %+v", state)
	}

	trained := observe(3000, 3300)
	if trained.Outcome != OutcomeTrained || trained.Diagnostic == nil {
		t.Fatalf("trained result = %+v", trained)
	}
	predictive := initialVariance + 2*processNoise + processNoise
	gain := predictive / (predictive + measurementNoise)
	wantDensity := initialDensity + gain*(0.3-initialDensity)
	wantVariance := (1 - gain) * predictive
	state = est.State()
	if !almostEqual(state.Density, wantDensity, 1e-12) || !almostEqual(state.Variance, wantVariance, 1e-12) {
		t.Fatalf("trained state = density %v variance %v, want %v %v", state.Density, state.Variance, wantDensity, wantVariance)
	}
	if state.AnchorBytes != 3000 || state.AnchorTokens != 3300 {
		t.Fatalf("trained anchor = %+v", state)
	}

	beforeInvalid := est.State()
	invalidRequest := RequestSize{TotalBytes: 4000}
	invalidForecast, err := est.Forecast(invalidRequest)
	if err != nil {
		t.Fatalf("Forecast invalid round error: %v", err)
	}
	invalid, err := est.Observe(Observation{
		Request: invalidRequest,
		Usage:   Usage{"PromptTokens": int64(9000)},
	})
	if err != nil {
		t.Fatalf("Observe invalid error: %v", err)
	}
	if invalid.Outcome != OutcomeInvalid || invalid.PromptValid || invalid.Diagnostic != nil {
		t.Fatalf("invalid result = %+v", invalid)
	}
	if invalidForecast.CentralTokens <= 0 {
		t.Fatalf("unexpected invalid forecast %+v", invalidForecast)
	}
	state = est.State()
	if !almostEqual(state.Density, beforeInvalid.Density, 1e-12) ||
		!almostEqual(state.Variance, beforeInvalid.Variance+processNoise, 1e-12) ||
		state.AnchorBytes != 3000 || state.AnchorTokens != 3300 {
		t.Fatalf("invalid observation changed anchor or state: %+v from %+v", state, beforeInvalid)
	}

	trainedAgain := observe(5000, 3700)
	if trainedAgain.Outcome != OutcomeTrained {
		t.Fatalf("round 4 outcome = %v, want trained", trainedAgain.Outcome)
	}
	state = est.State()
	if state.AnchorBytes != 5000 || state.AnchorTokens != 3700 {
		t.Fatalf("round 4 anchor = %+v", state)
	}

	negativeDelta := observe(6500, 3600)
	if negativeDelta.Outcome != OutcomeSampleRejected {
		t.Fatalf("round 5 outcome = %v, want sample rejected", negativeDelta.Outcome)
	}
	state = est.State()
	if state.AnchorBytes != 6500 || state.AnchorTokens != 3600 {
		t.Fatalf("round 5 anchor = %+v", state)
	}

	recovered := observe(7500, 4000)
	if recovered.Outcome != OutcomeTrained {
		t.Fatalf("round 6 outcome = %v, want trained", recovered.Outcome)
	}
	state = est.State()
	if state.AnchorBytes != 7500 || state.AnchorTokens != 4000 {
		t.Fatalf("round 6 anchor = %+v", state)
	}
}

func TestSmallNonPositiveDeltaReanchorsWithoutTraining(t *testing.T) {
	t.Parallel()
	est := New()
	observe := func(bytes, promptTokens int64) ObservationResult {
		t.Helper()
		request := RequestSize{TotalBytes: bytes}
		result, err := est.Observe(Observation{
			Request: request,
			Usage:   Usage{"PromptTokens": promptTokens},
		})
		if err != nil {
			t.Fatalf("Observe error: %v", err)
		}
		return result
	}
	if result := observe(1000, 300); result.Outcome != OutcomeAnchor {
		t.Fatalf("round 0 outcome = %v, want anchor", result.Outcome)
	}
	small := observe(1100, 330)
	if small.Outcome != OutcomeAnchor {
		t.Fatalf("small delta outcome = %v, want anchor", small.Outcome)
	}
	state := est.State()
	if state.AnchorBytes != 1100 || state.AnchorTokens != 330 || state.Density != initialDensity {
		t.Fatalf("small delta state = %+v", state)
	}
	nonPositive := observe(900, 270)
	if nonPositive.Outcome != OutcomeAnchor {
		t.Fatalf("non-positive delta outcome = %v, want anchor", nonPositive.Outcome)
	}
	state = est.State()
	if state.AnchorBytes != 900 || state.AnchorTokens != 270 || state.Density != initialDensity {
		t.Fatalf("non-positive delta state = %+v", state)
	}
	request := RequestSize{TotalBytes: 2000}
	forecast, err := est.Forecast(request)
	if err != nil {
		t.Fatalf("Forecast error: %v", err)
	}
	trained, err := est.Observe(Observation{
		Request: request,
		Usage:   Usage{"PromptTokens": int64(600)},
	})
	if err != nil {
		t.Fatalf("Observe error: %v", err)
	}
	if trained.Outcome != OutcomeTrained {
		t.Fatalf("follow-up outcome = %v, want trained", trained.Outcome)
	}
	if trained.Diagnostic == nil || trained.Diagnostic.Forecast != forecast {
		t.Fatalf("follow-up diagnostic = %+v, want forecast %+v", trained.Diagnostic, forecast)
	}
}

func TestMissingAndInvalidObservations(t *testing.T) {
	t.Parallel()
	est, err := NewFromState(State{
		Density:      0.3,
		Variance:     0.0016,
		HasAnchor:    true,
		AnchorBytes:  1000,
		AnchorTokens: 300,
	})
	if err != nil {
		t.Fatalf("NewFromState error: %v", err)
	}
	request := RequestSize{TotalBytes: 1500}
	predicted, err := est.Forecast(request)
	if err != nil {
		t.Fatalf("Forecast error: %v", err)
	}
	if !almostEqual(predicted.CentralTokens, 300+0.3*500, 1e-9) {
		t.Fatalf("anchored forecast central = %v, want %v", predicted.CentralTokens, 450)
	}
	missing, err := est.Observe(Observation{Request: request, Usage: nil})
	if err != nil {
		t.Fatalf("Observe missing error: %v", err)
	}
	if missing.Outcome != OutcomeMissing || missing.PromptValid || missing.PromptTokens != 0 || missing.Diagnostic != nil {
		t.Fatalf("missing result = %+v", missing)
	}
	state := est.State()
	if state.AnchorBytes != 1000 || state.AnchorTokens != 300 ||
		!almostEqual(state.Variance, 0.0016+processNoise, 1e-12) {
		t.Fatalf("state after missing = %+v", state)
	}
	empty, err := est.Observe(Observation{Request: request, Usage: Usage{}})
	if err != nil {
		t.Fatalf("Observe empty usage error: %v", err)
	}
	if empty.Outcome != OutcomeMissing || empty.Diagnostic != nil {
		t.Fatalf("empty usage result = %+v, want missing", empty)
	}
	state = est.State()
	if state.AnchorBytes != 1000 || state.AnchorTokens != 300 ||
		!almostEqual(state.Variance, 0.0016+2*processNoise, 1e-12) {
		t.Fatalf("state after empty usage = %+v", state)
	}
	invalidCases := []Usage{
		{"PromptTokens": 0},
		{"PromptTokens": -5},
		{"PromptTokens": 1.5},
		{"PromptTokens": math.NaN()},
		{"PromptTokens": "12"},
		{"TotalTokens": 900},
		{"TotalTokens": 900, "CompletionTokens": 900},
	}
	for i, usage := range invalidCases {
		prev := est.State()
		if _, err := est.Forecast(request); err != nil {
			t.Fatalf("Forecast case %d error: %v", i, err)
		}
		result, err := est.Observe(Observation{Request: request, Usage: usage})
		if err != nil {
			t.Fatalf("Observe case %d error: %v", i, err)
		}
		if result.Outcome != OutcomeInvalid || result.Diagnostic != nil {
			t.Fatalf("case %d result = %+v, want invalid without diagnostic", i, result)
		}
		next := est.State()
		if next.AnchorBytes != prev.AnchorBytes || next.AnchorTokens != prev.AnchorTokens ||
			!almostEqual(next.Variance, prev.Variance+processNoise, 1e-12) {
			t.Fatalf("case %d changed anchor or variance unexpectedly: %+v from %+v", i, next, prev)
		}
	}
}

func TestNoUsageSessionStaysBounded(t *testing.T) {
	t.Parallel()
	est := New()
	for i := 0; i < 1000; i++ {
		request := RequestSize{TotalBytes: int64(1000 + i), ProtectedBytes: 500}
		if _, err := est.Forecast(request); err != nil {
			t.Fatalf("round %d Forecast error: %v", i, err)
		}
		result, err := est.Observe(Observation{Request: request, Usage: Usage{}})
		if err != nil {
			t.Fatalf("round %d Observe error: %v", i, err)
		}
		if result.Outcome != OutcomeMissing {
			t.Fatalf("round %d outcome = %v, want missing", i, result.Outcome)
		}
		state := est.State()
		if state.HasAnchor || state.Density != initialDensity ||
			state.Variance < minVariance || state.Variance > maxVariance {
			t.Fatalf("round %d state out of bounds: %+v", i, state)
		}
	}
	prediction, err := est.Forecast(RequestSize{TotalBytes: 10000, ProtectedBytes: 5000})
	if err != nil {
		t.Fatalf("final Forecast error: %v", err)
	}
	if !almostEqual(prediction.CentralTokens, initialDensity*10000, 1e-9) {
		t.Fatalf("cold forecast after absent usage central = %v", prediction.CentralTokens)
	}
	if prediction.SafeTokens <= 0 || prediction.SafeTokens > int64(math.Ceil(maxForecastDensity*10000)) {
		t.Fatalf("cold forecast safe value out of bounds: %d", prediction.SafeTokens)
	}
}

func TestInvalidationPreservesDensityAndDiagnostic(t *testing.T) {
	t.Parallel()
	est, err := NewFromState(State{
		Density:      0.4,
		Variance:     0.01,
		HasAnchor:    true,
		AnchorBytes:  10000,
		AnchorTokens: 4000,
	})
	if err != nil {
		t.Fatalf("NewFromState error: %v", err)
	}
	request := RequestSize{TotalBytes: 12000, ProtectedBytes: 5000}
	preRebuild, err := est.Forecast(request)
	if err != nil {
		t.Fatalf("pre-rebuild Forecast error: %v", err)
	}
	if err := est.Invalidate(); err != nil {
		t.Fatalf("Invalidate error: %v", err)
	}
	state := est.State()
	if !state.HasAnchor && state.AnchorBytes == 0 && state.AnchorTokens == 0 && state.Density == 0.4 &&
		almostEqual(state.Variance, 0.01+resetPenalty, 1e-12) {
		// expected
	} else {
		t.Fatalf("state after invalidation = %+v", state)
	}
	postRebuild, err := est.Observe(Observation{
		Request: request,
		Usage:   Usage{"PromptTokens": int64(5000)},
	})
	if err != nil {
		t.Fatalf("post-rebuild Observe error: %v", err)
	}
	if postRebuild.Outcome != OutcomeAnchor || postRebuild.Diagnostic == nil {
		t.Fatalf("post-rebuild result = %+v", postRebuild)
	}
	if postRebuild.Diagnostic.Forecast != preRebuild ||
		postRebuild.Diagnostic.ActualPromptTokens != 5000 {
		t.Fatalf("post-rebuild diagnostic = %+v, want saved forecast %+v", postRebuild.Diagnostic, preRebuild)
	}
	state = est.State()
	if state.Density != 0.4 || !state.HasAnchor || state.AnchorBytes != 12000 || state.AnchorTokens != 5000 ||
		!almostEqual(state.Variance, 0.01+resetPenalty+processNoise, 1e-12) {
		t.Fatalf("state after first post-rebuild anchor = %+v", state)
	}
	nextRequest := RequestSize{TotalBytes: 14000, ProtectedBytes: 5000}
	if _, err := est.Forecast(nextRequest); err != nil {
		t.Fatalf("next Forecast error: %v", err)
	}
	trained, err := est.Observe(Observation{
		Request: nextRequest,
		Usage:   Usage{"PromptTokens": int64(5600)},
	})
	if err != nil {
		t.Fatalf("next Observe error: %v", err)
	}
	if trained.Outcome != OutcomeTrained {
		t.Fatalf("next outcome = %v, want trained", trained.Outcome)
	}
	if est.State().Density == 0.4 {
		t.Fatal("density did not update after post-rebuild training")
	}
	maxed, err := NewFromState(State{Density: 0.5, Variance: maxVariance})
	if err != nil {
		t.Fatalf("NewFromState maxed error: %v", err)
	}
	if err := maxed.Invalidate(); err != nil {
		t.Fatalf("maxed Invalidate error: %v", err)
	}
	if maxed.State().Variance != maxVariance {
		t.Fatalf("variance after capped invalidation = %v, want %v", maxed.State().Variance, maxVariance)
	}
}

func TestForecastDiagnosticOrderingAndPending(t *testing.T) {
	t.Parallel()
	est := New()
	request := RequestSize{TotalBytes: 2000}
	first, err := est.Forecast(request)
	if err != nil {
		t.Fatalf("first Forecast error: %v", err)
	}
	// An invalid Forecast must not overwrite the stored prediction.
	if _, err := est.Forecast(RequestSize{}); err == nil {
		t.Fatal("invalid Forecast succeeded")
	}
	result, err := est.Observe(Observation{
		Request: request,
		Usage:   Usage{"PromptTokens": int64(1000)},
	})
	if err != nil {
		t.Fatalf("Observe error: %v", err)
	}
	if result.Diagnostic == nil || result.Diagnostic.Forecast != first ||
		!almostEqual(result.Diagnostic.CentralErrorTokens, float64(1000)-first.CentralTokens, 1e-9) ||
		result.Diagnostic.SafeErrorTokens != 1000-first.SafeTokens {
		t.Fatalf("diagnostic = %+v, want forecast %+v", result.Diagnostic, first)
	}
	second, err := est.Observe(Observation{
		Request: RequestSize{TotalBytes: 3000},
		Usage:   Usage{"PromptTokens": int64(1500)},
	})
	if err != nil {
		t.Fatalf("second Observe error: %v", err)
	}
	if second.Diagnostic != nil {
		t.Fatalf("stored prediction was not consumed: %+v", second.Diagnostic)
	}
	firstAgain, err := est.Forecast(RequestSize{TotalBytes: 4000})
	if err != nil {
		t.Fatalf("Forecast error: %v", err)
	}
	if _, err := est.Observe(Observation{Request: RequestSize{TotalBytes: 4000}}); err != nil {
		t.Fatalf("missing Observe error: %v", err)
	}
	_, err = est.Forecast(RequestSize{TotalBytes: 4000})
	if err != nil {
		t.Fatalf("Forecast error: %v", err)
	}
	third, err := est.Observe(Observation{
		Request: RequestSize{TotalBytes: 4000},
		Usage:   Usage{"PromptTokens": int64(2000)},
	})
	if err != nil {
		t.Fatalf("third Observe error: %v", err)
	}
	if third.Diagnostic == nil || third.Diagnostic.Forecast == firstAgain {
		t.Fatalf("unexpected diagnostic after new forecast: %+v", third.Diagnostic)
	}
}

func TestFinalForecastReplacesCandidatePrediction(t *testing.T) {
	t.Parallel()
	est := New()
	candidateA := RequestSize{TotalBytes: 10000}
	candidateB := RequestSize{TotalBytes: 20000, ProtectedBytes: 5000}
	first, err := est.Forecast(candidateA)
	if err != nil {
		t.Fatalf("candidate A Forecast error: %v", err)
	}
	final, err := est.Forecast(candidateB)
	if err != nil {
		t.Fatalf("candidate B Forecast error: %v", err)
	}
	if first == final {
		t.Fatalf("candidate forecasts unexpectedly equal: %+v", first)
	}
	result, err := est.Observe(Observation{
		Request: candidateB,
		Usage:   Usage{"PromptTokens": int64(6000)},
	})
	if err != nil {
		t.Fatalf("Observe error: %v", err)
	}
	if result.Diagnostic == nil || result.Diagnostic.Forecast != final ||
		result.Diagnostic.Forecast == first {
		t.Fatalf("diagnostic = %+v, want final candidate forecast %+v", result.Diagnostic, final)
	}
}

func TestIndependentSessionsAndRestoration(t *testing.T) {
	t.Parallel()
	first := New()
	second := New()
	observePair := func(est *Estimator, firstBytes, firstTokens, nextBytes, nextTokens int64) State {
		t.Helper()
		if _, err := est.Observe(Observation{
			Request: RequestSize{TotalBytes: firstBytes},
			Usage:   Usage{"PromptTokens": firstTokens},
		}); err != nil {
			t.Fatalf("anchor Observe error: %v", err)
		}
		if _, err := est.Observe(Observation{
			Request: RequestSize{TotalBytes: nextBytes},
			Usage:   Usage{"PromptTokens": nextTokens},
		}); err != nil {
			t.Fatalf("train Observe error: %v", err)
		}
		return est.State()
	}
	firstState := observePair(first, 1000, 300, 2000, 1000)
	secondState := observePair(second, 1000, 300, 2000, 600)
	if firstState.Density == secondState.Density {
		t.Fatalf("independent sessions converged to same density: %+v", firstState)
	}
	firstAfterSecond := first.State()
	if firstAfterSecond != firstState {
		t.Fatalf("second session mutated first: %+v vs %+v", first.State(), firstState)
	}
	restored, err := NewFromState(firstState)
	if err != nil {
		t.Fatalf("NewFromState error: %v", err)
	}
	request := RequestSize{TotalBytes: 5000, ProtectedBytes: 1000}
	wantForecast, err := first.Forecast(request)
	if err != nil {
		t.Fatalf("first Forecast error: %v", err)
	}
	gotForecast, err := restored.Forecast(request)
	if err != nil {
		t.Fatalf("restored Forecast error: %v", err)
	}
	if wantForecast != gotForecast {
		t.Fatalf("restored forecast = %+v, want %+v", gotForecast, wantForecast)
	}
	originalBefore := first.State()
	if _, err := restored.Observe(Observation{
		Request: RequestSize{TotalBytes: 7000},
		Usage:   Usage{"PromptTokens": int64(4200)},
	}); err != nil {
		t.Fatalf("restored Observe error: %v", err)
	}
	if first.State() != originalBefore {
		t.Fatalf("restored session mutated original: %+v vs %+v", first.State(), originalBefore)
	}
}

func TestIndependentSessionsConcurrent(t *testing.T) {
	t.Parallel()
	var wg sync.WaitGroup
	run := func(densityPrompt int64) {
		defer wg.Done()
		est := New()
		for i := 1; i <= 100; i++ {
			total := int64(1000 * i)
			request := RequestSize{TotalBytes: total, ProtectedBytes: total / 2}
			if _, err := est.Forecast(request); err != nil {
				t.Errorf("Forecast error: %v", err)
				return
			}
			prompt := int64(float64(total) * float64(densityPrompt) / 1000)
			if prompt <= 0 {
				prompt = 1
			}
			if _, err := est.Observe(Observation{
				Request: request,
				Usage:   Usage{"PromptTokens": prompt},
			}); err != nil {
				t.Errorf("Observe error: %v", err)
				return
			}
		}
		state := est.State()
		if !isFinite(state.Density) || !isFinite(state.Variance) ||
			state.Density < minDensity || state.Density > maxDensity ||
			state.Variance < minVariance || state.Variance > maxVariance {
			t.Errorf("state out of bounds: %+v", state)
		}
	}
	wg.Add(2)
	go run(250)
	go run(750)
	wg.Wait()
}

func TestPlausiblePromptBounds(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name   string
		tokens int64
		bytes  int64
		want   bool
	}{
		{name: "lower boundary", tokens: 20, bytes: 1000, want: true},
		{name: "below lower boundary", tokens: 19, bytes: 1000, want: false},
		{name: "upper boundary", tokens: 2000, bytes: 1000, want: true},
		{name: "above upper boundary", tokens: 2001, bytes: 1000, want: false},
		{name: "zero tokens", tokens: 0, bytes: 1000, want: false},
		{name: "zero bytes", tokens: 100, bytes: 0, want: false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := plausiblePrompt(tc.tokens, tc.bytes); got != tc.want {
				t.Fatalf("plausiblePrompt(%d, %d) = %t, want %t", tc.tokens, tc.bytes, got, tc.want)
			}
		})
	}
}

func TestOutcomeString(t *testing.T) {
	t.Parallel()
	expected := []string{"missing", "invalid", "sample_rejected", "anchor", "trained"}
	for outcome, want := range expected {
		if got := Outcome(outcome).String(); got != want {
			t.Fatalf("Outcome(%d).String() = %q, want %q", outcome, got, want)
		}
	}
	if got := Outcome(99).String(); got != "outcome(99)" {
		t.Fatalf("unknown Outcome.String() = %q", got)
	}
}

func TestForecastMixedReplacement(t *testing.T) {
	e, err := NewFromState(State{Density: .45, Variance: .0032, HasAnchor: true, AnchorTokens: 4500, AnchorBytes: 10000})
	if err != nil {
		t.Fatal(err)
	}
	for _, added := range []int64{3000, 4000, 5000} {
		got, err := e.Forecast(RequestSize{TotalBytes: 6000 + added, ProtectedBytes: 5000, RemovedAnchorBytes: 4000})
		if err != nil {
			t.Fatal(err)
		}
		m := 2 * math.Sqrt(.0032+.0016+.0036)
		want := int64(math.Ceil(4500 + float64(added)*(.45+m) - 4000*(.45-m)))
		if got.SafeTokens != want {
			t.Fatalf("added %d, got %d want %d", added, got.SafeTokens, want)
		}
	}
}
