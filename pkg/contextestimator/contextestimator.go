// Package contextestimator provides session-local prompt token cost
// estimation from byte sizes and provider prompt counts. It uses numeric
// state only and has no storage, chat, model-client, or tool-execution
// dependencies. Density is stored in tokens per byte and forecasts are in
// tokens.
package contextestimator

import (
	"errors"
	"fmt"
	"math"
)

const (
	initialDensity           = 0.45
	initialVariance          = 0.0016
	processNoise             = 0.0016
	measurementNoise         = 0.0036
	resetPenalty             = 0.0016
	marginZ                  = 2.0
	minDensity               = 0.02
	maxDensity               = 2.0
	minVariance              = 1e-9
	maxVariance              = 0.25
	maxForecastDensity       = 4.0
	minInformativeDeltaBytes = int64(256)
	maxInt64AsFloat          = float64(1 << 63)
)

// RequestSize is the serialized byte size of one prompt request. TotalBytes
// must count every serialized component once: static text, effective tool
// declarations, replayed history, reasoning, tool arguments and responses,
// and new data. ProtectedBytes is the portion of TotalBytes that cannot be
// removed and therefore bounds removal credit when an anchor exists.
type RequestSize struct {
	// RemovedAnchorBytes counts displaced bytes of the last measured request.
	// Zero defaults to the minimum removal implied by total size.
	RemovedAnchorBytes int64
	TotalBytes         int64
	ProtectedBytes     int64
}

func (r RequestSize) validate() error {
	if r.RemovedAnchorBytes < 0 {
		return errors.New("negative removed anchor size")
	}
	if r.TotalBytes <= 0 {
		return fmt.Errorf("request total bytes must be positive, got %d", r.TotalBytes)
	}
	if r.ProtectedBytes < 0 {
		return fmt.Errorf("request protected bytes must be nonnegative, got %d", r.ProtectedBytes)
	}
	if r.ProtectedBytes > r.TotalBytes {
		return fmt.Errorf(
			"request protected bytes %d exceed total bytes %d",
			r.ProtectedBytes, r.TotalBytes,
		)
	}
	return nil
}

// Usage is provider usage metadata keyed like GenerationInfo: PromptTokens,
// CompletionTokens and TotalTokens. Missing keys or an empty map are unknown,
// never a zero-cost request.
type Usage map[string]any

// Outcome classifies how one observation affected the estimator baseline.
type Outcome int

const (
	OutcomeMissing Outcome = iota
	OutcomeInvalid
	OutcomeSampleRejected
	OutcomeAnchor
	OutcomeTrained
)

func (o Outcome) String() string {
	switch o {
	case OutcomeMissing:
		return "missing"
	case OutcomeInvalid:
		return "invalid"
	case OutcomeSampleRejected:
		return "sample_rejected"
	case OutcomeAnchor:
		return "anchor"
	case OutcomeTrained:
		return "trained"
	default:
		return fmt.Sprintf("outcome(%d)", int(o))
	}
}

// Forecast is an immutable prediction for one request. CentralTokens is the
// point estimate, MarginTokens is the conservative uncertainty margin, and
// SafeTokens is the rounded-up conservative estimate for required budgets.
type Forecast struct {
	CentralTokens float64
	MarginTokens  float64
	SafeTokens    int64
}

// Observation pairs one completed request size with its provider usage.
type Observation struct {
	Request RequestSize
	Usage   Usage
}

// Diagnostic compares the stored prediction for a request with the next valid
// actual prompt count before any learning occurs. Positive error fields mean
// the prediction underestimated the actual prompt.
type Diagnostic struct {
	Forecast           Forecast
	ActualPromptTokens int64
	CentralErrorTokens float64
	SafeErrorTokens    int64
}

// ObservationResult reports the observation outcome and, when available, the
// accepted prompt count and pre-learning diagnostic comparison.
type ObservationResult struct {
	Outcome      Outcome
	PromptTokens int64
	PromptValid  bool
	Diagnostic   *Diagnostic
}

// State is the calibration state of one estimator. It is a plain value that
// can be copied or restored independently of runtime handles.
type State struct {
	Density      float64
	Variance     float64
	HasAnchor    bool
	AnchorBytes  int64
	AnchorTokens int64
}

// Estimator owns calibration state for one session. It is not safe for
// concurrent use: Forecast writes pending prediction state and Observe writes
// calibration state. Its zero value is not initialized; use New or
// NewFromState.
type Estimator struct {
	density      float64
	variance     float64
	hasAnchor    bool
	anchorBytes  int64
	anchorTokens int64

	pending    Forecast
	hasPending bool
}

// New creates an estimator with the approved cold-start density and variance
// and no usage anchor.
func New() *Estimator {
	return &Estimator{
		density:  initialDensity,
		variance: initialVariance,
	}
}

// NewFromState creates an estimator from previously captured calibration
// state. The state is validated against the approved numeric bounds and
// anchor invariants.
func NewFromState(state State) (*Estimator, error) {
	if err := validateState(state); err != nil {
		return nil, err
	}
	return &Estimator{
		density:      state.Density,
		variance:     state.Variance,
		hasAnchor:    state.HasAnchor,
		anchorBytes:  state.AnchorBytes,
		anchorTokens: state.AnchorTokens,
	}, nil
}

// State returns a copy of the calibration state. The pending diagnostic
// prediction is transient and is not part of the calibration state.
func (e *Estimator) State() State {
	if e == nil {
		return State{}
	}
	return State{
		Density:      e.density,
		Variance:     e.variance,
		HasAnchor:    e.hasAnchor,
		AnchorBytes:  e.anchorBytes,
		AnchorTokens: e.anchorTokens,
	}
}

func validateState(state State) error {
	if !isFinite(state.Density) || state.Density < minDensity || state.Density > maxDensity {
		return fmt.Errorf("density state out of bounds: %v", state.Density)
	}
	if !isFinite(state.Variance) || state.Variance < minVariance || state.Variance > maxVariance {
		return fmt.Errorf("variance state out of bounds: %v", state.Variance)
	}
	if !state.HasAnchor {
		if state.AnchorBytes != 0 || state.AnchorTokens != 0 {
			return fmt.Errorf(
				"unanchored state carries anchor bytes=%d tokens=%d",
				state.AnchorBytes, state.AnchorTokens,
			)
		}
		return nil
	}
	if state.AnchorBytes <= 0 || state.AnchorTokens <= 0 {
		return fmt.Errorf(
			"anchor must be positive, got bytes=%d tokens=%d",
			state.AnchorBytes, state.AnchorTokens,
		)
	}
	if !plausiblePrompt(state.AnchorTokens, state.AnchorBytes) {
		return fmt.Errorf(
			"anchor density outside plausible bounds: tokens=%d bytes=%d",
			state.AnchorTokens, state.AnchorBytes,
		)
	}
	return nil
}

func (e *Estimator) validate() error {
	if e == nil {
		return errors.New("nil estimator")
	}
	return validateState(e.State())
}

func (e *Estimator) predictiveVariance() float64 {
	return clamp(e.variance+processNoise, minVariance, maxVariance)
}

// Forecast predicts the prompt cost of request without mutating the
// calibration state. The returned forecast is also retained as the single
// stored prediction for the next Observe diagnostic comparison. Each call
// replaces that pending prediction, so before observing the actually-sent
// request the caller must issue the final Forecast for that request after any
// candidate evaluation (or carry request identity and avoid overwriting the
// prediction). Candidate comparisons on a fixed calibration snapshot would
// otherwise replace the prediction compared at the next Observe. Repeated
// forecasts over identical state return identical results.
func (e *Estimator) Forecast(request RequestSize) (Forecast, error) {
	if err := e.validate(); err != nil {
		return Forecast{}, err
	}
	if err := request.validate(); err != nil {
		return Forecast{}, err
	}
	predictive := e.predictiveVariance()
	sigma := math.Sqrt(predictive + measurementNoise)
	if !isFinite(sigma) || sigma < 0 {
		return Forecast{}, fmt.Errorf("forecast uncertainty invalid: %v", sigma)
	}
	marginDensity := marginZ * sigma
	upperDensity := clamp(e.density+marginDensity, 0, maxForecastDensity)
	lowerDensity := clamp(e.density-marginDensity, 0, maxForecastDensity)
	totalBytes := float64(request.TotalBytes)

	var central, conservative float64
	if !e.hasAnchor {
		central = e.density * totalBytes
		conservative = upperDensity * totalBytes
	} else {
		if request.RemovedAnchorBytes > e.anchorBytes {
			return Forecast{}, errors.New("removed bytes exceed measured anchor")
		}
		removed := max(request.RemovedAnchorBytes, e.anchorBytes-request.TotalBytes)
		added := request.TotalBytes - (e.anchorBytes - removed)
		central = float64(e.anchorTokens) + e.density*float64(added-removed)
		conservative = float64(e.anchorTokens) + upperDensity*float64(added) - lowerDensity*float64(removed)
		if removed > 0 {
			conservative = max(conservative, lowerDensity*float64(request.ProtectedBytes))
		}
	}
	if !isFinite(central) || !isFinite(conservative) {
		return Forecast{}, errors.New("forecast produced a non-finite estimate")
	}
	if central < 0 {
		central = 0
	}
	if conservative < central {
		conservative = central
	}
	if conservative >= maxInt64AsFloat {
		return Forecast{}, fmt.Errorf("forecast token estimate overflows int64: %v", conservative)
	}
	safe := int64(math.Ceil(conservative))
	if safe < 0 {
		safe = 0
	}
	margin := conservative - central
	if margin < 0 {
		margin = 0
	}
	forecast := Forecast{
		CentralTokens: central,
		MarginTokens:  margin,
		SafeTokens:    safe,
	}
	e.pending = forecast
	e.hasPending = true
	return forecast, nil
}

// Observe records one completed request's usage. It compares the stored
// forecast with the actual prompt count before learning and then updates the
// measurement lifecycle. Invalid or missing prompt counts never update the
// anchor; a valid actual prompt count whose delta cannot train the filter
// still becomes the comparable anchor. Summary-model calls must not be
// observed because they do not measure main-context prompt density. Rebuilt
// or changed schemas require an explicit Invalidate before the next forecast.
func (e *Estimator) Observe(obs Observation) (ObservationResult, error) {
	if err := e.validate(); err != nil {
		return ObservationResult{}, err
	}
	if err := obs.Request.validate(); err != nil {
		return ObservationResult{}, err
	}
	predictive := e.predictiveVariance()
	promptTokens, promptOK := extractPromptTokens(obs.Usage)
	validPrompt := promptOK && plausiblePrompt(promptTokens, obs.Request.TotalBytes)
	trained := false
	var result ObservationResult

	if validPrompt {
		result.PromptTokens = promptTokens
		result.PromptValid = true
		if e.hasPending {
			predicted := e.pending
			result.Diagnostic = &Diagnostic{
				Forecast:           predicted,
				ActualPromptTokens: promptTokens,
				CentralErrorTokens: float64(promptTokens) - predicted.CentralTokens,
				SafeErrorTokens:    promptTokens - predicted.SafeTokens,
			}
		}
		switch {
		case !e.hasAnchor:
			e.setAnchor(obs.Request.TotalBytes, promptTokens)
			result.Outcome = OutcomeAnchor
		case obs.Request.TotalBytes-e.anchorBytes <= 0:
			e.setAnchor(obs.Request.TotalBytes, promptTokens)
			result.Outcome = OutcomeAnchor
		case obs.Request.TotalBytes-e.anchorBytes < minInformativeDeltaBytes:
			e.setAnchor(obs.Request.TotalBytes, promptTokens)
			result.Outcome = OutcomeAnchor
		default:
			deltaBytes := obs.Request.TotalBytes - e.anchorBytes
			deltaPrompt := promptTokens - e.anchorTokens
			z := float64(deltaPrompt) / float64(deltaBytes)
			if deltaPrompt > 0 && plausibleDensity(z) {
				e.density, e.variance = train(predictive, e.density, z)
				e.setAnchor(obs.Request.TotalBytes, promptTokens)
				result.Outcome = OutcomeTrained
				trained = true
			} else {
				e.setAnchor(obs.Request.TotalBytes, promptTokens)
				result.Outcome = OutcomeSampleRejected
			}
		}
	} else {
		if len(obs.Usage) == 0 {
			result.Outcome = OutcomeMissing
		} else {
			result.Outcome = OutcomeInvalid
		}
	}
	if !trained {
		e.variance = predictive
	}
	e.hasPending = false
	e.pending = Forecast{}
	return result, nil
}

func (e *Estimator) setAnchor(totalBytes, promptTokens int64) {
	e.hasAnchor = true
	e.anchorBytes = totalBytes
	e.anchorTokens = promptTokens
}

func train(predictive, density, z float64) (float64, float64) {
	gain := predictive / (predictive + measurementNoise)
	nextDensity := clamp(density+gain*(z-density), minDensity, maxDensity)
	nextVariance := clamp((1-gain)*predictive, minVariance, maxVariance)
	return nextDensity, nextVariance
}

// Invalidate preserves the learned density, increases uncertainty, and clears
// the usage anchor so post-rebuild deltas are not trained across the reset.
// The stored prediction is kept for the first post-rebuild diagnostic
// comparison; the next forecast overwrites it when requested.
func (e *Estimator) Invalidate() error {
	if err := e.validate(); err != nil {
		return err
	}
	e.hasAnchor = false
	e.anchorBytes = 0
	e.anchorTokens = 0
	e.variance = clamp(e.variance+resetPenalty, minVariance, maxVariance)
	return e.validate()
}

func clamp(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func isFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

func plausibleDensity(density float64) bool {
	return isFinite(density) && density >= minDensity && density <= maxDensity
}

func plausiblePrompt(promptTokens, totalBytes int64) bool {
	if promptTokens <= 0 || totalBytes <= 0 {
		return false
	}
	return plausibleDensity(float64(promptTokens) / float64(totalBytes))
}

func extractPromptTokens(usage Usage) (int64, bool) {
	if len(usage) == 0 {
		return 0, false
	}
	if value, ok := usage["PromptTokens"]; ok {
		n, ok := integralValue(value, false)
		if !ok {
			return 0, false
		}
		return n, true
	}
	totalRaw, totalPresent := usage["TotalTokens"]
	completionRaw, completionPresent := usage["CompletionTokens"]
	if !totalPresent || !completionPresent {
		return 0, false
	}
	total, okTotal := integralValue(totalRaw, false)
	completion, okCompletion := integralValue(completionRaw, true)
	if !okTotal || !okCompletion || total <= completion {
		return 0, false
	}
	return total - completion, true
}

func integralValue(value any, allowZero bool) (int64, bool) {
	checkSigned := func(n int64) (int64, bool) {
		if n < 0 || (!allowZero && n == 0) {
			return 0, false
		}
		return n, true
	}
	switch v := value.(type) {
	case int:
		return checkSigned(int64(v))
	case int8:
		return checkSigned(int64(v))
	case int16:
		return checkSigned(int64(v))
	case int32:
		return checkSigned(int64(v))
	case int64:
		return checkSigned(v)
	case uint:
		if uint64(v) > uint64(math.MaxInt64) || (!allowZero && v == 0) {
			return 0, false
		}
		return int64(v), true
	case uint8:
		return checkSigned(int64(v))
	case uint16:
		return checkSigned(int64(v))
	case uint32:
		return checkSigned(int64(v))
	case uint64:
		if v > uint64(math.MaxInt64) || (!allowZero && v == 0) {
			return 0, false
		}
		return int64(v), true
	case float32:
		return integralFloat(float64(v), allowZero)
	case float64:
		return integralFloat(v, allowZero)
	default:
		return 0, false
	}
}

func integralFloat(f float64, allowZero bool) (int64, bool) {
	if !isFinite(f) || math.Trunc(f) != f || f < 0 || f >= maxInt64AsFloat {
		return 0, false
	}
	if !allowZero && f == 0 {
		return 0, false
	}
	return int64(f), true
}
