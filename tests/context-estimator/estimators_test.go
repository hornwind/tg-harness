package contextestimator

import (
	"fmt"
	"math"
)

const (
	defaultX0            = 0.45
	defaultP0            = 0.0016
	defaultKalmanQ       = 0.0016
	defaultEWMAQ         = 0.0016
	defaultR             = 0.0036
	defaultV0            = defaultP0 + defaultKalmanQ + defaultR
	defaultResetPenalty  = 0.0016
	defaultAlphaUp       = 0.6
	defaultAlphaDown     = 0.2
	defaultEWMABeta      = 0.2
	adaptiveRefDelta     = 8192.0
	adaptiveMinRScale    = 0.5
	adaptiveMaxRScale    = 2.0
	adaptiveSurpriseZ    = 2.5
	adaptiveSurpriseGain = 0.1
)

type candidateSpec struct {
	name      string
	newFilter func() (densityFilter, error)
	newRunner func() (traceRunner, error)
}

func newFilterCandidateSpec(name string, newFilter func() (densityFilter, error)) candidateSpec {
	return candidateSpec{
		name:      name,
		newFilter: newFilter,
		newRunner: func() (traceRunner, error) {
			filter, err := newFilter()
			if err != nil {
				return nil, err
			}
			return &filterTraceRunner{filter: filter}, nil
		},
	}
}

func candidateSpecs() []candidateSpec {
	return []candidateSpec{
		newFilterCandidateSpec("asymmetric-ewma", func() (densityFilter, error) {
			return newEWMA(defaultEWMAParams())
		}),
		{
			name:      "scalar-kalman",
			newRunner: newProductionRunner,
		},
		newFilterCandidateSpec("adaptive-scalar-kalman", func() (densityFilter, error) {
			return newAdaptiveKalman(defaultAdaptiveKalmanParams())
		}),
	}
}

func requireFinite(name string, value float64) error {
	if !isFinite(value) {
		return fmt.Errorf("%s must be finite, got %v", name, value)
	}
	return nil
}

func requireFinitePositive(name string, value float64) error {
	if err := requireFinite(name, value); err != nil {
		return err
	}
	if value <= 0 {
		return fmt.Errorf("%s must be positive, got %v", name, value)
	}
	return nil
}

type ewmaParams struct {
	X0           float64
	V0           float64
	AlphaUp      float64
	AlphaDown    float64
	Beta         float64
	Q            float64
	ResetPenalty float64
}

func defaultEWMAParams() ewmaParams {
	return ewmaParams{
		X0:           defaultX0,
		V0:           defaultV0,
		AlphaUp:      defaultAlphaUp,
		AlphaDown:    defaultAlphaDown,
		Beta:         defaultEWMABeta,
		Q:            defaultEWMAQ,
		ResetPenalty: defaultResetPenalty,
	}
}

func (p ewmaParams) validate() error {
	if !plausibleDensity(p.X0) {
		return fmt.Errorf("X0 must be a plausible positive density, got %v", p.X0)
	}
	if err := requireFinitePositive("V0", p.V0); err != nil {
		return err
	}
	if p.V0 > maxFilterVariance {
		return fmt.Errorf("V0 must not exceed %v, got %v", maxFilterVariance, p.V0)
	}
	for _, item := range []struct {
		name  string
		value float64
	}{
		{name: "AlphaUp", value: p.AlphaUp},
		{name: "AlphaDown", value: p.AlphaDown},
		{name: "Beta", value: p.Beta},
	} {
		if err := requireFinitePositive(item.name, item.value); err != nil {
			return err
		}
		if item.value > 1 {
			return fmt.Errorf("%s must not exceed 1, got %v", item.name, item.value)
		}
	}
	if err := requireFinitePositive("Q", p.Q); err != nil {
		return err
	}
	if p.Q > maxFilterVariance {
		return fmt.Errorf("Q must not exceed %v, got %v", maxFilterVariance, p.Q)
	}
	if err := requireFinitePositive("ResetPenalty", p.ResetPenalty); err != nil {
		return err
	}
	if p.ResetPenalty > maxFilterVariance {
		return fmt.Errorf("ResetPenalty must not exceed %v, got %v", maxFilterVariance, p.ResetPenalty)
	}
	return nil
}

type ewmaFilter struct {
	params ewmaParams
	x      float64
	v      float64
}

func newEWMA(p ewmaParams) (*ewmaFilter, error) {
	if err := p.validate(); err != nil {
		return nil, err
	}
	return &ewmaFilter{params: p, x: p.X0, v: p.V0}, nil
}

func (f *ewmaFilter) Name() string {
	return "asymmetric-ewma"
}

func (f *ewmaFilter) validateState() error {
	if !isFinite(f.x) || f.x < minPlausibleDensity || f.x > maxPlausibleDensity {
		return fmt.Errorf("ewma density out of bounds: %v", f.x)
	}
	if !isFinite(f.v) || f.v < minFilterVariance || f.v > maxFilterVariance {
		return fmt.Errorf("ewma variance out of bounds: %v", f.v)
	}
	return nil
}

func (f *ewmaFilter) Snapshot() (float64, float64, error) {
	if err := f.validateState(); err != nil {
		return 0, 0, err
	}
	sigma := math.Sqrt(f.v)
	if !isFinite(sigma) {
		return 0, 0, fmt.Errorf("ewma produced non-finite uncertainty: %v", sigma)
	}
	return f.x, sigma, nil
}

func (f *ewmaFilter) Invalidate() error {
	if err := f.validateState(); err != nil {
		return err
	}
	f.v = clamp(f.v+f.params.ResetPenalty, minFilterVariance, maxFilterVariance)
	return f.validateState()
}

func (f *ewmaFilter) Advance(input filterInput) error {
	if err := f.validateState(); err != nil {
		return err
	}
	if input.z != nil {
		z := *input.z
		if !plausibleDensity(z) {
			return fmt.Errorf("ewma received implausible density observation: %v", z)
		}
		if input.deltaBytes <= 0 {
			return fmt.Errorf("ewma received nonpositive byte delta: %d", input.deltaBytes)
		}
		alpha := f.params.AlphaDown
		if z > f.x {
			alpha = f.params.AlphaUp
		}
		residual := z - f.x
		f.x = clamp(f.x+alpha*residual, minPlausibleDensity, maxPlausibleDensity)
		updated := (1-f.params.Beta)*f.v + f.params.Beta*residual*residual
		f.v = clamp(updated, minFilterVariance, maxFilterVariance)
	} else {
		f.v = clamp(f.v+f.params.Q, minFilterVariance, maxFilterVariance)
	}
	return f.validateState()
}

type kalmanParams struct {
	X0           float64
	P0           float64
	Q            float64
	R            float64
	ResetPenalty float64
}

func defaultKalmanParams() kalmanParams {
	return kalmanParams{
		X0:           defaultX0,
		P0:           defaultP0,
		Q:            defaultKalmanQ,
		R:            defaultR,
		ResetPenalty: defaultResetPenalty,
	}
}

func (p kalmanParams) validate() error {
	if !plausibleDensity(p.X0) {
		return fmt.Errorf("X0 must be a plausible positive density, got %v", p.X0)
	}
	for _, item := range []struct {
		name  string
		value float64
	}{
		{name: "P0", value: p.P0},
		{name: "Q", value: p.Q},
		{name: "R", value: p.R},
		{name: "ResetPenalty", value: p.ResetPenalty},
	} {
		if err := requireFinitePositive(item.name, item.value); err != nil {
			return err
		}
		if item.value > maxFilterVariance {
			return fmt.Errorf("%s must not exceed %v, got %v", item.name, maxFilterVariance, item.value)
		}
	}
	return nil
}

type adaptiveKalmanParams struct {
	kalmanParams
	RefDeltaBytes float64
	MinRScale     float64
	MaxRScale     float64
	SurpriseZ     float64
	SurpriseGain  float64
}

func defaultAdaptiveKalmanParams() adaptiveKalmanParams {
	return adaptiveKalmanParams{
		kalmanParams:  defaultKalmanParams(),
		RefDeltaBytes: adaptiveRefDelta,
		MinRScale:     adaptiveMinRScale,
		MaxRScale:     adaptiveMaxRScale,
		SurpriseZ:     adaptiveSurpriseZ,
		SurpriseGain:  adaptiveSurpriseGain,
	}
}

func (p adaptiveKalmanParams) validate() error {
	if err := p.kalmanParams.validate(); err != nil {
		return err
	}
	if err := requireFinitePositive("RefDeltaBytes", p.RefDeltaBytes); err != nil {
		return err
	}
	if err := requireFinitePositive("MinRScale", p.MinRScale); err != nil {
		return err
	}
	if err := requireFinitePositive("MaxRScale", p.MaxRScale); err != nil {
		return err
	}
	if p.MinRScale > p.MaxRScale {
		return fmt.Errorf("MinRScale (%v) must not exceed MaxRScale (%v)", p.MinRScale, p.MaxRScale)
	}
	if err := requireFinitePositive("SurpriseZ", p.SurpriseZ); err != nil {
		return err
	}
	if err := requireFinitePositive("SurpriseGain", p.SurpriseGain); err != nil {
		return err
	}
	return nil
}

type adaptiveKalman struct {
	params   adaptiveKalmanParams
	x        float64
	variance float64
}

func newAdaptiveKalman(p adaptiveKalmanParams) (*adaptiveKalman, error) {
	if err := p.validate(); err != nil {
		return nil, err
	}
	return &adaptiveKalman{params: p, x: p.kalmanParams.X0, variance: p.kalmanParams.P0}, nil
}

func (f *adaptiveKalman) Name() string {
	return "adaptive-scalar-kalman"
}

func (f *adaptiveKalman) validateState() error {
	if !isFinite(f.x) || f.x < minPlausibleDensity || f.x > maxPlausibleDensity {
		return fmt.Errorf("adaptive kalman density out of bounds: %v", f.x)
	}
	if !isFinite(f.variance) || f.variance < minFilterVariance || f.variance > maxFilterVariance {
		return fmt.Errorf("adaptive kalman variance out of bounds: %v", f.variance)
	}
	return nil
}

func (f *adaptiveKalman) predictiveVariance() float64 {
	return clamp(f.variance+f.params.Q, minFilterVariance, maxFilterVariance)
}

func (f *adaptiveKalman) Snapshot() (float64, float64, error) {
	if err := f.validateState(); err != nil {
		return 0, 0, err
	}
	predictive := f.predictiveVariance()
	sum := predictive + f.params.R
	if !isFinite(sum) || sum <= 0 {
		return 0, 0, fmt.Errorf("adaptive kalman predictive variance denominator invalid: %v", sum)
	}
	sigma := math.Sqrt(sum)
	if !isFinite(sigma) {
		return 0, 0, fmt.Errorf("adaptive kalman produced non-finite uncertainty: %v", sigma)
	}
	return f.x, sigma, nil
}

func (f *adaptiveKalman) Invalidate() error {
	if err := f.validateState(); err != nil {
		return err
	}
	f.variance = clamp(f.variance+f.params.ResetPenalty, minFilterVariance, maxFilterVariance)
	return f.validateState()
}

func (f *adaptiveKalman) Advance(input filterInput) error {
	if err := f.validateState(); err != nil {
		return err
	}
	predictive := f.predictiveVariance()
	if input.z != nil {
		z := *input.z
		if !plausibleDensity(z) {
			return fmt.Errorf("adaptive kalman received implausible density observation: %v", z)
		}
		if input.deltaBytes <= 0 {
			return fmt.Errorf("adaptive kalman received nonpositive byte delta: %d", input.deltaBytes)
		}
		scale := clamp(
			f.params.RefDeltaBytes/float64(input.deltaBytes),
			f.params.MinRScale,
			f.params.MaxRScale,
		)
		measurementVariance := f.params.R * scale
		if !isFinite(measurementVariance) || measurementVariance <= 0 {
			return fmt.Errorf("adaptive kalman measurement variance invalid: %v", measurementVariance)
		}
		innovation := z - f.x
		innovationSigma := math.Sqrt(predictive + measurementVariance)
		if !isFinite(innovationSigma) || innovationSigma <= 0 {
			return fmt.Errorf("adaptive kalman innovation scale invalid: %v", innovationSigma)
		}
		if math.Abs(innovation) > f.params.SurpriseZ*innovationSigma {
			predictive = clamp(
				predictive+f.params.SurpriseGain*innovation*innovation,
				minFilterVariance,
				maxFilterVariance,
			)
		}
		denominator := predictive + measurementVariance
		if !isFinite(denominator) || denominator <= 0 {
			return fmt.Errorf("adaptive kalman update denominator invalid: %v", denominator)
		}
		gain := predictive / denominator
		if !isFinite(gain) || gain <= 0 || gain > 1 {
			return fmt.Errorf("adaptive kalman gain out of bounds: %v", gain)
		}
		nextX := f.x + gain*innovation
		posterior := (1 - gain) * predictive
		f.x = clamp(nextX, minPlausibleDensity, maxPlausibleDensity)
		f.variance = clamp(posterior, minFilterVariance, maxFilterVariance)
	} else {
		f.variance = predictive
	}
	return f.validateState()
}
