package sessioncompact

import (
	"fmt"
	"math"

	"github.com/hornwind/tg-harness/pkg/logging"
)

const (
	trialReserveDivisor = 8
	trialReserveCap     = 32768
)

// LimitInput holds the explicit capacity and policy inputs used to derive a
// backend's compaction limits. GenerationReserve is zero for automatic
// selection; a positive value is an explicit token reserve. MaxTokensHint is
// a planning hint only and never changes actual generation parameters.
type LimitInput struct {
	Backend           string
	ContextTokens     int
	TargetRatio       float64
	TriggerRatio      float64
	GenerationReserve int
	MaxTokensHint     int
}

// ReserveSource records how the generation reserve was chosen.
type ReserveSource string

const (
	ReserveExplicit      ReserveSource = "explicit"
	ReserveMaxTokensHint ReserveSource = "max_tokens"
	ReserveTrial         ReserveSource = "trial"
	ReserveCorrected     ReserveSource = "corrected"
)

// Limits holds the derived input budget for one model. TargetTokens is the
// soft reduction goal, TriggerTokens is the ratio trigger before reserve
// capping, InputLimitTokens is the hard input ceiling after reserving
// generation space, and EffectiveTriggerTokens is the lower of the ratio
// trigger and the input limit.
type Limits struct {
	ContextTokens          int
	TargetRatio            float64
	TriggerRatio           float64
	ReserveTokens          int
	ReserveSource          ReserveSource
	TargetTokens           int
	TriggerTokens          int
	InputLimitTokens       int
	EffectiveTriggerTokens int
}

// Triggered reports whether a conservative input estimate S fires the
// effective trigger.
func (l Limits) Triggered(safeTokens int64) bool {
	return safeTokens >= int64(l.EffectiveTriggerTokens)
}

// Fits reports whether a conservative input estimate S fits the hard input
// limit. A request at the input limit still fits.
func (l Limits) Fits(safeTokens int64) bool {
	return safeTokens <= int64(l.InputLimitTokens)
}

// ComputeLimits derives the input budget for one backend. Explicit reserves
// that violate target < effective trigger are rejected. Automatic reserves
// that violate the invariant are corrected to floor((C - T) / 2) and logged
// as a warning when a logger is provided.
func ComputeLimits(input LimitInput, logger *logging.Logger) (Limits, error) {
	if input.ContextTokens <= 0 {
		return Limits{}, fmt.Errorf("context length must be positive, got %d", input.ContextTokens)
	}
	if err := validateRatioInputs(input.TargetRatio, input.TriggerRatio); err != nil {
		return Limits{}, err
	}
	if input.GenerationReserve < 0 {
		return Limits{}, fmt.Errorf("generation reserve must be nonnegative, got %d", input.GenerationReserve)
	}
	if input.MaxTokensHint < 0 {
		return Limits{}, fmt.Errorf("max tokens hint must be nonnegative, got %d", input.MaxTokensHint)
	}

	target, err := floorRatioTokens(input.ContextTokens, input.TargetRatio)
	if err != nil {
		return Limits{}, err
	}
	trigger, err := floorRatioTokens(input.ContextTokens, input.TriggerRatio)
	if err != nil {
		return Limits{}, err
	}
	if target <= 0 || target >= trigger || trigger >= input.ContextTokens {
		return Limits{}, fmt.Errorf(
			"rounded limits must satisfy 0 < target < trigger < context, got target=%d trigger=%d context=%d",
			target, trigger, input.ContextTokens,
		)
	}

	explicit := input.GenerationReserve > 0
	reserve := input.GenerationReserve
	source := ReserveExplicit
	if !explicit {
		switch {
		case input.MaxTokensHint > 0:
			reserve = input.MaxTokensHint
			source = ReserveMaxTokensHint
		default:
			reserve = trialReserveTokens(input.ContextTokens)
			source = ReserveTrial
		}
	}
	inputLimit := input.ContextTokens - reserve
	effective := min(trigger, inputLimit)
	if effective <= target {
		if explicit {
			maxReserve := input.ContextTokens - target - 1
			return Limits{}, fmt.Errorf(
				"explicit generation reserve %d leaves input limit %d and effective trigger %d at or below soft target %d for context %d; reserve must be between 1 and %d",
				reserve, inputLimit, effective, target, input.ContextTokens, maxReserve,
			)
		}
		original := reserve
		corrected := (input.ContextTokens - target) / 2
		reserve = corrected
		inputLimit = input.ContextTokens - reserve
		effective = min(trigger, inputLimit)
		source = ReserveCorrected
		logReserveCorrection(logger, input, original, corrected, target)
	}

	limits := Limits{
		ContextTokens:          input.ContextTokens,
		TargetRatio:            input.TargetRatio,
		TriggerRatio:           input.TriggerRatio,
		ReserveTokens:          reserve,
		ReserveSource:          source,
		TargetTokens:           target,
		TriggerTokens:          trigger,
		InputLimitTokens:       inputLimit,
		EffectiveTriggerTokens: effective,
	}
	if err := validateLimits(limits); err != nil {
		return Limits{}, err
	}
	return limits, nil
}

func validateLimits(limits Limits) error {
	if limits.ContextTokens <= 0 {
		return fmt.Errorf("limits require positive context length, got %d", limits.ContextTokens)
	}
	if err := validateRatioInputs(limits.TargetRatio, limits.TriggerRatio); err != nil {
		return err
	}
	target, err := floorRatioTokens(limits.ContextTokens, limits.TargetRatio)
	if err != nil {
		return err
	}
	trigger, err := floorRatioTokens(limits.ContextTokens, limits.TriggerRatio)
	if err != nil {
		return err
	}
	if target <= 0 || target >= trigger || trigger >= limits.ContextTokens {
		return fmt.Errorf(
			"rounded limits must satisfy 0 < target < trigger < context, got target=%d trigger=%d context=%d",
			target, trigger, limits.ContextTokens,
		)
	}
	if limits.TargetTokens != target {
		return fmt.Errorf("soft target %d does not match rounded target %d", limits.TargetTokens, target)
	}
	if limits.TriggerTokens != trigger {
		return fmt.Errorf("trigger %d does not match rounded trigger %d", limits.TriggerTokens, trigger)
	}
	if limits.ReserveTokens < 1 {
		return fmt.Errorf("generation reserve must be at least one token, got %d", limits.ReserveTokens)
	}
	if limits.InputLimitTokens != limits.ContextTokens-limits.ReserveTokens {
		return fmt.Errorf(
			"input limit %d does not match context %d minus reserve %d",
			limits.InputLimitTokens, limits.ContextTokens, limits.ReserveTokens,
		)
	}
	effective := min(limits.TriggerTokens, limits.InputLimitTokens)
	if limits.EffectiveTriggerTokens != effective {
		return fmt.Errorf(
			"effective trigger %d does not match min(trigger=%d, input limit=%d)",
			limits.EffectiveTriggerTokens, limits.TriggerTokens, limits.InputLimitTokens,
		)
	}
	if limits.TargetTokens >= limits.EffectiveTriggerTokens {
		return fmt.Errorf(
			"soft target %d must be below effective trigger %d",
			limits.TargetTokens, limits.EffectiveTriggerTokens,
		)
	}
	switch limits.ReserveSource {
	case ReserveExplicit, ReserveMaxTokensHint, ReserveTrial, ReserveCorrected:
	default:
		return fmt.Errorf("unknown reserve source %q", limits.ReserveSource)
	}
	return nil
}

func validateRatioInputs(target, trigger float64) error {
	if !isFiniteFloat(target) || target <= 0 || target >= 1 {
		return fmt.Errorf("target ratio must be finite and in (0, 1), got %v", target)
	}
	if !isFiniteFloat(trigger) || trigger <= target || trigger >= 1 {
		return fmt.Errorf("trigger ratio must be finite and in (target ratio, 1), got %v", trigger)
	}
	return nil
}

func floorRatioTokens(context int, ratio float64) (int, error) {
	value := math.Floor(float64(context) * ratio)
	if math.IsNaN(value) || math.IsInf(value, 0) || value < 0 || value >= float64(1<<63) {
		return 0, fmt.Errorf("rounded ratio value is out of range: %v", value)
	}
	return int(value), nil
}

func trialReserveTokens(context int) int {
	reserve := ceilDivInt(context, trialReserveDivisor)
	if reserve > trialReserveCap {
		return trialReserveCap
	}
	return reserve
}

func ceilDivInt(value, divisor int) int {
	quotient := value / divisor
	if value%divisor != 0 {
		quotient++
	}
	return quotient
}

func isFiniteFloat(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0)
}

func logReserveCorrection(logger *logging.Logger, input LimitInput, original, corrected, target int) {
	if logger == nil {
		return
	}
	logger.WithString("component", "sessioncompact").
		WithString("backend", input.Backend).
		WithInt("capacity", input.ContextTokens).
		WithInt("target", target).
		WithInt("original_reserve", original).
		WithInt("corrected_reserve", corrected).
		WithString("reason", "automatic generation reserve would leave no working interval above the soft target").
		Warn("automatic generation reserve corrected")
}
