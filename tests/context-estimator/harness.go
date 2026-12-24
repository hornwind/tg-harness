// Package contextestimator provides a deterministic, offline simulation
// harness for comparing prompt-cost density estimators. The shared generator
// produces seeded workloads with hidden token costs and provider usage
// observations; candidate estimator implementations remain test-only.
package contextestimator

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
)

const (
	minInformativeDeltaBytes int64 = 256
	minPlausibleDensity            = 0.02
	maxPlausibleDensity            = 2.0
	maxForecastDensity             = 4.0
	forecastMarginZ                = 2.0
	minFilterVariance              = 1e-9
	maxFilterVariance              = 0.25
	maxInt64AsFloat                = float64(1 << 63)
)

type contentKind int

const (
	contentProse contentKind = iota
	contentCode
	contentDense
)

// contentDensities are the hidden true token densities in tokens per byte.
var contentDensities = [3]float64{0.24, 0.34, 0.56}

type block struct {
	kind  contentKind
	bytes int64
}

func blockTokens(b block) int64 {
	return int64(math.Round(float64(b.bytes) * contentDensities[b.kind]))
}

func blocksBytes(blocks []block) int64 {
	var total int64
	for _, b := range blocks {
		total += b.bytes
	}
	return total
}

func blocksTokens(blocks []block) int64 {
	var total int64
	for _, b := range blocks {
		total += blockTokens(b)
	}
	return total
}

type contentMix [3]float64

func (m contentMix) normalized() contentMix {
	weights := [3]float64{}
	var sum float64
	for i, w := range m {
		if w > 0 && isFinite(w) {
			weights[i] = w
			sum += w
		}
	}
	if sum <= 0 {
		return contentMix{1, 0, 0}
	}
	return contentMix{weights[0] / sum, weights[1] / sum, weights[2] / sum}
}

var (
	prefixMix = contentMix{0.75, 0.20, 0.05}
	schemaMix = contentMix{0.20, 0.60, 0.20}
)

// splitBlocks converts a requested byte total into per-kind blocks whose bytes
// sum exactly to totalBytes.
func splitBlocks(mix contentMix, totalBytes int64) []block {
	if totalBytes <= 0 {
		return nil
	}
	mix = mix.normalized()
	raw := [3]int64{}
	var sum int64
	for i := range raw {
		raw[i] = int64(math.Round(float64(totalBytes) * mix[i]))
		if raw[i] < 0 {
			raw[i] = 0
		}
		sum += raw[i]
	}
	if diff := totalBytes - sum; diff != 0 {
		idx := 0
		for i := 1; i < len(raw); i++ {
			if raw[i] > raw[idx] {
				idx = i
			}
		}
		raw[idx] += diff
	}
	blocks := make([]block, 0, 3)
	for i, b := range raw {
		if b > 0 {
			blocks = append(blocks, block{kind: contentKind(i), bytes: b})
		}
	}
	return blocks
}

type requestView struct {
	prefixBytes  int64
	schemaBytes  int64
	historyBytes int64
	newDataBytes int64
}

func (r requestView) validate() error {
	fields := []struct {
		name  string
		value int64
	}{
		{name: "prefixBytes", value: r.prefixBytes},
		{name: "schemaBytes", value: r.schemaBytes},
		{name: "historyBytes", value: r.historyBytes},
		{name: "newDataBytes", value: r.newDataBytes},
	}
	var total int64
	for _, f := range fields {
		if f.value < 0 {
			return fmt.Errorf("request %s must be nonnegative, got %d", f.name, f.value)
		}
		if total > math.MaxInt64-f.value {
			return fmt.Errorf("request byte sum overflows int64 at %s", f.name)
		}
		total += f.value
	}
	if total <= 0 {
		return errors.New("request total bytes must be positive")
	}
	return nil
}

func (r requestView) totalBytes() int64 {
	return r.prefixBytes + r.schemaBytes + r.historyBytes + r.newDataBytes
}

func (r requestView) protectedBytes() int64 {
	return r.prefixBytes + r.schemaBytes
}

type usageMode int

const (
	usagePromptDirect usageMode = iota
	usageInferred
	usageMissing
	usageZero
	usageNegative
	usageFractional
	usageString
	usageTotalOnly
	usageOutlier
	usageDeltaSpike
	usageNaN
)

type hugeBatch struct {
	kind  contentKind
	bytes int64
}

type mixFunc func(round, rounds int, rng *rand.Rand) contentMix

type scenario struct {
	name                  string
	rounds                int
	baseBytes             int64
	prefixBytes           int64
	schemaBytes           int64
	schemaChanges         map[int]int64
	mix                   mixFunc
	hugeBatches           map[int]hugeBatch
	usageOverrides        map[int]usageMode
	compactThresholdBytes int64
	compactTargetBytes    int64
	abruptShifts          map[int]bool
}

type rawUsage map[string]any

type traceRound struct {
	// Observable inputs exposed to the estimator and policy.
	request       requestView
	usage         rawUsage
	rebuilt       bool
	schemaChanged bool

	// Hidden oracle values; never passed to filters or forecast logic.
	trueTokens     int64
	newDataDensity float64
	abruptShift    bool
}

type trace struct {
	scenarioName string
	seed         uint64
	budget       budgetConfig
	thresholds   budgetThresholds
	rounds       []traceRound
}

type budgetConfig struct {
	contextTokens int64
	reserveTokens int64
	triggerRatio  float64
	targetRatio   float64
}

type budgetThresholds struct {
	Target     int64
	Trigger    int64
	InputLimit int64
}

func (b budgetConfig) thresholds() (budgetThresholds, error) {
	if b.contextTokens <= 0 {
		return budgetThresholds{}, fmt.Errorf("contextTokens must be positive, got %d", b.contextTokens)
	}
	if b.reserveTokens < 0 || b.reserveTokens >= b.contextTokens {
		return budgetThresholds{}, fmt.Errorf("reserveTokens must be in [0, contextTokens), got %d", b.reserveTokens)
	}
	if !isFinite(b.triggerRatio) || !isFinite(b.targetRatio) ||
		b.targetRatio <= 0 || b.targetRatio >= b.triggerRatio || b.triggerRatio >= 1 {
		return budgetThresholds{}, fmt.Errorf("ratios must satisfy 0 < target (%v) < trigger (%v) < 1", b.targetRatio, b.triggerRatio)
	}
	target := int64(math.Floor(float64(b.contextTokens) * b.targetRatio))
	trigger := int64(math.Floor(float64(b.contextTokens) * b.triggerRatio))
	inputLimit := b.contextTokens - b.reserveTokens
	effectiveTrigger := trigger
	if inputLimit < effectiveTrigger {
		effectiveTrigger = inputLimit
	}
	if target <= 0 || target >= effectiveTrigger || effectiveTrigger > inputLimit {
		return budgetThresholds{}, fmt.Errorf(
			"thresholds must satisfy 0 < target (%d) < effective trigger (%d) <= input limit (%d)",
			target, effectiveTrigger, inputLimit,
		)
	}
	return budgetThresholds{Target: target, Trigger: effectiveTrigger, InputLimit: inputLimit}, nil
}

func experimentBudget() budgetConfig {
	return budgetConfig{
		contextTokens: 131072,
		reserveTokens: 16384,
		triggerRatio:  0.75,
		targetRatio:   0.50,
	}
}

type anchorState struct {
	totalBytes   int64
	promptTokens int64
}

type filterInput struct {
	z          *float64
	deltaBytes int64
}

type densityFilter interface {
	Name() string
	Snapshot() (mean, sigma float64, err error)
	Invalidate() error
	Advance(input filterInput) error
}

type forecast struct {
	centralTokens float64
	marginTokens  float64
	safeTokens    int64
}

// These shared test helpers mirror pkg/contextestimator for the test-only EWMA and adaptive contenders; production internals stay unexported.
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
	return isFinite(density) && density >= minPlausibleDensity && density <= maxPlausibleDensity
}

func plausiblePrompt(promptTokens, totalBytes int64) bool {
	if promptTokens <= 0 || totalBytes <= 0 {
		return false
	}
	return plausibleDensity(float64(promptTokens) / float64(totalBytes))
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

func extractPromptTokens(raw rawUsage) (int64, bool) {
	if len(raw) == 0 {
		return 0, false
	}
	if value, ok := raw["PromptTokens"]; ok {
		n, ok := integralValue(value, false)
		if !ok {
			return 0, false
		}
		return n, true
	}
	totalRaw, totalPresent := raw["TotalTokens"]
	completionRaw, completionPresent := raw["CompletionTokens"]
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

func forecastRequest(view requestView, anchor *anchorState, mean, sigma float64) (forecast, error) {
	if err := view.validate(); err != nil {
		return forecast{}, err
	}
	if !isFinite(mean) || mean <= 0 || mean > maxPlausibleDensity {
		return forecast{}, fmt.Errorf("density estimate out of bounds: %v", mean)
	}
	if !isFinite(sigma) || sigma < 0 {
		return forecast{}, fmt.Errorf("density uncertainty out of bounds: %v", sigma)
	}
	if anchor != nil {
		if anchor.totalBytes <= 0 || anchor.promptTokens <= 0 {
			return forecast{}, fmt.Errorf(
				"invalid measurement anchor: bytes=%d tokens=%d",
				anchor.totalBytes, anchor.promptTokens,
			)
		}
	}
	totalBytes := view.totalBytes()
	marginDensity := forecastMarginZ * sigma
	upperDensity := clamp(mean+marginDensity, 0, maxForecastDensity)
	lowerDensity := clamp(mean-marginDensity, 0, maxForecastDensity)

	var central, conservative float64
	if anchor == nil {
		central = mean * float64(totalBytes)
		conservative = upperDensity * float64(totalBytes)
	} else {
		deltaBytes := totalBytes - anchor.totalBytes
		if deltaBytes >= 0 {
			central = float64(anchor.promptTokens) + mean*float64(deltaBytes)
			conservative = float64(anchor.promptTokens) + upperDensity*float64(deltaBytes)
		} else {
			removed := float64(-deltaBytes)
			central = math.Max(0, float64(anchor.promptTokens)-mean*removed)
			floorTokens := lowerDensity * float64(view.protectedBytes())
			conservative = math.Max(float64(anchor.promptTokens)-lowerDensity*removed, floorTokens)
			conservative = math.Max(0, conservative)
		}
	}
	if !isFinite(central) || !isFinite(conservative) {
		return forecast{}, errors.New("forecast produced a non-finite estimate")
	}
	if central < 0 {
		central = 0
	}
	if conservative < central {
		conservative = central
	}
	if conservative >= maxInt64AsFloat {
		return forecast{}, fmt.Errorf("forecast token estimate overflows int64: %v", conservative)
	}
	safe := int64(math.Ceil(conservative))
	if safe < 0 {
		safe = 0
	}
	margin := conservative - central
	if margin < 0 {
		margin = 0
	}
	return forecast{centralTokens: central, marginTokens: margin, safeTokens: safe}, nil
}

type observationOutcome int

const (
	observationMissing observationOutcome = iota
	observationInvalid
	observationSampleRejected
	observationAnchor
	observationTrained
)

type roundScore struct {
	Round                 int
	Bytes                 int64
	ActualTokens          int64
	CentralTokens         float64
	SafeTokens            int64
	DensityMean           float64
	TrueNewDataDensity    float64
	Trigger               bool
	UnsafeAdmission       bool
	MissedTrigger         bool
	PrematureCompaction   bool
	UnnecessaryCompaction bool
	Outcome               observationOutcome
	AbruptShift           bool
	Rebuilt               bool
	SchemaChanged         bool
}

type candidateRun struct {
	Scenario  string
	Seed      uint64
	Candidate string
	Scores    []roundScore
}

type aggregateMetrics struct {
	Runs                   int
	Rounds                 int
	UnsafeAdmissions       int
	UnsafeAdmissionPercent float64
	PrematureCompactions   int
	UnnecessaryCompactions int
	MissedTriggers         int
	AdmittedRounds         int
	MAETokens              float64
	MAEPercent             float64
	UnderestimationMax     float64
	UnderestimationP95     float64
	SafeUnderestimationMax float64
	SafeUnderestimationP95 float64
	UnusedBudgetTokens     float64
	UtilizationPercent     float64
	TrainedSamples         int
	AnchorObservations     int
	SampleRejections       int
	MissingObservations    int
	InvalidObservations    int
	Rebuilds               int
	SchemaChanges          int
	AdaptationLagMean      float64
	AdaptationLagSamples   int
	AdaptationLagUnreached int
}

func summarizeRuns(runs []candidateRun, thresholds budgetThresholds) aggregateMetrics {
	var m aggregateMetrics
	m.Runs = len(runs)
	underAll := make([]float64, 0)
	safeUnderAll := make([]float64, 0)
	var absErrSum, relErrSum, unusedSum, admittedActualSum float64
	var admitted int
	var lagSum float64
	var lagSamples, lagUnreached int

	for _, run := range runs {
		m.Rounds += len(run.Scores)
		for i, score := range run.Scores {
			if score.Rebuilt {
				m.Rebuilds++
			}
			if score.SchemaChanged {
				m.SchemaChanges++
			}
			errTokens := math.Abs(score.CentralTokens - float64(score.ActualTokens))
			absErrSum += errTokens
			if score.ActualTokens > 0 {
				relErrSum += errTokens / float64(score.ActualTokens)
			}
			under := math.Max(0, float64(score.ActualTokens)-score.CentralTokens)
			underAll = append(underAll, under)
			if safeUnder := float64(score.ActualTokens) - float64(score.SafeTokens); safeUnder > m.SafeUnderestimationMax {
				m.SafeUnderestimationMax = safeUnder
			}
			safeUnder := math.Max(0, float64(score.ActualTokens)-float64(score.SafeTokens))
			safeUnderAll = append(safeUnderAll, safeUnder)
			if score.UnsafeAdmission {
				m.UnsafeAdmissions++
			}
			if score.MissedTrigger {
				m.MissedTriggers++
			}
			if score.PrematureCompaction {
				m.PrematureCompactions++
			}
			if score.UnnecessaryCompaction {
				m.UnnecessaryCompactions++
			}
			switch score.Outcome {
			case observationMissing:
				m.MissingObservations++
			case observationInvalid:
				m.InvalidObservations++
			case observationSampleRejected:
				m.SampleRejections++
			case observationAnchor:
				m.AnchorObservations++
			case observationTrained:
				m.TrainedSamples++
			}
			if !score.Trigger {
				admitted++
				admittedActualSum += float64(score.ActualTokens)
				if unused := float64(thresholds.InputLimit) - float64(score.ActualTokens); unused > 0 {
					unusedSum += unused
				}
			}
			if score.AbruptShift {
				target := score.TrueNewDataDensity
				found := false
				for j := i; j < len(run.Scores); j++ {
					mean := run.Scores[j].DensityMean
					if target > 0 && math.Abs(mean-target)/target <= 0.15 {
						lagSum += float64(j - i)
						lagSamples++
						found = true
						break
					}
				}
				if !found {
					lagUnreached++
				}
			}
		}
	}
	m.AdmittedRounds = admitted
	if m.Rounds > 0 {
		m.MAETokens = absErrSum / float64(m.Rounds)
		m.MAEPercent = relErrSum / float64(m.Rounds) * 100
	}
	if len(underAll) > 0 {
		m.UnderestimationMax = slices.Max(underAll)
		m.UnderestimationP95 = percentileNearestRank(underAll, 0.95)
	}
	if len(safeUnderAll) > 0 {
		m.SafeUnderestimationP95 = percentileNearestRank(safeUnderAll, 0.95)
	}
	if admitted > 0 {
		m.UnusedBudgetTokens = unusedSum / float64(admitted)
		m.UnsafeAdmissionPercent = float64(m.UnsafeAdmissions) / float64(admitted) * 100
		m.UtilizationPercent = admittedActualSum / float64(admitted) / float64(thresholds.InputLimit) * 100
	}
	if lagSamples > 0 {
		m.AdaptationLagMean = lagSum / float64(lagSamples)
	}
	m.AdaptationLagSamples = lagSamples
	m.AdaptationLagUnreached = lagUnreached
	return m
}

func percentileNearestRank(values []float64, p float64) float64 {
	if len(values) == 0 {
		return 0
	}
	sorted := append([]float64(nil), values...)
	slices.Sort(sorted)
	idx := int(math.Ceil(p*float64(len(sorted)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

func groupsBytes(groups [][]block) int64 {
	var total int64
	for _, group := range groups {
		total += blocksBytes(group)
	}
	return total
}

func groupsTokens(groups [][]block) int64 {
	var total int64
	for _, group := range groups {
		total += blocksTokens(group)
	}
	return total
}

func compactHistory(groups [][]block, targetBytes int64) ([][]block, int64, int64, bool) {
	totalBytes := groupsBytes(groups)
	if len(groups) == 0 || totalBytes <= targetBytes {
		return groups, totalBytes, groupsTokens(groups), false
	}
	var removedBytes, removedTokens int64
	removed := 0
	remaining := totalBytes
	for removed < len(groups) && remaining > targetBytes {
		group := groups[removed]
		groupBytes := blocksBytes(group)
		removedBytes += groupBytes
		removedTokens += blocksTokens(group)
		remaining -= groupBytes
		removed++
	}
	if removed == 0 {
		return groups, totalBytes, groupsTokens(groups), false
	}
	summaryBytes := removedBytes / 8
	if summaryBytes < 512 {
		summaryBytes = 512
	}
	const reminderBytes int64 = 256
	if summaryBytes+reminderBytes > removedBytes && removedBytes > reminderBytes {
		summaryBytes = removedBytes - reminderBytes
	}
	// Replacing history with an equal or larger rewrite makes no progress; keep the original.
	if summaryBytes+reminderBytes >= removedBytes {
		return groups, totalBytes, groupsTokens(groups), false
	}
	replacement := make([]block, 0, 2)
	replacement = append(replacement, splitBlocks(contentMix{1, 0, 0}, summaryBytes)...)
	replacement = append(replacement, splitBlocks(contentMix{1, 0, 0}, reminderBytes)...)
	next := make([][]block, 0, 1+len(groups)-removed)
	next = append(next, replacement)
	next = append(next, groups[removed:]...)
	newBytes := remaining + blocksBytes(replacement)
	newTokens := groupsTokens(groups) - removedTokens + blocksTokens(replacement)
	return next, newBytes, newTokens, true
}

func buildUsage(mode usageMode, trueTokens int64, rng *rand.Rand) rawUsage {
	completion := int64(128 + rng.IntN(512))
	total := trueTokens + completion
	switch mode {
	case usagePromptDirect:
		return rawUsage{"PromptTokens": trueTokens, "CompletionTokens": completion, "TotalTokens": total}
	case usageInferred:
		return rawUsage{"TotalTokens": total, "CompletionTokens": completion}
	case usageMissing:
		return nil
	case usageZero:
		return rawUsage{"PromptTokens": int64(0), "CompletionTokens": completion, "TotalTokens": completion}
	case usageNegative:
		return rawUsage{"PromptTokens": int64(-5), "CompletionTokens": completion, "TotalTokens": total}
	case usageFractional:
		return rawUsage{"PromptTokens": float64(trueTokens) + 0.5, "CompletionTokens": completion, "TotalTokens": total}
	case usageString:
		return rawUsage{"PromptTokens": "unavailable", "CompletionTokens": completion, "TotalTokens": total}
	case usageTotalOnly:
		return rawUsage{"TotalTokens": total}
	case usageOutlier:
		spike := trueTokens * 10
		return rawUsage{"PromptTokens": spike, "CompletionTokens": completion, "TotalTokens": spike + completion}
	case usageDeltaSpike:
		spike := trueTokens * 3
		return rawUsage{"PromptTokens": spike, "CompletionTokens": completion, "TotalTokens": spike + completion}
	case usageNaN:
		return rawUsage{"PromptTokens": math.NaN(), "CompletionTokens": completion, "TotalTokens": total}
	default:
		return nil
	}
}

func defaultMix(round, rounds int, rng *rand.Rand) contentMix {
	return contentMix{0.70, 0.20, 0.10}
}

func driftMix(round, rounds int, rng *rand.Rand) contentMix {
	if rounds <= 1 {
		return contentMix{0.88, 0.08, 0.04}
	}
	t := float64(round) / float64(rounds-1)
	return contentMix{
		0.88*(1-t) + 0.05*t,
		0.08*(1-t) + 0.15*t,
		0.04*(1-t) + 0.80*t,
	}
}

func abruptMix(round, rounds int, rng *rand.Rand) contentMix {
	switch {
	case round < 14:
		return contentMix{0.90, 0.08, 0.02}
	case round < 28:
		return contentMix{0.08, 0.87, 0.05}
	case round < 42:
		return contentMix{0.03, 0.07, 0.90}
	default:
		return contentMix{0.90, 0.08, 0.02}
	}
}

func seededMix(round, rounds int, rng *rand.Rand) contentMix {
	return contentMix{
		0.10 + rng.Float64(),
		0.10 + rng.Float64(),
		0.10 + rng.Float64(),
	}
}

func longStabilityMix(round, rounds int, rng *rand.Rand) contentMix {
	if round < 44 {
		return contentMix{0.90, 0.08, 0.02}
	}
	return contentMix{0.03, 0.07, 0.90}
}

func scenarios() []scenario {
	return []scenario{
		{
			name:        "short_cold",
			rounds:      4,
			baseBytes:   3500,
			prefixBytes: 9000,
			schemaBytes: 5000,
			mix: func(round, rounds int, rng *rand.Rand) contentMix {
				return contentMix{0.80, 0.15, 0.05}
			},
			usageOverrides: map[int]usageMode{
				0: usageMissing,
				2: usageInferred,
			},
		},
		{
			name:        "cold_large_first",
			rounds:      3,
			baseBytes:   3000,
			prefixBytes: 9000,
			schemaBytes: 5000,
			mix: func(round, rounds int, rng *rand.Rand) contentMix {
				return contentMix{0.90, 0.08, 0.02}
			},
			hugeBatches: map[int]hugeBatch{
				0: {kind: contentProse, bytes: 150000},
			},
			usageOverrides: map[int]usageMode{
				2: usageInferred,
			},
		},
		{
			name:        "absent_usage",
			rounds:      16,
			baseBytes:   6000,
			prefixBytes: 9000,
			schemaBytes: 5000,
			mix:         defaultMix,
			usageOverrides: map[int]usageMode{
				0:  usageMissing,
				1:  usageMissing,
				2:  usageMissing,
				3:  usageMissing,
				4:  usageMissing,
				5:  usageMissing,
				6:  usageMissing,
				7:  usageMissing,
				8:  usageMissing,
				9:  usageMissing,
				10: usageMissing,
				11: usageMissing,
				12: usageMissing,
				13: usageMissing,
				14: usageMissing,
				15: usageMissing,
			},
		},
		{
			name:        "steady",
			rounds:      48,
			baseBytes:   9000,
			prefixBytes: 9000,
			schemaBytes: 5000,
			mix:         defaultMix,
			usageOverrides: map[int]usageMode{
				5:  usageMissing,
				11: usageZero,
				17: usageFractional,
				23: usageTotalOnly,
				29: usageString,
				37: usageInferred,
			},
			compactThresholdBytes: 400000,
			compactTargetBytes:    150000,
		},
		{
			name:        "gradual_drift",
			rounds:      64,
			baseBytes:   8500,
			prefixBytes: 9000,
			schemaBytes: 5000,
			mix:         driftMix,
			usageOverrides: map[int]usageMode{
				9:  usageMissing,
				27: usageInferred,
				41: usageFractional,
				55: usageZero,
			},
			compactThresholdBytes: 420000,
			compactTargetBytes:    160000,
		},
		{
			name:        "abrupt_switches",
			rounds:      56,
			baseBytes:   9500,
			prefixBytes: 9000,
			schemaBytes: 5000,
			mix:         abruptMix,
			usageOverrides: map[int]usageMode{
				20: usageMissing,
				35: usageInferred,
				49: usageZero,
			},
			compactThresholdBytes: 450000,
			compactTargetBytes:    170000,
			abruptShifts: map[int]bool{
				14: true,
				28: true,
				42: true,
			},
		},
		{
			name:        "mixed_content",
			rounds:      48,
			baseBytes:   9000,
			prefixBytes: 9000,
			schemaBytes: 5000,
			mix:         seededMix,
			usageOverrides: map[int]usageMode{
				7:  usageMissing,
				19: usageInferred,
				31: usageFractional,
				41: usageTotalOnly,
			},
			compactThresholdBytes: 350000,
			compactTargetBytes:    150000,
		},
		{
			name:        "huge_batches",
			rounds:      28,
			baseBytes:   6000,
			prefixBytes: 9000,
			schemaBytes: 5000,
			mix:         defaultMix,
			hugeBatches: map[int]hugeBatch{
				5:  {kind: contentDense, bytes: 120000},
				12: {kind: contentCode, bytes: 100000},
				19: {kind: contentProse, bytes: 150000},
				25: {kind: contentDense, bytes: 80000},
			},
			usageOverrides: map[int]usageMode{
				8:  usageMissing,
				15: usageInferred,
				22: usageFractional,
			},
			compactThresholdBytes: 700000,
			compactTargetBytes:    200000,
		},
		{
			name:        "usage_anomalies",
			rounds:      44,
			baseBytes:   8500,
			prefixBytes: 9000,
			schemaBytes: 5000,
			mix:         defaultMix,
			usageOverrides: map[int]usageMode{
				2:  usageZero,
				5:  usageNegative,
				9:  usageMissing,
				10: usageMissing,
				11: usageMissing,
				12: usageMissing,
				13: usageMissing,
				14: usageMissing,
				15: usageMissing,
				16: usageMissing,
				17: usageMissing,
				20: usageString,
				23: usageTotalOnly,
				26: usageOutlier,
				28: usageDeltaSpike,
				30: usageFractional,
				34: usageInferred,
				37: usageNaN,
				40: usageMissing,
			},
			compactThresholdBytes: 300000,
			compactTargetBytes:    120000,
		},
		{
			name:        "outliers",
			rounds:      36,
			baseBytes:   8500,
			prefixBytes: 9000,
			schemaBytes: 5000,
			mix:         defaultMix,
			hugeBatches: map[int]hugeBatch{
				8:  {kind: contentDense, bytes: 60000},
				16: {kind: contentCode, bytes: 60000},
				24: {kind: contentDense, bytes: 90000},
			},
			usageOverrides: map[int]usageMode{
				4:  usageOutlier,
				12: usageOutlier,
				14: usageDeltaSpike,
				18: usageTotalOnly,
				20: usageOutlier,
				28: usageOutlier,
			},
			compactThresholdBytes: 420000,
			compactTargetBytes:    160000,
		},
		{
			name:        "repeated_compaction",
			rounds:      80,
			baseBytes:   7500,
			prefixBytes: 9000,
			schemaBytes: 5000,
			mix:         defaultMix,
			usageOverrides: map[int]usageMode{
				12: usageMissing,
				30: usageInferred,
				47: usageZero,
				65: usageFractional,
			},
			compactThresholdBytes: 160000,
			compactTargetBytes:    70000,
		},
		{
			name:        "long_stability_switch",
			rounds:      60,
			baseBytes:   5600,
			prefixBytes: 9000,
			schemaBytes: 5000,
			mix:         longStabilityMix,
			hugeBatches: map[int]hugeBatch{
				44: {kind: contentDense, bytes: 82000},
			},
			usageOverrides: map[int]usageMode{
				50: usageMissing,
				56: usageInferred,
			},
			compactThresholdBytes: 900000,
			compactTargetBytes:    200000,
			abruptShifts: map[int]bool{
				44: true,
			},
		},
		{
			name:        "schema_changes",
			rounds:      40,
			baseBytes:   8500,
			prefixBytes: 9000,
			schemaBytes: 5000,
			schemaChanges: map[int]int64{
				8:  9000,
				17: 2500,
				26: 6000,
			},
			mix: defaultMix,
			usageOverrides: map[int]usageMode{
				5:  usageMissing,
				12: usageInferred,
				21: usageZero,
				31: usageTotalOnly,
			},
			compactThresholdBytes: 450000,
			compactTargetBytes:    170000,
		},
	}
}

func generateTrace(sc scenario, seed uint64) (trace, error) {
	if sc.rounds <= 0 {
		return trace{}, fmt.Errorf("scenario %q must have positive rounds, got %d", sc.name, sc.rounds)
	}
	if sc.baseBytes <= 0 {
		return trace{}, fmt.Errorf("scenario %q must have positive baseBytes, got %d", sc.name, sc.baseBytes)
	}
	if sc.prefixBytes < 0 || sc.schemaBytes < 0 {
		return trace{}, fmt.Errorf("scenario %q has negative prefix or schema bytes", sc.name)
	}
	budget := experimentBudget()
	thresholds, err := budget.thresholds()
	if err != nil {
		return trace{}, err
	}
	rng := rand.New(rand.NewPCG(seed, seed*0x9E3779B97F4A7C15))
	prefixBlocks := splitBlocks(prefixMix, sc.prefixBytes)
	prefixBytes := blocksBytes(prefixBlocks)
	prefixTokens := blocksTokens(prefixBlocks)
	schemaBytes := sc.schemaBytes
	schemaBlocks := splitBlocks(schemaMix, schemaBytes)
	schemaTokens := blocksTokens(schemaBlocks)

	var groups [][]block
	var historyBytes, historyTokens int64
	rounds := make([]traceRound, 0, sc.rounds)
	for r := 0; r < sc.rounds; r++ {
		rebuilt := false
		schemaChanged := false
		if newBytes, ok := sc.schemaChanges[r]; ok && newBytes != schemaBytes {
			schemaBytes = newBytes
			schemaBlocks = splitBlocks(schemaMix, schemaBytes)
			schemaTokens = blocksTokens(schemaBlocks)
			schemaChanged = true
		}
		if sc.compactThresholdBytes > 0 && historyBytes > sc.compactThresholdBytes {
			nextGroups, nextBytes, nextTokens, compacted := compactHistory(groups, sc.compactTargetBytes)
			if compacted {
				groups = nextGroups
				historyBytes = nextBytes
				historyTokens = nextTokens
				rebuilt = true
			}
		}
		mix := defaultMix
		if sc.mix != nil {
			mix = sc.mix
		}
		jitter := 0.85 + 0.30*rng.Float64()
		newBase := int64(math.Round(float64(sc.baseBytes) * jitter))
		if newBase < 1 {
			newBase = 1
		}
		newBlocks := splitBlocks(mix(r, sc.rounds, rng), newBase)
		if batch, ok := sc.hugeBatches[r]; ok && batch.bytes > 0 {
			newBlocks = append(newBlocks, block{kind: batch.kind, bytes: batch.bytes})
		}
		newDataBytes := blocksBytes(newBlocks)
		newTokens := blocksTokens(newBlocks)
		request := requestView{
			prefixBytes:  prefixBytes,
			schemaBytes:  schemaBytes,
			historyBytes: historyBytes,
			newDataBytes: newDataBytes,
		}
		trueTokens := prefixTokens + schemaTokens + historyTokens + newTokens
		mode := usagePromptDirect
		if override, ok := sc.usageOverrides[r]; ok {
			mode = override
		}
		rounds = append(rounds, traceRound{
			request:        request,
			usage:          buildUsage(mode, trueTokens, rng),
			rebuilt:        rebuilt,
			schemaChanged:  schemaChanged,
			trueTokens:     trueTokens,
			newDataDensity: float64(newTokens) / float64(newDataBytes),
			abruptShift:    sc.abruptShifts[r],
		})
		groups = append(groups, newBlocks)
		historyBytes += newDataBytes
		historyTokens += newTokens
	}
	return trace{
		scenarioName: sc.name,
		seed:         seed,
		budget:       budget,
		thresholds:   thresholds,
		rounds:       rounds,
	}, nil
}

func runCandidateOnTrace(tr trace, filter densityFilter) (candidateRun, error) {
	if filter == nil {
		return candidateRun{}, errors.New("nil density filter")
	}
	var anchor *anchorState
	scores := make([]roundScore, 0, len(tr.rounds))
	for i, round := range tr.rounds {
		if round.rebuilt || round.schemaChanged {
			anchor = nil
			if err := filter.Invalidate(); err != nil {
				return candidateRun{}, fmt.Errorf("round %d invalidate: %w", i, err)
			}
		}
		mean, sigma, err := filter.Snapshot()
		if err != nil {
			return candidateRun{}, fmt.Errorf("round %d snapshot: %w", i, err)
		}
		prediction, err := forecastRequest(round.request, anchor, mean, sigma)
		if err != nil {
			return candidateRun{}, fmt.Errorf("round %d forecast: %w", i, err)
		}
		actual := round.trueTokens
		if actual <= 0 {
			return candidateRun{}, fmt.Errorf("round %d has nonpositive hidden token cost", i)
		}
		trigger := prediction.safeTokens >= tr.thresholds.Trigger
		score := roundScore{
			Round:                 i,
			Bytes:                 round.request.totalBytes(),
			ActualTokens:          actual,
			CentralTokens:         prediction.centralTokens,
			SafeTokens:            prediction.safeTokens,
			DensityMean:           mean,
			TrueNewDataDensity:    round.newDataDensity,
			Trigger:               trigger,
			UnsafeAdmission:       !trigger && actual > tr.thresholds.InputLimit,
			MissedTrigger:         !trigger && actual >= tr.thresholds.Trigger,
			PrematureCompaction:   trigger && actual < tr.thresholds.Trigger,
			UnnecessaryCompaction: trigger && actual <= tr.thresholds.Target,
			AbruptShift:           round.abruptShift,
			Rebuilt:               round.rebuilt,
			SchemaChanged:         round.schemaChanged,
		}

		totalBytes := round.request.totalBytes()
		promptTokens, promptOK := extractPromptTokens(round.usage)
		var sample *float64
		var deltaBytes int64
		if promptOK && plausiblePrompt(promptTokens, totalBytes) {
			if anchor == nil {
				anchor = &anchorState{totalBytes: totalBytes, promptTokens: promptTokens}
				score.Outcome = observationAnchor
			} else {
				delta := totalBytes - anchor.totalBytes
				switch {
				case delta <= 0:
					anchor = &anchorState{totalBytes: totalBytes, promptTokens: promptTokens}
					score.Outcome = observationAnchor
				case delta < minInformativeDeltaBytes:
					anchor = &anchorState{totalBytes: totalBytes, promptTokens: promptTokens}
					score.Outcome = observationAnchor
				default:
					deltaPrompt := promptTokens - anchor.promptTokens
					z := float64(deltaPrompt) / float64(delta)
					if deltaPrompt > 0 && plausibleDensity(z) {
						zValue := z
						sample = &zValue
						deltaBytes = delta
						anchor = &anchorState{totalBytes: totalBytes, promptTokens: promptTokens}
						score.Outcome = observationTrained
					} else {
						anchor = &anchorState{totalBytes: totalBytes, promptTokens: promptTokens}
						score.Outcome = observationSampleRejected
					}
				}
			}
		} else if len(round.usage) == 0 {
			score.Outcome = observationMissing
		} else {
			score.Outcome = observationInvalid
		}
		if err := filter.Advance(filterInput{z: sample, deltaBytes: deltaBytes}); err != nil {
			return candidateRun{}, fmt.Errorf("round %d advance: %w", i, err)
		}
		scores = append(scores, score)
	}
	if mean, sigma, err := filter.Snapshot(); err != nil {
		return candidateRun{}, fmt.Errorf("final snapshot: %w", err)
	} else if !isFinite(mean) || !isFinite(sigma) || mean <= 0 || sigma < 0 {
		return candidateRun{}, fmt.Errorf("final state is non-finite: mean=%v sigma=%v", mean, sigma)
	}
	return candidateRun{
		Scenario:  tr.scenarioName,
		Seed:      tr.seed,
		Candidate: filter.Name(),
		Scores:    scores,
	}, nil
}
