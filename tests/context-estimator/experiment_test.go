package contextestimator

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"
)

var (
	calibrationSeeds = []uint64{1001, 1002, 1003}
	evaluationSeeds  = []uint64{2001, 2002, 2003, 2004, 2005}
)

type traceStats struct {
	Rounds         int
	MinBytes       int64
	MaxBytes       int64
	MinTokens      int64
	MaxTokens      int64
	Rebuilds       int
	SchemaChanges  int
	MissingUsage   int
	InvalidUsage   int
	SampleRejected int
	Anchors        int
	Trained        int
}

type evaluationResults struct {
	seeds      []uint64
	allRuns    map[string][]candidateRun
	byScenario map[string]map[string][]candidateRun
	traces     map[string]traceStats
}

func evaluateSeeds(t *testing.T, seeds []uint64) evaluationResults {
	t.Helper()
	results := evaluationResults{
		seeds:      seeds,
		allRuns:    make(map[string][]candidateRun),
		byScenario: make(map[string]map[string][]candidateRun),
		traces:     make(map[string]traceStats),
	}
	specs := candidateSpecs()
	for _, sc := range scenarios() {
		results.byScenario[sc.name] = make(map[string][]candidateRun)
		stats := traceStats{}
		for _, seed := range seeds {
			tr, err := generateTrace(sc, seed)
			if err != nil {
				t.Fatalf("generateTrace(%q, %d) error: %v", sc.name, seed, err)
			}
			for _, round := range tr.rounds {
				stats.Rounds++
				bytes := round.request.totalBytes()
				if stats.MinBytes == 0 || bytes < stats.MinBytes {
					stats.MinBytes = bytes
				}
				if bytes > stats.MaxBytes {
					stats.MaxBytes = bytes
				}
				if stats.MinTokens == 0 || round.trueTokens < stats.MinTokens {
					stats.MinTokens = round.trueTokens
				}
				if round.trueTokens > stats.MaxTokens {
					stats.MaxTokens = round.trueTokens
				}
				if round.rebuilt {
					stats.Rebuilds++
				}
				if round.schemaChanged {
					stats.SchemaChanges++
				}
			}
			for _, spec := range specs {
				runner, err := spec.newRunner()
				if err != nil {
					t.Fatalf("newRunner(%q) error: %v", spec.name, err)
				}
				run, err := runner.Run(tr)
				if err != nil {
					t.Fatalf("Run(%q, %q, %d) error: %v", spec.name, sc.name, seed, err)
				}
				results.allRuns[spec.name] = append(results.allRuns[spec.name], run)
				results.byScenario[sc.name][spec.name] = append(results.byScenario[sc.name][spec.name], run)
				// Observation outcomes are filter-independent, so count them once from the first candidate.
				if spec.name == specs[0].name {
					for _, score := range run.Scores {
						switch score.Outcome {
						case observationMissing:
							stats.MissingUsage++
						case observationInvalid:
							stats.InvalidUsage++
						case observationSampleRejected:
							stats.SampleRejected++
						case observationAnchor:
							stats.Anchors++
						case observationTrained:
							stats.Trained++
						}
					}
				}
			}
		}
		results.traces[sc.name] = stats
	}
	return results
}

func thresholdsForTest(t *testing.T) budgetThresholds {
	t.Helper()
	thresholds, err := experimentBudget().thresholds()
	if err != nil {
		t.Fatalf("experimentBudget thresholds error: %v", err)
	}
	return thresholds
}

func rankCandidates(items []rankedCandidate) []rankedCandidate {
	sorted := append([]rankedCandidate(nil), items...)
	slices.SortStableFunc(sorted, func(a, b rankedCandidate) int {
		return compareRanked(a.metrics, b.metrics)
	})
	return sorted
}

type rankedCandidate struct {
	name    string
	metrics aggregateMetrics
}

func compareRanked(a, b aggregateMetrics) int {
	compareInt := func(x, y int) int {
		switch {
		case x < y:
			return -1
		case x > y:
			return 1
		default:
			return 0
		}
	}
	compareFloat := func(x, y float64) int {
		const epsilon = 1e-9
		switch {
		case x < y-epsilon:
			return -1
		case x > y+epsilon:
			return 1
		default:
			return 0
		}
	}
	if c := compareInt(a.UnsafeAdmissions, b.UnsafeAdmissions); c != 0 {
		return c
	}
	if c := compareFloat(a.UnsafeAdmissionPercent, b.UnsafeAdmissionPercent); c != 0 {
		return c
	}
	if c := compareFloat(a.SafeUnderestimationMax, b.SafeUnderestimationMax); c != 0 {
		return c
	}
	if c := compareFloat(a.SafeUnderestimationP95, b.SafeUnderestimationP95); c != 0 {
		return c
	}
	if c := compareFloat(a.UnderestimationMax, b.UnderestimationMax); c != 0 {
		return c
	}
	if c := compareFloat(a.UnderestimationP95, b.UnderestimationP95); c != 0 {
		return c
	}
	if c := compareInt(a.PrematureCompactions, b.PrematureCompactions); c != 0 {
		return c
	}
	if c := compareInt(a.UnnecessaryCompactions, b.UnnecessaryCompactions); c != 0 {
		return c
	}
	if c := compareFloat(a.UnusedBudgetTokens, b.UnusedBudgetTokens); c != 0 {
		return c
	}
	if c := compareFloat(a.MAETokens, b.MAETokens); c != 0 {
		return c
	}
	return 0
}

func practicallyEqual(a, b, relativeTolerance, absoluteTolerance float64) bool {
	scale := math.Max(math.Abs(a), math.Abs(b))
	tolerance := math.Max(scale*relativeTolerance, absoluteTolerance)
	return math.Abs(a-b) <= tolerance
}

func practicalEquivalence(a, b aggregateMetrics) (bool, []string) {
	var differences []string
	if a.UnsafeAdmissions != b.UnsafeAdmissions {
		differences = append(differences, "unsafe_admissions")
	}
	if !practicallyEqual(a.UnsafeAdmissionPercent, b.UnsafeAdmissionPercent, 0.05, 0.2) {
		differences = append(differences, "unsafe_admission_percent")
	}
	if !practicallyEqual(a.SafeUnderestimationMax, b.SafeUnderestimationMax, 0.05, 250) {
		differences = append(differences, "safe_underestimation_max")
	}
	if !practicallyEqual(a.SafeUnderestimationP95, b.SafeUnderestimationP95, 0.05, 250) {
		differences = append(differences, "safe_underestimation_p95")
	}
	if !practicallyEqual(a.UnderestimationMax, b.UnderestimationMax, 0.05, 250) {
		differences = append(differences, "underestimation_max")
	}
	if !practicallyEqual(a.UnderestimationP95, b.UnderestimationP95, 0.05, 250) {
		differences = append(differences, "underestimation_p95")
	}
	if !practicallyEqual(float64(a.PrematureCompactions), float64(b.PrematureCompactions), 0.05, 2) {
		differences = append(differences, "premature_compactions")
	}
	if !practicallyEqual(float64(a.UnnecessaryCompactions), float64(b.UnnecessaryCompactions), 0.05, 2) {
		differences = append(differences, "unnecessary_compactions")
	}
	if !practicallyEqual(a.UnusedBudgetTokens, b.UnusedBudgetTokens, 0.01, 1000) {
		differences = append(differences, "unused_budget_tokens")
	}
	if !practicallyEqual(a.MAETokens, b.MAETokens, 0.05, 50) {
		differences = append(differences, "mae_tokens")
	}
	return len(differences) == 0, differences
}

func groupRankedByPracticalEquivalence(ranked []rankedCandidate) [][]rankedCandidate {
	groups := make([][]rankedCandidate, 0)
	for _, item := range ranked {
		placed := false
		for i := range groups {
			equivalent := true
			for _, member := range groups[i] {
				if eq, _ := practicalEquivalence(member.metrics, item.metrics); !eq {
					equivalent = false
					break
				}
			}
			if equivalent {
				groups[i] = append(groups[i], item)
				placed = true
				break
			}
		}
		if !placed {
			groups = append(groups, []rankedCandidate{item})
		}
	}
	return groups
}

func TestSeedsAreSeparateAndPublished(t *testing.T) {
	t.Parallel()
	if len(calibrationSeeds) == 0 || len(evaluationSeeds) == 0 {
		t.Fatal("calibration and evaluation seeds must both be nonempty")
	}
	seen := make(map[uint64]bool, len(calibrationSeeds))
	for _, seed := range calibrationSeeds {
		if seen[seed] {
			t.Fatalf("duplicate calibration seed %d", seed)
		}
		seen[seed] = true
	}
	for _, seed := range evaluationSeeds {
		if seen[seed] {
			t.Fatalf("evaluation seed %d overlaps calibration seeds", seed)
		}
		seen[seed] = true
	}
}

func TestSafetyFirstRankingOrder(t *testing.T) {
	t.Parallel()
	base := aggregateMetrics{
		UnsafeAdmissions:       0,
		SafeUnderestimationMax: 0,
		UnderestimationMax:     100,
		UnderestimationP95:     50,
		PrematureCompactions:   2,
		UnnecessaryCompactions: 1,
		UnusedBudgetTokens:     1000,
		MAETokens:              20,
	}
	unsafe := base
	unsafe.UnsafeAdmissions = 1
	largeMiss := base
	largeMiss.UnderestimationMax = 200
	premature := base
	premature.PrematureCompactions = 3
	wasteful := base
	wasteful.UnusedBudgetTokens = 2000
	expensive := base
	expensive.MAETokens = 30
	items := []rankedCandidate{
		{name: "unsafe", metrics: unsafe},
		{name: "large-miss", metrics: largeMiss},
		{name: "premature", metrics: premature},
		{name: "wasteful", metrics: wasteful},
		{name: "expensive", metrics: expensive},
		{name: "best", metrics: base},
	}
	ranked := rankCandidates(items)
	got := make([]string, len(ranked))
	for i, item := range ranked {
		got[i] = item.name
	}
	want := []string{"best", "expensive", "wasteful", "premature", "large-miss", "unsafe"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("ranking = %v, want %v", got, want)
	}
	tieA := rankedCandidate{name: "a", metrics: base}
	tieB := rankedCandidate{name: "b", metrics: base}
	tied := rankCandidates([]rankedCandidate{tieA, tieB})
	if tied[0].name != "a" || tied[1].name != "b" {
		t.Fatalf("ties must preserve input order, got %v", tied)
	}
	if compareRanked(tieA.metrics, tieB.metrics) != 0 {
		t.Fatal("equal metrics must compare equal for tie reporting")
	}
	if eq, differences := practicalEquivalence(tieA.metrics, tieB.metrics); !eq {
		t.Fatalf("equal metrics must be practically equivalent, differences=%v", differences)
	}
	equivalent := base
	equivalent.UnderestimationMax = base.UnderestimationMax * 1.03
	equivalent.UnderestimationP95 = base.UnderestimationP95 + 20
	equivalent.PrematureCompactions = base.PrematureCompactions + 1
	equivalent.MAETokens = base.MAETokens + 10
	if eq, differences := practicalEquivalence(base, equivalent); !eq {
		t.Fatalf("small metric changes within tolerances should be practically equivalent, differences=%v", differences)
	}
	groups := groupRankedByPracticalEquivalence([]rankedCandidate{
		{name: "scalar", metrics: base},
		{name: "adaptive", metrics: equivalent},
		{name: "unsafe", metrics: unsafe},
	})
	if len(groups) != 2 || len(groups[0]) != 2 {
		t.Fatalf("expected two rank groups with a two-candidate tie, got %d groups", len(groups))
	}
}

func TestEvaluationFiniteAndConsistent(t *testing.T) {
	t.Parallel()
	results := evaluateSeeds(t, evaluationSeeds)
	thresholds := thresholdsForTest(t)
	if len(results.allRuns) != len(candidateSpecs()) {
		t.Fatalf("got %d candidates, want %d", len(results.allRuns), len(candidateSpecs()))
	}
	for _, spec := range candidateSpecs() {
		runs := results.allRuns[spec.name]
		wantRuns := len(scenarios()) * len(evaluationSeeds)
		if len(runs) != wantRuns {
			t.Fatalf("candidate %q got %d runs, want %d", spec.name, len(runs), wantRuns)
		}
		for _, run := range runs {
			for _, score := range run.Scores {
				if !isFinite(score.CentralTokens) || score.SafeTokens < 0 {
					t.Fatalf("candidate %q produced invalid forecast: %+v", spec.name, score)
				}
				if score.ActualTokens <= 0 || score.Bytes <= 0 {
					t.Fatalf("candidate %q got nonpositive oracle values: %+v", spec.name, score)
				}
				if score.UnsafeAdmission && score.Trigger {
					t.Fatalf("candidate %q recorded unsafe admission on triggered round", spec.name)
				}
			}
		}
		metrics := summarizeRuns(runs, thresholds)
		if metrics.Rounds == 0 {
			t.Fatalf("candidate %q has zero rounds", spec.name)
		}
		outcomes := metrics.MissingObservations + metrics.InvalidObservations +
			metrics.SampleRejections + metrics.AnchorObservations + metrics.TrainedSamples
		if outcomes != metrics.Rounds {
			t.Fatalf("candidate %q outcome counts = %d, want %d", spec.name, outcomes, metrics.Rounds)
		}
		if metrics.UnsafeAdmissions > metrics.AdmittedRounds {
			t.Fatalf("candidate %q unsafe admissions exceed admitted rounds", spec.name)
		}
	}
}

func TestFrozenEvaluationOutcomes(t *testing.T) {
	results := evaluateSeeds(t, evaluationSeeds)
	thresholds := thresholdsForTest(t)
	metrics := make(map[string]aggregateMetrics, len(candidateSpecs()))
	items := make([]rankedCandidate, 0, len(candidateSpecs()))
	for _, spec := range candidateSpecs() {
		m := summarizeRuns(results.allRuns[spec.name], thresholds)
		metrics[spec.name] = m
		items = append(items, rankedCandidate{name: spec.name, metrics: m})
	}
	scalar := metrics["scalar-kalman"]
	if scalar.UnsafeAdmissions != 0 || scalar.MissedTriggers != 0 {
		t.Fatalf("scalar-kalman unsafe=%d missed=%d, want 0/0", scalar.UnsafeAdmissions, scalar.MissedTriggers)
	}
	if got := metrics["adaptive-scalar-kalman"].UnsafeAdmissions; got != 0 {
		t.Fatalf("adaptive-scalar-kalman unsafe=%d, want 0", got)
	}
	if got := metrics["asymmetric-ewma"].UnsafeAdmissions; got <= 0 {
		t.Fatalf("asymmetric-ewma unsafe=%d, want > 0", got)
	}
	expected := []struct {
		name      string
		runs      int
		rounds    int
		unsafe    int
		missed    int
		premature int
		unnec     int
		mae       float64
		safeUnder float64
		underMax  float64
		unused    float64
	}{
		{name: "asymmetric-ewma", runs: 65, rounds: 2635, unsafe: 5, missed: 5, premature: 60, unnec: 5, mae: 1655.9, safeUnder: 26421.0, underMax: 26766.5, unused: 68765.8},
		{name: "scalar-kalman", runs: 65, rounds: 2635, unsafe: 0, missed: 0, premature: 69, unnec: 5, mae: 1529.7, safeUnder: 12099.0, underMax: 32209.2, unused: 69150.5},
		{name: "adaptive-scalar-kalman", runs: 65, rounds: 2635, unsafe: 0, missed: 0, premature: 67, unnec: 5, mae: 1570.6, safeUnder: 11649.0, underMax: 33907.5, unused: 69107.3},
	}
	for _, want := range expected {
		m := metrics[want.name]
		if m.Runs != want.runs || m.Rounds != want.rounds || m.UnsafeAdmissions != want.unsafe ||
			m.MissedTriggers != want.missed || m.PrematureCompactions != want.premature ||
			m.UnnecessaryCompactions != want.unnec {
			t.Fatalf("%s counts = %+v, want runs=%d rounds=%d unsafe=%d missed=%d premature=%d unnec=%d",
				want.name, m, want.runs, want.rounds, want.unsafe, want.missed, want.premature, want.unnec)
		}
		if math.Abs(m.MAETokens-want.mae) > 0.05 || math.Abs(m.SafeUnderestimationMax-want.safeUnder) > 0.05 ||
			math.Abs(m.UnderestimationMax-want.underMax) > 0.05 || math.Abs(m.UnusedBudgetTokens-want.unused) > 0.05 {
			t.Fatalf("%s metrics = mae %.1f safe_under %.1f under_max %.1f unused %.1f, want %.1f %.1f %.1f %.1f",
				want.name, m.MAETokens, m.SafeUnderestimationMax, m.UnderestimationMax, m.UnusedBudgetTokens,
				want.mae, want.safeUnder, want.underMax, want.unused)
		}
	}
	ranked := rankCandidates(items)
	wantOrder := []string{"adaptive-scalar-kalman", "scalar-kalman", "asymmetric-ewma"}
	gotOrder := make([]string, len(ranked))
	for i, item := range ranked {
		gotOrder[i] = item.name
	}
	if !slices.Equal(gotOrder, wantOrder) {
		t.Fatalf("strict ranking = %v, want %v", gotOrder, wantOrder)
	}
	groups := groupRankedByPracticalEquivalence(ranked)
	if len(groups) != len(wantOrder) {
		t.Fatalf("practical equivalence groups = %d, want %d", len(groups), len(wantOrder))
	}
	for i, group := range groups {
		if len(group) != 1 || group[0].name != wantOrder[i] {
			t.Fatalf("rank group %d = %v, want singleton %s", i+1, group, wantOrder[i])
		}
	}
	adaptive := metrics["adaptive-scalar-kalman"]
	if eq, differences := practicalEquivalence(scalar, adaptive); eq || !slices.Equal(differences, []string{"underestimation_max"}) {
		t.Fatalf("scalar/adaptive practical equivalence = %t differences=%v, want false [underestimation_max]", eq, differences)
	}
}

func TestEvaluationDeterministic(t *testing.T) {
	t.Parallel()
	specs := candidateSpecs()
	for _, sc := range scenarios() {
		tr, err := generateTrace(sc, evaluationSeeds[0])
		if err != nil {
			t.Fatalf("generateTrace error: %v", err)
		}
		for _, spec := range specs {
			firstRunner, err := spec.newRunner()
			if err != nil {
				t.Fatalf("newRunner error: %v", err)
			}
			first, err := firstRunner.Run(tr)
			if err != nil {
				t.Fatalf("first run error: %v", err)
			}
			secondRunner, err := spec.newRunner()
			if err != nil {
				t.Fatalf("newRunner error: %v", err)
			}
			second, err := secondRunner.Run(tr)
			if err != nil {
				t.Fatalf("second run error: %v", err)
			}
			if len(first.Scores) != len(second.Scores) {
				t.Fatalf("candidate %q non-deterministic score length", spec.name)
			}
			for i := range first.Scores {
				if first.Scores[i] != second.Scores[i] {
					t.Fatalf("candidate %q round %d non-deterministic: %+v vs %+v", spec.name, i, first.Scores[i], second.Scores[i])
				}
			}
		}
	}
}

type worstScore struct {
	Scenario      string
	Seed          uint64
	Candidate     string
	Round         int
	Bytes         int64
	ActualTokens  int64
	CentralTokens float64
	SafeTokens    int64
	Margin        float64
}

func findWorstUnderestimation(runs []candidateRun, safe bool) (worstScore, bool) {
	var best worstScore
	bestValue := 0.0
	found := false
	for _, run := range runs {
		for _, score := range run.Scores {
			value := float64(score.ActualTokens) - score.CentralTokens
			if safe {
				value = float64(score.ActualTokens) - float64(score.SafeTokens)
			}
			if value > bestValue {
				bestValue = value
				best = worstScore{
					Scenario:      run.Scenario,
					Seed:          run.Seed,
					Candidate:     run.Candidate,
					Round:         score.Round,
					Bytes:         score.Bytes,
					ActualTokens:  score.ActualTokens,
					CentralTokens: score.CentralTokens,
					SafeTokens:    score.SafeTokens,
					Margin:        float64(score.SafeTokens) - score.CentralTokens,
				}
				found = true
			}
		}
	}
	return best, found
}

func findUnsafeExamples(runs []candidateRun, limit int) []worstScore {
	examples := make([]worstScore, 0, limit)
	for _, run := range runs {
		for _, score := range run.Scores {
			if !score.UnsafeAdmission {
				continue
			}
			examples = append(examples, worstScore{
				Scenario:      run.Scenario,
				Seed:          run.Seed,
				Candidate:     run.Candidate,
				Round:         score.Round,
				Bytes:         score.Bytes,
				ActualTokens:  score.ActualTokens,
				CentralTokens: score.CentralTokens,
				SafeTokens:    score.SafeTokens,
				Margin:        float64(score.SafeTokens) - score.CentralTokens,
			})
			if len(examples) >= limit {
				return examples
			}
		}
	}
	return examples
}

func findWorstPremature(runs []candidateRun, thresholds budgetThresholds) (worstScore, bool) {
	var best worstScore
	bestGap := int64(0)
	found := false
	for _, run := range runs {
		for _, score := range run.Scores {
			if !score.PrematureCompaction {
				continue
			}
			gap := thresholds.Trigger - score.ActualTokens
			if gap > bestGap {
				bestGap = gap
				best = worstScore{
					Scenario:      run.Scenario,
					Seed:          run.Seed,
					Candidate:     run.Candidate,
					Round:         score.Round,
					Bytes:         score.Bytes,
					ActualTokens:  score.ActualTokens,
					CentralTokens: score.CentralTokens,
					SafeTokens:    score.SafeTokens,
					Margin:        float64(score.SafeTokens) - score.CentralTokens,
				}
				found = true
			}
		}
	}
	return best, found
}

func TestEvaluationSummary(t *testing.T) {
	results := evaluateSeeds(t, evaluationSeeds)
	thresholds := thresholdsForTest(t)
	budget := experimentBudget()

	t.Logf("environment seeds calibration=%v evaluation=%v", calibrationSeeds, evaluationSeeds)
	t.Logf(
		"budget C=%d R=%d T=%d G=%d I=%d E=%d target=%.2f trigger=%.2f",
		budget.contextTokens, budget.reserveTokens,
		thresholds.Target, int64(math.Floor(float64(budget.contextTokens)*budget.triggerRatio)),
		thresholds.InputLimit, thresholds.Trigger, budget.targetRatio, budget.triggerRatio,
	)
	t.Logf("shared lifecycle minInformativeDeltaBytes=%d plausibleDensity=[%g,%g] marginZ=%g maxForecastDensity=%g",
		minInformativeDeltaBytes, minPlausibleDensity, maxPlausibleDensity, forecastMarginZ, maxForecastDensity)
	t.Logf("ewma params X0=%g V0=%g AlphaUp=%g AlphaDown=%g Beta=%g Q=%g ResetPenalty=%g",
		defaultX0, defaultV0, defaultAlphaUp, defaultAlphaDown, defaultEWMABeta, defaultEWMAQ, defaultResetPenalty)
	t.Logf("kalman params X0=%g P0=%g Q=%g R=%g ResetPenalty=%g",
		defaultX0, defaultP0, defaultKalmanQ, defaultR, defaultResetPenalty)
	t.Logf("adaptive kalman params base same, RefDeltaBytes=%g MinRScale=%g MaxRScale=%g SurpriseZ=%g SurpriseGain=%g",
		adaptiveRefDelta, adaptiveMinRScale, adaptiveMaxRScale, adaptiveSurpriseZ, adaptiveSurpriseGain)

	t.Logf("TRACE STATS")
	for _, sc := range scenarios() {
		st := results.traces[sc.name]
		t.Logf(
			"scenario=%s rounds=%d bytes=[%d,%d] tokens=[%d,%d] rebuilds=%d schema=%d missing=%d invalid=%d rejected=%d anchor=%d trained=%d",
			sc.name, st.Rounds, st.MinBytes, st.MaxBytes, st.MinTokens, st.MaxTokens,
			st.Rebuilds, st.SchemaChanges, st.MissingUsage, st.InvalidUsage, st.SampleRejected,
			st.Anchors, st.Trained,
		)
	}

	t.Logf("PER-SCENARIO RESULTS")
	for _, sc := range scenarios() {
		for _, spec := range candidateSpecs() {
			runs := results.byScenario[sc.name][spec.name]
			m := summarizeRuns(runs, thresholds)
			t.Logf(
				"scenario=%s candidate=%s rounds=%d mae=%.1f mae_pct=%.2f under_p95=%.1f under_max=%.1f safe_under_max=%.1f unsafe=%d unsafe_pct=%.2f premature=%d unnecessary=%d missed=%d unused=%.1f util_pct=%.2f lag_mean=%.2f lag_n=%d lag_unreached=%d",
				sc.name, spec.name, m.Rounds, m.MAETokens, m.MAEPercent,
				m.UnderestimationP95, m.UnderestimationMax, m.SafeUnderestimationMax,
				m.UnsafeAdmissions, m.UnsafeAdmissionPercent,
				m.PrematureCompactions, m.UnnecessaryCompactions, m.MissedTriggers,
				m.UnusedBudgetTokens, m.UtilizationPercent,
				m.AdaptationLagMean, m.AdaptationLagSamples, m.AdaptationLagUnreached,
			)
		}
	}

	t.Logf("AGGREGATE METRICS")
	rankedItems := make([]rankedCandidate, 0, len(candidateSpecs()))
	for _, spec := range candidateSpecs() {
		m := summarizeRuns(results.allRuns[spec.name], thresholds)
		rankedItems = append(rankedItems, rankedCandidate{name: spec.name, metrics: m})
		t.Logf(
			"candidate=%s runs=%d rounds=%d mae=%.1f mae_pct=%.2f under_p95=%.1f under_max=%.1f safe_under_max=%.1f safe_under_p95=%.1f unsafe=%d unsafe_pct=%.2f premature=%d unnecessary=%d missed=%d admitted=%d unused=%.1f util_pct=%.2f lag_mean=%.2f lag_n=%d lag_unreached=%d missing=%d invalid=%d rejected=%d anchor=%d trained=%d",
			spec.name, m.Runs, m.Rounds, m.MAETokens, m.MAEPercent,
			m.UnderestimationP95, m.UnderestimationMax, m.SafeUnderestimationMax, m.SafeUnderestimationP95,
			m.UnsafeAdmissions, m.UnsafeAdmissionPercent,
			m.PrematureCompactions, m.UnnecessaryCompactions, m.MissedTriggers,
			m.AdmittedRounds, m.UnusedBudgetTokens, m.UtilizationPercent,
			m.AdaptationLagMean, m.AdaptationLagSamples, m.AdaptationLagUnreached,
			m.MissingObservations, m.InvalidObservations, m.SampleRejections,
			m.AnchorObservations, m.TrainedSamples,
		)
	}

	t.Logf("RANKING")
	ranked := rankCandidates(rankedItems)
	groups := groupRankedByPracticalEquivalence(ranked)
	for i, item := range ranked {
		tie := ""
		if i > 0 && compareRanked(ranked[i-1].metrics, item.metrics) == 0 {
			tie = fmt.Sprintf(" exact_tie_with=%s", ranked[i-1].name)
		}
		t.Logf("strict_rank=%d candidate=%s unsafe=%d under_max=%.1f premature=%d unnecessary=%d unused=%.1f mae=%.1f%s",
			i+1, item.name, item.metrics.UnsafeAdmissions, item.metrics.UnderestimationMax,
			item.metrics.PrematureCompactions, item.metrics.UnnecessaryCompactions,
			item.metrics.UnusedBudgetTokens, item.metrics.MAETokens, tie)
	}
	for i, group := range groups {
		names := make([]string, len(group))
		for j, item := range group {
			names[j] = item.name
		}
		t.Logf("rank_group=%d candidates=%s practical_tie=%t", i+1, strings.Join(names, ","), len(group) > 1)
	}

	t.Logf("WORST FAILURES")
	for _, spec := range candidateSpecs() {
		runs := results.allRuns[spec.name]
		underCentral, ok := findWorstUnderestimation(runs, false)
		if ok {
			t.Logf("candidate=%s worst_central_under scenario=%s seed=%d round=%d bytes=%d actual=%d central=%.1f safe=%d margin=%.1f",
				spec.name, underCentral.Scenario, underCentral.Seed, underCentral.Round,
				underCentral.Bytes, underCentral.ActualTokens, underCentral.CentralTokens,
				underCentral.SafeTokens, underCentral.Margin)
		} else {
			t.Logf("candidate=%s worst_central_under none", spec.name)
		}
		underSafe, ok := findWorstUnderestimation(runs, true)
		if ok {
			t.Logf("candidate=%s worst_safe_under scenario=%s seed=%d round=%d bytes=%d actual=%d central=%.1f safe=%d margin=%.1f",
				spec.name, underSafe.Scenario, underSafe.Seed, underSafe.Round,
				underSafe.Bytes, underSafe.ActualTokens, underSafe.CentralTokens,
				underSafe.SafeTokens, underSafe.Margin)
		} else {
			t.Logf("candidate=%s worst_safe_under none", spec.name)
		}
		unsafe := findUnsafeExamples(runs, 3)
		for _, example := range unsafe {
			t.Logf("candidate=%s unsafe_example scenario=%s seed=%d round=%d bytes=%d actual=%d central=%.1f safe=%d margin=%.1f",
				spec.name, example.Scenario, example.Seed, example.Round, example.Bytes,
				example.ActualTokens, example.CentralTokens, example.SafeTokens, example.Margin)
		}
		if len(unsafe) == 0 {
			t.Logf("candidate=%s unsafe_example none", spec.name)
		}
		if premature, ok := findWorstPremature(runs, thresholds); ok {
			t.Logf("candidate=%s worst_premature scenario=%s seed=%d round=%d bytes=%d actual=%d central=%.1f safe=%d margin=%.1f",
				spec.name, premature.Scenario, premature.Seed, premature.Round, premature.Bytes,
				premature.ActualTokens, premature.CentralTokens, premature.SafeTokens, premature.Margin)
		} else {
			t.Logf("candidate=%s worst_premature none", spec.name)
		}
	}
}

func TestCalibrationSeedsSummary(t *testing.T) {
	results := evaluateSeeds(t, calibrationSeeds)
	thresholds := thresholdsForTest(t)
	t.Logf("calibration seeds=%v", calibrationSeeds)
	for _, spec := range candidateSpecs() {
		m := summarizeRuns(results.allRuns[spec.name], thresholds)
		t.Logf(
			"candidate=%s rounds=%d mae=%.1f mae_pct=%.2f under_p95=%.1f under_max=%.1f safe_under_max=%.1f safe_under_p95=%.1f unsafe=%d premature=%d unnecessary=%d unused=%.1f util_pct=%.2f lag_mean=%.2f lag_n=%d",
			spec.name, m.Rounds, m.MAETokens, m.MAEPercent,
			m.UnderestimationP95, m.UnderestimationMax, m.SafeUnderestimationMax, m.SafeUnderestimationP95,
			m.UnsafeAdmissions, m.PrematureCompactions, m.UnnecessaryCompactions,
			m.UnusedBudgetTokens, m.UtilizationPercent,
			m.AdaptationLagMean, m.AdaptationLagSamples,
		)
	}
}

// A trigger can leave a fitting request unchanged. Count those predictions
// separately from the original below-trigger safety metric.
func TestInputLimitForecasts(t *testing.T) {
	results := evaluateSeeds(t, evaluationSeeds)
	limit := thresholdsForTest(t).InputLimit
	for _, spec := range candidateSpecs() {
		var fits, unsafe, triggeredUnsafe int
		for _, run := range results.allRuns[spec.name] {
			for _, score := range run.Scores {
				if score.SafeTokens > limit {
					continue
				}
				fits++
				if score.ActualTokens > limit {
					unsafe++
					if score.Trigger {
						triggeredUnsafe++
					}
				}
			}
		}
		if fits == 0 {
			t.Fatalf("%s has no predicted fits", spec.name)
		}
		t.Logf("%s predicted fits=%d above input limit=%d including triggered=%d", spec.name, fits, unsafe, triggeredUnsafe)
	}
}
