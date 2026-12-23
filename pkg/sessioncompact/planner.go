package sessioncompact

import (
	"encoding/json"
	"fmt"
	"math"

	"github.com/hornwind/tg-harness/pkg/contextestimator"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// RequestShape describes the stable parts of a working request that do not
// live in the message history. Tools must be the effective request
// declarations, not a display catalog rendered into the messages.
// ReplayReasoning reports whether the provider serializes MessageContent's
// separate ReasoningContent field for this request.
type RequestShape struct {
	Tools           []llms.Tool
	ReplayReasoning bool
}

// Planner evaluates request sizes and selects whole-group history cuts
// against one immutable calibration snapshot and one request shape. It has
// no file, model or generation side effects and may be reused for repeated
// projections with identical state.
type Planner struct {
	limits          Limits
	calibration     contextestimator.State
	schemaBytes     int64
	replayReasoning bool
}

// NewPlanner validates the limits, calibration snapshot and tool
// declarations used for one planning basis.
func NewPlanner(limits Limits, calibration contextestimator.State, shape RequestShape) (*Planner, error) {
	if err := validateLimits(limits); err != nil {
		return nil, fmt.Errorf("invalid compaction limits: %w", err)
	}
	if _, err := contextestimator.NewFromState(calibration); err != nil {
		return nil, fmt.Errorf("invalid calibration snapshot: %w", err)
	}
	schemaBytes, err := measureToolDeclarations(shape.Tools)
	if err != nil {
		return nil, err
	}
	return &Planner{
		limits:          limits,
		calibration:     calibration,
		schemaBytes:     schemaBytes,
		replayReasoning: shape.ReplayReasoning,
	}, nil
}

// Projection is one conservative size estimate for a request built with the
// planner's frozen calibration snapshot. TotalBytes and ProtectedBytes are
// the consistent byte measure used for calibration and forecasting.
type Projection struct {
	removedAnchorBytes int64
	TotalBytes         int64
	ProtectedBytes     int64
	Forecast           contextestimator.Forecast
}

func (p Projection) conservativeTokens() float64 {
	return p.Forecast.CentralTokens + p.Forecast.MarginTokens
}

// Triggered reports whether the projection's conservative estimate reaches
// the effective trigger.
func (p Projection) Triggered(limits Limits) bool {
	return limits.Triggered(p.Forecast.SafeTokens)
}

// Fits reports whether the projection's conservative estimate fits the hard
// input limit.
func (p Projection) Fits(limits Limits) bool {
	return limits.Fits(p.Forecast.SafeTokens)
}

// ProjectionInput identifies the request history, its construction layout,
// and the index where protected unseen working messages start. UnseenStart
// equal to len(History) means no unseen messages are protected.
type ProjectionInput struct {
	removedAnchorBytes int64
	History            []llms.MessageContent
	Layout             Layout
	UnseenStart        int
}

// Project estimates one request without mutating the caller's estimator or
// history.
func (p *Planner) Project(input ProjectionInput) (Projection, error) {
	measured, err := p.measureHistory(input.History, input.Layout, input.UnseenStart)
	if err != nil {
		return Projection{}, err
	}
	return p.projectSizes(measured.totalBytes, measured.protectedBytes, input.removedAnchorBytes)
}

// RegionKind names a construction-owned region eligible for compaction.
type RegionKind string

const (
	RegionInherited RegionKind = "inherited"
	RegionWorking   RegionKind = "working"
)

// SourceRange is an inclusive-start, exclusive-end message range in the
// original history.
type SourceRange struct {
	Start int
	End   int
}

// RegionPlan describes the selected whole-group cut for one changed region.
type RegionPlan struct {
	Region RegionKind
	// RemovedRanges are disjoint original-history ranges removed from this
	// region. Inherited material can produce two ranges when a prior summary
	// and an inherited conversation prefix are both consumed.
	RemovedRanges []SourceRange
	// RetainedRange is the surviving tail of the region's historical
	// conversation in the original history. It may be empty.
	RetainedRange SourceRange
	// RemovedBytes is the byte size of the removed region material,
	// including any previous summary consumed with it.
	RemovedBytes int64
	// RemovedTokens is the central estimated token worth of RemovedBytes,
	// rounded up to an integral token count.
	RemovedTokens int64
	// SummaryBudgetTokens is the trial output goal for the replacement
	// summary: ceil(min(0.10 * RemovedTokens, 0.10 * soft target)), at least
	// one token.
	SummaryBudgetTokens int64
	// ReservedSummaryBytes is the byte reservation corresponding to
	// SummaryBudgetTokens at the frozen central density, rounded up.
	ReservedSummaryBytes int64
	// ReminderBytes is the separately supplied byte size of this region's
	// archive reminder text.
	ReminderBytes int64
	// ReplacementBytes is the complete reserved human summary-message size,
	// including message framing, summary reservation, separator and reminder.
	ReplacementBytes int64
}

// PlanOutcome classifies the planning decision.
type PlanOutcome string

const (
	// PlanBelowTrigger means the conservative input estimate is below the
	// effective trigger and no rewrite is planned.
	PlanBelowTrigger PlanOutcome = "below_trigger"
	// PlanTargetReached means a shortest oldest-first prefix of whole groups
	// reaches the soft target.
	PlanTargetReached PlanOutcome = "target_reached"
	// PlanPartialReduction means target was unreachable but a feasible
	// oldest-first reduction was selected; Blocker names the limiting case.
	PlanPartialReduction PlanOutcome = "partial_reduction"
	// PlanNoEligibleGroups means no eligible whole groups exist to remove.
	PlanNoEligibleGroups PlanOutcome = "no_eligible_groups"
	// PlanNoProgress means eligible groups exist but no prefix produced a
	// strictly smaller estimated request.
	PlanNoProgress PlanOutcome = "no_progress"
)

// PlanBlocker distinguishes why the soft target remained unreachable after
// the selected reduction or why no reduction was possible.
type PlanBlocker string

const (
	BlockerNone                  PlanBlocker = ""
	BlockerOversizedUnseenResult PlanBlocker = "oversized_unseen_result"
	// BlockerOversizedReplacement marks a protected base that fits the soft
	// target while replacement reservations prevent the cut from reaching it.
	BlockerOversizedReplacement        PlanBlocker = "oversized_replacement"
	BlockerIrreducibleProtectedContext PlanBlocker = "irreducible_protected_context"
)

// PlanInput holds the current history and construction metadata for one
// planning decision.
type PlanInput struct {
	History []llms.MessageContent
	Layout  Layout
	// InheritedSummary and WorkingSummary report that the first message of
	// the corresponding eligible segment is a generated summary owned by
	// that region.
	InheritedSummary bool
	WorkingSummary   bool
	// UnseenStart is the history index where protected unseen working
	// messages begin. Equal to len(History) when all working messages have
	// been seen by a successful working-model request.
	UnseenStart int
	// InheritedReminderBytes and WorkingReminderBytes are the separately
	// measured UTF-8 byte sizes of each region's program-generated archive
	// reminder. They are reserved only for changed regions.
	InheritedReminderBytes int64
	WorkingReminderBytes   int64
}

// Plan is the complete pure planning result. Before is the pre-rewrite
// estimate with the frozen calibration; Planned is the estimate after the
// selected cuts using reserved replacement summary space and reminders.
type Plan struct {
	Limits         Limits
	Calibration    contextestimator.State
	Outcome        PlanOutcome
	Blocker        PlanBlocker
	Triggered      bool
	FitsInputLimit bool
	Before         Projection
	Planned        Projection
	Regions        []RegionPlan
}

// CandidateCheck is the re-evaluated result for an actual assembled
// candidate. Shrunk requires both measured bytes and the conservative
// estimated size to decrease strictly; a candidate with Shrunk false must be
// rejected even when it fits a limit.
type CandidateCheck struct {
	Estimate       Projection
	TargetReached  bool
	FitsInputLimit bool
	Shrunk         bool
}

// Recheck evaluates a real assembled candidate with the planner's frozen
// calibration snapshot. The plan must have been produced by this planner.
func (p *Planner) Recheck(plan Plan, candidate ProjectionInput) (CandidateCheck, error) {
	if plan.Limits != p.limits {
		return CandidateCheck{}, fmt.Errorf("candidate plan uses different compaction limits")
	}
	if plan.Calibration != p.calibration {
		return CandidateCheck{}, fmt.Errorf("candidate plan uses different calibration snapshot")
	}
	estimate, err := p.Project(candidate)
	if err != nil {
		return CandidateCheck{}, err
	}
	return CandidateCheck{
		Estimate:       estimate,
		TargetReached:  estimate.Forecast.SafeTokens <= int64(p.limits.TargetTokens),
		FitsInputLimit: p.limits.Fits(estimate.Forecast.SafeTokens),
		Shrunk: estimate.TotalBytes < plan.Before.TotalBytes &&
			estimate.Forecast.SafeTokens < plan.Before.Forecast.SafeTokens,
	}, nil
}

// Plan evaluates the request and selects the shortest oldest-first prefix
// of complete eligible groups that reaches the soft target. Inherited groups
// are considered before working groups, and unseen working messages and
// immutable segments are never removed.
func (p *Planner) Plan(input PlanInput) (Plan, error) {
	if input.InheritedReminderBytes < 0 {
		return Plan{}, fmt.Errorf("inherited reminder bytes must be nonnegative, got %d", input.InheritedReminderBytes)
	}
	if input.WorkingReminderBytes < 0 {
		return Plan{}, fmt.Errorf("working reminder bytes must be nonnegative, got %d", input.WorkingReminderBytes)
	}
	measured, err := p.measureHistory(input.History, input.Layout, input.UnseenStart)
	if err != nil {
		return Plan{}, err
	}
	if err := validateSummaryOwnershipState(measured.resolved, input.InheritedSummary, input.WorkingSummary); err != nil {
		return Plan{}, fmt.Errorf("invalid summary ownership: %w", err)
	}
	before, err := p.projectSizes(measured.totalBytes, measured.protectedBytes, 0)
	if err != nil {
		return Plan{}, err
	}
	triggered := p.limits.Triggered(before.Forecast.SafeTokens)
	fits := p.limits.Fits(before.Forecast.SafeTokens)
	if !triggered {
		return Plan{
			Limits:         p.limits,
			Calibration:    p.calibration,
			Outcome:        PlanBelowTrigger,
			Blocker:        BlockerNone,
			Triggered:      false,
			FitsInputLimit: fits,
			Before:         before,
			Planned:        before,
		}, nil
	}

	inhMaterial, err := p.inheritedMaterial(input, measured)
	if err != nil {
		return Plan{}, err
	}
	workMaterial, err := p.workingMaterial(input, measured)
	if err != nil {
		return Plan{}, err
	}

	inhProgress := regionProgress{
		material:  inhMaterial,
		candidate: regionCandidate{reminderBytes: input.InheritedReminderBytes},
	}
	workProgress := regionProgress{
		material:  workMaterial,
		candidate: regionCandidate{reminderBytes: input.WorkingReminderBytes},
	}

	if len(inhMaterial.eligible) == 0 && len(workMaterial.eligible) == 0 {
		blocker, err := p.noCutBlocker(measured, false)
		if err != nil {
			return Plan{}, err
		}
		return Plan{
			Limits:         p.limits,
			Calibration:    p.calibration,
			Outcome:        PlanNoEligibleGroups,
			Blocker:        blocker,
			Triggered:      true,
			FitsInputLimit: fits,
			Before:         before,
			Planned:        before,
		}, nil
	}

	density := p.calibration.Density
	bestFound := false
	var bestInh, bestWork regionCandidate
	var bestPlanned Projection

	consider := func(progress *regionProgress, group groupSpan) (Projection, bool, error) {
		if err := progress.selectGroup(group, density, p.limits.TargetTokens); err != nil {
			return Projection{}, false, err
		}
		planned, err := p.projectSizesForCandidate(before, measured, inhProgress.candidate, workProgress.candidate)
		if err != nil {
			return Projection{}, false, err
		}
		if planned.Forecast.SafeTokens <= int64(p.limits.TargetTokens) {
			return planned, true, nil
		}
		if planned.TotalBytes < before.TotalBytes && planned.Forecast.SafeTokens < before.Forecast.SafeTokens {
			if !bestFound || planned.Forecast.SafeTokens < bestPlanned.Forecast.SafeTokens {
				bestFound = true
				bestPlanned = planned
				bestInh = inhProgress.candidate
				bestWork = workProgress.candidate
			}
		}
		return planned, false, nil
	}

	for _, group := range inhMaterial.eligible {
		planned, reached, err := consider(&inhProgress, group)
		if err != nil {
			return Plan{}, err
		}
		if reached {
			return p.buildPlan(PlanTargetReached, BlockerNone, before, planned, measured, inhMaterial, workMaterial, inhProgress.candidate, workProgress.candidate)
		}
	}
	for _, group := range workMaterial.eligible {
		planned, reached, err := consider(&workProgress, group)
		if err != nil {
			return Plan{}, err
		}
		if reached {
			return p.buildPlan(PlanTargetReached, BlockerNone, before, planned, measured, inhMaterial, workMaterial, inhProgress.candidate, workProgress.candidate)
		}
	}

	if !bestFound {
		blocker, err := p.noCutBlocker(measured, true)
		if err != nil {
			return Plan{}, err
		}
		return Plan{
			Limits:         p.limits,
			Calibration:    p.calibration,
			Outcome:        PlanNoProgress,
			Blocker:        blocker,
			Triggered:      true,
			FitsInputLimit: fits,
			Before:         before,
			Planned:        before,
		}, nil
	}
	blocker, err := p.partialBlocker(bestPlanned, measured)
	if err != nil {
		return Plan{}, err
	}
	return p.buildPlan(PlanPartialReduction, blocker, before, bestPlanned, measured, inhMaterial, workMaterial, bestInh, bestWork)
}

func (p *Planner) buildPlan(
	outcome PlanOutcome,
	blocker PlanBlocker,
	before Projection,
	planned Projection,
	measured measuredHistory,
	inhMaterial regionMaterial,
	workMaterial regionMaterial,
	inhCandidate regionCandidate,
	workCandidate regionCandidate,
) (Plan, error) {
	regions, err := buildRegionPlans(measured, inhMaterial, workMaterial, inhCandidate, workCandidate)
	if err != nil {
		return Plan{}, err
	}
	return Plan{
		Limits:         p.limits,
		Calibration:    p.calibration,
		Outcome:        outcome,
		Blocker:        blocker,
		Triggered:      true,
		FitsInputLimit: p.limits.Fits(before.Forecast.SafeTokens),
		Before:         before,
		Planned:        planned,
		Regions:        regions,
	}, nil
}

func (p *Planner) noCutBlocker(measured measuredHistory, eligiblePresent bool) (PlanBlocker, error) {
	blocker, err := p.protectedBlocker(measured)
	if err != nil {
		return "", err
	}
	if blocker != BlockerNone {
		return blocker, nil
	}
	if eligiblePresent {
		return BlockerOversizedReplacement, nil
	}
	return BlockerNone, nil
}

func (p *Planner) partialBlocker(planned Projection, measured measuredHistory) (PlanBlocker, error) {
	if planned.Forecast.SafeTokens <= int64(p.limits.TargetTokens) {
		return BlockerNone, nil
	}
	blocker, err := p.protectedBlocker(measured)
	if err != nil {
		return "", err
	}
	if blocker != BlockerNone {
		return blocker, nil
	}
	return BlockerOversizedReplacement, nil
}

func (p *Planner) protectedBlocker(measured measuredHistory) (PlanBlocker, error) {
	target := int64(p.limits.TargetTokens)
	immutableBytes, err := subtractSize(measured.protectedBytes, measured.unseenBytes)
	if err != nil {
		return "", fmt.Errorf("unseen byte accounting is inconsistent: %w", err)
	}
	immutableFits, err := p.sizeFitsTarget(immutableBytes, target)
	if err != nil {
		return "", err
	}
	if !immutableFits {
		return BlockerIrreducibleProtectedContext, nil
	}
	protectedFits, err := p.sizeFitsTarget(measured.protectedBytes, target)
	if err != nil {
		return "", err
	}
	if protectedFits {
		return BlockerNone, nil
	}
	if measured.unseenHasToolResponse {
		return BlockerOversizedUnseenResult, nil
	}
	return BlockerIrreducibleProtectedContext, nil
}

func (p *Planner) sizeFitsTarget(bytes, target int64) (bool, error) {
	if bytes == 0 {
		return true, nil
	}
	projection, err := p.projectSizes(bytes, bytes, 0)
	if err != nil {
		return false, err
	}
	return projection.Forecast.SafeTokens <= target, nil
}

func (p *Planner) inheritedMaterial(input PlanInput, measured measuredHistory) (regionMaterial, error) {
	r := measured.resolved
	priorSpan := r.spanOf(SegmentEligiblePriorSummary)
	priorLen := priorSpan.end - priorSpan.start
	inhSpan := r.spanOf(SegmentEligibleInherited)
	inhLen := inhSpan.end - inhSpan.start

	segments := make([]materialSegment, 0, 2)
	if priorLen > 0 {
		segments = append(segments, materialSegment{historyStart: priorSpan.start, length: priorLen})
	}
	if inhLen > 0 {
		segments = append(segments, materialSegment{historyStart: inhSpan.start, length: inhLen})
	}
	summaryCount := 0
	if input.InheritedSummary {
		summaryCount = priorLen + 1
	}
	material, err := buildRegionMaterial(
		RegionInherited, input.History, measured.messageBytes, segments, summaryCount,
	)
	if err != nil {
		return regionMaterial{}, err
	}
	material.eligible = filterEligibleGroups(material.groups, summaryCount, material.length)
	return material, nil
}

func (p *Planner) workingMaterial(input PlanInput, measured measuredHistory) (regionMaterial, error) {
	r := measured.resolved
	workSpan := r.spanOf(SegmentEligibleWorking)
	workStart := workSpan.start
	workEnd := workSpan.end
	workLen := workEnd - workStart
	summaryCount := 0
	if input.WorkingSummary {
		summaryCount = 1
	}
	unseenRel := workLen
	if input.UnseenStart < len(input.History) {
		unseenRel = input.UnseenStart - workStart
	}
	if unseenRel < summaryCount {
		return regionMaterial{}, fmt.Errorf(
			"unseen boundary at history index %d starts before the working summary ends",
			input.UnseenStart,
		)
	}
	segments := make([]materialSegment, 0, 1)
	if workLen > 0 {
		segments = append(segments, materialSegment{historyStart: workStart, length: workLen})
	}
	material, err := buildRegionMaterial(
		RegionWorking, input.History, measured.messageBytes, segments, summaryCount,
	)
	if err != nil {
		return regionMaterial{}, err
	}
	if input.UnseenStart < len(input.History) && !isGroupStart(material.groups, unseenRel) {
		return regionMaterial{}, fmt.Errorf(
			"unseen boundary at history index %d does not start an interaction group",
			input.UnseenStart,
		)
	}
	material.eligible = filterEligibleGroups(material.groups, summaryCount, unseenRel)
	return material, nil
}

func (p *Planner) projectSizesForCandidate(
	before Projection,
	measured measuredHistory,
	inh regionCandidate,
	work regionCandidate,
) (Projection, error) {
	protectedBytes := measured.protectedBytes
	totalBytes := before.TotalBytes
	var err error
	for _, candidate := range []regionCandidate{inh, work} {
		if candidate.cut == 0 {
			continue
		}
		totalBytes, err = subtractSize(totalBytes, candidate.removedBytes)
		if err != nil {
			return Projection{}, err
		}
		totalBytes, err = addSize(totalBytes, candidate.replacementBytes)
		if err != nil {
			return Projection{}, err
		}
	}
	if totalBytes <= 0 {
		return Projection{}, fmt.Errorf("planned candidate has no measurable content")
	}
	if protectedBytes > totalBytes {
		return Projection{}, fmt.Errorf(
			"planned candidate protected bytes %d exceed total bytes %d",
			protectedBytes, totalBytes,
		)
	}
	return p.projectSizes(totalBytes, protectedBytes, p.removedAnchorBytes(measured, inh.removedBytes, work.removedBytes))
}

// Until a rebuild, the measured history is an append-only prefix. All
// inherited material predates that measurement. Missing observations may
// leave an arbitrarily long unmeasured suffix of the working region.
func (p *Planner) removedAnchorBytes(m measuredHistory, inherited, working int64) int64 {
	if !p.calibration.HasAnchor {
		return 0
	}
	anchoredWorking := max(0, p.calibration.AnchorBytes-m.workingStartBytes)
	return inherited + min(working, anchoredWorking)
}

func (p *Planner) projectSizes(totalBytes, protectedBytes, removedAnchorBytes int64) (Projection, error) {
	estimator, err := contextestimator.NewFromState(p.calibration)
	if err != nil {
		return Projection{}, fmt.Errorf("create projection estimator: %w", err)
	}
	forecast, err := estimator.Forecast(contextestimator.RequestSize{
		RemovedAnchorBytes: removedAnchorBytes,
		TotalBytes:         totalBytes,
		ProtectedBytes:     protectedBytes,
	})
	if err != nil {
		return Projection{}, fmt.Errorf("forecast request size: %w", err)
	}
	return Projection{
		removedAnchorBytes: removedAnchorBytes,
		TotalBytes:         totalBytes,
		ProtectedBytes:     protectedBytes,
		Forecast:           forecast,
	}, nil
}

func validateSummaryOwnershipState(r resolvedLayout, inheritedSummary, workingSummary bool) error {
	if inheritedSummary {
		span := r.spanOf(SegmentEligibleInherited)
		if !r.has(SegmentEligibleInherited) || span.end-span.start == 0 {
			return fmt.Errorf("inherited summary ownership requires a non-empty inherited segment")
		}
		priorSpan := r.spanOf(SegmentEligiblePriorSummary)
		if r.has(SegmentEligiblePriorSummary) && priorSpan.end-priorSpan.start > 0 {
			return fmt.Errorf("prior summary and inherited summary cannot both remain live")
		}
	}
	if workingSummary && r.spanOf(SegmentEligibleWorking).end-r.spanOf(SegmentEligibleWorking).start == 0 {
		return fmt.Errorf("working summary ownership requires a non-empty working segment")
	}
	return nil
}

type materialSegment struct {
	historyStart int
	length       int
}

type groupSpan struct {
	start int
	end   int
}

type regionMaterial struct {
	kind     RegionKind
	segments []materialSegment
	prefix   []int64
	groups   []groupSpan
	eligible []groupSpan
	length   int
}

func buildRegionMaterial(
	kind RegionKind,
	history []llms.MessageContent,
	messageBytes []int64,
	segments []materialSegment,
	summaryCount int,
) (regionMaterial, error) {
	material := regionMaterial{kind: kind, segments: segments}
	messages := make([]llms.MessageContent, 0)
	materialBytes := make([]int64, 0)
	for _, segment := range segments {
		if segment.historyStart < 0 || segment.length < 0 ||
			segment.historyStart+segment.length > len(history) {
			return regionMaterial{}, fmt.Errorf(
				"%s material segment [%d,%d) is outside history length %d",
				kind, segment.historyStart, segment.historyStart+segment.length, len(history),
			)
		}
		messages = append(messages, history[segment.historyStart:segment.historyStart+segment.length]...)
		materialBytes = append(materialBytes, messageBytes[segment.historyStart:segment.historyStart+segment.length]...)
	}
	material.length = len(messages)
	if summaryCount < 0 || summaryCount > material.length {
		return regionMaterial{}, fmt.Errorf(
			"%s summary count %d exceeds material length %d",
			kind, summaryCount, material.length,
		)
	}
	material.prefix = make([]int64, material.length+1)
	for i, size := range materialBytes {
		total, err := addSize(material.prefix[i], size)
		if err != nil {
			return regionMaterial{}, err
		}
		material.prefix[i+1] = total
	}
	if material.length == 0 {
		return material, nil
	}
	units, err := validateInteractionGroups(string(kind), messages)
	if err != nil {
		return regionMaterial{}, err
	}
	start := 0
	for _, unit := range units {
		material.groups = append(material.groups, groupSpan{
			start: start,
			end:   unit.end,
		})
		start = unit.end
	}
	return material, nil
}

func validateInteractionGroups(label string, messages []llms.MessageContent) ([]messageGroup, error) {
	if len(messages) == 0 {
		return nil, nil
	}
	units, err := groupMessageUnits(messages)
	if err != nil {
		return nil, fmt.Errorf("%s region interaction groups are malformed: %w", label, err)
	}
	return units, nil
}

func filterEligibleGroups(groups []groupSpan, summaryCount, limit int) []groupSpan {
	eligible := make([]groupSpan, 0, len(groups))
	for _, group := range groups {
		if group.end <= summaryCount || group.end > limit {
			continue
		}
		eligible = append(eligible, group)
	}
	return eligible
}

func isGroupStart(groups []groupSpan, relative int) bool {
	if relative == 0 {
		return true
	}
	for _, group := range groups {
		if group.start == relative {
			return true
		}
	}
	return false
}

func (m regionMaterial) removedRanges(cut int) ([]SourceRange, error) {
	if cut < 0 || cut > m.length {
		return nil, fmt.Errorf("%s cut %d is outside material length %d", m.kind, cut, m.length)
	}
	remaining := cut
	ranges := make([]SourceRange, 0, len(m.segments))
	for _, segment := range m.segments {
		if remaining <= 0 {
			break
		}
		take := segment.length
		if take > remaining {
			take = remaining
		}
		if take > 0 {
			ranges = append(ranges, SourceRange{
				Start: segment.historyStart,
				End:   segment.historyStart + take,
			})
			remaining -= take
		}
	}
	if remaining != 0 {
		return nil, fmt.Errorf("%s removed prefix exceeds material segments", m.kind)
	}
	return ranges, nil
}

type regionCandidate struct {
	cut                  int
	removedBytes         int64
	removedTokens        int64
	summaryBudgetTokens  int64
	reservedSummaryBytes int64
	replacementBytes     int64
	reminderBytes        int64
}

type regionProgress struct {
	material  regionMaterial
	candidate regionCandidate
}

func (p *regionProgress) selectGroup(group groupSpan, density float64, softTarget int) error {
	if group.end <= p.candidate.cut || group.end > p.material.length {
		return fmt.Errorf("selected group end %d is out of order for material length %d", group.end, p.material.length)
	}
	removedBytes := p.material.prefix[group.end]
	removedTokens, budget, reserved, replacement, err := planReplacement(
		removedBytes, p.candidate.reminderBytes, density, softTarget,
	)
	if err != nil {
		return err
	}
	p.candidate = regionCandidate{
		cut:                  group.end,
		removedBytes:         removedBytes,
		removedTokens:        removedTokens,
		summaryBudgetTokens:  budget,
		reservedSummaryBytes: reserved,
		replacementBytes:     replacement,
		reminderBytes:        p.candidate.reminderBytes,
	}
	return nil
}

func planReplacement(
	removedBytes int64,
	reminderBytes int64,
	density float64,
	softTarget int,
) (int64, int64, int64, int64, error) {
	if removedBytes <= 0 {
		return 0, 0, 0, 0, fmt.Errorf("removed region bytes must be positive, got %d", removedBytes)
	}
	if reminderBytes < 0 {
		return 0, 0, 0, 0, fmt.Errorf("reminder bytes must be nonnegative, got %d", reminderBytes)
	}
	removedTokens, err := tokensForBytesCeil(removedBytes, density)
	if err != nil {
		return 0, 0, 0, 0, err
	}
	minTokens := removedTokens
	if target := int64(softTarget); target < minTokens {
		minTokens = target
	}
	budget := minTokens / 10
	if minTokens%10 != 0 {
		budget++
	}
	if budget < 1 {
		budget = 1
	}
	reservedSummaryBytes, err := bytesForTokensCeil(budget, density)
	if err != nil {
		return 0, 0, 0, 0, err
	}
	replacementBytes, err := replacementMessageBytes(reservedSummaryBytes, reminderBytes)
	if err != nil {
		return 0, 0, 0, 0, err
	}
	return removedTokens, budget, reservedSummaryBytes, replacementBytes, nil
}

func tokensForBytesCeil(bytes int64, density float64) (int64, error) {
	if bytes < 0 {
		return 0, fmt.Errorf("bytes must be nonnegative, got %d", bytes)
	}
	if bytes == 0 {
		return 0, nil
	}
	if !isFiniteFloat(density) || density <= 0 {
		return 0, fmt.Errorf("density must be positive and finite, got %v", density)
	}
	value := math.Ceil(float64(bytes) * density)
	if math.IsNaN(value) || math.IsInf(value, 0) || value < 1 || value >= float64(1<<63) {
		return 0, fmt.Errorf("estimated tokens are out of range: %v", value)
	}
	return int64(value), nil
}

func bytesForTokensCeil(tokens int64, density float64) (int64, error) {
	if tokens < 0 {
		return 0, fmt.Errorf("tokens must be nonnegative, got %d", tokens)
	}
	if tokens == 0 {
		return 0, nil
	}
	if !isFiniteFloat(density) || density <= 0 {
		return 0, fmt.Errorf("density must be positive and finite, got %v", density)
	}
	value := math.Ceil(float64(tokens) / density)
	if math.IsNaN(value) || math.IsInf(value, 0) || value < 1 || value >= float64(1<<63) {
		return 0, fmt.Errorf("reserved bytes are out of range: %v", value)
	}
	bytes := int64(value)
	if bytes < 1 {
		bytes = 1
	}
	return bytes, nil
}

func replacementMessageBytes(summaryBytes, reminderBytes int64) (int64, error) {
	if summaryBytes < 0 || reminderBytes < 0 {
		return 0, fmt.Errorf("replacement byte components must be nonnegative")
	}
	textBytes, err := addSize(summaryBytes, reminderBytes)
	if err != nil {
		return 0, err
	}
	if summaryBytes > 0 && reminderBytes > 0 {
		textBytes, err = addSize(textBytes, int64(len(summaryReminderSeparator)))
		if err != nil {
			return 0, err
		}
	}
	return addSize(humanTextMessageOverhead(), textBytes)
}

func buildRegionPlans(
	measured measuredHistory,
	inhMaterial regionMaterial,
	workMaterial regionMaterial,
	inhCandidate regionCandidate,
	workCandidate regionCandidate,
) ([]RegionPlan, error) {
	plans := make([]RegionPlan, 0, 2)
	if inhCandidate.cut > 0 {
		ranges, err := inhMaterial.removedRanges(inhCandidate.cut)
		if err != nil {
			return nil, err
		}
		r := measured.resolved
		priorSpan := r.spanOf(SegmentEligiblePriorSummary)
		priorLen := priorSpan.end - priorSpan.start
		inhSpan := r.spanOf(SegmentEligibleInherited)
		consumed := inhCandidate.cut - priorLen
		plans = append(plans, regionPlanFromCandidate(
			RegionInherited, ranges,
			SourceRange{Start: inhSpan.start + consumed, End: inhSpan.end},
			inhCandidate,
		))
	}
	if workCandidate.cut > 0 {
		ranges, err := workMaterial.removedRanges(workCandidate.cut)
		if err != nil {
			return nil, err
		}
		workSpan := measured.resolved.spanOf(SegmentEligibleWorking)
		plans = append(plans, regionPlanFromCandidate(
			RegionWorking, ranges,
			SourceRange{Start: workSpan.start + workCandidate.cut, End: workSpan.end},
			workCandidate,
		))
	}
	return plans, nil
}

func regionPlanFromCandidate(kind RegionKind, removed []SourceRange, retained SourceRange, candidate regionCandidate) RegionPlan {
	return RegionPlan{
		Region:               kind,
		RemovedRanges:        removed,
		RetainedRange:        retained,
		RemovedBytes:         candidate.removedBytes,
		RemovedTokens:        candidate.removedTokens,
		SummaryBudgetTokens:  candidate.summaryBudgetTokens,
		ReservedSummaryBytes: candidate.reservedSummaryBytes,
		ReminderBytes:        candidate.reminderBytes,
		ReplacementBytes:     candidate.replacementBytes,
	}
}

type measuredHistory struct {
	workingStartBytes     int64
	resolved              resolvedLayout
	messageBytes          []int64
	totalBytes            int64
	protectedBytes        int64
	unseenBytes           int64
	unseenHasToolResponse bool
}

func (p *Planner) measureHistory(history []llms.MessageContent, layout Layout, unseenStart int) (measuredHistory, error) {
	if len(history) == 0 {
		return measuredHistory{}, fmt.Errorf("history is empty")
	}
	resolved, err := resolveLayout(layout, len(history))
	if err != nil {
		return measuredHistory{}, fmt.Errorf("invalid construction layout: %w", err)
	}
	workSpan := resolved.spanOf(SegmentEligibleWorking)
	workStart := workSpan.start
	workEnd := workSpan.end
	if unseenStart < workStart || unseenStart > len(history) {
		return measuredHistory{}, fmt.Errorf(
			"unseen boundary %d is outside working history [%d,%d)",
			unseenStart, workStart, workEnd,
		)
	}
	priorSpan := resolved.spanOf(SegmentEligiblePriorSummary)
	if _, err := validateInteractionGroups("prior summary", history[priorSpan.start:priorSpan.end]); err != nil {
		return measuredHistory{}, err
	}
	inheritedSpan := resolved.spanOf(SegmentEligibleInherited)
	if _, err := validateInteractionGroups("inherited", history[inheritedSpan.start:inheritedSpan.end]); err != nil {
		return measuredHistory{}, err
	}
	workMessages := history[workStart:workEnd]
	if len(workMessages) > 0 {
		groups, err := validateInteractionGroups("working", workMessages)
		if err != nil {
			return measuredHistory{}, err
		}
		if unseenStart < len(history) {
			relative := unseenStart - workStart
			if !isGroupStartFromUnits(groups, relative) {
				return measuredHistory{}, fmt.Errorf(
					"unseen boundary at history index %d does not start an interaction group",
					unseenStart,
				)
			}
		}
	}

	messageBytes := make([]int64, len(history))
	prefix := make([]int64, len(history)+1)
	for i, message := range history {
		size := measureMessage(message, p.replayReasoning)
		if size < 0 {
			return measuredHistory{}, fmt.Errorf("message %d has a negative measured size", i)
		}
		messageBytes[i] = size
		total, err := addSize(prefix[i], size)
		if err != nil {
			return measuredHistory{}, err
		}
		prefix[i+1] = total
	}
	totalBytes, err := addSize(p.schemaBytes, prefix[len(history)])
	if err != nil {
		return measuredHistory{}, err
	}
	if totalBytes <= 0 {
		return measuredHistory{}, fmt.Errorf("request has no measurable content")
	}

	var protectedMessageBytes int64
	for _, kind := range []SegmentKind{
		SegmentProtectedStatic,
		SegmentProtectedPinnedMemory,
		SegmentProtectedExamples,
		SegmentProtectedTask,
	} {
		if !resolved.has(kind) {
			continue
		}
		span := resolved.spanOf(kind)
		segmentBytes := prefix[span.end] - prefix[span.start]
		protectedMessageBytes, err = addSize(protectedMessageBytes, segmentBytes)
		if err != nil {
			return measuredHistory{}, err
		}
	}
	unseenBytes := int64(0)
	if unseenStart < workEnd {
		unseenBytes = prefix[workEnd] - prefix[unseenStart]
	}
	protectedBytes, err := addSize(p.schemaBytes, protectedMessageBytes)
	if err != nil {
		return measuredHistory{}, err
	}
	protectedBytes, err = addSize(protectedBytes, unseenBytes)
	if err != nil {
		return measuredHistory{}, err
	}
	if protectedBytes > totalBytes {
		return measuredHistory{}, fmt.Errorf(
			"protected bytes %d exceed total bytes %d",
			protectedBytes, totalBytes,
		)
	}
	return measuredHistory{
		workingStartBytes:     p.schemaBytes + prefix[workStart],
		resolved:              resolved,
		messageBytes:          messageBytes,
		totalBytes:            totalBytes,
		protectedBytes:        protectedBytes,
		unseenBytes:           unseenBytes,
		unseenHasToolResponse: containsToolResponse(history[unseenStart:workEnd]),
	}, nil
}

func isGroupStartFromUnits(groups []messageGroup, relative int) bool {
	if relative == 0 {
		return true
	}
	start := 0
	for _, group := range groups {
		if start == relative {
			return true
		}
		start = group.end
	}
	return false
}

func containsToolResponse(messages []llms.MessageContent) bool {
	for _, message := range messages {
		for _, part := range message.Parts {
			if partHasToolResponse(part) {
				return true
			}
		}
	}
	return false
}

func partHasToolResponse(part llms.ContentPart) bool {
	if part == nil {
		return false
	}
	if cached, ok := part.(llms.CachedContent); ok {
		return partHasToolResponse(cached.ContentPart)
	}
	_, ok := part.(llms.ToolCallResponse)
	return ok
}

func measureToolDeclarations(tools []llms.Tool) (int64, error) {
	if len(tools) == 0 {
		return 0, nil
	}
	data, err := json.Marshal(tools)
	if err != nil {
		return 0, fmt.Errorf("measure tool declarations: %w", err)
	}
	return int64(len(data)), nil
}

const (
	messageRoleLabel         = "\nmessage:role="
	messageEndLabel          = "\nend-message\n"
	textPartLabel            = "\ntext:"
	imageURLLabel            = "\nimage-url:"
	imageDetailLabel         = "\nimage-detail:"
	binaryMIMELabel          = "\nbinary-mime:"
	binaryDataLabel          = "\nbinary-data:"
	toolCallLabel            = "\ntool-call:id="
	toolCallTypeLabel        = "\ntool-call-type="
	toolCallFunctionLabel    = "\ntool-call-function="
	toolCallArgsLabel        = "\ntool-call-arguments="
	toolCallNilFunction      = "\ntool-call-function=nil"
	toolResponseLabel        = "\ntool-response:id="
	toolResponseNameLabel    = "\ntool-response-name="
	toolResponseContentLabel = "\ntool-response-content="
	thinkingLabel            = "\nthinking:"
	thinkingSignatureLabel   = "\nthinking-signature="
	redactedThinkingLabel    = "\nredacted-thinking:"
	reasoningLabel           = "\nreasoning:"
	unknownPartLabel         = "\npart:"
	cachedContentLabel       = "\ncached-content:"
	cacheControlLabel        = "\ncache-control:"
	nilPartLabel             = "\nnil-part"
	summaryReminderSeparator = "\n\n"
)

func measureMessage(message llms.MessageContent, replayReasoning bool) int64 {
	size := int64(len(messageRoleLabel)) + int64(len(message.Role))
	for _, part := range message.Parts {
		size += measurePart(part)
	}
	if replayReasoning && message.ReasoningContent != "" {
		size += int64(len(reasoningLabel)) + int64(len(message.ReasoningContent))
	}
	return size + int64(len(messageEndLabel))
}

func measurePart(part llms.ContentPart) int64 {
	if part == nil {
		return int64(len(nilPartLabel))
	}
	switch value := part.(type) {
	case llms.TextContent:
		return int64(len(textPartLabel)) + int64(len(value.Text))
	case llms.ImageURLContent:
		return int64(len(imageURLLabel)) + int64(len(value.URL)) +
			int64(len(imageDetailLabel)) + int64(len(value.Detail))
	case llms.BinaryContent:
		return int64(len(binaryMIMELabel)) + int64(len(value.MIMEType)) +
			int64(len(binaryDataLabel)) + int64(len(value.Data))
	case llms.ToolCall:
		size := int64(len(toolCallLabel)) + int64(len(value.ID)) +
			int64(len(toolCallTypeLabel)) + int64(len(value.Type))
		if value.FunctionCall == nil {
			return size + int64(len(toolCallNilFunction))
		}
		return size +
			int64(len(toolCallFunctionLabel)) + int64(len(value.FunctionCall.Name)) +
			int64(len(toolCallArgsLabel)) + int64(len(value.FunctionCall.Arguments))
	case llms.ToolCallResponse:
		return int64(len(toolResponseLabel)) + int64(len(value.ToolCallID)) +
			int64(len(toolResponseNameLabel)) + int64(len(value.Name)) +
			int64(len(toolResponseContentLabel)) + int64(len(value.Content))
	case llms.ThinkingContent:
		return int64(len(thinkingLabel)) + int64(len(value.Thinking)) +
			int64(len(thinkingSignatureLabel)) + int64(len(value.Signature))
	case llms.RedactedThinkingContent:
		return int64(len(redactedThinkingLabel)) + int64(len(value.Data))
	case llms.CachedContent:
		size := int64(len(cachedContentLabel)) + measurePart(value.ContentPart)
		if value.CacheControl != nil {
			size += int64(len(cacheControlLabel)) + int64(len(value.CacheControl.Type))
		}
		return size
	default:
		return int64(len(unknownPartLabel)) + int64(len(fmt.Sprintf("%T", part)))
	}
}

func humanTextMessageOverhead() int64 {
	return measureMessage(llms.MessageContent{
		Role:  llms.ChatMessageTypeHuman,
		Parts: []llms.ContentPart{llms.TextContent{}},
	}, false)
}

func addSize(a, b int64) (int64, error) {
	if a < 0 || b < 0 {
		return 0, fmt.Errorf("cannot add negative size components %d and %d", a, b)
	}
	if a > math.MaxInt64-b {
		return 0, fmt.Errorf("request size overflows int64")
	}
	return a + b, nil
}

func subtractSize(a, b int64) (int64, error) {
	if b < 0 || b > a {
		return 0, fmt.Errorf("cannot subtract size %d from %d", b, a)
	}
	return a - b, nil
}
