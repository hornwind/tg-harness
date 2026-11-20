package prompts

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/internal/graphmemory/codec"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Response parsers for the built-in prompts. Every parser receives the
// fence-stripped response text, validates the typed shape per item, and
// logs malformed items through the injected logger instead of failing
// the batch: a warn names the skipped item and parsing continues. Only
// a response that is not a JSON object at all is a hard error; the
// caller decides whether to retry. Parsers never mutate their inputs;
// results are new values.

const (
	opParseNodes      = "prompts-parse-nodes"
	opParseEdges      = "prompts-parse-edges"
	opParseCombined   = "prompts-parse-combined"
	opParseDedupe     = "prompts-parse-dedupe"
	opParseTimestamps = "prompts-parse-timestamps"
	opParseSummaries  = "prompts-parse-summaries"
	opParseAttributes = "prompts-parse-attributes"
)

// echoMinDescriptionRunes bounds the substring arm of parser-level
// description-echo classification, matching the wire guard's threshold so
// both layers draw the same line.
const echoMinDescriptionRunes = 24

// echoDropLogMsg is the fixed audit message for one dropped echo item.
const echoDropLogMsg = "dropping response item that reproduces schema description text"

// echoField is one parsed string field offered to echo classification.
type echoField struct {
	field string
	value string
}

// descriptionTexts collects every non-empty description a response schema
// carries: the schema-level text, top-level property descriptions, and
// each definition's own and property descriptions.
func descriptionTexts(schema *llm.Schema) []string {
	texts := make([]string, 0, len(schema.Properties)+len(schema.Defs))
	appendDescription := func(description string) {
		if description != "" {
			texts = append(texts, description)
		}
	}
	appendDescription(schema.Description)
	for _, property := range schema.Properties {
		appendDescription(property.Description)
	}
	for _, def := range schema.Defs {
		appendDescription(def.Description)
		for _, property := range def.Properties {
			appendDescription(property.Description)
		}
	}
	return texts
}

// containsDescription reports whether value equals a collected
// description or contains a sufficiently long one as a substring. The
// length threshold keeps short generic descriptions from matching
// legitimate values.
func containsDescription(descriptions []string, value string) bool {
	if value == "" {
		return false
	}
	for _, description := range descriptions {
		if value == description {
			return true
		}
		if utf8.RuneCountInString(description) >= echoMinDescriptionRunes && strings.Contains(value, description) {
			return true
		}
	}
	return false
}

// firstEchoField returns the declaration-order field whose value
// reproduces a schema description.
func firstEchoField(descriptions []string, fields []echoField) (string, bool) {
	for _, field := range fields {
		if containsDescription(descriptions, field.value) {
			return field.field, true
		}
	}
	return "", false
}

// logEchoItem records one dropped description-echo item. The record
// carries identities and counts only: operation, item index, field name,
// and the running echo count. It never carries the echoed text or an
// entity name.
func logEchoItem(log *logging.Logger, op string, index int, field string, count int) {
	log.WithString("op", op).
		WithInt("index", index).
		WithString("field", field).
		WithInt("echo_count", count).
		Warn(echoDropLogMsg)
}

// ExtractedNode is one validated entity of a node extraction response.
type ExtractedNode struct {
	Name           string
	EntityTypeID   int64
	EpisodeIndices []int
}

// ExtractedNodes is the parsed node extraction response.
type ExtractedNodes struct {
	Nodes []ExtractedNode
	// Skipped counts items dropped for malformed shape; the details go
	// to the injected logger, not the return value.
	Skipped int
}

// ParseExtractNodes validates a node extraction response. Episode
// indices default to [0] when absent, mirroring the pinned response
// model. Entity type ids are carried through unvalidated; range checks
// belong to the caller that supplied the entity types.
func ParseExtractNodes(raw string, log *logging.Logger) (ExtractedNodes, error) {
	list, err := responseList(raw, "extracted_entities", opParseNodes)
	if err != nil {
		return ExtractedNodes{}, err
	}
	out := ExtractedNodes{Nodes: make([]ExtractedNode, 0, len(list))}
	descriptions := descriptionTexts(ExtractedEntitiesSchema())
	echoes := 0
	for i, item := range list {
		obj, ok := item.(map[string]any)
		if !ok {
			skipItem(log, opParseNodes, i, "", "the item is not a JSON object")
			out.Skipped++
			continue
		}
		name, ok := requiredString(obj, "name")
		if !ok {
			skipItem(log, opParseNodes, i, name, "the required field %q is missing or not a string; it must be the entity name", "name")
			out.Skipped++
			continue
		}
		typeID, ok := requiredInt(obj, "entity_type_id")
		if !ok {
			skipItem(log, opParseNodes, i, name, "the required field %q is missing or not an integer; it must be one of the provided entity type ids", "entity_type_id")
			out.Skipped++
			continue
		}
		indices, ok := intList(obj, "episode_indices")
		if !ok {
			skipItem(log, opParseNodes, i, name, "the field %q is not a list of integers; it must list the 0-based episode numbers the entity came from", "episode_indices")
			out.Skipped++
			continue
		}
		if len(indices) == 0 {
			indices = []int{0}
		}
		if field, ok := firstEchoField(descriptions, []echoField{{field: "name", value: name}}); ok {
			echoes++
			logEchoItem(log, opParseNodes, i, field, echoes)
			out.Skipped++
			continue
		}
		out.Nodes = append(out.Nodes, ExtractedNode{Name: name, EntityTypeID: typeID, EpisodeIndices: indices})
	}
	return out, nil
}

// ExtractedEdge is one validated fact of an edge extraction response.
// Timestamps stay verbatim strings; temporal parsing belongs to the
// caller's temporal utils.
type ExtractedEdge struct {
	SourceEntityName string
	TargetEntityName string
	RelationType     string
	Fact             string
	ValidAt          string
	InvalidAt        string
	EpisodeIndices   []int
}

// ExtractedEdges is the parsed edge extraction response.
type ExtractedEdges struct {
	Edges   []ExtractedEdge
	Skipped int
}

// ParseExtractEdges validates an edge extraction response. Endpoint
// names are carried through unvalidated against the entity list; name
// resolution belongs to the caller that supplied the entities.
func ParseExtractEdges(raw string, log *logging.Logger) (ExtractedEdges, error) {
	list, err := responseList(raw, "edges", opParseEdges)
	if err != nil {
		return ExtractedEdges{}, err
	}
	out := ExtractedEdges{Edges: make([]ExtractedEdge, 0, len(list))}
	descriptions := descriptionTexts(ExtractedEdgesSchema())
	echoes := 0
	for i, item := range list {
		edge, ok := parseEdgeItem(item, i, opParseEdges, descriptions, log, &out.Skipped, &echoes)
		if ok {
			out.Edges = append(out.Edges, edge)
		}
	}
	return out, nil
}

// parseEdgeItem validates one fact object shared by the edge and
// combined extraction shapes. It reports false after logging and
// counting a skip.
func parseEdgeItem(item any, index int, op string, descriptions []string, log *logging.Logger, skipped *int, echoes *int) (ExtractedEdge, bool) {
	obj, ok := item.(map[string]any)
	if !ok {
		skipItem(log, op, index, "", "the item is not a JSON object")
		*skipped++
		return ExtractedEdge{}, false
	}
	var e ExtractedEdge
	for _, field := range [...]struct {
		name   string
		target *string
	}{
		{"source_entity_name", &e.SourceEntityName},
		{"target_entity_name", &e.TargetEntityName},
		{"relation_type", &e.RelationType},
		{"fact", &e.Fact},
	} {
		value, ok := requiredString(obj, field.name)
		if !ok {
			skipItem(log, op, index, e.SourceEntityName,
				"the required field %q is missing or not a string; the fact cannot be used without it", field.name)
			*skipped++
			return ExtractedEdge{}, false
		}
		*field.target = value
	}
	e.ValidAt = optionalString(obj, "valid_at")
	e.InvalidAt = optionalString(obj, "invalid_at")
	indices, ok := intList(obj, "episode_indices")
	if !ok {
		skipItem(log, op, index, e.SourceEntityName,
			"the field %q is not a list of integers; it must list the 0-based episode numbers the fact came from", "episode_indices")
		*skipped++
		return ExtractedEdge{}, false
	}
	if len(indices) == 0 {
		indices = []int{0}
	}
	e.EpisodeIndices = indices
	if field, ok := firstEchoField(descriptions, []echoField{
		{field: "source_entity_name", value: e.SourceEntityName},
		{field: "target_entity_name", value: e.TargetEntityName},
		{field: "relation_type", value: e.RelationType},
		{field: "fact", value: e.Fact},
		{field: "valid_at", value: e.ValidAt},
		{field: "invalid_at", value: e.InvalidAt},
	}); ok {
		*echoes++
		logEchoItem(log, op, index, field, *echoes)
		*skipped++
		return ExtractedEdge{}, false
	}
	return e, true
}

// CombinedExtraction is the parsed combined node and edge extraction
// response.
type CombinedExtraction struct {
	Nodes   []ExtractedNode
	Edges   []ExtractedEdge
	Skipped int
}

// ParseCombined validates a combined node and edge extraction
// response. Both top-level lists are required; a missing or wrongly
// typed list is a validation error, mirroring the pinned response
// model.
func ParseCombined(raw string, log *logging.Logger) (CombinedExtraction, error) {
	top, err := responseObject(raw, opParseCombined)
	if err != nil {
		return CombinedExtraction{}, err
	}
	out := CombinedExtraction{}
	descriptions := descriptionTexts(CombinedExtractionSchema())
	echoes := 0
	entityList, err := requiredList(top, "extracted_entities", opParseCombined)
	if err != nil {
		return CombinedExtraction{}, err
	}
	out.Nodes = make([]ExtractedNode, 0, len(entityList))
	for i, item := range entityList {
		obj, ok := item.(map[string]any)
		if !ok {
			skipItem(log, opParseCombined, i, "", "the item is not a JSON object")
			out.Skipped++
			continue
		}
		name, ok := requiredString(obj, "name")
		if !ok {
			skipItem(log, opParseCombined, i, name, "the required field %q is missing or not a string; it must be the entity name", "name")
			out.Skipped++
			continue
		}
		typeID, ok := requiredInt(obj, "entity_type_id")
		if !ok {
			skipItem(log, opParseCombined, i, name, "the required field %q is missing or not an integer; it must be one of the provided entity type ids", "entity_type_id")
			out.Skipped++
			continue
		}
		if field, ok := firstEchoField(descriptions, []echoField{{field: "name", value: name}}); ok {
			echoes++
			logEchoItem(log, opParseCombined, i, field, echoes)
			out.Skipped++
			continue
		}
		out.Nodes = append(out.Nodes, ExtractedNode{Name: name, EntityTypeID: typeID})
	}
	edgeList, err := requiredList(top, "edges", opParseCombined)
	if err != nil {
		return CombinedExtraction{}, err
	}
	out.Edges = make([]ExtractedEdge, 0, len(edgeList))
	for i, item := range edgeList {
		edge, ok := parseEdgeItem(item, i, opParseCombined, descriptions, log, &out.Skipped, &echoes)
		if ok {
			out.Edges = append(out.Edges, edge)
		}
	}
	return out, nil
}

// NodeResolution is one validated entity resolution of a node dedupe
// response.
type NodeResolution struct {
	ID                   int64
	Name                 string
	DuplicateCandidateID int64
}

// NodeResolutions is the parsed batch node dedupe response.
type NodeResolutions struct {
	Resolutions []NodeResolution
	Skipped     int
}

// ParseDedupeNodes validates a batch node dedupe response. Candidate
// ids are carried through unvalidated; range checks against the
// existing entity list belong to the caller.
func ParseDedupeNodes(raw string, log *logging.Logger) (NodeResolutions, error) {
	list, err := responseList(raw, "entity_resolutions", opParseDedupe)
	if err != nil {
		return NodeResolutions{}, err
	}
	out := NodeResolutions{Resolutions: make([]NodeResolution, 0, len(list))}
	for i, item := range list {
		res, ok := parseResolutionItem(item, i, log, &out.Skipped)
		if ok {
			out.Resolutions = append(out.Resolutions, res)
		}
	}
	return out, nil
}

// ParseDedupeNode validates a single-node dedupe response carrying one
// resolution object at the top level.
func ParseDedupeNode(raw string, log *logging.Logger) (NodeResolution, error) {
	top, err := responseObject(raw, opParseDedupe)
	if err != nil {
		return NodeResolution{}, err
	}
	skipped := 0
	res, ok := parseResolutionItem(top, 0, log, &skipped)
	if !ok {
		return NodeResolution{}, grapherr.NewValidationError(opParseDedupe,
			"the node dedupe response is not a usable resolution object; it must carry the integer id, the string name and the integer duplicate_candidate_id of the entity. Request the dedupe call again")
	}
	return res, nil
}

// parseResolutionItem validates one resolution object shared by the two
// node dedupe parsers.
func parseResolutionItem(item any, index int, log *logging.Logger, skipped *int) (NodeResolution, bool) {
	obj, ok := item.(map[string]any)
	if !ok {
		skipItem(log, opParseDedupe, index, "", "the item is not a JSON object")
		*skipped++
		return NodeResolution{}, false
	}
	var res NodeResolution
	id, ok := requiredInt(obj, "id")
	if !ok {
		skipItem(log, opParseDedupe, index, "", "the required field %q is missing or not an integer; it must be the entity id from the ENTITIES list", "id")
		*skipped++
		return NodeResolution{}, false
	}
	res.ID = id
	name, ok := requiredString(obj, "name")
	if !ok {
		skipItem(log, opParseDedupe, index, "", "the required field %q is missing or not a string; it must be the best full name of the entity", "name")
		*skipped++
		return NodeResolution{}, false
	}
	res.Name = name
	candidate, ok := requiredInt(obj, "duplicate_candidate_id")
	if !ok {
		skipItem(log, opParseDedupe, index, name, "the required field %q is missing or not an integer; it must be the matching candidate id or -1 when there is no duplicate", "duplicate_candidate_id")
		*skipped++
		return NodeResolution{}, false
	}
	res.DuplicateCandidateID = candidate
	return res, true
}

// EdgeDuplicate is the parsed edge dedupe response: idx lists over the
// continuous existing-plus-invalidation fact space.
type EdgeDuplicate struct {
	DuplicateFacts    []int64
	ContradictedFacts []int64
}

// ParseDedupeEdges validates an edge dedupe response. Idx values are
// carried through unvalidated; range checks against the two fact lists
// belong to the caller.
func ParseDedupeEdges(raw string, log *logging.Logger) (EdgeDuplicate, error) {
	top, err := responseObject(raw, opParseDedupe)
	if err != nil {
		return EdgeDuplicate{}, err
	}
	var out EdgeDuplicate
	duplicates, ok := int64List(top, "duplicate_facts")
	if !ok {
		return EdgeDuplicate{}, grapherr.NewValidationError(opParseDedupe, fmt.Sprintf(
			"the field %q of the edge dedupe response is not a list of integers; it must list the duplicate fact idx values, empty when there are none. Request the dedupe call again", "duplicate_facts"))
	}
	contradicted, ok := int64List(top, "contradicted_facts")
	if !ok {
		return EdgeDuplicate{}, grapherr.NewValidationError(opParseDedupe, fmt.Sprintf(
			"the field %q of the edge dedupe response is not a list of integers; it must list the contradicted fact idx values, empty when there are none. Request the dedupe call again", "contradicted_facts"))
	}
	out.DuplicateFacts = duplicates
	out.ContradictedFacts = contradicted
	return out, nil
}

// EdgeTimestamps is the parsed temporal bounds of one fact.
type EdgeTimestamps struct {
	ValidAt   string
	InvalidAt string
}

// ParseEdgeTimestamps validates a single-fact timestamp response.
func ParseEdgeTimestamps(raw string, log *logging.Logger) (EdgeTimestamps, error) {
	top, err := responseObject(raw, opParseTimestamps)
	if err != nil {
		return EdgeTimestamps{}, err
	}
	return EdgeTimestamps{
		ValidAt:   optionalString(top, "valid_at"),
		InvalidAt: optionalString(top, "invalid_at"),
	}, nil
}

// ParseEdgeTimestampsBatch validates a batch timestamp response. The
// entry count is not checked against the fact count; the caller pairs
// them positionally and logs its own mismatch.
func ParseEdgeTimestampsBatch(raw string, log *logging.Logger) ([]EdgeTimestamps, error) {
	list, err := responseList(raw, "timestamps", opParseTimestamps)
	if err != nil {
		return nil, err
	}
	out := make([]EdgeTimestamps, 0, len(list))
	skipped := 0
	for i, item := range list {
		obj, ok := item.(map[string]any)
		if !ok {
			skipItem(log, opParseTimestamps, i, "", "the item is not a JSON object")
			skipped++
			continue
		}
		out = append(out, EdgeTimestamps{
			ValidAt:   optionalString(obj, "valid_at"),
			InvalidAt: optionalString(obj, "invalid_at"),
		})
	}
	if skipped > 0 {
		log.WithString("op", opParseTimestamps).
			WithInt("skipped", skipped).
			Warn("timestamp batch response contained malformed entries that were skipped")
	}
	return out, nil
}

// EntitySummary is one validated entity summary of a batch summary
// response.
type EntitySummary struct {
	Name    string
	Summary string
}

// SummarizedEntities is the parsed batch summary response.
type SummarizedEntities struct {
	Summaries []EntitySummary
	Skipped   int
}

// ParseSummarizeNodes validates a batch summary response.
func ParseSummarizeNodes(raw string, log *logging.Logger) (SummarizedEntities, error) {
	list, err := responseList(raw, "summaries", opParseSummaries)
	if err != nil {
		return SummarizedEntities{}, err
	}
	out := SummarizedEntities{Summaries: make([]EntitySummary, 0, len(list))}
	for i, item := range list {
		obj, ok := item.(map[string]any)
		if !ok {
			skipItem(log, opParseSummaries, i, "", "the item is not a JSON object")
			out.Skipped++
			continue
		}
		name, ok := requiredString(obj, "name")
		if !ok {
			skipItem(log, opParseSummaries, i, name, "the required field %q is missing or not a string; it must name the summarized entity", "name")
			out.Skipped++
			continue
		}
		summary, ok := requiredString(obj, "summary")
		if !ok {
			skipItem(log, opParseSummaries, i, name, "the required field %q is missing or not a string; it must carry the updated entity summary", "summary")
			out.Skipped++
			continue
		}
		out.Summaries = append(out.Summaries, EntitySummary{Name: name, Summary: summary})
	}
	return out, nil
}

// ParseSummary validates a single-summary response carrying one string
// at the top level.
func ParseSummary(raw string, log *logging.Logger) (string, error) {
	top, err := responseObject(raw, opParseSummaries)
	if err != nil {
		return "", err
	}
	summary, ok := requiredString(top, "summary")
	if !ok {
		return "", grapherr.NewValidationError(opParseSummaries, fmt.Sprintf(
			"the summary response is missing the %q field or it is not a string; it must carry the summary text. Request the summary call again", "summary"))
	}
	return summary, nil
}

// ParseSummaryDescription validates a one-sentence summary description
// response.
func ParseSummaryDescription(raw string, log *logging.Logger) (string, error) {
	top, err := responseObject(raw, opParseSummaries)
	if err != nil {
		return "", err
	}
	description, ok := requiredString(top, "description")
	if !ok {
		return "", grapherr.NewValidationError(opParseSummaries, fmt.Sprintf(
			"the summary description response is missing the %q field or it is not a string; it must carry the one-sentence description. Request the description call again", "description"))
	}
	return description, nil
}

// Attribute cap constants mirroring the pinned attribute maintenance
// rules: over-cap non-required values are dropped, never truncated,
// list-typed string values get an aggregate budget of per-item cap
// times the multiplier.
const (
	AttributeMaxLength        = 250
	listTotalLengthMultiplier = 8
)

// ParseExtractAttributes validates an attribute extraction response
// against the descriptor field set and merges it with the prior
// attributes under the pinned cap and merge rules:
//
//   - a string value longer than the cap is dropped from the kept
//     values (info log), never truncated; a REQUIRED field's over-cap
//     value is retained instead
//   - list-typed string values are capped per item and on the total
//     length of all string items together
//   - an explicit null keeps a known non-null prior value and stays
//     null without one
//   - replace mode clears fields the response omitted and restores
//     cap-dropped fields from the prior values; overlay mode retains
//     every absent prior value
//   - known fields convert to the canonical Go types their descriptors
//     pin (int64 integers, typed slices) before the merge, so descriptor
//     validation sees values it accepts; a value that cannot convert is
//     a Validation error
//
// Required-and-absent enforcement stays with the caller's validation
// pass. Neither the response map nor the prior map is mutated.
func ParseExtractAttributes(raw string, fs models.FieldSet, replace bool, prior models.Attributes, log *logging.Logger) (models.Attributes, error) {
	top, err := responseObjectNumbers(raw, opParseAttributes)
	if err != nil {
		return nil, err
	}
	kept := make(map[string]any, len(top))
	dropped := make([]string, 0, len(top))
	for field, value := range top {
		overCap, reason, observed, cap := capExceeded(value)
		if !overCap {
			kept[field] = value
			continue
		}
		if fieldRequired(fs, field) {
			log.WithString("op", opParseAttributes).
				WithString("field", field).
				WithString("reason", reason).
				WithInt("length", observed).
				WithInt("cap", cap).
				Warn("attribute length cap skipped for a required field; the over-cap value is retained")
			kept[field] = value
			continue
		}
		log.WithString("op", opParseAttributes).
			WithString("field", field).
			WithString("reason", reason).
			WithInt("length", observed).
			WithInt("cap", cap).
			Info("attribute length cap exceeded; the over-cap value is dropped, never truncated")
		dropped = append(dropped, field)
	}
	if err := convertKeptValues(kept, fs); err != nil {
		return nil, err
	}
	// Structured-output clients emit explicit nulls for fields with no
	// extracted value; a known non-null prior value wins, a null without
	// one stays null so first extraction can materialize unknown.
	for field, value := range kept {
		if value != nil {
			continue
		}
		if priorValue, inPrior := prior[field]; inPrior && priorValue != nil {
			kept[field] = priorValue
		}
	}
	merged := make(models.Attributes, len(prior)+len(kept))
	switch {
	case replace:
		for field, value := range kept {
			merged[field] = value
		}
		for _, field := range dropped {
			if value, inPrior := prior[field]; inPrior {
				merged[field] = value
			}
		}
	default:
		for field, value := range prior {
			merged[field] = value
		}
		for field, value := range kept {
			merged[field] = value
		}
	}
	return merged, nil
}

// capExceeded reports whether the value breaches the attribute cap and
// on which axis: per_item for one over-cap string (or list item), and
// aggregate for a list whose string items exceed the total budget
// together. Non-string, non-list values never breach.
func capExceeded(value any) (exceeded bool, reason string, observed int, cap int) {
	switch v := value.(type) {
	case string:
		if runeLen(v) > AttributeMaxLength {
			return true, "per_item", runeLen(v), AttributeMaxLength
		}
	case []any:
		maxItem, total := 0, 0
		for _, item := range v {
			s, isString := item.(string)
			if !isString {
				continue
			}
			if runeLen(s) > maxItem {
				maxItem = runeLen(s)
			}
			total += runeLen(s)
		}
		if maxItem > AttributeMaxLength {
			return true, "per_item", maxItem, AttributeMaxLength
		}
		if total > AttributeMaxLength*listTotalLengthMultiplier {
			return true, "aggregate", total, AttributeMaxLength * listTotalLengthMultiplier
		}
	}
	return false, "", 0, AttributeMaxLength
}

// fieldRequired reports whether the descriptor declares the field
// required; unknown fields are never required.
func fieldRequired(fs models.FieldSet, field string) bool {
	for _, f := range fs.Fields {
		if f.Name == field {
			return f.Required
		}
	}
	return false
}

// convertKeptValues converts the kept response values to the canonical
// Go types their descriptors pin: integer fields decode exact int64s
// from their JSON literals (rejecting fractional and out-of-range
// values), array fields convert homogeneous JSON arrays to their typed
// slices, and numbers in unknown fields fall back to the float64 the
// generic decoder produces. Nulls pass through untouched; the null-merge
// and descriptor validation run after this pass. kept is mutated in
// place; every violation joins one validation error in declaration
// order, unknown fields last, so the message is deterministic.
func convertKeptValues(kept map[string]any, fs models.FieldSet) error {
	var problems []string
	known := make(map[string]struct{}, len(fs.Fields))
	for _, f := range fs.Fields {
		known[f.Name] = struct{}{}
		value, present := kept[f.Name]
		if !present || value == nil {
			continue
		}
		converted, problem := convertFieldValue(f, value)
		if problem != "" {
			problems = append(problems, problem)
			continue
		}
		kept[f.Name] = converted
	}
	for _, field := range slices.Sorted(maps.Keys(kept)) {
		if _, isKnown := known[field]; isKnown {
			continue
		}
		converted, problem := normalizeUnknownValue(kept[field])
		if problem != "" {
			problems = append(problems, problem)
			continue
		}
		kept[field] = converted
	}
	if len(problems) > 0 {
		return grapherr.NewValidationError(opParseAttributes, fmt.Sprintf(
			"the attribute response carries values that do not match the configured field set: %s. Request the extraction again with values matching the prompted schema",
			strings.Join(problems, "; ")))
	}
	return nil
}

// convertFieldValue converts one known field's present, non-null decoded
// value to the canonical Go type its descriptor pins, returning a
// self-contained problem sentence instead of a value on mismatch.
func convertFieldValue(f models.FieldDescriptor, value any) (any, string) {
	switch f.Type {
	case models.FieldString:
		s, ok := value.(string)
		if !ok {
			return nil, mismatchProblem(f.Name, -1, value, f.Type.String())
		}
		return s, ""
	case models.FieldInt:
		return convertIntValue(f.Name, -1, value)
	case models.FieldFloat:
		return convertFloatValue(f.Name, -1, value)
	case models.FieldBool:
		b, ok := value.(bool)
		if !ok {
			return nil, mismatchProblem(f.Name, -1, value, f.Type.String())
		}
		return b, ""
	default:
		return convertArrayValue(f, value)
	}
}

// convertIntValue converts a decoded JSON number to the exact int64 the
// integer kinds pin. Plain integer literals keep their full 64-bit
// precision through json.Number; exponent or fraction notation falls
// back to float64 and must still be integral and inside the int64 range.
// index < 0 names the field itself, otherwise the field's array element.
func convertIntValue(field string, index int, value any) (int64, string) {
	num, ok := value.(json.Number)
	if !ok {
		return 0, mismatchProblem(field, index, value, models.FieldInt.String())
	}
	n, err := num.Int64()
	switch {
	case err == nil:
		return n, ""
	case errors.Is(err, strconv.ErrRange):
		return 0, intOverflowProblem(field, index, num.String())
	}
	f, ferr := num.Float64()
	if ferr != nil || f != math.Trunc(f) {
		return 0, fractionalProblem(field, index, num.String())
	}
	// float64(math.MaxInt64) rounds up to 2^63, so the upper bound
	// compares exclusive and every integral float below it converts
	// exactly.
	if f < float64(math.MinInt64) || f >= float64(math.MaxInt64) {
		return 0, intOverflowProblem(field, index, num.String())
	}
	return int64(f), ""
}

// convertFloatValue converts a decoded JSON number to a finite float64.
// index < 0 names the field itself, otherwise the field's array element.
func convertFloatValue(field string, index int, value any) (float64, string) {
	num, ok := value.(json.Number)
	if !ok {
		return 0, mismatchProblem(field, index, value, models.FieldFloat.String())
	}
	f, err := num.Float64()
	if err != nil {
		return 0, fmt.Sprintf(
			"the response %s is the number %s, which overflows the finite number range; request the extraction again with a smaller magnitude",
			at(field, index), num.String())
	}
	return f, ""
}

// convertArrayValue converts a homogeneous JSON array to the typed slice
// its array kind pins; an element that does not convert names its index.
func convertArrayValue(f models.FieldDescriptor, value any) (any, string) {
	list, ok := value.([]any)
	if !ok {
		return nil, mismatchProblem(f.Name, -1, value, f.Type.String())
	}
	switch f.Type {
	case models.FieldStringArray:
		out := make([]string, len(list))
		for i, item := range list {
			s, ok := item.(string)
			if !ok {
				return nil, mismatchProblem(f.Name, i, item, models.FieldString.String())
			}
			out[i] = s
		}
		return out, ""
	case models.FieldIntArray:
		out := make([]int64, len(list))
		for i, item := range list {
			n, problem := convertIntValue(f.Name, i, item)
			if problem != "" {
				return nil, problem
			}
			out[i] = n
		}
		return out, ""
	case models.FieldFloatArray:
		out := make([]float64, len(list))
		for i, item := range list {
			fl, problem := convertFloatValue(f.Name, i, item)
			if problem != "" {
				return nil, problem
			}
			out[i] = fl
		}
		return out, ""
	default: // FieldBoolArray
		out := make([]bool, len(list))
		for i, item := range list {
			b, ok := item.(bool)
			if !ok {
				return nil, mismatchProblem(f.Name, i, item, models.FieldBool.String())
			}
			out[i] = b
		}
		return out, ""
	}
}

// normalizeUnknownValue maps the number artifacts of the UseNumber
// decode in values no descriptor claims back to the float64 shape the
// generic decoder produces, recursively through arrays. Other shapes
// pass through untouched.
func normalizeUnknownValue(v any) (any, string) {
	switch x := v.(type) {
	case json.Number:
		// An integer lexeme converts to float64 only when the conversion is
		// exact: silently rounding 2^53+1 or MaxInt64 to a nearby float64
		// changes the extracted value, so those lexemes are rejected instead.
		// Fraction and exponent lexemes are not integer literals and keep the
		// plain float64 profile below.
		n, err := x.Int64()
		switch {
		case err == nil:
			f, exact := codec.Float64FromInt64(n)
			if !exact {
				return nil, fmt.Sprintf(
					"the response carries the number %s, which is not exactly representable as a float64 number; request the extraction again with an exactly representable value",
					x.String())
			}
			return f, ""
		case errors.Is(err, strconv.ErrRange):
			return nil, fmt.Sprintf(
				"the response carries the number %s, outside the signed 64-bit range; request the extraction again with a smaller magnitude",
				x.String())
		}
		f, ferr := x.Float64()
		if ferr != nil {
			return nil, fmt.Sprintf(
				"the response carries the number %s, which overflows the finite number range; request the extraction again with a smaller magnitude",
				x.String())
		}
		return f, ""
	case []any:
		out := make([]any, len(x))
		for i, item := range x {
			converted, problem := normalizeUnknownValue(item)
			if problem != "" {
				return nil, problem
			}
			out[i] = converted
		}
		return out, ""
	default:
		return v, ""
	}
}

// at names the problem location: the field itself, or one element of its
// array.
func at(field string, index int) string {
	if index < 0 {
		return fmt.Sprintf("field %q", field)
	}
	return fmt.Sprintf("element %d of field %q", index, field)
}

// mismatchProblem explains a value whose JSON kind contradicts the
// pinned descriptor kind.
func mismatchProblem(field string, index int, value any, kind string) string {
	return fmt.Sprintf(
		"the response %s is a JSON %s, but the descriptor declares %s; request the extraction again with a matching value",
		at(field, index), jsonKind(value), kind)
}

// fractionalProblem explains an integer field fed a non-integral number.
func fractionalProblem(field string, index int, literal string) string {
	return fmt.Sprintf(
		"the response %s is the number %s, which is not an integer; request the extraction again with an integral value",
		at(field, index), literal)
}

// intOverflowProblem explains an integer field fed a number outside the
// int64 range.
func intOverflowProblem(field string, index int, literal string) string {
	return fmt.Sprintf(
		"the response %s is the number %s, outside the int64 range the integer descriptor pins; request a value between -9223372036854775808 and 9223372036854775807",
		at(field, index), literal)
}

// EpisodeUUIDs resolves the episode indices of one extracted fact
// against the episode uuids in ingestion order: out-of-range indices
// are dropped, and an empty resolution falls back to every episode so a
// fact is never left unattributed.
func EpisodeUUIDs(indices []int, episodeUUIDs []string) []string {
	resolved := make([]string, 0, len(indices))
	for _, idx := range indices {
		if idx >= 0 && idx < len(episodeUUIDs) {
			resolved = append(resolved, episodeUUIDs[idx])
		}
	}
	if len(resolved) == 0 {
		return append(resolved, episodeUUIDs...)
	}
	return resolved
}

// responseObject decodes raw into a JSON object, failing with an
// actionable validation error naming the kind that arrived instead.
func responseObject(raw string, op string) (map[string]any, error) {
	return decodeObject(raw, op, false)
}

// responseObjectNumbers decodes like responseObject but keeps numbers as
// json.Number, so integer fields can convert to exact int64s instead of
// losing precision through float64's 53-bit mantissa.
func responseObjectNumbers(raw string, op string) (map[string]any, error) {
	return decodeObject(raw, op, true)
}

// decodeObject is the shared object decode; useNumber selects the
// json.Number number representation. Both branches accept exactly one
// JSON object: content after it is a validation error, matching
// json.Unmarshal and Python's json.loads.
func decodeObject(raw string, op string, useNumber bool) (map[string]any, error) {
	var top any
	if useNumber {
		dec := json.NewDecoder(strings.NewReader(raw))
		dec.UseNumber()
		if err := dec.Decode(&top); err != nil {
			return nil, grapherr.NewValidationError(op, fmt.Sprintf(
				"the response text does not decode as JSON (%v); it must be a JSON object matching the requested format", err))
		}
		// A single Decode stops at the end of the first value, so a second
		// pass must find nothing but EOF.
		var trailing any
		if err := dec.Decode(&trailing); !errors.Is(err, io.EOF) {
			return nil, grapherr.NewValidationError(op,
				"the response text carries content after the JSON object; it must be exactly one JSON object matching the requested format")
		}
	} else {
		if err := json.Unmarshal([]byte(raw), &top); err != nil {
			return nil, grapherr.NewValidationError(op, fmt.Sprintf(
				"the response text does not decode as JSON (%v); it must be a JSON object matching the requested format", err))
		}
	}
	obj, ok := top.(map[string]any)
	if !ok {
		return nil, grapherr.NewValidationError(op, fmt.Sprintf(
			"the response is a JSON %s, not an object; it must be a JSON object matching the requested format", jsonKind(top)))
	}
	return obj, nil
}

// responseList extracts the required item list from the response
// object. A missing or wrongly typed list is a validation error matching
// the pinned response model, where every top-level list is a required
// field; empty lists stay valid.
func responseList(raw string, field string, op string) ([]any, error) {
	top, err := responseObject(raw, op)
	if err != nil {
		return nil, err
	}
	return requiredList(top, field, op)
}

// requiredList returns the named top-level field when it is a present
// JSON array, or a validation error naming the field.
func requiredList(obj map[string]any, field string, op string) ([]any, error) {
	value, present := obj[field]
	if !present {
		return nil, grapherr.NewValidationError(op, fmt.Sprintf(
			"the required field %q is missing from the response; it must be a list, empty when nothing was extracted. Request the call again", field))
	}
	list, ok := value.([]any)
	if !ok {
		return nil, grapherr.NewValidationError(op, fmt.Sprintf(
			"the field %q is a JSON %s, not a list; it must be a list, empty when nothing was extracted. Request the call again", field, jsonKind(value)))
	}
	return list, nil
}

// requiredString returns the named field when it is a present,
// non-null string.
func requiredString(obj map[string]any, field string) (string, bool) {
	value, present := obj[field]
	if !present || value == nil {
		return "", false
	}
	s, ok := value.(string)
	return s, ok
}

// optionalString returns the named field as a string, empty when the
// field is absent or null.
func optionalString(obj map[string]any, field string) string {
	s, _ := requiredString(obj, field)
	return s
}

// requiredInt returns the named field when it is a present, non-null
// JSON number with an integral value; a JSON string of digits is not
// accepted, matching the pinned validation behavior.
func requiredInt(obj map[string]any, field string) (int64, bool) {
	value, present := obj[field]
	if !present || value == nil {
		return 0, false
	}
	n, ok := value.(float64)
	if !ok || n != float64(int64(n)) {
		return 0, false
	}
	return int64(n), true
}

// intList returns the named field when every element is an integral
// JSON number; absent reports true with a nil list, driving the [0]
// default at the call sites.
func intList(obj map[string]any, field string) ([]int, bool) {
	value, present := obj[field]
	if !present {
		return nil, true
	}
	list, ok := value.([]any)
	if !ok {
		return nil, false
	}
	out := make([]int, 0, len(list))
	for _, item := range list {
		n, ok := item.(float64)
		if !ok || n != float64(int64(n)) {
			return nil, false
		}
		out = append(out, int(n))
	}
	return out, true
}

// int64List returns the named top-level field when it is a present
// list of integral JSON numbers; absent reports true with a nil list,
// mirroring intList so omission means "none" for the caller.
func int64List(obj map[string]any, field string) ([]int64, bool) {
	value, present := obj[field]
	if !present {
		return nil, true
	}
	list, ok := value.([]any)
	if !ok {
		return nil, false
	}
	out := make([]int64, 0, len(list))
	for _, item := range list {
		n, ok := item.(float64)
		if !ok || n != float64(int64(n)) {
			return nil, false
		}
		out = append(out, int64(n))
	}
	return out, true
}

// skipItem logs one skipped malformed item with its identity.
func skipItem(log *logging.Logger, op string, index int, name string, problem string, args ...any) {
	logger := log.WithString("op", op).WithInt("index", index)
	if name != "" {
		logger = logger.WithString("name", name)
	}
	detail := fmt.Sprintf(problem, args...)
	msg := fmt.Sprintf("skipping malformed response item: %s", detail)
	logger.Warn(msg)
}

// jsonKind names a decoded JSON value's kind for error messages.
func jsonKind(v any) string {
	switch v.(type) {
	case nil:
		return "null"
	case bool:
		return "boolean"
	case float64:
		return "number"
	case json.Number:
		return "number"
	case string:
		return "string"
	case []any:
		return "array"
	case map[string]any:
		return "object"
	default:
		return fmt.Sprintf("%T", v)
	}
}
