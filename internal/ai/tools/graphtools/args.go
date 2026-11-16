package graphtools

import (
	"encoding/json"
	"fmt"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/google/uuid"
	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/pkg/config"
)

// parseToolObject enforces the raw byte cap and strictly decodes exactly
// one JSON object. The cap is measured on UTF-8 bytes of the raw input and
// runs before any decode, so oversized input never reaches the journal or
// engine seams. The second return is a rejection reason, empty on success.
func parseToolObject(input string, maxRawBytes int) (map[string]json.RawMessage, string) {
	if len(input) > maxRawBytes {
		return nil, fmt.Sprintf(
			"arguments exceed the %d-byte raw JSON limit (got %d bytes). Shorten the arguments and retry",
			maxRawBytes, len(input),
		)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal([]byte(input), &raw); err != nil {
		return nil, "arguments must be exactly one valid JSON object; the input is malformed, an array or scalar, or contains trailing JSON"
	}
	return raw, ""
}

// blankPolicy says whether a decoded string field may be whitespace-only.
type blankPolicy int

const (
	blankAllowed blankPolicy = iota
	blankRejected
)

// decodeStringArg decodes one string field of the raw tool object. what
// names the expected content for rejection wording; the cap is measured
// in UTF-8 bytes of the decoded value. Absent returns present=false with
// no reason: the caller owns optionality.
func decodeStringArg(
	raw map[string]json.RawMessage,
	key, what string,
	maxBytes int,
	blank blankPolicy,
) (value string, present bool, reason string) {
	field, ok := raw[key]
	if !ok {
		return "", false, ""
	}
	if isJSONNull(field) {
		return "", true, fmt.Sprintf("%s must be a string, not null; pass %s of at most %d UTF-8 bytes", key, what, maxBytes)
	}
	var s string
	if err := json.Unmarshal(field, &s); err != nil {
		return "", true, fmt.Sprintf("%s must be a string; pass %s of at most %d UTF-8 bytes", key, what, maxBytes)
	}
	if blank == blankRejected && strings.TrimSpace(s) == "" {
		return "", true, fmt.Sprintf("%s must not be blank; pass %s of at most %d UTF-8 bytes", key, what, maxBytes)
	}
	if len(s) > maxBytes {
		return "", true, fmt.Sprintf("%s exceeds the %d-byte limit (got %d bytes); shorten %s and retry", key, maxBytes, len(s), what)
	}
	return s, true, ""
}

// isJSONNull reports whether one raw field value is an explicit JSON
// null; absence and null are different inputs.
func isJSONNull(raw json.RawMessage) bool {
	return strings.TrimSpace(string(raw)) == "null"
}

// addMemoryArgs is the validated add_memory input.
type addMemoryArgs struct {
	name              string
	text              string
	sourceDescription string     // empty means absent
	referenceTime     *time.Time // nil means not supplied
}

// parseAddMemoryArgs validates add_memory input: the raw cap, the allowed
// key set, required non-blank name and text, the optional non-null
// source_description, the optional boundary-grammar reference_time, and
// the per-field UTF-8 byte caps.
func parseAddMemoryArgs(input string, limits config.GraphMemoryToolLimitsConfig) (addMemoryArgs, string) {
	raw, reason := parseToolObject(input, limits.MaxRawArgsBytes)
	if reason != "" {
		return addMemoryArgs{}, reason
	}
	for key := range raw {
		switch key {
		case "name", "text", "source_description", "reference_time":
		default:
			return addMemoryArgs{}, fmt.Sprintf(
				"unknown argument %q; allowed arguments are name, text, source_description, and reference_time", key,
			)
		}
	}

	var args addMemoryArgs
	name, present, reason := decodeStringArg(raw, "name", "the episode name", limits.MaxNameBytes, blankRejected)
	if !present {
		return addMemoryArgs{}, fmt.Sprintf(
			"name is required: pass the episode name of at most %d UTF-8 bytes", limits.MaxNameBytes)
	}
	if reason != "" {
		return addMemoryArgs{}, reason
	}
	args.name = name

	text, present, reason := decodeStringArg(raw, "text", "the episode text", limits.MaxTextBytes, blankRejected)
	if !present {
		return addMemoryArgs{}, fmt.Sprintf(
			"text is required: pass the episode text of at most %d UTF-8 bytes", limits.MaxTextBytes)
	}
	if reason != "" {
		return addMemoryArgs{}, reason
	}
	args.text = text

	// Optional provenance: absent decodes as the empty string, an explicit
	// null is still invalid.
	source, _, reason := decodeStringArg(raw, "source_description", "the provenance note", limits.MaxSourceDescriptionBytes, blankAllowed)
	if reason != "" {
		return addMemoryArgs{}, reason
	}
	args.sourceDescription = source

	// Optional temporal reference: absent key and explicit JSON null are
	// the same not-supplied state; a present value must match the pinned
	// boundary grammar.
	referenceTime, reason := parseTemporalInstant(raw, "reference_time")
	if reason != "" {
		return addMemoryArgs{}, reason
	}
	args.referenceTime = referenceTime
	return args, ""
}

// searchArgs is the validated query input shared by both search tools.
// temporal is the boundary-validated fact-search temporal group; it stays
// the zero group on the search_nodes path, which accepts no temporal keys.
type searchArgs struct {
	query    string
	temporal memory.FactSearchTemporal
}

// decodeSearchQuery decodes the required query field both search tools
// share, enforcing max_query_bytes and non-blankness.
func decodeSearchQuery(raw map[string]json.RawMessage, limits config.GraphMemoryToolLimitsConfig) (string, string) {
	query, present, reason := decodeStringArg(raw, "query", "the search query", limits.MaxQueryBytes, blankRejected)
	if !present {
		return "", fmt.Sprintf(
			"query is required: pass the search query of at most %d UTF-8 bytes", limits.MaxQueryBytes)
	}
	if reason != "" {
		return "", reason
	}
	return query, ""
}

// parseSearchArgs validates the search_nodes input: the single required
// query against max_query_bytes and nothing else — search_nodes accepts
// no other arguments.
func parseSearchArgs(input string, limits config.GraphMemoryToolLimitsConfig) (searchArgs, string) {
	raw, reason := parseToolObject(input, limits.MaxRawArgsBytes)
	if reason != "" {
		return searchArgs{}, reason
	}
	for key := range raw {
		switch key {
		case "query":
		default:
			return searchArgs{}, fmt.Sprintf(
				"unknown argument %q; the only allowed argument is query", key)
		}
	}
	query, reason := decodeSearchQuery(raw, limits)
	if reason != "" {
		return searchArgs{}, reason
	}
	return searchArgs{query: query}, ""
}

// parseFactSearchArgs validates the search_memory_facts input: the
// required query plus eight optional temporal keys. Temporal values run
// through the boundary stage only — semantic combination checks belong
// to rule resolution in the shaping layer.
func parseFactSearchArgs(input string, limits config.GraphMemoryToolLimitsConfig) (searchArgs, string) {
	raw, reason := parseToolObject(input, limits.MaxRawArgsBytes)
	if reason != "" {
		return searchArgs{}, reason
	}
	for key := range raw {
		switch key {
		case "query", "valid_at_after", "valid_at_before", "invalid_at_after", "invalid_at_before", "created_at_after", "created_at_before", "as_of", "include_invalidated":
		default:
			return searchArgs{}, fmt.Sprintf(
				"unknown argument %q; allowed arguments are query and the optional temporal filters valid_at_after, valid_at_before, invalid_at_after, invalid_at_before, created_at_after, created_at_before, as_of, include_invalidated", key)
		}
	}
	query, reason := decodeSearchQuery(raw, limits)
	if reason != "" {
		return searchArgs{}, reason
	}
	temporal, reason := parseFactSearchTemporal(raw)
	if reason != "" {
		return searchArgs{}, reason
	}
	return searchArgs{query: query, temporal: temporal}, ""
}

// episodesArgs is the validated get_episodes input. limit is the raw
// requested limit: nil means absent; present values stay unclamped so the
// shaper sees the original request. window is the boundary-validated
// reference-time window; the zero group means no bounds.
type episodesArgs struct {
	limit  *int
	window memory.EpisodeWindow
}

// parseEpisodesArgs validates the optional limit and the optional
// reference-time window: absent keys and explicit JSON nulls both mean
// not supplied for the window keys (the boundary parser's deliberate
// divergence from the shared string decoder), while a present limit must
// be an integer of at least 1 and never null. The default and hard-cap
// clamps belong to the shaping layer, whose truncation report depends on
// seeing the raw request; the after>before semantic check also belongs
// to the shaping layer.
func parseEpisodesArgs(input string, limits config.GraphMemoryToolLimitsConfig) (episodesArgs, string) {
	raw, reason := parseToolObject(input, limits.MaxRawArgsBytes)
	if reason != "" {
		return episodesArgs{}, reason
	}
	for key := range raw {
		switch key {
		case "limit", "before", "after":
		default:
			return episodesArgs{}, fmt.Sprintf(
				"unknown argument %q; allowed arguments are limit, before, and after", key)
		}
	}
	var requested *int
	if field, ok := raw["limit"]; ok {
		if isJSONNull(field) {
			return episodesArgs{}, "limit must be a positive integer, not null; omit it to use the configured default"
		}
		var value int64
		if err := json.Unmarshal(field, &value); err != nil || value <= 0 {
			return episodesArgs{}, "limit must be a positive integer; omit it to use the configured default"
		}
		requested = new(int(value))
	}
	window, reason := parseEpisodeWindow(raw)
	if reason != "" {
		return episodesArgs{}, reason
	}
	return episodesArgs{limit: requested, window: window}, ""
}

// deleteArgs is the validated delete_entity_edge input.
type deleteArgs struct {
	edgeUUID uuid.UUID
}

// parseDeleteArgs requires edge_uuid with canonical UUID syntax.
func parseDeleteArgs(input string, limits config.GraphMemoryToolLimitsConfig) (deleteArgs, string) {
	raw, reason := parseToolObject(input, limits.MaxRawArgsBytes)
	if reason != "" {
		return deleteArgs{}, reason
	}
	for key := range raw {
		switch key {
		case "edge_uuid":
		default:
			return deleteArgs{}, fmt.Sprintf(
				"unknown argument %q; the only allowed argument is edge_uuid", key)
		}
	}
	field, present := raw["edge_uuid"]
	if !present {
		return deleteArgs{}, "edge_uuid is required: pass the canonical UUID of the edge to delete"
	}
	if isJSONNull(field) {
		return deleteArgs{}, "edge_uuid must be a string, not null; pass the canonical UUID of the edge to delete"
	}
	var text string
	if err := json.Unmarshal(field, &text); err != nil {
		return deleteArgs{}, "edge_uuid must be a string; pass the canonical UUID of the edge to delete"
	}
	parsed, err := uuid.Parse(text)
	if err != nil {
		return deleteArgs{}, fmt.Sprintf(
			"edge_uuid %q is not a UUID; pass the edge UUID in canonical form exactly as returned by search_memory_facts, for example 123e4567-e89b-12d3-a456-426614174000",
			boundedEcho(text))
	}
	return deleteArgs{edgeUUID: parsed}, ""
}

// boundedEchoLimit caps how much rejected input boundedEcho echoes back.
const boundedEchoLimit = 64

// boundedEcho returns at most boundedEchoLimit bytes of s with a trailing
// ellipsis when truncation happened, cut at a rune boundary so a rejection
// echo never carries arbitrarily large input into tool error text.
func boundedEcho(s string) string {
	if len(s) <= boundedEchoLimit {
		return s
	}
	cut := s[:boundedEchoLimit]
	for len(cut) > 0 && !utf8.ValidString(cut) {
		cut = cut[:len(cut)-1]
	}
	return fmt.Sprintf("%s...", cut)
}
