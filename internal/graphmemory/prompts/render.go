// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package prompts

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// UnicodeNote is appended to the system message of every prompt at
// library level so LLM providers keep non-ASCII characters. The bytes
// mirror the pinned prompt library's wrap layer, which applies the note
// after the raw prompt text; the render functions do not include it.
const UnicodeNote = "\nDo not escape unicode characters.\n"

// ExtractionLanguageInstruction is appended to message 0 of every LLM
// call. The bytes mirror the pinned generic client's language
// instruction; the llm adapter applies it at send time through
// AdapterConfig.LanguageInstruction.
const ExtractionLanguageInstruction = "\n\nAny extracted information should be returned in the same language as it was written in. Only output non-English text when the user has written full sentences or phrases in that non-English language. Otherwise, output English."

// sentinelPrefix marks an already-appended attribute preamble so
// repeated extraction calls do not duplicate it.
const sentinelPrefix = "<<graphiti.attr_extraction.preamble.v1>>"

// attributePreambleBody is the strict-framing note appended to the
// first message of attribute extraction calls.
const attributePreambleBody = "ATTRIBUTE EXTRACTION: Field descriptions in the response schema describe what a real value LOOKS LIKE — they are NEVER themselves valid values and must NEVER be copied into any field. If you have no value for a field, set it to null; never explain the absence in the field itself."

// AppendAttributePreamble adds the attribute-extraction preamble to the
// first message content once. System messages get the note appended;
// every other role gets it prepended. Content already carrying the
// sentinel returns unchanged, making repeated calls idempotent.
func AppendAttributePreamble(content string, system bool) string {
	if strings.Contains(content, sentinelPrefix) {
		return content
	}
	if system {
		return fmt.Sprintf("%s\n\n%s\n%s", content, sentinelPrefix, attributePreambleBody)
	}
	return fmt.Sprintf("%s\n%s\n\n%s", sentinelPrefix, attributePreambleBody, content)
}

// CleanupInput strips the input-shape noise the pinned client removes
// from every message before sending: undecodable UTF-8 bytes,
// zero-width marks and control characters other than newline, carriage
// return and tab. The ll adapter owns the runtime behavior; this helper
// exposes it to prompt-side callers.
func CleanupInput(s string) string {
	return llm.CleanInput(s)
}

// FieldSetSchema renders one custom entity or edge type descriptor as
// the response schema of an attribute extraction call: properties in
// declaration order with descriptions, requiredness, nullability and
// default presence preserved, plus the caller's type description as
// the schema description (upstream derives it from the type model's
// docstring, which the descriptor surface does not carry). The
// serialized bytes match the pinned rendering of an equivalent
// descriptor model.
func FieldSetSchema(fs models.FieldSet, typeDescription string) *llm.Schema {
	s := llm.NewDynamicSchema(fs.Type, fs.SchemaEntries())
	s.Description = typeDescription
	return s
}

// promptJSON serializes a prompt payload the way the pinned prompts
// embed JSON: the Python-compatible serializer with non-ASCII kept raw.
func promptJSON(v any) (string, error) {
	data, err := utils.MarshalPython(v, utils.ASCIIUnescaped)
	if err != nil {
		return "", fmt.Errorf("cannot serialize a prompt payload: %s. Build the value from utils.Object entries with supported value types and render again", err)
	}
	return string(data), nil
}

// pyRepr renders v with Python repr semantics, the dialect the pinned
// prompts produce by interpolating plain Python values into f-strings:
// single-quoted strings, True/False/None, insertion-ordered dicts and
// comma-space separated collections. Like the JSON serializer it takes
// only ordered values; plain maps are rejected by the serializer
// upstream of these helpers.
func pyRepr(v any) string {
	var b strings.Builder
	appendRepr(&b, v)
	return b.String()
}

func appendRepr(b *strings.Builder, v any) {
	switch x := v.(type) {
	case nil:
		b.WriteString("None")
	case bool:
		// Python spells its booleans with a capital first letter; the
		// lowercase JSON form would break repr parity.
		if x {
			b.WriteString("True")
		} else {
			b.WriteString("False")
		}
	case string:
		appendReprString(b, x)
	case utils.Object:
		b.WriteByte('{')
		for i, kv := range x {
			if i > 0 {
				b.WriteString(", ")
			}
			appendReprString(b, kv.Key)
			b.WriteString(": ")
			appendRepr(b, kv.Value)
		}
		b.WriteByte('}')
	case []any:
		b.WriteByte('[')
		for i, item := range x {
			if i > 0 {
				b.WriteString(", ")
			}
			appendRepr(b, item)
		}
		b.WriteByte(']')
	case int:
		b.WriteString(strconv.FormatInt(int64(x), 10))
	case int64:
		b.WriteString(strconv.FormatInt(x, 10))
	case uint64:
		b.WriteString(strconv.FormatUint(x, 10))
	case float64:
		b.WriteString(reprFloat(x))
	default:
		// Unsupported repr shapes have no fixture coverage; a visible
		// marker beats silently wrong bytes.
		_, _ = fmt.Fprintf(b, "<<unsupported %T>>", v)
	}
}

// appendReprString writes s as a Python repr string literal: single
// quotes unless the text contains one and no double quote, the short
// escapes for newline, carriage return and tab, and \xHH escapes for
// the remaining control bytes. Printable non-ASCII stays raw.
func appendReprString(b *strings.Builder, s string) {
	quote := byte('\'')
	if strings.ContainsRune(s, '\'') && !strings.ContainsRune(s, '"') {
		quote = byte('"')
	}
	b.WriteByte(quote)
	for _, r := range s {
		switch {
		case r == '\\':
			b.WriteString(`\\`)
		case r == rune(quote):
			b.WriteByte('\\')
			b.WriteRune(r)
		case r == '\n':
			b.WriteString(`\n`)
		case r == '\r':
			b.WriteString(`\r`)
		case r == '\t':
			b.WriteString(`\t`)
		case r < 0x20 || (r >= 0x7f && r <= 0x9f):
			fmt.Fprintf(b, `\x%02x`, r)
		default:
			b.WriteRune(r)
		}
	}
	b.WriteByte(quote)
}

// reprFloat renders f the way Python repr does: shortest round-trip
// digits with a mandatory ".0" on integral values and exponent form
// outside the fixed range. The mantissa is formatted from the absolute
// value and the sign is written exactly once up front, so negative
// numbers never render a double minus in any branch. This mirrors the
// float rendering of the JSON serializer, which keeps its own copy
// unexported.
func reprFloat(f float64) string {
	sci := strconv.FormatFloat(math.Abs(f), 'e', -1, 64)
	mantissa, exp, found := strings.Cut(sci, "e")
	if !found {
		return sci
	}
	digits := strings.Replace(mantissa, ".", "", 1)
	n, err := strconv.Atoi(exp)
	if err != nil {
		return sci
	}
	fracLen := len(digits) - 1 - n
	var b strings.Builder
	if math.Signbit(f) {
		b.WriteByte('-')
	}
	switch {
	case n >= 16 || n < -4:
		b.WriteString(mantissa)
		b.WriteString("e")
		b.WriteString(exp)
	case fracLen <= 0:
		b.WriteString(digits)
		for range n + 1 - len(digits) {
			b.WriteByte('0')
		}
		b.WriteString(".0")
	case n >= 0:
		b.WriteString(digits[:n+1])
		b.WriteByte('.')
		b.WriteString(digits[n+1:])
	default:
		b.WriteString("0.")
		for range -n - 1 {
			b.WriteByte('0')
		}
		b.WriteString(digits)
	}
	return b.String()
}

// entityTypesRepr renders the entity type list in the Python repr
// dialect the extraction prompts embed.
func entityTypesRepr(types []EntityType) string {
	items := make([]any, len(types))
	for i, t := range types {
		items[i] = utils.Object{
			{Key: "entity_type_id", Value: t.ID},
			{Key: "entity_type_name", Value: t.Name},
			{Key: "entity_type_description", Value: t.Description},
		}
	}
	return pyRepr(items)
}

// stringsRepr renders a plain string list in the Python repr dialect.
func stringsRepr(values []string) string {
	items := make([]any, len(values))
	for i, v := range values {
		items[i] = v
	}
	return pyRepr(items)
}

// factRefsRepr renders the fact lists of the edge dedupe prompt in the
// Python repr dialect.
func factRefsRepr(facts []FactRef, offset int) string {
	items := make([]any, len(facts))
	for i, f := range facts {
		items[i] = append(utils.Object{{Key: "idx", Value: offset + i}}, factRefObject(f)...)
	}
	return pyRepr(items)
}

func factRefObject(f FactRef) utils.Object {
	return utils.Object{
		{Key: "uuid", Value: f.UUID},
		{Key: "fact", Value: f.Fact},
		{Key: "relation_type", Value: f.RelationType},
		{Key: "source_node_uuid", Value: f.SourceNodeUUID},
		{Key: "target_node_uuid", Value: f.TargetNodeUUID},
		{Key: "valid_at", Value: optionalFactTime(f.ValidAt)},
		{Key: "invalid_at", Value: optionalFactTime(f.InvalidAt)},
	}
}

func optionalFactTime(value *time.Time) any {
	if value == nil {
		return nil
	}
	return utils.FormatPythonISO(value.UTC())
}

// episodesJSON renders the previous-episode context list as prompt
// JSON.
func episodesJSON(episodes []EpisodeRef) (string, error) {
	items := make([]any, len(episodes))
	for i, ep := range episodes {
		items[i] = utils.Object{
			{Key: "name", Value: ep.Name},
			{Key: "content", Value: ep.Content},
		}
	}
	return promptJSON(items)
}

// edgeTypesJSON renders the fact type list as prompt JSON.
func edgeTypesJSON(types []EdgeType) (string, error) {
	items := make([]any, len(types))
	for i, t := range types {
		signatures := make([]any, len(t.Signatures))
		for j, sig := range t.Signatures {
			signatures[j] = []any{sig[0], sig[1]}
		}
		items[i] = utils.Object{
			{Key: "fact_type_name", Value: t.Name},
			{Key: "fact_type_signatures", Value: signatures},
			{Key: "fact_type_description", Value: t.Description},
		}
	}
	return promptJSON(items)
}

// edgeEntitiesJSON renders the ENTITIES list of the edge prompt as
// prompt JSON.
func edgeEntitiesJSON(nodes []EdgeEntity) (string, error) {
	items := make([]any, len(nodes))
	for i, n := range nodes {
		labelValues := make([]any, len(n.Labels))
		for j, l := range n.Labels {
			labelValues[j] = l
		}
		items[i] = utils.Object{
			{Key: "uuid", Value: n.UUID},
			{Key: "name", Value: n.Name},
			{Key: "group_id", Value: n.GroupID},
			{Key: "labels", Value: labelValues},
		}
	}
	return promptJSON(items)
}

// nodeRefsJSON renders a node list (uuid, name, summary) as prompt
// JSON.
func nodeRefsJSON(nodes []NodeRef) (string, error) {
	items := make([]any, len(nodes))
	for i, n := range nodes {
		items[i] = nodeRefObject(n)
	}
	return promptJSON(items)
}

func nodeCandidatesJSON(nodes []NodeRef) (string, error) {
	items := make([]any, len(nodes))
	for i, node := range nodes {
		items[i] = append(utils.Object{{Key: "candidate_id", Value: i}}, nodeRefObject(node)...)
	}
	return promptJSON(items)
}

func nodeRefObject(n NodeRef) utils.Object {
	return utils.Object{
		{Key: "uuid", Value: n.UUID},
		{Key: "name", Value: n.Name},
		{Key: "summary", Value: n.Summary},
	}
}

// nodeRefJSON renders one node entry as prompt JSON.
func nodeRefJSON(n NodeRef) (string, error) {
	return promptJSON(nodeRefObject(n))
}

// summaryEntitiesJSON renders the batch summary entity list as prompt
// JSON.
func summaryEntitiesJSON(entities []SummaryEntity) (string, error) {
	items := make([]any, len(entities))
	for i, e := range entities {
		items[i] = utils.Object{
			{Key: "name", Value: e.Name},
			{Key: "summary", Value: e.Summary},
		}
	}
	return promptJSON(items)
}

// episodeSummaryEntitiesJSON renders the episode-summary entity list as
// prompt JSON.
func episodeSummaryEntitiesJSON(entities []EpisodeSummaryEntity) (string, error) {
	items := make([]any, len(entities))
	for i, e := range entities {
		items[i] = utils.Object{
			{Key: "name", Value: e.Name},
			{Key: "existing_summary", Value: e.ExistingSummary},
		}
	}
	return promptJSON(items)
}

// nodeSummaryPairsJSON renders the summary pair list as prompt JSON.
func nodeSummaryPairsJSON(pairs []NodeSummaryPair) (string, error) {
	items := make([]any, len(pairs))
	for i, p := range pairs {
		items[i] = utils.Object{
			{Key: "uuid", Value: p.UUID},
			{Key: "summary", Value: p.Summary},
		}
	}
	return promptJSON(items)
}

// stringsJSON renders a plain string list as prompt JSON.
func stringsJSON(values []string) (string, error) {
	items := make([]any, len(values))
	for i, v := range values {
		items[i] = v
	}
	return promptJSON(items)
}

// runeLen counts string length in code points, matching the Python
// len() the attribute cap uses.
func runeLen(s string) int {
	return utf8.RuneCountInString(s)
}
