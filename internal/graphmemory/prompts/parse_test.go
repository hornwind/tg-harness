package prompts

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/pkg/logging"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

func TestParseSkipsMalformedReferencesWithWarn(t *testing.T) {
	t.Parallel()
	log := logging.GetLogger()
	raw := `{"extracted_entities": [
		{"name": "Lin Zhao", "entity_type_id": 0},
		{"entity_type_id": 1},
		{"name": 42, "entity_type_id": 1},
		{"name": "Rijksmuseum", "entity_type_id": "zero"},
		{"name": "Vondelpark", "entity_type_id": 2, "episode_indices": "none"}
	]}`
	out, err := ParseExtractNodes(raw, log)
	if err != nil {
		t.Fatalf("ParseExtractNodes failed on an item-malformed response: %v", err)
	}
	if len(out.Nodes) != 1 || out.Nodes[0].Name != "Lin Zhao" {
		t.Errorf("the one well-formed entity must survive, got %+v", out.Nodes)
	}
	if out.Nodes[0].EpisodeIndices == nil || out.Nodes[0].EpisodeIndices[0] != 0 {
		t.Errorf("absent episode indices must default to [0], got %v", out.Nodes[0].EpisodeIndices)
	}
	if out.Skipped != 4 {
		t.Errorf("Skipped = %d, want 4", out.Skipped)
	}

	edgeLog := logging.GetLogger()
	edgeRaw := `{"edges": [
		{"source_entity_name": "Lin Zhao", "target_entity_name": "Vondelpark", "relation_type": "PARKED_AT"},
		{"source_entity_name": "Lin Zhao", "target_entity_name": "Rijksmuseum", "relation_type": "VISITED", "fact": "Lin visited", "episode_indices": [0]}
	]}`
	edges, err := ParseExtractEdges(edgeRaw, edgeLog)
	if err != nil {
		t.Fatalf("ParseExtractEdges failed on an item-malformed response: %v", err)
	}
	if len(edges.Edges) != 1 || edges.Skipped != 1 {
		t.Errorf("Edges = %+v, Skipped = %d; want one kept edge and one skip", edges.Edges, edges.Skipped)
	}
}

// attrFieldSet mirrors the pinned descriptor fixture: industry and
// phones are optional, sector is required.
func attrFieldSet(t *testing.T) models.FieldSet {
	t.Helper()
	fs, err := models.NewFieldSet("OrganizationModel", []models.FieldDescriptor{
		{Name: "industry", Type: models.FieldString, Description: "Primary industry"},
		{Name: "phones", Type: models.FieldStringArray, Description: "Contact numbers"},
		{Name: "sector", Type: models.FieldString, Required: true, Description: "Retail or wholesale"},
	})
	if err != nil {
		t.Fatalf("cannot build the descriptor fixture set: %v", err)
	}
	return fs
}

func TestParseAttributesDropsOverCapNonRequired(t *testing.T) {
	t.Parallel()
	log := logging.GetLogger()
	overCap := strings.Repeat("x", AttributeMaxLength+1)
	raw := fmt.Sprintf(`{"industry": %q, "sector": "retail"}`, overCap)
	merged, err := ParseExtractAttributes(raw, attrFieldSet(t), false, models.Attributes{"industry": "bike shops"}, log)
	if err != nil {
		t.Fatalf("ParseExtractAttributes failed: %v", err)
	}
	if got := merged["industry"]; got != "bike shops" {
		t.Errorf("an over-cap non-required value must be dropped, restoring the prior under overlay; got %v", got)
	}

	// Replace mode with no prior: the dropped field simply disappears.
	merged, err = ParseExtractAttributes(raw, attrFieldSet(t), true, nil, log)
	if err != nil {
		t.Fatalf("ParseExtractAttributes failed: %v", err)
	}
	if _, present := merged["industry"]; present {
		t.Error("an over-cap non-required value with no prior must stay dropped in replace mode")
	}

	// Exactly at the cap the value survives: the cap is strict.
	atCap := strings.Repeat("x", AttributeMaxLength)
	raw = fmt.Sprintf(`{"industry": %q}`, atCap)
	merged, err = ParseExtractAttributes(raw, attrFieldSet(t), false, nil, log)
	if err != nil {
		t.Fatalf("ParseExtractAttributes failed: %v", err)
	}
	if merged["industry"] != atCap {
		t.Error("a value exactly at the cap must be kept")
	}
}

func TestParseAttributesRetainsOverCapRequired(t *testing.T) {
	t.Parallel()
	log := logging.GetLogger()
	overCap := strings.Repeat("y", AttributeMaxLength+1)
	raw := fmt.Sprintf(`{"sector": %q}`, overCap)
	merged, err := ParseExtractAttributes(raw, attrFieldSet(t), false, nil, log)
	if err != nil {
		t.Fatalf("ParseExtractAttributes failed: %v", err)
	}
	if merged["sector"] != overCap {
		t.Errorf("a required field's over-cap value must be retained, got %.20s...", merged["sector"])
	}
}

func TestParseAttributesAggregateListLengthCap(t *testing.T) {
	t.Parallel()
	log := logging.GetLogger()
	// Each item under the per-item cap, but together over
	// cap * multiplier: the aggregate budget drops the whole list.
	item := strings.Repeat("z", 100)
	list := make([]string, 21) // 2100 > 250 * 8
	for i := range list {
		list[i] = item
	}
	raw, err := json.Marshal(map[string]any{"phones": list})
	if err != nil {
		t.Fatal(err)
	}
	prior := models.Attributes{"phones": []any{"+31 20 555 0000"}}
	merged, err := ParseExtractAttributes(string(raw), attrFieldSet(t), false, prior, log)
	if err != nil {
		t.Fatalf("ParseExtractAttributes failed: %v", err)
	}
	if got := merged["phones"]; !reflect.DeepEqual(got, []any{"+31 20 555 0000"}) {
		t.Errorf("an over-aggregate list must be dropped whole, restoring the prior; got %v", got)
	}

	// At the aggregate cap exactly (2000) the list survives.
	atCap := make([]string, 20)
	for i := range atCap {
		atCap[i] = item
	}
	raw, err = json.Marshal(map[string]any{"phones": atCap})
	if err != nil {
		t.Fatal(err)
	}
	merged, err = ParseExtractAttributes(string(raw), attrFieldSet(t), true, nil, log)
	if err != nil {
		t.Fatalf("ParseExtractAttributes failed: %v", err)
	}
	if got, ok := merged["phones"].([]string); !ok || len(got) != 20 {
		t.Errorf("a list exactly at the aggregate cap must be kept, got %v", merged["phones"])
	}

	// A single over-cap item still trips the per-item cap first.
	overItem := []any{strings.Repeat("z", AttributeMaxLength+1), "short"}
	raw, err = json.Marshal(map[string]any{"phones": overItem})
	if err != nil {
		t.Fatal(err)
	}
	log2 := logging.GetLogger()
	merged, err = ParseExtractAttributes(string(raw), attrFieldSet(t), true, nil, log2)
	if err != nil {
		t.Fatalf("ParseExtractAttributes failed: %v", err)
	}
	if _, present := merged["phones"]; present {
		t.Error("a list with one over-cap item must be dropped on the per-item axis")
	}
}

func TestReplaceModeClearsOmittedFields(t *testing.T) {
	t.Parallel()
	log := logging.GetLogger()
	prior := models.Attributes{
		"industry": "bike shops",
		"phones":   []any{"+31 20 555 0000"},
		"sector":   "retail",
	}
	raw := `{"sector": "wholesale"}`
	merged, err := ParseExtractAttributes(raw, attrFieldSet(t), true, prior, log)
	if err != nil {
		t.Fatalf("ParseExtractAttributes failed: %v", err)
	}
	want := models.Attributes{"sector": "wholesale"}
	if !reflect.DeepEqual(merged, want) {
		t.Errorf("replace mode must clear omitted fields; got %v, want %v", merged, want)
	}

	// Cap-dropped fields are the one exception: they restore the prior
	// value even in replace mode.
	overCap := strings.Repeat("x", AttributeMaxLength+1)
	raw = fmt.Sprintf(`{"industry": %q, "sector": "wholesale"}`, overCap)
	merged, err = ParseExtractAttributes(raw, attrFieldSet(t), true, prior, log)
	if err != nil {
		t.Fatalf("ParseExtractAttributes failed: %v", err)
	}
	if merged["industry"] != "bike shops" {
		t.Errorf("a cap-dropped field must restore the prior value in replace mode; got %v", merged["industry"])
	}
}

func TestOverlayRetainsAbsentKeys(t *testing.T) {
	t.Parallel()
	log := logging.GetLogger()
	prior := models.Attributes{
		"industry": "bike shops",
		"phones":   []any{"+31 20 555 0000"},
		"sector":   "retail",
	}
	raw := `{"sector": "wholesale"}`
	merged, err := ParseExtractAttributes(raw, attrFieldSet(t), false, prior, log)
	if err != nil {
		t.Fatalf("ParseExtractAttributes failed: %v", err)
	}
	want := models.Attributes{
		"industry": "bike shops",
		"phones":   []any{"+31 20 555 0000"},
		"sector":   "wholesale",
	}
	if !reflect.DeepEqual(merged, want) {
		t.Errorf("overlay mode must retain absent prior keys; got %v, want %v", merged, want)
	}
	if !reflect.DeepEqual(prior["phones"], []any{"+31 20 555 0000"}) {
		t.Error("parsing must never mutate the prior attributes")
	}
}

func TestParseAttributesNullPreservationRule(t *testing.T) {
	t.Parallel()
	log := logging.GetLogger()
	prior := models.Attributes{"industry": "bike shops", "phones": []any{"+31 20 555 0000"}}
	raw := `{"industry": null, "phones": null, "sector": "retail"}`
	merged, err := ParseExtractAttributes(raw, attrFieldSet(t), false, prior, log)
	if err != nil {
		t.Fatalf("ParseExtractAttributes failed: %v", err)
	}
	if merged["industry"] != "bike shops" {
		t.Errorf("an explicit null must keep a known non-null prior value; got %v", merged["industry"])
	}
	if !reflect.DeepEqual(merged["phones"], []any{"+31 20 555 0000"}) {
		t.Errorf("an explicit null must keep a known non-null prior list; got %v", merged["phones"])
	}

	// Without a prior value the null stays null.
	merged, err = ParseExtractAttributes(raw, attrFieldSet(t), true, models.Attributes{}, log)
	if err != nil {
		t.Fatalf("ParseExtractAttributes failed: %v", err)
	}
	if v, present := merged["industry"]; !present || v != nil {
		t.Errorf("a null without a prior value must stay null; got %v (present %v)", v, present)
	}

	// A prior null does not resurrect anything either.
	merged, err = ParseExtractAttributes(`{"industry": null, "sector": "retail"}`, attrFieldSet(t), false, models.Attributes{"industry": nil}, log)
	if err != nil {
		t.Fatalf("ParseExtractAttributes failed: %v", err)
	}
	if v := merged["industry"]; v != nil {
		t.Errorf("a null over a null prior must stay null; got %v", v)
	}
}

// attributesFixture drives the parser against the pinned cap-and-merge
// case table.
type attributesFixture struct {
	Rule         string `json:"rule"`
	PerItemCap   int    `json:"per_item_cap"`
	AggregateCap int    `json:"aggregate_cap"`
	Cases        []struct {
		ID              string         `json:"id"`
		MergeMode       string         `json:"merge_mode"`
		Response        map[string]any `json:"response"`
		Prior           map[string]any `json:"prior"`
		ExpectedMerged  map[string]any `json:"expected_merged"`
		ExpectedDropped []string       `json:"expected_dropped"`
	} `json:"cases"`
}

// widenTypedSlices converts the typed slices the parser returns for
// known array fields back to the []any shape the JSON-decoded fixture
// expectations carry, so reflect.DeepEqual compares like shapes.
func widenTypedSlices(attrs models.Attributes) map[string]any {
	out := make(map[string]any, len(attrs))
	for k, v := range attrs {
		switch list := v.(type) {
		case []string:
			widened := make([]any, len(list))
			for i, s := range list {
				widened[i] = s
			}
			out[k] = widened
		case []int64:
			widened := make([]any, len(list))
			for i, n := range list {
				widened[i] = n
			}
			out[k] = widened
		case []float64:
			widened := make([]any, len(list))
			for i, f := range list {
				widened[i] = f
			}
			out[k] = widened
		case []bool:
			widened := make([]any, len(list))
			for i, b := range list {
				widened[i] = b
			}
			out[k] = widened
		default:
			out[k] = v
		}
	}
	return out
}

func TestParseAttributesFixtureCases(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "parity", "extraction", "attributes.json"))
	if err != nil {
		t.Fatalf("cannot read the attributes fixture: %v", err)
	}
	var fx attributesFixture
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatalf("the attributes fixture does not decode: %v", err)
	}
	if len(fx.Cases) == 0 {
		t.Fatal("the attributes fixture carries no cases")
	}
	if fx.PerItemCap != AttributeMaxLength || fx.AggregateCap != AttributeMaxLength*listTotalLengthMultiplier {
		t.Fatalf("the fixture caps drifted from the parser constants: fixture %d/%d, parser %d/%d",
			fx.PerItemCap, fx.AggregateCap, AttributeMaxLength, AttributeMaxLength*listTotalLengthMultiplier)
	}
	for _, c := range fx.Cases {
		response, err := json.Marshal(c.Response)
		if err != nil {
			t.Fatal(err)
		}
		prior := models.Attributes{}
		for k, v := range c.Prior {
			prior[k] = v
		}
		log := logging.GetLogger()
		merged, err := ParseExtractAttributes(string(response), attrFieldSet(t), c.MergeMode == "replace", prior, log)
		if err != nil {
			t.Errorf("case %s failed: %v", c.ID, err)
			continue
		}
		if !reflect.DeepEqual(widenTypedSlices(merged), c.ExpectedMerged) {
			t.Errorf("case %s merged mismatch:\n got  %#v\n want %#v", c.ID, widenTypedSlices(merged), c.ExpectedMerged)
		}
	}
}

// responseModelFixture drives every parser against the pinned response
// model case table.
type responseModelFixture struct {
	Cases []struct {
		ID    string          `json:"id"`
		Model string          `json:"model"`
		Input json.RawMessage `json:"input"`
		OK    bool            `json:"ok"`
	} `json:"cases"`
}

func TestParsersFixtureCases(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "parity", "extraction", "response_models.json"))
	if err != nil {
		t.Fatalf("cannot read the response model fixture: %v", err)
	}
	var fx responseModelFixture
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatalf("the response model fixture does not decode: %v", err)
	}
	if len(fx.Cases) == 0 {
		t.Fatal("the response model fixture carries no cases")
	}
	for _, c := range fx.Cases {
		// This case records the upstream contract that both idx lists are
		// required. Omission is accepted by design now, and the fixture
		// stays as the upstream record, so the case is not executed here;
		// the tolerance is asserted by TestParseDedupeEdgesAbsentLists.
		if c.ID == "dedupe_edges_missing_contradicted_facts" {
			continue
		}
		text := string(c.Input)
		log := logging.GetLogger()
		var parseErr error
		var skipped int
		switch c.Model {
		case "ExtractedEntities":
			var out ExtractedNodes
			out, parseErr = ParseExtractNodes(text, log)
			skipped = out.Skipped
			if parseErr == nil && c.OK {
				assertNodesParsed(t, c.ID, text, out)
			}
		case "ExtractedEdges":
			var out ExtractedEdges
			out, parseErr = ParseExtractEdges(text, log)
			skipped = out.Skipped
			if parseErr == nil && c.OK {
				assertEdgesParsed(t, c.ID, text, out)
			}
		case "CombinedExtraction":
			var out CombinedExtraction
			out, parseErr = ParseCombined(text, log)
			skipped = out.Skipped
			if parseErr == nil && c.OK {
				assertCombinedParsed(t, c.ID, text, out)
			}
		case "NodeResolutions":
			var out NodeResolutions
			out, parseErr = ParseDedupeNodes(text, log)
			skipped = out.Skipped
			if parseErr == nil && c.OK {
				assertResolutionsParsed(t, c.ID, text, out)
			}
		case "EdgeDuplicate":
			var out EdgeDuplicate
			out, parseErr = ParseDedupeEdges(text, log)
			if parseErr == nil && c.OK {
				assertEdgeDuplicateParsed(t, c.ID, text, out)
			}
		case "EdgeTimestamps":
			var out EdgeTimestamps
			out, parseErr = ParseEdgeTimestamps(text, log)
			if parseErr == nil && c.OK {
				assertTimestampsParsed(t, c.ID, text, out)
			}
		case "BatchEdgeTimestamps":
			var out []EdgeTimestamps
			out, parseErr = ParseEdgeTimestampsBatch(text, log)
			if parseErr == nil && c.OK {
				assertBatchTimestampsParsed(t, c.ID, text, out)
			}
		case "SummarizedEntities":
			var out SummarizedEntities
			out, parseErr = ParseSummarizeNodes(text, log)
			skipped = out.Skipped
			if parseErr == nil && c.OK {
				assertSummariesParsed(t, c.ID, text, out)
			}
		case "Summary":
			_, parseErr = ParseSummary(text, log)
		case "SummaryDescription":
			_, parseErr = ParseSummaryDescription(text, log)
		default:
			t.Fatalf("fixture model %q names no ported parser", c.Model)
		}
		if c.OK && parseErr != nil {
			t.Errorf("case %s must parse, got error: %v", c.ID, parseErr)
		}
		// A rejected response must never be silently fully accepted:
		// item-level rejects surface as warn-and-skip (a nonzero Skipped
		// count), response-shape rejects surface as errors. Downstream
		// branching depends on this split, so a case accepted with
		// neither signal is a contract break.
		if !c.OK && parseErr == nil && skipped == 0 {
			t.Errorf("case %s is rejected by the pinned response model but the parser accepted it with no error and no skipped items", c.ID)
		}
	}
}

// TestParseDedupeEdgesAbsentLists pins the absence-tolerant contract at
// the parser layer: an omitted idx list reads as nil (none), while a
// present empty array stays a non-nil zero-length slice.
func TestParseDedupeEdgesAbsentLists(t *testing.T) {
	t.Parallel()
	log := logging.GetLogger()
	cases := []struct {
		name    string
		raw     string
		wantDup []int64
		wantCon []int64
	}{
		{"both absent", `{}`, nil, nil},
		{"duplicate absent", `{"contradicted_facts": [3]}`, nil, []int64{3}},
		{"contradicted absent", `{"duplicate_facts": [0, 1]}`, []int64{0, 1}, nil},
		{"both present empty", `{"duplicate_facts": [], "contradicted_facts": []}`, []int64{}, []int64{}},
	}
	for _, c := range cases {
		got, err := ParseDedupeEdges(c.raw, log)
		if err != nil {
			t.Errorf("case %s must parse, got: %v", c.name, err)
			continue
		}
		if len(got.DuplicateFacts) != len(c.wantDup) || len(got.ContradictedFacts) != len(c.wantCon) {
			t.Errorf("case %s lists = %v/%v, want %v/%v", c.name, got.DuplicateFacts, got.ContradictedFacts, c.wantDup, c.wantCon)
		}
		if c.wantDup == nil && got.DuplicateFacts != nil {
			t.Errorf("case %s absent duplicate_facts must yield a nil slice, got %v", c.name, got.DuplicateFacts)
		}
		if c.wantCon == nil && got.ContradictedFacts != nil {
			t.Errorf("case %s absent contradicted_facts must yield a nil slice, got %v", c.name, got.ContradictedFacts)
		}
		if c.wantDup != nil && got.DuplicateFacts == nil {
			t.Errorf("case %s present duplicate_facts must yield a non-nil slice", c.name)
		}
		if c.wantCon != nil && got.ContradictedFacts == nil {
			t.Errorf("case %s present contradicted_facts must yield a non-nil slice", c.name)
		}
		for i, want := range c.wantDup {
			if got.DuplicateFacts[i] != want {
				t.Errorf("case %s duplicate idx %d = %d, want %d", c.name, i, got.DuplicateFacts[i], want)
			}
		}
		for i, want := range c.wantCon {
			if got.ContradictedFacts[i] != want {
				t.Errorf("case %s contradicted idx %d = %d, want %d", c.name, i, got.ContradictedFacts[i], want)
			}
		}
	}
}

// TestParseDedupeEdgesRejectsPresentWrongTypes pins that absence
// tolerance did not loosen present values: containers, null, fractional
// and non-numeric elements stay validation errors, and the wording no
// longer claims a present field is missing.
func TestParseDedupeEdgesRejectsPresentWrongTypes(t *testing.T) {
	t.Parallel()
	log := logging.GetLogger()
	cases := []struct {
		name string
		raw  string
	}{
		{"duplicate string", `{"duplicate_facts": "none", "contradicted_facts": []}`},
		{"duplicate object", `{"duplicate_facts": {}, "contradicted_facts": []}`},
		{"duplicate number", `{"duplicate_facts": 1, "contradicted_facts": []}`},
		{"duplicate null", `{"duplicate_facts": null, "contradicted_facts": []}`},
		{"contradicted string", `{"duplicate_facts": [], "contradicted_facts": "none"}`},
		{"contradicted null", `{"duplicate_facts": [], "contradicted_facts": null}`},
		{"fractional element", `{"duplicate_facts": [1.5], "contradicted_facts": []}`},
		{"non-numeric element", `{"duplicate_facts": [0, "one"], "contradicted_facts": []}`},
	}
	for _, c := range cases {
		_, err := ParseDedupeEdges(c.raw, log)
		if err == nil {
			t.Errorf("case %s must be rejected by the parser", c.name)
			continue
		}
		ge, ok := errors.AsType[*grapherr.Error](err)
		if !ok || ge.Kind != grapherr.KindValidation {
			t.Errorf("case %s error is not a validation error: %v", c.name, err)
		}
		if strings.Contains(err.Error(), "missing") {
			t.Errorf("case %s error still claims the field is missing: %v", c.name, err)
		}
	}
}

// decodeObject must accept exactly one JSON object: a single Decoder
// Decode in the UseNumber branch stops at the end of the first value and
// would otherwise admit trailing content that json.Unmarshal (the other
// branch) and Python's json.loads both reject. Both branches must keep
// agreeing on every input shape.
func TestDecodeObjectRejectsTrailingContent(t *testing.T) {
	t.Parallel()
	cases := []struct {
		id        string
		raw       string
		useNumber bool
		ok        bool
	}{
		{"single-object-default", `{"a": 1}`, false, true},
		{"single-object-numbers", `{"a": 1}`, true, true},
		{"trailing-whitespace-numbers", "{\"a\": 1}\n  ", true, true},
		{"trailing-json-value-default", `{"a": 1} {"b": 2}`, false, false},
		{"trailing-json-value-numbers", `{"a": 1} {"b": 2}`, true, false},
		{"trailing-garbage-default", `{"a": 1} garbage`, false, false},
		{"trailing-garbage-numbers", `{"a": 1} garbage`, true, false},
		{"empty-default", ``, false, false},
		{"empty-numbers", ``, true, false},
	}
	for _, c := range cases {
		obj, err := decodeObject(c.raw, opParseAttributes, c.useNumber)
		if c.ok && err != nil {
			t.Errorf("case %s must decode, got error: %v", c.id, err)
			continue
		}
		if !c.ok && err == nil {
			t.Errorf("case %s must be rejected, decoded %+v", c.id, obj)
		}
	}
}

// decodeInput re-decodes a fixture input fragment into generic values.
func decodeInput(t *testing.T, id string, text string) map[string]any {
	t.Helper()
	var top map[string]any
	if err := json.Unmarshal([]byte(text), &top); err != nil {
		t.Fatalf("case %s input does not decode: %v", id, err)
	}
	return top
}

func assertNodesParsed(t *testing.T, id string, text string, out ExtractedNodes) {
	t.Helper()
	want := decodeInput(t, id, text)["extracted_entities"].([]any)
	if len(out.Nodes) != len(want) {
		t.Fatalf("case %s: parsed %d nodes, want %d", id, len(out.Nodes), len(want))
	}
	for i, raw := range want {
		w := raw.(map[string]any)
		got := out.Nodes[i]
		if got.Name != w["name"] {
			t.Errorf("case %s node %d name = %q, want %v", id, i, got.Name, w["name"])
		}
		if float64(got.EntityTypeID) != w["entity_type_id"] {
			t.Errorf("case %s node %d type id = %d, want %v", id, i, got.EntityTypeID, w["entity_type_id"])
		}
		indices, ok := w["episode_indices"].([]any)
		if !ok {
			indices = []any{float64(0)}
		}
		if len(got.EpisodeIndices) != len(indices) {
			t.Fatalf("case %s node %d indices = %v, want %v", id, i, got.EpisodeIndices, indices)
		}
		for j, idx := range indices {
			if float64(got.EpisodeIndices[j]) != idx {
				t.Errorf("case %s node %d index %d = %d, want %v", id, i, j, got.EpisodeIndices[j], idx)
			}
		}
	}
}

func assertEdgesParsed(t *testing.T, id string, text string, out ExtractedEdges) {
	t.Helper()
	want := decodeInput(t, id, text)["edges"].([]any)
	if len(out.Edges) != len(want) {
		t.Fatalf("case %s: parsed %d edges, want %d", id, len(out.Edges), len(want))
	}
	for i, raw := range want {
		w := raw.(map[string]any)
		got := out.Edges[i]
		if got.SourceEntityName != w["source_entity_name"] || got.TargetEntityName != w["target_entity_name"] {
			t.Errorf("case %s edge %d endpoints = %q/%q", id, i, got.SourceEntityName, got.TargetEntityName)
		}
		if got.RelationType != w["relation_type"] || got.Fact != w["fact"] {
			t.Errorf("case %s edge %d relation/fact mismatch", id, i)
		}
		if got.ValidAt != nullToEmpty(w["valid_at"]) || got.InvalidAt != nullToEmpty(w["invalid_at"]) {
			t.Errorf("case %s edge %d timestamps = %q/%q", id, i, got.ValidAt, got.InvalidAt)
		}
	}
}

// nullToEmpty maps a decoded absent-or-null timestamp to the empty
// string the parser carries.
func nullToEmpty(v any) string {
	s, _ := v.(string)
	return s
}

func assertCombinedParsed(t *testing.T, id string, text string, out CombinedExtraction) {
	t.Helper()
	top := decodeInput(t, id, text)
	wantNodes := top["extracted_entities"].([]any)
	if len(out.Nodes) != len(wantNodes) {
		t.Fatalf("case %s: parsed %d nodes, want %d", id, len(out.Nodes), len(wantNodes))
	}
	wantEdges := top["edges"].([]any)
	if len(out.Edges) != len(wantEdges) {
		t.Fatalf("case %s: parsed %d edges, want %d", id, len(out.Edges), len(wantEdges))
	}
	for i, raw := range wantEdges {
		w := raw.(map[string]any)
		indices, ok := w["episode_indices"].([]any)
		if !ok {
			indices = []any{float64(0)}
		}
		got := out.Edges[i]
		if len(got.EpisodeIndices) != len(indices) {
			t.Fatalf("case %s edge %d indices = %v, want %v", id, i, got.EpisodeIndices, indices)
		}
		for j, idx := range indices {
			if float64(got.EpisodeIndices[j]) != idx {
				t.Errorf("case %s edge %d index %d = %d, want %v", id, i, j, got.EpisodeIndices[j], idx)
			}
		}
	}
}

func assertResolutionsParsed(t *testing.T, id string, text string, out NodeResolutions) {
	t.Helper()
	want := decodeInput(t, id, text)["entity_resolutions"].([]any)
	if len(out.Resolutions) != len(want) {
		t.Fatalf("case %s: parsed %d resolutions, want %d", id, len(out.Resolutions), len(want))
	}
	for i, raw := range want {
		w := raw.(map[string]any)
		got := out.Resolutions[i]
		if float64(got.ID) != w["id"] || got.Name != w["name"] ||
			float64(got.DuplicateCandidateID) != w["duplicate_candidate_id"] {
			t.Errorf("case %s resolution %d = %+v, want %v", id, i, got, w)
		}
	}
}

func assertEdgeDuplicateParsed(t *testing.T, id string, text string, out EdgeDuplicate) {
	t.Helper()
	top := decodeInput(t, id, text)
	duplicates := top["duplicate_facts"].([]any)
	contradicted := top["contradicted_facts"].([]any)
	if len(out.DuplicateFacts) != len(duplicates) || len(out.ContradictedFacts) != len(contradicted) {
		t.Fatalf("case %s: idx lists %v/%v", id, out.DuplicateFacts, out.ContradictedFacts)
	}
	for i, idx := range duplicates {
		if float64(out.DuplicateFacts[i]) != idx {
			t.Errorf("case %s duplicate idx %d = %d, want %v", id, i, out.DuplicateFacts[i], idx)
		}
	}
	for i, idx := range contradicted {
		if float64(out.ContradictedFacts[i]) != idx {
			t.Errorf("case %s contradicted idx %d = %d, want %v", id, i, out.ContradictedFacts[i], idx)
		}
	}
}

func assertTimestampsParsed(t *testing.T, id string, text string, out EdgeTimestamps) {
	t.Helper()
	top := decodeInput(t, id, text)
	if out.ValidAt != nullToEmpty(top["valid_at"]) || out.InvalidAt != nullToEmpty(top["invalid_at"]) {
		t.Errorf("case %s timestamps = %q/%q", id, out.ValidAt, out.InvalidAt)
	}
}

func assertBatchTimestampsParsed(t *testing.T, id string, text string, out []EdgeTimestamps) {
	t.Helper()
	want := decodeInput(t, id, text)["timestamps"].([]any)
	if len(out) != len(want) {
		t.Fatalf("case %s: parsed %d entries, want %d", id, len(out), len(want))
	}
	for i, raw := range want {
		w := raw.(map[string]any)
		if out[i].ValidAt != nullToEmpty(w["valid_at"]) || out[i].InvalidAt != nullToEmpty(w["invalid_at"]) {
			t.Errorf("case %s entry %d = %q/%q", id, i, out[i].ValidAt, out[i].InvalidAt)
		}
	}
}

func assertSummariesParsed(t *testing.T, id string, text string, out SummarizedEntities) {
	t.Helper()
	want := decodeInput(t, id, text)["summaries"].([]any)
	if len(out.Summaries) != len(want) {
		t.Fatalf("case %s: parsed %d summaries, want %d", id, len(out.Summaries), len(want))
	}
	for i, raw := range want {
		w := raw.(map[string]any)
		if out.Summaries[i].Name != w["name"] || out.Summaries[i].Summary != w["summary"] {
			t.Errorf("case %s summary %d = %+v, want %v", id, i, out.Summaries[i], w)
		}
	}
}

// episodeUUIDFixture drives the index-to-uuid resolution rule.
type episodeUUIDFixture struct {
	UUIDs []string `json:"episode_uuids_in_order"`
	Cases []struct {
		ID                  string     `json:"id"`
		EpisodeUUIDsPerFact [][]string `json:"episode_uuids_per_fact"`
	} `json:"cases"`
}

func TestEpisodeUUIDsFixtureCases(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "parity", "extraction", "episode_uuid_mapping.json"))
	if err != nil {
		t.Fatalf("cannot read the episode uuid fixture: %v", err)
	}
	var fx episodeUUIDFixture
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatalf("the episode uuid fixture does not decode: %v", err)
	}

	// The combined-extraction fixture carries the per-fact episode
	// indices the resolution consumes; join the two tables by case id.
	responses := fixtureCasesByID(t, "../testdata/parity/extraction/response_models.json")
	for _, c := range fx.Cases {
		response, ok := responses[c.ID]
		if !ok {
			t.Fatalf("uuid fixture case %q has no combined-extraction response", c.ID)
		}
		out, err := ParseCombined(response, logging.GetLogger())
		if err != nil {
			t.Fatalf("case %s does not parse: %v", c.ID, err)
		}
		if len(out.Edges) != len(c.EpisodeUUIDsPerFact) {
			t.Fatalf("case %s: %d facts, %d expected uuid lists", c.ID, len(out.Edges), len(c.EpisodeUUIDsPerFact))
		}
		for i, want := range c.EpisodeUUIDsPerFact {
			got := EpisodeUUIDs(out.Edges[i].EpisodeIndices, fx.UUIDs)
			if !reflect.DeepEqual(got, want) {
				t.Errorf("case %s fact %d uuids = %v, want %v", c.ID, i, got, want)
			}
		}
	}
}

// fixtureCasesByID returns the raw response text of every fixture case
// keyed by its id.
func fixtureCasesByID(t *testing.T, path string) map[string]string {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("cannot read the response model fixture: %v", err)
	}
	var fx responseModelFixture
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatalf("the response model fixture does not decode: %v", err)
	}
	out := make(map[string]string, len(fx.Cases))
	for _, c := range fx.Cases {
		out[c.ID] = string(c.Input)
	}
	return out
}

// typedFieldSet declares one field of each of the eight descriptor
// kinds, all optional.
func typedFieldSet(t *testing.T) models.FieldSet {
	t.Helper()
	fs, err := models.NewFieldSet("TypedModel", []models.FieldDescriptor{
		{Name: "label", Type: models.FieldString},
		{Name: "age", Type: models.FieldInt},
		{Name: "score", Type: models.FieldFloat},
		{Name: "active", Type: models.FieldBool},
		{Name: "tags", Type: models.FieldStringArray},
		{Name: "levels", Type: models.FieldIntArray},
		{Name: "scores", Type: models.FieldFloatArray},
		{Name: "flags", Type: models.FieldBoolArray},
	})
	if err != nil {
		t.Fatalf("cannot build the typed descriptor set: %v", err)
	}
	return fs
}

// TestParseAttributesConvertsDescriptorTypes pins the descriptor-typed
// conversion: valid JSON values for every field kind reach the caller
// as the canonical Go types the descriptors pin, so descriptor
// validation accepts a well-formed response end to end.
func TestParseAttributesConvertsDescriptorTypes(t *testing.T) {
	t.Parallel()
	raw := `{
		"label": "core",
		"age": 42,
		"score": 4.5,
		"active": true,
		"tags": ["a", "b"],
		"levels": [1, -2],
		"scores": [0.5, -1e-7],
		"flags": [true, false]
	}`
	merged, err := ParseExtractAttributes(raw, typedFieldSet(t), false, nil, logging.GetLogger())
	if err != nil {
		t.Fatalf("a response valid for every field kind must parse: %v", err)
	}
	if merged["label"] != "core" || merged["age"] != int64(42) || merged["score"] != float64(4.5) || merged["active"] != true {
		t.Errorf("scalar conversions are wrong: label=%#v age=%#v score=%#v active=%#v",
			merged["label"], merged["age"], merged["score"], merged["active"])
	}
	if want := []string{"a", "b"}; !reflect.DeepEqual(merged["tags"], want) {
		t.Errorf("tags = %#v, want %#v", merged["tags"], want)
	}
	if want := []int64{1, -2}; !reflect.DeepEqual(merged["levels"], want) {
		t.Errorf("levels = %#v, want %#v", merged["levels"], want)
	}
	if want := []float64{0.5, -1e-7}; !reflect.DeepEqual(merged["scores"], want) {
		t.Errorf("scores = %#v, want %#v", merged["scores"], want)
	}
	if want := []bool{true, false}; !reflect.DeepEqual(merged["flags"], want) {
		t.Errorf("flags = %#v, want %#v", merged["flags"], want)
	}
	if err := typedFieldSet(t).Validate(merged); err != nil {
		t.Errorf("the converted values must satisfy descriptor validation: %v", err)
	}
}

// TestParseAttributesConvertsEmptyArrays pins the empty-array shape of
// every array kind: the caller receives typed empty slices, never the
// decoder's []any.
func TestParseAttributesConvertsEmptyArrays(t *testing.T) {
	t.Parallel()
	raw := `{"tags": [], "levels": [], "scores": [], "flags": []}`
	merged, err := ParseExtractAttributes(raw, typedFieldSet(t), true, nil, logging.GetLogger())
	if err != nil {
		t.Fatalf("empty arrays must parse: %v", err)
	}
	for field, want := range map[string]any{
		"tags":   []string{},
		"levels": []int64{},
		"scores": []float64{},
		"flags":  []bool{},
	} {
		if !reflect.DeepEqual(merged[field], want) {
			t.Errorf("%s = %#v, want %#v", field, merged[field], want)
		}
	}
}

// TestParseAttributesIntBounds pins integer precision and range: the
// int64 bounds survive exactly, and fractional or out-of-range numbers
// fail with a validation error naming the field.
func TestParseAttributesIntBounds(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		raw  string
		want int64
	}{
		{"min bound", `{"age": -9223372036854775808}`, math.MinInt64},
		{"max bound", `{"age": 9223372036854775807}`, math.MaxInt64},
		{"past float mantissa width", `{"age": 9007199254740993}`, 9007199254740993},
		{"integral exponent notation", `{"age": 1e2}`, 100},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			merged, err := ParseExtractAttributes(c.raw, typedFieldSet(t), true, nil, logging.GetLogger())
			if err != nil {
				t.Fatalf("an in-range integer must parse: %v", err)
			}
			if merged["age"] != c.want {
				t.Errorf("age = %#v, want %#v", merged["age"], c.want)
			}
		})
	}
	bad := []struct {
		name string
		raw  string
		want string
	}{
		{"fractional", `{"age": 42.5}`, "not an integer"},
		{"overflow above", `{"age": 9223372036854775808}`, "outside the int64 range"},
		{"overflow below", `{"age": -9223372036854775809}`, "outside the int64 range"},
		{"overflow via exponent", `{"age": 1e19}`, "outside the int64 range"},
		{"string for integer", `{"age": "42"}`, "descriptor declares integer"},
	}
	for _, c := range bad {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			_, err := ParseExtractAttributes(c.raw, typedFieldSet(t), true, nil, logging.GetLogger())
			assertAttributeValidationError(t, err, c.want)
		})
	}
}

// TestParseAttributesRejectsMismatchedValues pins the validation errors
// for known fields whose JSON kind contradicts the descriptor, including
// array elements, and for float overflow.
func TestParseAttributesRejectsMismatchedValues(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		raw  string
		want string
	}{
		{"number for string", `{"label": 7}`, "descriptor declares string"},
		{"bool for number", `{"score": true}`, "descriptor declares number"},
		{"string for bool", `{"active": "yes"}`, "descriptor declares boolean"},
		{"scalar for array", `{"tags": "a"}`, "descriptor declares string[]"},
		{"mixed array", `{"tags": ["a", 1]}`, "element 1 of field \"tags\""},
		{"null array element", `{"levels": [1, null]}`, "element 1 of field \"levels\""},
		{"float overflow", `{"score": 1e999}`, "overflows the finite number range"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			_, err := ParseExtractAttributes(c.raw, typedFieldSet(t), true, nil, logging.GetLogger())
			assertAttributeValidationError(t, err, c.want)
		})
	}
}

// TestParseAttributesPreservesNullAndAbsent pin the null and absence
// semantics through the conversion pass: explicit nulls stay null
// without a prior, absent fields stay absent, and prior values ride
// along untouched in overlay mode.
func TestParseAttributesPreservesNullAndAbsent(t *testing.T) {
	t.Parallel()
	log := logging.GetLogger()
	prior := models.Attributes{"age": int64(7), "tags": []string{"old"}}
	merged, err := ParseExtractAttributes(`{"age": null, "active": false}`, typedFieldSet(t), false, prior, log)
	if err != nil {
		t.Fatalf("a null over a prior value must parse: %v", err)
	}
	if v := merged["age"]; v != int64(7) {
		t.Errorf("an explicit null must keep the known non-null prior value, got %#v", v)
	}
	if v := merged["tags"]; !reflect.DeepEqual(v, []string{"old"}) {
		t.Errorf("an absent field must keep its prior value, got %#v", v)
	}
	if v := merged["active"]; v != false {
		t.Errorf("active = %#v, want false", v)
	}

	merged, err = ParseExtractAttributes(`{"age": null}`, typedFieldSet(t), true, nil, log)
	if err != nil {
		t.Fatalf("a null without a prior value must parse: %v", err)
	}
	if v, present := merged["age"]; !present || v != nil {
		t.Errorf("a null without a prior value must stay null, got %#v (present %v)", v, present)
	}
	if _, present := merged["tags"]; present {
		t.Error("a field the response omits must stay absent in replace mode")
	}
}

// TestParseAttributesNormalizesUnknownFields pins the unknown-field
// pass-through: numbers keep the generic decoder's float64 shape and
// arrays stay []any, matching the upstream extra-ignore behavior.
func TestParseAttributesNormalizesUnknownFields(t *testing.T) {
	t.Parallel()
	raw := `{"label": "core", "rank": 3, "nested": [1, 2.5], "keep": "text"}`
	merged, err := ParseExtractAttributes(raw, typedFieldSet(t), true, nil, logging.GetLogger())
	if err != nil {
		t.Fatalf("unknown fields must pass through: %v", err)
	}
	if merged["rank"] != float64(3) {
		t.Errorf("an unknown-field integer must keep the generic float64 shape, got %#v", merged["rank"])
	}
	if want := []any{float64(1), float64(2.5)}; !reflect.DeepEqual(merged["nested"], want) {
		t.Errorf("nested = %#v, want %#v", merged["nested"], want)
	}
	if merged["keep"] != "text" {
		t.Errorf("keep = %#v, want text", merged["keep"])
	}
}

// assertAttributeValidationError fails unless err is a Validation-kind
// error carrying want.
func assertAttributeValidationError(t *testing.T, err error, want string) {
	t.Helper()
	if err == nil {
		t.Fatalf("the malformed response must fail, want an error containing %q", want)
	}
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok {
		t.Fatalf("%v is not a *grapherr.Error", err)
	}
	if ge.Kind != grapherr.KindValidation {
		t.Errorf("%v has kind %v, want KindValidation", err, ge.Kind)
	}
	if !strings.Contains(err.Error(), want) {
		t.Errorf("the error does not contain %q: %v", want, err)
	}
}

// Boundary magnitudes pinned by their float64 bit patterns, so the
// expectations name the represented value instead of recomputing it from the
// input lexeme under test.
const (
	bitsTwoPow53MinusOne = 0x433FFFFFFFFFFFFF
	bitsTwoPow53         = 0x4340000000000000
	bitsMinInt64         = 0xC3E0000000000000
	bitsTwoPow63         = 0x43E0000000000000
)

// TestBoundaryKnownInt covers the known-integer column of the width matrix:
// the full signed 64-bit range reaches the caller exactly, and only the value
// past MaxInt64 is rejected.
func TestBoundaryKnownInt(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name    string
		raw     string
		want    int64
		wantErr string
	}{
		{name: "2^53-1", raw: `{"age": 9007199254740991}`, want: 9007199254740991},
		{name: "2^53", raw: `{"age": 9007199254740992}`, want: 9007199254740992},
		{name: "2^53+1", raw: `{"age": 9007199254740993}`, want: 9007199254740993},
		{name: "MinInt64", raw: `{"age": -9223372036854775808}`, want: math.MinInt64},
		{name: "MaxInt64", raw: `{"age": 9223372036854775807}`, want: math.MaxInt64},
		{name: "MaxInt64+1", raw: `{"age": 9223372036854775808}`, wantErr: "outside the int64 range"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			merged, err := ParseExtractAttributes(c.raw, typedFieldSet(t), true, nil, logging.GetLogger())
			if c.wantErr != "" {
				assertAttributeValidationError(t, err, c.wantErr)
				return
			}
			if err != nil {
				t.Fatalf("an in-range integer must parse: %v", err)
			}
			if got := merged["age"]; got != c.want {
				t.Errorf("age = %#v, want %#v", got, c.want)
			}
		})
	}
}

// TestBoundaryKnownFloat covers the known-float column of the width matrix:
// the float domain is wider than signed64, so every lexeme is accepted and
// the two values past 2^53 round to their pinned nearest float64 instead of
// being rejected.
func TestBoundaryKnownFloat(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		raw  string
		bits uint64
	}{
		{name: "2^53-1", raw: `{"score": 9007199254740991}`, bits: bitsTwoPow53MinusOne},
		{name: "2^53", raw: `{"score": 9007199254740992}`, bits: bitsTwoPow53},
		{name: "2^53+1", raw: `{"score": 9007199254740993}`, bits: bitsTwoPow53},
		{name: "MinInt64", raw: `{"score": -9223372036854775808}`, bits: bitsMinInt64},
		{name: "MaxInt64", raw: `{"score": 9223372036854775807}`, bits: bitsTwoPow63},
		{name: "MaxInt64+1", raw: `{"score": 9223372036854775808}`, bits: bitsTwoPow63},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			merged, err := ParseExtractAttributes(c.raw, typedFieldSet(t), true, nil, logging.GetLogger())
			if err != nil {
				t.Fatalf("a known float field accepts every finite lexeme: %v", err)
			}
			got, ok := merged["score"].(float64)
			if !ok {
				t.Fatalf("score has Go type %T, want float64", merged["score"])
			}
			if bits := math.Float64bits(got); bits != c.bits {
				t.Errorf("score bits = %#x, want %#x", bits, c.bits)
			}
		})
	}
}

// TestBoundaryUnclaimed covers the unclaimed-number column of the width
// matrix: an unclaimed integer lexeme keeps the generic float64 profile only
// when the conversion is exact, because silently rounding it would change
// the extracted value. Float-syntax lexemes stay accepted: only integer
// lexemes carry the exactness gate.
func TestBoundaryUnclaimed(t *testing.T) {
	t.Parallel()
	accepted := []struct {
		name string
		raw  string
		bits uint64
	}{
		{name: "2^53-1", raw: `{"x": 9007199254740991}`, bits: bitsTwoPow53MinusOne},
		{name: "2^53", raw: `{"x": 9007199254740992}`, bits: bitsTwoPow53},
		{name: "MinInt64", raw: `{"x": -9223372036854775808}`, bits: bitsMinInt64},
	}
	for _, c := range accepted {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			merged, err := ParseExtractAttributes(c.raw, typedFieldSet(t), true, nil, logging.GetLogger())
			if err != nil {
				t.Fatalf("an exactly representable unclaimed number must parse: %v", err)
			}
			got, ok := merged["x"].(float64)
			if !ok {
				t.Fatalf("x has Go type %T, want float64", merged["x"])
			}
			if bits := math.Float64bits(got); bits != c.bits {
				t.Errorf("x bits = %#x, want %#x", bits, c.bits)
			}
		})
	}

	rejected := []struct {
		name string
		raw  string
		want string
	}{
		{name: "2^53+1", raw: `{"x": 9007199254740993}`, want: "not exactly representable as a float64 number"},
		{name: "MaxInt64", raw: `{"x": 9223372036854775807}`, want: "not exactly representable as a float64 number"},
		{name: "MaxInt64+1", raw: `{"x": 9223372036854775808}`, want: "outside the signed 64-bit range"},
	}
	for _, c := range rejected {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			merged, err := ParseExtractAttributes(c.raw, typedFieldSet(t), true, nil, logging.GetLogger())
			if err == nil {
				t.Fatalf("the lexeme must be rejected (%s), but it parsed and stored %#v for x: the silent rounding changes the extracted value", c.want, merged["x"])
			}
			assertAttributeValidationError(t, err, c.want)
		})
	}

	t.Run("float-syntax wide value stays accepted", func(t *testing.T) {
		t.Parallel()
		merged, err := ParseExtractAttributes(`{"x": 9.3e18}`, typedFieldSet(t), true, nil, logging.GetLogger())
		if err != nil {
			t.Fatalf("a float-syntax lexeme carries no exactness gate: %v", err)
		}
		if got, ok := merged["x"].(float64); !ok || got != 9.3e18 {
			t.Errorf("x = %#v, want the float64 9.3e18", merged["x"])
		}
	})
}

// newObservedLogger returns a logger whose records a test can inspect.
func newObservedLogger() (*logging.Logger, *observer.ObservedLogs) {
	core, logs := observer.New(zapcore.DebugLevel)
	return &logging.Logger{SugaredLogger: zap.New(core).Sugar()}, logs
}

// edgePropertyDescription returns one edge schema property's description.
func edgePropertyDescription(t *testing.T, name string) string {
	t.Helper()
	for _, property := range ExtractedEdgesSchema().Defs[0].Properties {
		if property.Name == name {
			return property.Description
		}
	}
	t.Fatalf("the edge schema has no %q property", name)
	return ""
}

// entityPropertyDescription returns one entity schema property's description.
func entityPropertyDescription(t *testing.T, name string) string {
	t.Helper()
	for _, property := range ExtractedEntitiesSchema().Defs[0].Properties {
		if property.Name == name {
			return property.Description
		}
	}
	t.Fatalf("the entity schema has no %q property", name)
	return ""
}

func TestParseExtractEdgesClassifiesDescriptionEcho(t *testing.T) {
	t.Parallel()
	log, logs := newObservedLogger()
	echoed := edgePropertyDescription(t, "fact")
	raw := fmt.Sprintf(`{"edges":[
		{"source_entity_name":"Alice","target_entity_name":"Bob","relation_type":"CONGRATULATED","fact":"Alice congratulated Bob","episode_indices":[0]},
		{"source_entity_name":"Alice","target_entity_name":"Carol","relation_type":"VISITED","fact":%q,"episode_indices":[0]}
	]}`, echoed)
	out, err := ParseExtractEdges(raw, log)
	if err != nil {
		t.Fatalf("ParseExtractEdges failed: %v", err)
	}
	if len(out.Edges) != 1 || out.Edges[0].Fact != "Alice congratulated Bob" {
		t.Errorf("the one non-echo edge must survive, got %+v", out.Edges)
	}
	if out.Skipped != 1 {
		t.Errorf("Skipped = %d, want 1", out.Skipped)
	}
	entries := logs.FilterMessage(echoDropLogMsg).All()
	if len(entries) != 1 {
		t.Fatalf("echo classification records = %d, want 1", len(entries))
	}
	fields := entries[0].ContextMap()
	if fields["op"] != opParseEdges {
		t.Errorf("op = %v, want %q", fields["op"], opParseEdges)
	}
	if fields["index"] != int64(1) {
		t.Errorf("index = %v, want 1", fields["index"])
	}
	if fields["field"] != "fact" {
		t.Errorf("field = %v, want fact", fields["field"])
	}
	if _, present := fields["name"]; present {
		t.Errorf("the echo classification must not log a name field, got %v", fields)
	}
}

func TestParseExtractNodesClassifiesDescriptionEcho(t *testing.T) {
	t.Parallel()
	log, logs := newObservedLogger()
	echoed := entityPropertyDescription(t, "name")
	raw := fmt.Sprintf(`{"extracted_entities":[
		{"name":"Alice","entity_type_id":0},
		{"name":%q,"entity_type_id":1}
	]}`, echoed)
	out, err := ParseExtractNodes(raw, log)
	if err != nil {
		t.Fatalf("ParseExtractNodes failed: %v", err)
	}
	if len(out.Nodes) != 1 || out.Nodes[0].Name != "Alice" {
		t.Errorf("the one non-echo node must survive, got %+v", out.Nodes)
	}
	if out.Skipped != 1 {
		t.Errorf("Skipped = %d, want 1", out.Skipped)
	}
	entries := logs.FilterMessage(echoDropLogMsg).All()
	if len(entries) != 1 {
		t.Fatalf("echo classification records = %d, want 1", len(entries))
	}
	fields := entries[0].ContextMap()
	if fields["op"] != opParseNodes {
		t.Errorf("op = %v, want %q", fields["op"], opParseNodes)
	}
	if fields["index"] != int64(1) {
		t.Errorf("index = %v, want 1", fields["index"])
	}
	if fields["field"] != "name" {
		t.Errorf("field = %v, want name", fields["field"])
	}
	if _, present := fields["name"]; present {
		t.Errorf("the echo classification must not log a name field, got %v", fields)
	}
}

func TestEchoClassificationLoggingContract(t *testing.T) {
	t.Parallel()
	log, logs := newObservedLogger()
	echoed := entityPropertyDescription(t, "name")
	raw := fmt.Sprintf(`{"extracted_entities":[{"name":%q,"entity_type_id":0}]}`, echoed)
	if _, err := ParseExtractNodes(raw, log); err != nil {
		t.Fatalf("ParseExtractNodes failed: %v", err)
	}
	entries := logs.FilterMessage(echoDropLogMsg).All()
	if len(entries) != 1 {
		t.Fatalf("echo classification records = %d, want 1", len(entries))
	}
	fields := entries[0].ContextMap()
	if len(fields) != 4 {
		t.Errorf("the record carries %d fields, want exactly op/index/field/echo_count: %v", len(fields), fields)
	}
	for _, key := range []string{"op", "index", "field", "echo_count"} {
		if _, present := fields[key]; !present {
			t.Errorf("the record is missing the %q field: %v", key, fields)
		}
	}
	if _, present := fields["name"]; present {
		t.Errorf("the record must not carry a name field: %v", fields)
	}
	for key, value := range fields {
		if text, ok := value.(string); ok && text == echoed {
			t.Errorf("field %q carries the echoed description text; only identities and counts may be logged", key)
		}
	}
	if _, ok := fields["echo_count"].(int64); !ok {
		t.Errorf("echo_count = %v (%T), want an integer count", fields["echo_count"], fields["echo_count"])
	}
}

func TestParseExtractNodesKeepsNonEchoValues(t *testing.T) {
	t.Parallel()
	log, logs := newObservedLogger()
	raw := `{"extracted_entities":[{"name":"Alice","entity_type_id":0}]}`
	out, err := ParseExtractNodes(raw, log)
	if err != nil {
		t.Fatalf("ParseExtractNodes failed: %v", err)
	}
	if len(out.Nodes) != 1 || out.Nodes[0].Name != "Alice" {
		t.Errorf("a legitimate name must survive, got %+v", out.Nodes)
	}
	if out.Skipped != 0 {
		t.Errorf("Skipped = %d, want 0", out.Skipped)
	}
	if got := len(logs.FilterMessage(echoDropLogMsg).All()); got != 0 {
		t.Errorf("echo classification records = %d, want 0", got)
	}
}

func TestParseExtractEdgesMalformedItemStillUsesSkipItem(t *testing.T) {
	t.Parallel()
	log, logs := newObservedLogger()
	raw := `{"edges":[{"source_entity_name":"Alice","target_entity_name":"Bob","relation_type":"VISITED"}]}`
	out, err := ParseExtractEdges(raw, log)
	if err != nil {
		t.Fatalf("ParseExtractEdges failed: %v", err)
	}
	if len(out.Edges) != 0 || out.Skipped != 1 {
		t.Errorf("Edges = %+v, Skipped = %d; want no edge and one skip", out.Edges, out.Skipped)
	}
	if got := len(logs.FilterMessage(echoDropLogMsg).All()); got != 0 {
		t.Errorf("a malformed non-echo item must not be classified as an echo, got %d records", got)
	}
	var skipEntries []observer.LoggedEntry
	for _, entry := range logs.All() {
		if strings.HasPrefix(entry.Message, "skipping malformed response item") {
			skipEntries = append(skipEntries, entry)
		}
	}
	if len(skipEntries) != 1 {
		t.Fatalf("skipItem records = %d, want 1", len(skipEntries))
	}
	if skipEntries[0].ContextMap()["name"] != "Alice" {
		t.Errorf("the pre-existing skip path keeps its behavior; got %v", skipEntries[0].ContextMap())
	}
}
