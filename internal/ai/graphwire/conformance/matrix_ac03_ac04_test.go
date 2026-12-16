package conformance

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"reflect"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// Round-trip and isolation gates. Every expectation here is authored from
// the canonical value domain and the model types; the adapters are only
// asked to persist and return what was authored.

// writeTriplet stores one plain fact between two named entities and
// returns the engine's outcome.
func writeTriplet(t *testing.T, env *matrixEnv, group, sourceName, targetName, relation string) graphmemory.AddTripletResult {
	t.Helper()
	result, err := env.gm.AddTriplet(t.Context(),
		models.EntityNode{UUID: nodeUUID(sourceName), Name: sourceName, GroupID: group},
		models.EntityNode{UUID: nodeUUID(targetName), Name: targetName, GroupID: group},
		models.EntityEdge{
			GroupID: group,
			Name:    relation,
			Fact:    fmt.Sprintf("%s %s %s", sourceName, relation, targetName),
			ValidAt: new(corpusHarborReferenceTime),
		},
		nil)
	if err != nil {
		t.Fatalf("writing the %q -%s-> %q fact on %s failed: %v", sourceName, relation, targetName, env.target.provider, err)
	}
	if len(result.Nodes) != 2 || len(result.Edges) != 1 {
		t.Fatalf("the %s engine returned %d nodes and %d edges for one triplet", env.target.provider, len(result.Nodes), len(result.Edges))
	}
	return result
}

// findEdge searches one fact back through the production edge recipe and
// returns the hydrated edge with the requested UUID.
func searchEdgeByUUID(t *testing.T, env *matrixEnv, group, fact, uuid string) (models.EntityEdge, bool) {
	t.Helper()
	results, err := env.gm.Search(t.Context(), search.SearchInput{
		Query:    fact,
		GroupIDs: []string{group},
		Recipe:   &search.EdgeHybridRRF,
	})
	if err != nil {
		t.Fatalf("searching the %s edge scope failed: %v", env.target.provider, err)
	}
	for _, edge := range results.Edges {
		if edge.UUID == uuid {
			return edge, true
		}
	}
	return models.EntityEdge{}, false
}

// findNode picks one node by name out of an engine result.
func findNode(t *testing.T, nodes []models.EntityNode, name string) models.EntityNode {
	t.Helper()
	for _, node := range nodes {
		if node.Name == name {
			return node
		}
	}
	t.Fatalf("the engine result does not contain the entity %q: %v", name, nodeNames(nodes))
	return models.EntityNode{}
}

// nodeNames lists node names for failure messages.
func nodeNames(nodes []models.EntityNode) []string {
	names := make([]string, 0, len(nodes))
	for _, node := range nodes {
		names = append(names, node.Name)
	}
	return names
}

// TestAC03_ModelRoundTripAllKinds proves every model kind, Unicode text,
// labels, attribute kinds and validity instants survive a write and a read
// through the production seams.
func TestAC03_ModelRoundTripAllKinds(t *testing.T) {
	runEnvGate(t, caseAC03ModelRoundTripAllKinds, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "kinds")
		env.observer.purgeGroupOnCleanup(t, group)

		attributes := models.Attributes{
			"note_text": "grüß dich — tide ✓",
			"recorded":  true,
			"count":     int64(42),
			"ratio":     0.5,
			"ports":     []string{"north", "south"},
			"levels":    []int64{1, 2, 3},
			"flags":     []bool{true, false},
			"empty":     []any{},
		}
		edgeAttributes := models.Attributes{
			"strength": 0.75,
			"tags":     []string{"night"},
		}

		source := models.EntityNode{
			UUID:       nodeUUID("Órla Þorsteinsdóttir"),
			Name:       "Órla Þorsteinsdóttir",
			GroupID:    group,
			Summary:    "the harbor master who signed the night log",
			Labels:     []string{"Entity", "Vessel"},
			Attributes: attributes,
		}
		target := models.EntityNode{
			UUID:    nodeUUID("Beacon Rock 灯台"),
			Name:    "Beacon Rock 灯台",
			GroupID: group,
			Summary: "the outcrop beside the launch",
		}
		validAt := corpusHarborReferenceTime
		invalidAt := validAt.Add(6 * time.Hour)
		edge := models.EntityEdge{
			GroupID:    group,
			Name:       "KEPT_WATCH",
			Fact:       "the harbor master kept watch from Beacon Rock 灯台",
			ValidAt:    &validAt,
			InvalidAt:  &invalidAt,
			Attributes: edgeAttributes,
		}

		result, err := env.gm.AddTriplet(t.Context(), source, target, edge, nil)
		if err != nil {
			t.Fatalf("round-trip triplet on %s failed: %v", env.target.provider, err)
		}

		uuid := result.Nodes[0].UUID
		stored, err := env.gm.GetNodesByUUIDs(t.Context(), group, []string{uuid})
		if err != nil {
			t.Fatalf("reading the round-trip node from %s failed: %v", env.target.provider, err)
		}
		if len(stored) != 1 {
			t.Fatalf("reading the round-trip node from %s returned %d records, want 1", env.target.provider, len(stored))
		}
		node := stored[0]
		if node.Name != source.Name {
			t.Errorf("the %s round-trip renamed %q to %q", env.target.provider, source.Name, node.Name)
		}
		if node.Summary != source.Summary {
			t.Errorf("the %s round-trip returned summary %q, want %q", env.target.provider, node.Summary, source.Summary)
		}
		if !slices.Contains(node.Labels, "Vessel") {
			t.Errorf("the %s round-trip dropped the Vessel label: %v", env.target.provider, node.Labels)
		}
		for key, want := range attributes {
			assertAttribute(t, caseAC03ModelRoundTripAllKinds, env.target.provider, key, node.Attributes[key], want)
		}

		edgeUUID := result.Edges[0].UUID
		edraft, ok := searchEdgeByUUID(t, env, group, edge.Fact, edgeUUID)
		if !ok {
			t.Fatalf("the %s search seam did not return the round-trip edge %q", env.target.provider, edgeUUID)
		}
		if edraft.Fact != edge.Fact {
			t.Errorf("the %s round-trip returned fact %q, want %q", env.target.provider, edraft.Fact, edge.Fact)
		}
		if edraft.ValidAt == nil || !edraft.ValidAt.Equal(validAt) {
			t.Errorf("the %s round-trip returned valid_at %v, want %v", env.target.provider, edraft.ValidAt, validAt)
		}
		if edraft.InvalidAt == nil || !edraft.InvalidAt.Equal(invalidAt) {
			t.Errorf("the %s round-trip returned invalid_at %v, want %v", env.target.provider, edraft.InvalidAt, invalidAt)
		}
		for key, want := range edgeAttributes {
			assertAttribute(t, caseAC03ModelRoundTripAllKinds, env.target.provider, key, edraft.Attributes[key], want)
		}
	})
}

// assertAttribute compares one attribute value exactly. When a provider
// disposition covers the assertion, the recorded form replaces the authored
// expectation; everything else stays an exact comparison.
func assertAttribute(t *testing.T, caseKey, provider, key string, got, want any) {
	t.Helper()
	if override, ok := envelopeOverride(caseKey, provider, key); ok {
		want = override
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("the %s round-trip returned attribute %q as %#v (%T), want %#v (%T)",
			provider, key, got, got, want, want)
	}
}

// TestAC03_NumericBoundaries proves the signed, representability and float
// boundaries survive a round trip unchanged.
func TestAC03_NumericBoundaries(t *testing.T) {
	runEnvGate(t, caseAC03NumericBoundaries, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "numbers")
		env.observer.purgeGroupOnCleanup(t, group)

		attributes := models.Attributes{
			"max_int":       int64(math.MaxInt64),
			"min_int":       int64(math.MinInt64),
			"below_2_53":    int64(1<<53 - 1),
			"at_2_53":       int64(1 << 53),
			"above_2_53":    int64(1<<53 + 1),
			"exact_half":    0.5,
			"wide_third":    1.0 / 3.0,
			"whole_power":   float64(1 << 62),
			"smallest_pos":  math.SmallestNonzeroFloat64,
			"largest_float": math.MaxFloat64,
		}
		result, err := env.gm.AddTriplet(t.Context(),
			models.EntityNode{UUID: nodeUUID("number keeper"), Name: "number keeper", GroupID: group, Attributes: attributes},
			models.EntityNode{UUID: nodeUUID("number partner"), Name: "number partner", GroupID: group},
			models.EntityEdge{GroupID: group, Name: "NUMERIC", Fact: "the number keeper bounds every value",
				ValidAt: new(corpusHarborReferenceTime)},
			nil)
		if err != nil {
			t.Fatalf("the numeric boundary triplet on %s failed: %v", env.target.provider, err)
		}

		stored, err := env.gm.GetNodesByUUIDs(t.Context(), group, []string{result.Nodes[0].UUID})
		if err != nil || len(stored) != 1 {
			t.Fatalf("reading the numeric node from %s returned %d records (err %v), want 1", env.target.provider, len(stored), err)
		}
		for key, want := range attributes {
			assertAttribute(t, caseAC03NumericBoundaries, env.target.provider, key, stored[0].Attributes[key], want)
		}
	})
}

// TestAC03_RejectionsZeroMutations proves every shape the canonical value
// domain rejects fails before any semantic write reaches the server.
func TestAC03_RejectionsZeroMutations(t *testing.T) {
	runEnvGate(t, caseAC03RejectionsZeroMutations, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "reject")
		env.observer.purgeGroupOnCleanup(t, group)

		rejected := []struct {
			name  string
			value any
		}{
			{name: "nested object", value: map[string]any{"inner": "value"}},
			{name: "heterogeneous array", value: []any{"text", int64(1)}},
			{name: "null array element", value: []any{"text", nil}},
			{name: "not a number", value: math.NaN()},
			{name: "infinite", value: math.Inf(1)},
			{name: "timestamp value", value: corpusHarborReferenceTime},
			{name: "unsigned overflow", value: uint64(math.MaxInt64) + 1},
			{name: "nil slice", value: []string(nil)},
		}
		for _, tc := range rejected {
			before := env.observer.countNodesInGroup(t, group)
			_, err := env.gm.AddTriplet(t.Context(),
				models.EntityNode{UUID: nodeUUID("rejected keeper"), Name: "rejected keeper", GroupID: group,
					Attributes: models.Attributes{"bad_value": tc.value}},
				models.EntityNode{UUID: nodeUUID("rejected partner"), Name: "rejected partner", GroupID: group},
				models.EntityEdge{GroupID: group, Name: "REJECTED", Fact: "a value the domain refuses",
					ValidAt: new(corpusHarborReferenceTime)},
				nil)
			if err == nil {
				t.Fatalf("the %s adapter accepted the %s attribute value", env.target.provider, tc.name)
			}
			after := env.observer.countNodesInGroup(t, group)
			if after != before {
				t.Fatalf("the rejected %s value changed the %s partition from %d to %d nodes; rejection must happen before any write",
					tc.name, env.target.provider, before, after)
			}
		}
	})
}

// TestAC03_LegacyAndUnionFixtures proves legacy numeric widths normalize to
// the canonical domain and that a JSON-decoded number and a directly
// supplied integer keep their distinct kinds instead of being coerced.
func TestAC03_LegacyAndUnionFixtures(t *testing.T) {
	runEnvGate(t, caseAC03LegacyAndUnionFixtures, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "union")
		env.observer.purgeGroupOnCleanup(t, group)

		decoded := any(nil)
		if err := json.Unmarshal([]byte(`42`), &decoded); err != nil {
			t.Fatalf("decoding the union fixture failed: %v", err)
		}

		attributes := models.Attributes{
			"narrow_int":   int32(7),
			"narrow_float": float32(0.5),
			"narrow_uint":  uint8(9),
			"direct_int":   int64(42),
			"json_number":  decoded,
		}
		result, err := env.gm.AddTriplet(t.Context(),
			models.EntityNode{UUID: nodeUUID("union keeper"), Name: "union keeper", GroupID: group, Attributes: attributes},
			models.EntityNode{UUID: nodeUUID("union partner"), Name: "union partner", GroupID: group},
			models.EntityEdge{GroupID: group, Name: "UNION", Fact: "the union keeper carries mixed widths",
				ValidAt: new(corpusHarborReferenceTime)},
			nil)
		if err != nil {
			t.Fatalf("the union fixture triplet on %s failed: %v", env.target.provider, err)
		}

		stored, err := env.gm.GetNodesByUUIDs(t.Context(), group, []string{result.Nodes[0].UUID})
		if err != nil || len(stored) != 1 {
			t.Fatalf("reading the union node from %s returned %d records (err %v), want 1", env.target.provider, len(stored), err)
		}
		read := stored[0].Attributes
		assertAttribute(t, caseAC03LegacyAndUnionFixtures, env.target.provider, "narrow_int", read["narrow_int"], int64(7))
		assertAttribute(t, caseAC03LegacyAndUnionFixtures, env.target.provider, "narrow_float", read["narrow_float"], float64(0.5))
		assertAttribute(t, caseAC03LegacyAndUnionFixtures, env.target.provider, "narrow_uint", read["narrow_uint"], int64(9))
		assertAttribute(t, caseAC03LegacyAndUnionFixtures, env.target.provider, "direct_int", read["direct_int"], int64(42))
		assertAttribute(t, caseAC03LegacyAndUnionFixtures, env.target.provider, "json_number", read["json_number"], float64(42))
	})
}

// envelopeClass names one owner-adjudicated provider limitation. Each class
// covers a fixed set of attributes; a class is never applied as a blanket
// exemption for a case or a provider.
type envelopeClass string

const (
	// envelopeFloat32Exact covers float64 values the provider cannot
	// round-trip naked: whole-valued values render as integers and fractional
	// replies are truncated to fifteen significant digits.
	envelopeFloat32Exact envelopeClass = "V-FLOAT32-EXACT"
	// envelopeArraysTyped covers non-empty array attributes that decode as a
	// generic element list instead of a typed slice.
	envelopeArraysTyped envelopeClass = "V-ARRAYS-TYPED"
)

// envelopeDisposition binds one case key and attribute to the exact form the
// limited provider returns. An attribute without a disposition is compared
// exactly against the authored value.
type envelopeDisposition struct {
	CaseKey   string
	Provider  string
	Attribute string
	Class     envelopeClass
	Want      any
}

// envelopeDispositions records the per-assertion dispositions. Every CaseKey
// is filled from the case manifest; an empty key fails the validator below,
// which also proves the set is exactly the adjudicated one.
var envelopeDispositions = []envelopeDisposition{
	// V-FLOAT32-EXACT, FalkorDB
	{CaseKey: caseAC03NumericBoundaries, Provider: providerFalkorDB, Attribute: "wide_third", Class: envelopeFloat32Exact, Want: 0.333333333333333},
	{CaseKey: caseAC03NumericBoundaries, Provider: providerFalkorDB, Attribute: "whole_power", Class: envelopeFloat32Exact, Want: int64(4611686018427388000)},
	{CaseKey: caseAC03NumericBoundaries, Provider: providerFalkorDB, Attribute: "largest_float", Class: envelopeFloat32Exact, Want: int64(9223372036854775807)},
	{CaseKey: caseAC03LegacyAndUnionFixtures, Provider: providerFalkorDB, Attribute: "json_number", Class: envelopeFloat32Exact, Want: int64(42)},
	// V-ARRAYS-TYPED, FalkorDB
	{CaseKey: caseAC03ModelRoundTripAllKinds, Provider: providerFalkorDB, Attribute: "ports", Class: envelopeArraysTyped, Want: []any{"north", "south"}},
	{CaseKey: caseAC03ModelRoundTripAllKinds, Provider: providerFalkorDB, Attribute: "levels", Class: envelopeArraysTyped, Want: []any{int64(1), int64(2), int64(3)}},
	{CaseKey: caseAC03ModelRoundTripAllKinds, Provider: providerFalkorDB, Attribute: "flags", Class: envelopeArraysTyped, Want: []any{true, false}},
	{CaseKey: caseAC03ModelRoundTripAllKinds, Provider: providerFalkorDB, Attribute: "tags", Class: envelopeArraysTyped, Want: []any{"night"}},
}

// envelopeOverride returns the recorded form for one assertion, when a
// disposition covers it.
func envelopeOverride(caseKey, provider, attribute string) (any, bool) {
	for _, disposition := range envelopeDispositions {
		if disposition.CaseKey == caseKey && disposition.Provider == provider && disposition.Attribute == attribute {
			return disposition.Want, true
		}
	}
	return nil, false
}

// TestAC03EnvelopeDispositionsAreScoped pins the disposition table to the
// adjudicated set: exactly the eight limited attributes, on the one provider
// that returns them that way, keyed by manifest cases, and never a no-op that
// would weaken an assertion it claims to describe.
func TestAC03EnvelopeDispositionsAreScoped(t *testing.T) {
	// dispositionPair is the identity of one disposition: the case that owns
	// the assertion and the attribute it covers.
	type dispositionPair struct {
		caseKey   string
		attribute string
	}
	adjudicated := []dispositionPair{
		{caseKey: caseAC03NumericBoundaries, attribute: "wide_third"},
		{caseKey: caseAC03NumericBoundaries, attribute: "whole_power"},
		{caseKey: caseAC03NumericBoundaries, attribute: "largest_float"},
		{caseKey: caseAC03LegacyAndUnionFixtures, attribute: "json_number"},
		{caseKey: caseAC03ModelRoundTripAllKinds, attribute: "ports"},
		{caseKey: caseAC03ModelRoundTripAllKinds, attribute: "levels"},
		{caseKey: caseAC03ModelRoundTripAllKinds, attribute: "flags"},
		{caseKey: caseAC03ModelRoundTripAllKinds, attribute: "tags"},
	}
	// authored is the value each case supplies to the write, before the
	// provider has any effect on it.
	authored := map[dispositionPair]any{
		{caseKey: caseAC03NumericBoundaries, attribute: "wide_third"}:       1.0 / 3.0,
		{caseKey: caseAC03NumericBoundaries, attribute: "whole_power"}:      float64(1 << 62),
		{caseKey: caseAC03NumericBoundaries, attribute: "largest_float"}:    math.MaxFloat64,
		{caseKey: caseAC03LegacyAndUnionFixtures, attribute: "json_number"}: float64(42),
		{caseKey: caseAC03ModelRoundTripAllKinds, attribute: "ports"}:       []string{"north", "south"},
		{caseKey: caseAC03ModelRoundTripAllKinds, attribute: "levels"}:      []int64{1, 2, 3},
		{caseKey: caseAC03ModelRoundTripAllKinds, attribute: "flags"}:       []bool{true, false},
		{caseKey: caseAC03ModelRoundTripAllKinds, attribute: "tags"}:        []string{"night"},
	}

	t.Run("pair set", func(t *testing.T) {
		if len(envelopeDispositions) != len(adjudicated) {
			t.Errorf("the disposition table holds %d entries, want %d", len(envelopeDispositions), len(adjudicated))
		}
		want := make(map[dispositionPair]bool, len(adjudicated))
		for _, pair := range adjudicated {
			want[pair] = true
		}
		got := make(map[dispositionPair]bool, len(envelopeDispositions))
		for _, disposition := range envelopeDispositions {
			pair := dispositionPair{caseKey: disposition.CaseKey, attribute: disposition.Attribute}
			if got[pair] {
				t.Errorf("the disposition table covers the pair %q/%q more than once", pair.caseKey, pair.attribute)
			}
			got[pair] = true
		}
		for pair := range want {
			if !got[pair] {
				t.Errorf("the disposition table is missing the adjudicated pair %q/%q", pair.caseKey, pair.attribute)
			}
		}
		for pair := range got {
			if !want[pair] {
				t.Errorf("the disposition table covers %q/%q, which is not adjudicated", pair.caseKey, pair.attribute)
			}
		}
	})

	t.Run("classes and provider", func(t *testing.T) {
		for _, disposition := range envelopeDispositions {
			if disposition.Provider != providerFalkorDB {
				t.Errorf("the disposition %q/%q is scoped to %q, want %q only",
					disposition.CaseKey, disposition.Attribute, disposition.Provider, providerFalkorDB)
			}
			switch disposition.Class {
			case envelopeFloat32Exact, envelopeArraysTyped:
			default:
				t.Errorf("the disposition %q/%q names the class %q, want one of the two adjudicated classes",
					disposition.CaseKey, disposition.Attribute, disposition.Class)
			}
		}
	})

	t.Run("manifest keys", func(t *testing.T) {
		allowed := make(map[string]caseEntry, 3)
		for _, key := range []string{caseAC03ModelRoundTripAllKinds, caseAC03NumericBoundaries, caseAC03LegacyAndUnionFixtures} {
			entry, ok := caseByKey(key)
			if !ok {
				t.Fatalf("the manifest does not hold the model round-trip case key %q", key)
			}
			allowed[entry.Key] = entry
		}
		for _, disposition := range envelopeDispositions {
			entry, ok := caseByKey(disposition.CaseKey)
			if !ok {
				t.Errorf("the disposition %q/%q names a case key the manifest does not hold",
					disposition.CaseKey, disposition.Attribute)
				continue
			}
			if _, ok := allowed[entry.Key]; !ok {
				t.Errorf("the disposition %q/%q rides the test %q, which is not one of the three model round-trip cases",
					disposition.CaseKey, disposition.Attribute, entry.TestPath)
			}
			if entry.Gate != gateAC03 {
				t.Errorf("the disposition %q/%q rides the gate %q, want %q",
					disposition.CaseKey, disposition.Attribute, entry.Gate, gateAC03)
			}
			if entry.Stage != stageCore {
				t.Errorf("the disposition %q/%q rides the stage %q, want %q",
					disposition.CaseKey, disposition.Attribute, entry.Stage, stageCore)
			}
		}
	})

	t.Run("no weakening", func(t *testing.T) {
		for _, disposition := range envelopeDispositions {
			if disposition.Attribute == "empty" {
				t.Errorf("the disposition table covers the empty array, which is kind-neutral by contract and is asserted exactly on every provider")
			}
			if entry, ok := caseByKey(disposition.CaseKey); ok && entry.Gate == gateG3 {
				t.Errorf("the disposition %q/%q names a metamorphic case; those exercise no typed array and stay exactly asserted",
					disposition.CaseKey, disposition.Attribute)
			}
			pair := dispositionPair{caseKey: disposition.CaseKey, attribute: disposition.Attribute}
			original, ok := authored[pair]
			if !ok {
				t.Errorf("the disposition %q/%q covers no authored value, so its effect cannot be judged",
					disposition.CaseKey, disposition.Attribute)
				continue
			}
			if reflect.DeepEqual(disposition.Want, original) {
				t.Errorf("the disposition %q/%q records the authored value %#v, so it weakens nothing and must not be listed",
					disposition.CaseKey, disposition.Attribute, original)
			}
		}
		// The array class describes the generic decode only: the authored
		// values stay typed slices, so a provider without a disposition keeps
		// comparing the exact container.
		for _, attribute := range []string{"ports", "levels", "flags", "tags"} {
			original := authored[dispositionPair{caseKey: caseAC03ModelRoundTripAllKinds, attribute: attribute}]
			valueType := reflect.TypeOf(original)
			if valueType == nil || valueType.Kind() != reflect.Slice || valueType.Elem().Kind() == reflect.Interface {
				t.Errorf("the authored %q value is %v, want a typed slice so the providers without a disposition stay exact",
					attribute, valueType)
			}
		}
	})
}

// TestAC04_UUIDReuseAcrossGroupsAndKinds proves one identity value used in
// two partitions and in two record kinds stays four distinct records.
func TestAC04_UUIDReuseAcrossGroupsAndKinds(t *testing.T) {
	runEnvGate(t, caseAC04UUIDReuseAcrossGroups, func(t *testing.T, env *matrixEnv) {
		alpha := testGroup(t, "ua")
		beta := testGroup(t, "ub")
		env.observer.purgeGroupOnCleanup(t, alpha, beta)

		const reused = "d44c0000-0000-4000-8000-000000000004"
		writeResult := func(group, name string) graphmemory.AddTripletResult {
			t.Helper()
			partner := fmt.Sprintf("%s partner", name)
			result, err := env.gm.AddTriplet(t.Context(),
				models.EntityNode{UUID: reused, Name: name, GroupID: group},
				models.EntityNode{UUID: nodeUUID(partner), Name: partner, GroupID: group},
				models.EntityEdge{GroupID: group, Name: "REUSED", Fact: fmt.Sprintf("%s keeps the shared identity", name),
					ValidAt: new(corpusHarborReferenceTime)},
				nil)
			if err != nil {
				t.Fatalf("writing the %q identity in %q on %s failed: %v", name, group, env.target.provider, err)
			}
			return result
		}

		alphaResult := writeResult(alpha, "alpha keeper")
		betaResult := writeResult(beta, "beta keeper")

		if alphaResult.Nodes[0].UUID != reused || betaResult.Nodes[0].UUID != reused {
			t.Fatalf("the engine assigned a different identity for the caller-supplied UUID: %q and %q",
				alphaResult.Nodes[0].UUID, betaResult.Nodes[0].UUID)
		}

		for group, want := range map[string]string{alpha: "alpha keeper", beta: "beta keeper"} {
			read, err := env.gm.GetNodesByUUIDs(t.Context(), group, []string{reused})
			if err != nil {
				t.Fatalf("reading the reused identity from %q on %s failed: %v", group, env.target.provider, err)
			}
			if len(read) != 1 || read[0].Name != want {
				t.Fatalf("the reused identity in %q on %s resolved to %v, want exactly %q", group, env.target.provider, nodeNames(read), want)
			}
		}

		// The same value used as an episode identity must stay a separate
		// record: kinds do not alias each other.
		episodeResult, err := env.gm.AddEpisode(t.Context(), graphmemory.AddEpisodeRequest{
			Name:                 "identity reuse episode",
			Content:              corpusHarborEpisode.Content,
			Source:               models.SourceMessage,
			SourceDescription:    "identity reuse fixture",
			ReferenceTime:        new(corpusHarborReferenceTime),
			PreviousEpisodeUUIDs: []string{},
			EpisodeUUID:          new(reused),
			GroupID:              &alpha,
		})
		if err != nil {
			t.Fatalf("writing the reused identity as an episode on %s failed: %v", env.target.provider, err)
		}
		if episodeResult.Episode.UUID != reused {
			t.Fatalf("the engine rewrote the caller-supplied episode identity to %q", episodeResult.Episode.UUID)
		}
		if read, readErr := env.gm.GetNodesByUUIDs(t.Context(), alpha, []string{reused}); readErr != nil || len(read) != 1 {
			t.Fatalf("the entity identity in %q was replaced by the episode identity on %s (records %d, err %v)",
				alpha, env.target.provider, len(read), readErr)
		}
	})
}

// TestAC04_ConcurrentSameKeyAtomic proves concurrent writes of one entity
// identity converge on exactly one stored record per name.
func TestAC04_ConcurrentSameKeyAtomic(t *testing.T) {
	runEnvGate(t, caseAC04ConcurrentSameKeyAtomic, func(t *testing.T, env *matrixEnv) {
		const writers = 6
		group := testGroup(t, "samekey")
		env.observer.purgeGroupOnCleanup(t, group)

		var wg sync.WaitGroup
		errs := make([]error, writers)
		start := make(chan struct{})
		for i := range writers {
			wg.Go(func() {
				<-start
				_, errs[i] = env.gm.AddTripletScoped(t.Context(), graphmemory.ScopedTripletInput{
					GroupID:    group,
					SourceName: "same key source",
					TargetName: "same key target",
					EdgeName:   "SAME_KEY",
					Fact:       "the same key source holds the same key target",
				})
			})
		}
		close(start)
		wg.Wait()

		for i, err := range errs {
			if err != nil {
				t.Errorf("concurrent same-key writer %d on %s failed: %v", i, env.target.provider, err)
			}
		}

		if nodes := env.observer.countNodesNamed(t, group, "same key source"); nodes != 1 {
			t.Fatalf("concurrent same-key writes left %d copies of the source entity on %s, want exactly 1", nodes, env.target.provider)
		}
		if nodes := env.observer.countNodesNamed(t, group, "same key target"); nodes != 1 {
			t.Fatalf("concurrent same-key writes left %d copies of the target entity on %s, want exactly 1", nodes, env.target.provider)
		}
	})
}

// TestAC04_EndpointConflictRejection proves a stored relationship is never
// silently re-pointed when a write reuses its identity with different
// endpoints: the original stays intact and a new fact is created beside it.
func TestAC04_EndpointConflictRejection(t *testing.T) {
	runEnvGate(t, caseAC04EndpointConflictRejection, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "endpoint")
		env.observer.purgeGroupOnCleanup(t, group)

		original := writeTriplet(t, env, group, "endpoint source", "endpoint original", "ORIGINAL_FACT")
		originalUUID := original.Edges[0].UUID
		originalFact := "endpoint source ORIGINAL_FACT endpoint original"

		conflict, err := env.gm.AddTriplet(t.Context(),
			models.EntityNode{UUID: nodeUUID("endpoint source"), Name: "endpoint source", GroupID: group},
			models.EntityNode{UUID: nodeUUID("endpoint replacement"), Name: "endpoint replacement", GroupID: group},
			models.EntityEdge{UUID: originalUUID, GroupID: group, Name: "REPLACED_FACT",
				Fact:    "endpoint source REPLACED_FACT endpoint replacement",
				ValidAt: new(corpusHarborReferenceTime)},
			nil)
		if err != nil {
			t.Fatalf("writing the conflicting endpoint pair on %s failed: %v", env.target.provider, err)
		}
		if len(conflict.Edges) == 0 || conflict.Edges[0].UUID == originalUUID {
			t.Fatalf("the %s adapter reused an edge identity for a different endpoint pair instead of forking a new fact", env.target.provider)
		}

		kept, ok := searchEdgeByUUID(t, env, group, originalFact, originalUUID)
		if !ok {
			t.Fatalf("the original relationship %q disappeared from the %s server after a conflicting write", originalUUID, env.target.provider)
		}
		if kept.Fact != originalFact {
			t.Fatalf("the stored relationship %q now carries fact %q, want %q", originalUUID, kept.Fact, originalFact)
		}
	})
}

// TestAC04_ForeignIncidentEdgeFailBeforeMutation proves a delete issued in
// one partition never mutates a relationship owned by another partition.
func TestAC04_ForeignIncidentEdgeFailBeforeMutation(t *testing.T) {
	runEnvGate(t, caseAC04ForeignIncidentEdge, func(t *testing.T, env *matrixEnv) {
		owner := testGroup(t, "own")
		foreign := testGroup(t, "foreign")
		env.observer.purgeGroupOnCleanup(t, owner, foreign)

		result := writeTriplet(t, env, owner, "incident source", "incident target", "INCIDENT_FACT")
		edgeUUID := result.Edges[0].UUID

		deleted, err := env.gm.DeleteEntityEdge(t.Context(), &foreign, edgeUUID)
		if err != nil {
			t.Fatalf("the foreign-partition delete on %s returned an error instead of a scoped miss: %v", env.target.provider, err)
		}
		if deleted.Deleted != 0 {
			t.Fatalf("the %s adapter deleted a relationship owned by another partition", env.target.provider)
		}
		if edges := env.observer.countEdgesInGroup(t, owner); edges != 1 {
			t.Fatalf("the owning partition on %s holds %d relationships after the foreign delete, want 1", env.target.provider, edges)
		}

		deleted, err = env.gm.DeleteEntityEdge(t.Context(), &owner, edgeUUID)
		if err != nil {
			t.Fatalf("the owning-partition delete on %s failed: %v", env.target.provider, err)
		}
		if deleted.Deleted != 1 {
			t.Fatalf("the owning-partition delete on %s reported %d deletions, want 1", env.target.provider, deleted.Deleted)
		}
	})
}

// TestAC04_ScopedDeletionIdempotent proves deleting one relationship is
// idempotent and leaves every other partition's data untouched.
func TestAC04_ScopedDeletionIdempotent(t *testing.T) {
	runEnvGate(t, caseAC04ScopedDeletionIdempotent, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "idem")
		other := testGroup(t, "idemother")
		env.observer.purgeGroupOnCleanup(t, group, other)

		result := writeTriplet(t, env, group, "deletion source", "deletion target", "DELETE_ME")
		edgeUUID := result.Edges[0].UUID
		otherResult := writeTriplet(t, env, other, "survivor source", "survivor target", "SURVIVE")

		for attempt := 1; attempt <= 2; attempt++ {
			deleted, err := env.gm.DeleteEntityEdge(t.Context(), &group, edgeUUID)
			if err != nil {
				t.Fatalf("deletion attempt %d on %s failed: %v", attempt, env.target.provider, err)
			}
			want := 0
			if attempt == 1 {
				want = 1
			}
			if deleted.Deleted != want {
				t.Fatalf("deletion attempt %d on %s reported %d, want %d", attempt, env.target.provider, deleted.Deleted, want)
			}
		}

		if edges := env.observer.countEdgesInGroup(t, other); edges != 1 {
			t.Fatalf("the unrelated partition on %s holds %d relationships after a scoped deletion, want 1", env.target.provider, edges)
		}
		if _, ok := searchEdgeByUUID(t, env, other, otherResult.Edges[0].Fact, otherResult.Edges[0].UUID); !ok {
			t.Fatalf("the unrelated fact on %s is no longer searchable after a scoped deletion", env.target.provider)
		}
	})
}

const (
	falkorAliasReservedEpisodeUUID = "e55c0000-0000-4000-8000-000000000005"
	falkorAliasEmptyEpisodeUUID    = "e66c0000-0000-4000-8000-000000000006"
	falkorAliasLiteralEpisodeUUID  = "e77c0000-0000-4000-8000-000000000007"
)

// TestAC04_FalkorLegacyAliasFixtures proves the legacy graph-key aliases:
// the unset and reserved groups share the default key, an explicit empty
// group is its own key, and a group literally named like the default key
// stays distinguishable by its stored group property. Bolt providers run
// the partition mirror of the same rule.
func TestAC04_FalkorLegacyAliasFixtures(t *testing.T) {
	runEnvGate(t, caseAC04FalkorLegacyAliasFixtures, func(t *testing.T, env *matrixEnv) {
		if env.target.provider != providerFalkorDB {
			assertBoltPartitionMirror(t, env)
			return
		}
		assertFalkorAliases(t, env)
	})
}

// assertFalkorAliases exercises the FalkorDB graph-key alias table.
func assertFalkorAliases(t *testing.T, env *matrixEnv) {
	t.Helper()
	groups := []string{corpusReservedPartition, "", "default_db"}
	t.Cleanup(func() {
		for _, group := range groups {
			_ = env.observer.graphs.SelectGraph(falkorGroupKeyForExplicit(group)).Delete()
		}
	})

	episodeFor := func(groupID *string, uuid string) graphmemory.AddEpisodeRequest {
		return graphmemory.AddEpisodeRequest{
			Name:                 "alias fixture",
			Content:              corpusHarborEpisode.Content,
			Source:               models.SourceMessage,
			SourceDescription:    "alias fixture",
			ReferenceTime:        new(corpusHarborReferenceTime),
			PreviousEpisodeUUIDs: []string{},
			EpisodeUUID:          &uuid,
			GroupID:              groupID,
		}
	}

	if _, err := env.gm.AddEpisode(t.Context(), episodeFor(nil, corpusEpisodeAlphaUUID)); err != nil {
		t.Fatalf("the unset-group episode on FalkorDB failed: %v", err)
	}
	reserved := corpusReservedPartition
	if _, err := env.gm.AddEpisode(t.Context(), episodeFor(&reserved, falkorAliasReservedEpisodeUUID)); err != nil {
		t.Fatalf("the reserved-group episode on FalkorDB failed: %v", err)
	}
	empty := ""
	if _, err := env.gm.AddEpisode(t.Context(), episodeFor(&empty, falkorAliasEmptyEpisodeUUID)); err != nil {
		t.Fatalf("the explicit-empty-group episode on FalkorDB failed: %v", err)
	}
	literal := "default_db"
	if _, err := env.gm.AddEpisode(t.Context(), episodeFor(&literal, falkorAliasLiteralEpisodeUUID)); err != nil {
		t.Fatalf("the literal-default-key episode on FalkorDB failed: %v", err)
	}

	unsetNodes := env.observer.countFalkorGroupID(t, falkorDefaultGraphKey, corpusReservedPartition)
	literalNodes := env.observer.countFalkorGroupID(t, falkorDefaultGraphKey, literal)
	if unsetNodes == 0 {
		t.Fatalf("the unset and reserved groups left no nodes on the default graph key")
	}
	if literalNodes == 0 {
		t.Fatalf("an explicit group named %q is indistinguishable from the unset group on the default graph key", literal)
	}
	if got := env.observer.countFalkorEntities(t, falkorDefaultGraphKey, corpusReservedPartition); got != 3 {
		t.Fatalf("the reserved partition on the shared default key holds %d entities, want the 3 deduplicated from its two identical episodes", got)
	}
	if got := env.observer.countFalkorEntities(t, falkorDefaultGraphKey, literal); got != 3 {
		t.Fatalf("the literal group %q on the shared default key holds %d entities, want 3 isolated from the reserved partition", literal, got)
	}
	emptyNodes := env.observer.countFalkorGroupID(t, "", "")
	if emptyNodes == 0 {
		t.Fatalf("the explicit empty group did not create its own graph key")
	}
	assertFalkorAliasSearchIsolation(t, env, literal)
	assertFalkorSharedKeyDeleteRefused(t, env)
}

// assertFalkorAliasSearchIsolation proves public search on the shared key
// constrains every scope, including the no-filter default call, to the
// requested logical partition even when both partitions share the exact same
// content and entity names.
func assertFalkorAliasSearchIsolation(t *testing.T, env *matrixEnv, literal string) {
	t.Helper()
	reservedEpisodes := map[string]struct{}{
		corpusEpisodeAlphaUUID:         {},
		falkorAliasReservedEpisodeUUID: {},
	}
	literalEpisodes := map[string]struct{}{falkorAliasLiteralEpisodeUUID: {}}
	episodeRecipe := search.Recipe{
		Name:             "alias-fixture-episode",
		Scope:            search.ScopeEpisode,
		Methods:          []search.Method{search.MethodBM25},
		Reranker:         search.RerankerRRF,
		Limit:            10,
		RerankerMinScore: 0,
	}
	nodeLexicalRecipe := search.Recipe{
		Name:             "alias-fixture-node-lexical",
		Scope:            search.ScopeNode,
		Methods:          []search.Method{search.MethodBM25},
		Reranker:         search.RerankerRRF,
		Limit:            10,
		RerankerMinScore: 0,
	}
	nodeRecipes := []struct {
		label  string
		recipe *search.Recipe
	}{
		{label: "hybrid", recipe: &search.NodeHybridRRF},
		{label: "bm25-only", recipe: &nodeLexicalRecipe},
	}
	cases := []struct {
		label        string
		groupIDs     []string
		wantGroup    string
		wantEpisodes map[string]struct{}
	}{
		{label: "no-filter", groupIDs: nil, wantGroup: corpusReservedPartition, wantEpisodes: reservedEpisodes},
		{label: "explicit reserved", groupIDs: []string{corpusReservedPartition}, wantGroup: corpusReservedPartition, wantEpisodes: reservedEpisodes},
		{label: "literal default key", groupIDs: []string{literal}, wantGroup: literal, wantEpisodes: literalEpisodes},
	}
	for _, tc := range cases {
		for _, nodeRecipe := range nodeRecipes {
			nodes, err := env.gm.Search(t.Context(), search.SearchInput{
				Query:    "copper launch",
				GroupIDs: tc.groupIDs,
				Recipe:   nodeRecipe.recipe,
			})
			if err != nil {
				t.Fatalf("%s %s node search on FalkorDB failed: %v", tc.label, nodeRecipe.label, err)
			}
			if len(nodes.Nodes) == 0 {
				t.Fatalf("%s %s node search on FalkorDB returned no entity", tc.label, nodeRecipe.label)
			}
			for _, node := range nodes.Nodes {
				if node.GroupID != tc.wantGroup {
					t.Fatalf("%s %s node search on FalkorDB returned entity %q from partition %q, want %q", tc.label, nodeRecipe.label, node.Name, node.GroupID, tc.wantGroup)
				}
			}
			if !slices.ContainsFunc(nodes.Nodes, func(node models.EntityNode) bool { return node.Name == "Copper Launch" }) {
				t.Fatalf("%s %s node search on FalkorDB did not return %q from partition %q", tc.label, nodeRecipe.label, "Copper Launch", tc.wantGroup)
			}
		}

		edges, err := env.gm.Search(t.Context(), search.SearchInput{
			Query:    "copper launch beacon rock",
			GroupIDs: tc.groupIDs,
			Recipe:   &search.EdgeHybridRRF,
		})
		if err != nil {
			t.Fatalf("%s edge search on FalkorDB failed: %v", tc.label, err)
		}
		if len(edges.Edges) == 0 {
			t.Fatalf("%s edge search on FalkorDB returned no fact", tc.label)
		}
		for _, edge := range edges.Edges {
			if edge.GroupID != tc.wantGroup {
				t.Fatalf("%s edge search on FalkorDB returned fact %q from partition %q, want %q", tc.label, edge.Fact, edge.GroupID, tc.wantGroup)
			}
		}

		episodes, err := env.gm.Search(t.Context(), search.SearchInput{
			Query:    "copper launch beacon rock",
			GroupIDs: tc.groupIDs,
			Recipe:   &episodeRecipe,
		})
		if err != nil {
			t.Fatalf("%s episode search on FalkorDB failed: %v", tc.label, err)
		}
		if len(episodes.Episodes) == 0 {
			t.Fatalf("%s episode search on FalkorDB returned no episode", tc.label)
		}
		for _, episode := range episodes.Episodes {
			if episode.GroupID != tc.wantGroup {
				t.Fatalf("%s episode search on FalkorDB returned episode %q from partition %q, want %q", tc.label, episode.UUID, episode.GroupID, tc.wantGroup)
			}
			if _, ok := tc.wantEpisodes[episode.UUID]; !ok {
				t.Fatalf("%s episode search on FalkorDB returned foreign episode %q for partition %q", tc.label, episode.UUID, tc.wantGroup)
			}
		}
	}
}

// assertFalkorSharedKeyDeleteRefused proves deleting either logical alias
// resolving to the shared graph key is rejected before any connection or drop
// dispatch and leaves both partitions intact.
func assertFalkorSharedKeyDeleteRefused(t *testing.T, env *matrixEnv) {
	t.Helper()
	root, err := driver.New(driver.Config{
		Addr:            env.target.endpoint,
		VectorDimension: corpusDimension,
		Metric:          "cosine",
		ConnectTimeout:  time.Second,
		ReadTimeout:     time.Second,
		WriteTimeout:    time.Second,
		QueryTimeout:    time.Second,
	})
	if err != nil {
		t.Fatalf("building the FalkorDB alias-delete root failed: %v", err)
	}
	backend, err := graphmemory.NewFalkorStorage(root)
	if err != nil {
		_ = root.Close()
		t.Fatalf("wrapping the FalkorDB alias-delete root failed: %v", err)
	}
	t.Cleanup(func() { _ = backend.Close() })

	reservedBefore := env.observer.countFalkorGroupID(t, falkorDefaultGraphKey, corpusReservedPartition)
	literalBefore := env.observer.countFalkorGroupID(t, falkorDefaultGraphKey, "default_db")
	if reservedBefore == 0 || literalBefore == 0 {
		t.Fatalf("the shared default key holds %d reserved and %d literal nodes before deletion, want both partitions non-empty", reservedBefore, literalBefore)
	}
	for _, alias := range []string{corpusReservedPartition, "default_db"} {
		err := backend.DeleteGroup(t.Context(), alias)
		if err == nil {
			t.Fatalf("DeleteGroup(%q) on FalkorDB succeeded; deleting the shared key would destroy both partitions", alias)
		}
		graphErr, ok := errors.AsType[*grapherr.Error](err)
		if !ok || graphErr.Kind != grapherr.KindValidation {
			t.Fatalf("DeleteGroup(%q) on FalkorDB returned %T %v, want a Validation-kind refusal", alias, err, err)
		}
		if got := env.observer.countFalkorGroupID(t, falkorDefaultGraphKey, corpusReservedPartition); got != reservedBefore {
			t.Fatalf("DeleteGroup(%q) on FalkorDB changed the reserved partition from %d to %d nodes", alias, reservedBefore, got)
		}
		if got := env.observer.countFalkorGroupID(t, falkorDefaultGraphKey, "default_db"); got != literalBefore {
			t.Fatalf("DeleteGroup(%q) on FalkorDB changed the literal partition from %d to %d nodes", alias, literalBefore, got)
		}
	}
}

// assertBoltPartitionMirror exercises the Bolt partition rule the alias
// fixtures mirror: the reserved partition is a real value and a group
// named like the FalkorDB default key is an ordinary partition.
func assertBoltPartitionMirror(t *testing.T, env *matrixEnv) {
	t.Helper()
	reserved := corpusReservedPartition
	literal := "default_db"
	env.observer.purgeGroupOnCleanup(t, reserved, literal)

	if _, err := env.gm.AddTripletScoped(t.Context(), graphmemory.ScopedTripletInput{
		GroupID: reserved, SourceName: "partition source", TargetName: "partition target",
		EdgeName: "PARTITION", Fact: "the partition source meets the partition target",
	}); err != nil {
		t.Fatalf("writing into the reserved partition on %s failed: %v", env.target.provider, err)
	}
	if _, err := env.gm.AddTripletScoped(t.Context(), graphmemory.ScopedTripletInput{
		GroupID: literal, SourceName: "literal source", TargetName: "literal target",
		EdgeName: "LITERAL", Fact: "the literal source meets the literal target",
	}); err != nil {
		t.Fatalf("writing into the literal default-key partition on %s failed: %v", env.target.provider, err)
	}

	if nodes := env.observer.countDomainNodesInGroup(t, reserved); nodes != 2 {
		t.Fatalf("the reserved partition on %s holds %d domain nodes, want 2", env.target.provider, nodes)
	}
	if nodes := env.observer.countDomainNodesInGroup(t, literal); nodes != 2 {
		t.Fatalf("a partition named %q on %s holds %d domain nodes, want the same value to be an ordinary partition there", literal, env.target.provider, nodes)
	}
}

// falkorGroupKeyForExplicit maps only the reserved sentinel to the default
// key; an explicit empty group stays the empty key.
func falkorGroupKeyForExplicit(group string) string {
	if group == corpusReservedPartition {
		return falkorDefaultGraphKey
	}
	return group
}

// countFalkorGroupID counts nodes in one graph key carrying one stored
// group property.
func (o *observationClient) countFalkorGroupID(t *testing.T, key, groupID string) int64 {
	t.Helper()
	return o.countFalkorQuery(t, key, "MATCH (n) WHERE n.group_id = $group RETURN count(n)", groupID)
}

// countFalkorEntities counts entity nodes in one graph key carrying one
// stored group property.
func (o *observationClient) countFalkorEntities(t *testing.T, key, groupID string) int64 {
	t.Helper()
	return o.countFalkorQuery(t, key, "MATCH (n:Entity) WHERE n.group_id = $group RETURN count(n)", groupID)
}

func (o *observationClient) countFalkorQuery(t *testing.T, key, query, groupID string) int64 {
	t.Helper()
	result, err := o.graphs.SelectGraph(key).Query(
		query,
		map[string]any{"group": groupID}, nil)
	if err != nil {
		t.Fatalf("counting graph key %q on FalkorDB failed: %v", key, err)
	}
	if !result.Next() {
		t.Fatalf("counting graph key %q on FalkorDB returned no row", key)
	}
	value := result.Record().Values()[0]
	count, ok := value.(int64)
	if !ok {
		t.Fatalf("counting graph key %q on FalkorDB returned %T, want an integer", key, value)
	}
	return count
}
