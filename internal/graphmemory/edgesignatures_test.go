package graphmemory

import (
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// Configured endpoint signatures must reach both extraction prompts and
// drive the resolution-side rename: the single-edge and combined
// assemblers derive per-type signature lists from the configured
// edge-type map (inverted, with the (Entity, Entity) fallback), and a
// signed relation on matching endpoint types survives resolution.

// signatureConfig covers forward, inverse, explicit-default and fallback
// derivation: EMPLOYED_BY is declared by a custom forward pair and its
// inverse, RELATES_TO by the default pair, and MENTIONS by no signature.
func signatureConfig(c *Config) {
	c.EdgeTypes = map[string]string{
		"EMPLOYED_BY": "A person is employed by an organization",
		"MENTIONS":    "A generic mention relation",
		"RELATES_TO":  "A generic relation between two entities",
	}
	c.EdgeTypeMap = map[EdgeKey][]string{
		{From: "Person", To: "Organization"}: {"EMPLOYED_BY"},
		{From: "Organization", To: "Person"}: {"EMPLOYED_BY"},
		{From: "Entity", To: "Entity"}:       {"RELATES_TO"},
	}
}

// expectedFactTypes is the exact FACT_TYPES payload both extraction
// prompts must carry: sorted type names, EMPLOYED_BY's signatures in the
// sorted pair order (Organization first), and the (Entity, Entity)
// fallback for the undeclared MENTIONS type.
const expectedFactTypes = `[{"fact_type_name": "EMPLOYED_BY", "fact_type_signatures": [["Organization", "Person"], ["Person", "Organization"]], "fact_type_description": "A person is employed by an organization"}, {"fact_type_name": "MENTIONS", "fact_type_signatures": [["Entity", "Entity"]], "fact_type_description": "A generic mention relation"}, {"fact_type_name": "RELATES_TO", "fact_type_signatures": [["Entity", "Entity"]], "fact_type_description": "A generic relation between two entities"}]`

// factTypesOf extracts the fact-types payload from a rendered user
// message; the edge prompt spells the section FACT_TYPES, the combined
// prompt FACT TYPES.
func factTypesOf(t *testing.T, user, open, closing string) string {
	t.Helper()
	start := strings.Index(user, open)
	if start < 0 {
		t.Fatalf("user message carries no %s section: %s", open, user)
	}
	start += len(open)
	end := strings.Index(user[start:], closing)
	if end < 0 {
		t.Fatalf("%s section never closes: %s", open, user)
	}
	return user[start : start+end]
}

func TestSingleEdgePromptCarriesConfiguredSignatures(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t, withConfig(signatureConfig))
	_, err := env.add()
	requireNoError(t, err)
	for _, call := range env.llm.callList() {
		if call.Schema != "ExtractedEdges" {
			continue
		}
		if got := factTypesOf(t, call.User, "<FACT_TYPES>\n", "\n</FACT_TYPES>"); got != expectedFactTypes {
			t.Fatalf("FACT_TYPES = %s, want %s", got, expectedFactTypes)
		}
		return
	}
	t.Fatalf("the scenario made no ExtractedEdges call")
}

func TestCombinedPromptCarriesConfiguredSignatures(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t, withConfig(signatureConfig))
	env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
	env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
	_, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("first content"))
	requireNoError(t, err)
	for _, call := range env.llm.callList() {
		if call.Schema != "CombinedExtraction" {
			continue
		}
		if got := factTypesOf(t, call.User, "<FACT TYPES>\n", "\n</FACT TYPES>"); got != expectedFactTypes {
			t.Fatalf("FACT TYPES = %s, want %s", got, expectedFactTypes)
		}
		return
	}
	t.Fatalf("the scenario made no CombinedExtraction call")
}

// TestEdgeTypeSignatureEnforcement covers the resolution side: a relation
// assigned to matching endpoint types keeps its typed relation and
// attributes, while a signed name on mismatching endpoints is renamed to
// the default relation and loses them. The signature is declared for the
// person-to-organization direction only, so the undeclared reverse
// direction must also fall to the default relation.
func TestEdgeTypeSignatureEnforcement(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t, withConfig(func(c *Config) {
		c.EdgeTypes = map[string]string{
			"EMPLOYED_BY": "A person is employed by an organization",
			"RELATES_TO":  "A generic relation between two entities",
		}
		c.EdgeTypeMap = map[EdgeKey][]string{
			{From: "Person", To: "Organization"}: {"EMPLOYED_BY"},
		}
	}))
	person := models.EntityNode{UUID: "node-person", Labels: []string{"Entity", "Person"}}
	organization := models.EntityNode{UUID: "node-organization", Labels: []string{"Entity", "Organization"}}
	plain := models.EntityNode{UUID: "node-plain", Labels: []string{"Entity"}}
	nodes := map[string]models.EntityNode{
		person.UUID:       person,
		organization.UUID: organization,
		plain.UUID:        plain,
	}
	edges := []models.EntityEdge{
		{
			Name: "EMPLOYED_BY", SourceNodeUUID: person.UUID, TargetNodeUUID: organization.UUID,
			Attributes: models.Attributes{"since": "2020"},
		},
		{
			Name: "EMPLOYED_BY", SourceNodeUUID: organization.UUID, TargetNodeUUID: person.UUID,
			Attributes: models.Attributes{"since": "2020"},
		},
		{
			Name: "EMPLOYED_BY", SourceNodeUUID: plain.UUID, TargetNodeUUID: plain.UUID,
			Attributes: models.Attributes{"since": "2020"},
		},
	}
	matching := make([][]string, len(edges))
	for i, edge := range edges {
		matching[i] = env.g.edgeTypesForEndpoints(edge, nodes)
	}
	got := env.g.enforceEdgeTypeSignatures(edges, matching)

	if got[0].Name != "EMPLOYED_BY" || got[0].Attributes["since"] != "2020" {
		t.Fatalf("matching endpoints: edge = %q attributes %v, want the typed relation and attributes kept", got[0].Name, got[0].Attributes)
	}
	if got[1].Name != defaultEdgeName || len(got[1].Attributes) != 0 {
		t.Fatalf("reversed direction: edge = %q attributes %v, want the default relation with cleared attributes because only person-to-organization declares the typed relation", got[1].Name, got[1].Attributes)
	}
	if got[2].Name != defaultEdgeName || len(got[2].Attributes) != 0 {
		t.Fatalf("mismatching endpoints: edge = %q attributes %v, want the default relation with cleared attributes", got[2].Name, got[2].Attributes)
	}
}
