package prompts

import (
	"math"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// TestPyReprPythonLiterals pins the Python repr dialect over the value
// shapes prompts interpolate: booleans spell True/False, negative floats
// carry their sign exactly once in both exponent and fixed branches, and
// negative zero keeps its sign. Expected strings follow Python repr
// rules (shortest round-trip digits, exponent form outside
// 1e-4 <= abs < 1e16).
func TestPyReprPythonLiterals(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		in   any
		want string
	}{
		{"true", true, "True"},
		{"false", false, "False"},
		{"none", nil, "None"},
		{"negative small exponent", float64(-1e-5), "-1e-05"},
		{"negative five exponent", float64(-1e-100), "-1e-100"},
		{"negative at fixed lower boundary", float64(-0.0001), "-0.0001"},
		{"negative just past fixed lower boundary", float64(-0.00001), "-1e-05"},
		{"negative large exponent", float64(-1.5e20), "-1.5e+20"},
		{"negative at fixed upper boundary", float64(-9999999999999998.0), "-9999999999999998.0"},
		{"negative just past fixed upper boundary", float64(-1e16), "-1e+16"},
		{"negative ordinary fixed float", float64(-123.456), "-123.456"},
		{"negative integral fixed float", float64(-2500.0), "-2500.0"},
		{"negative zero", math.Copysign(0, -1), "-0.0"},
		{"positive zero", float64(0), "0.0"},
		{"positive small exponent", float64(1e-5), "1e-05"},
		{"positive large exponent", float64(1e20), "1e+20"},
		{"wide int64 stays exact", int64(-9007199254740993), "-9007199254740993"},
		{"bool and float in a list", []any{true, float64(-1e-5), false}, "[True, -1e-05, False]"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			if got := pyRepr(c.in); got != c.want {
				t.Errorf("pyRepr(%v) = %q, want %q", c.in, got, c.want)
			}
		})
	}
}

// TestRenderNodeAttributesPythonReprValues drives the bool and negative
// float repr shapes through the full prompt render, the path the
// extraction calls embed them on.
func TestRenderNodeAttributesPythonReprValues(t *testing.T) {
	t.Parallel()
	_, user, err := RenderNodeAttributes(NodeAttributesInput{
		EpisodeContent: "Lin Zhao cycled to the Vondelpark.",
		Node: utils.Object{
			{Key: "name", Value: "Lin Zhao"},
			{Key: "attributes", Value: utils.Object{
				{Key: "active", Value: true},
				{Key: "alive", Value: false},
				{Key: "debt", Value: float64(-1e-5)},
				{Key: "balance", Value: math.Copysign(0, -1)},
			}},
		},
	})
	if err != nil {
		t.Fatalf("RenderNodeAttributes failed: %v", err)
	}
	for _, want := range []string{
		"'active': True",
		"'alive': False",
		"'debt': -1e-05",
		"'balance': -0.0",
	} {
		if !strings.Contains(user, want) {
			t.Errorf("the rendered prompt must contain %s; got %s", want, user)
		}
	}
	if strings.Contains(user, "'active': true") || strings.Contains(user, "--1e-05") {
		t.Errorf("the rendered prompt must not carry JSON-style booleans or a double-signed float; got %s", user)
	}
}

// TestEdgeTypesJSONSignatureShape pins the fact-type serialization: the
// pinned three-key object order with each endpoint signature as a
// two-element array, in the entry's given order.
func TestEdgeTypesJSONSignatureShape(t *testing.T) {
	t.Parallel()
	got, err := edgeTypesJSON([]EdgeType{
		{
			Name:        "EMPLOYED_BY",
			Description: "A person is employed by an organization",
			Signatures:  [][2]string{{"Organization", "Person"}, {"Person", "Organization"}},
		},
		{
			Name:        "RELATES_TO",
			Description: "A generic relation between two entities",
			Signatures:  [][2]string{{"Entity", "Entity"}},
		},
	})
	if err != nil {
		t.Fatalf("edgeTypesJSON failed: %v", err)
	}
	want := `[{"fact_type_name": "EMPLOYED_BY", "fact_type_signatures": [["Organization", "Person"], ["Person", "Organization"]], "fact_type_description": "A person is employed by an organization"}, {"fact_type_name": "RELATES_TO", "fact_type_signatures": [["Entity", "Entity"]], "fact_type_description": "A generic relation between two entities"}]`
	if got != want {
		t.Fatalf("edgeTypesJSON = %s, want %s", got, want)
	}
}
