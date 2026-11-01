package driver_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"testing"

	falkordb "github.com/FalkorDB/falkordb-go/v2"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// maxFuzzLen caps mutation-amplified inputs: boundary work is linear in
// input length, so unbounded strings would slow brief fuzz runs without
// adding coverage beyond the committed 10KB seeds.
const maxFuzzLen = 1 << 16

// fuzzRole names the parameter under conversion; it appears in every
// rejection message and doubles as the header key during marshaling.
const fuzzRole = "fuzz-value"

// specLabelPattern is compiled from the spec's label regex text, not from
// the validator's own pattern: the spec is the oracle, so a validator that
// drifts from the spec fails the fuzz targets instead of agreeing with
// itself.
var specLabelPattern = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)

// adversarialSeeds lists the spec's adversarial value classes plus valid
// controls. Duplicated in the models fuzz test on purpose: fuzz seeding is
// test-local and the two packages deliberately share no test package.
func adversarialSeeds() []string {
	return []string{
		// Valid controls.
		"Entity", "_private", "A9_z", "x",
		// Quote, escape and whitespace payloads.
		"\"", "'", "\\", "quote\"double", "back\\slash",
		"trailing\n", "carriage\r", "tab\tbetween", "space label",
		// NUL and control characters.
		"\x00", "Entity\x00Tail", "\x01", "\x1f", "\x7f",
		// Multi-byte runes.
		"кириллица", "你好", "e\u0301", "😀",
		// Cypher-shaped payloads.
		"MATCH (n) DETACH DELETE n", "Entity} RETURN 1 //",
		"back`tick", "`Entity`", "semi;colon",
		// Templates and near-miss identifiers.
		"${injection}", "1starts-digit", "dash-label", "with.dot", "",
		// Oversized values.
		strings.Repeat("A", 10*1024), strings.Repeat("\x00", 1024),
	}
}

// adversarialJSONSeeds feeds the composite target: JSON scalars (which
// must be accepted), maps (which must be rejected before the client can
// splice them into query text), arrays and nested composites (either
// outcome, rejections Validation-kind), plus junk exercising the skip
// branch.
func adversarialJSONSeeds() []string {
	return []string{
		// JSON scalars: acceptance is the required outcome.
		`"plain"`, `""`, "true", "false", "0", "-0", "-4.5", "1e2", "3.14159",
		`"quote \" backslash \\ newline \n"`,
		`"MATCH (n) DETACH DELETE n"`, `"${injection}"`, `"😀 你好"`, "\"`Entity`\"",
		// Maps: rejection mandatory - the client flattens these silently.
		"{}", `{"k":"v"}`, `{"k":{"nested":true}}`, `{"a":1,"b":[1,2]}`,
		fmt.Sprintf(`{"k":%q}`, strings.Repeat("a", 10*1024)),
		// Arrays and nesting: any outcome, rejections Validation-kind.
		"[]", "[1,2,3]", `["a","b"]`, `[{"k":1}]`, "[[1],[2]]",
		`{"a":{"b":{"c":[1,{"d":null}]}}}`,
		// null decodes to untyped nil: the nil-shape rejection path.
		"null",
		// Not decodable JSON: exercises the skip branch.
		"not json", "", "MATCH (n) DETACH DELETE n",
	}
}

// fuzzRejection asserts the boundary's rejection contract: a
// grapherr.Error of Validation kind carrying actionable detail. A bare
// error here is a fuzz failure; a panic fails the run on its own.
func fuzzRejection(t *testing.T, err error) {
	t.Helper()
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindValidation {
		t.Fatalf("rejection must be a Validation-kind grapherr.Error, got %v", err)
	}
	if ge.Detail == "" && ge.Cause == nil {
		t.Fatalf("rejection must carry actionable detail: %v", err)
	}
}

// clientSupported reports whether v is a shape the pinned client's
// parameter switch serializes. map[string]any is deliberately excluded:
// the client's renderer flattens maps into the CYPHER header without any
// error, which is exactly the silent parameter splice this boundary
// exists to prevent.
func clientSupported(v any) bool {
	switch v.(type) {
	case nil, string, bool, int, int64, float64, []string, []any:
		return true
	default:
		return false
	}
}

// assertSerializeStable proves the serialization invariant for one
// accepted parameter. The pinned client's header builder is a pure
// function (no connection, no I/O), so marshaling runs offline here and
// the strong form is checked: serialize(parse(serialize(x))) == serialize(x).
// If a client upgrade ever removes the exported marshal path, drop back
// to the clientSupported membership check alone and note the degradation
// here so the upgrade that restores it re-enables the round trip.
func assertSerializeStable(t *testing.T, converted any) {
	t.Helper()
	if !clientSupported(converted) {
		t.Fatalf("accepted value of type %T is outside the client's supported parameter set", converted)
	}
	first := falkordb.BuildParamsHeader(map[string]any{fuzzRole: converted})
	if second := falkordb.BuildParamsHeader(map[string]any{fuzzRole: converted}); first != second {
		t.Fatalf("client marshaling of %T is not deterministic: %q vs %q", converted, first, second)
	}
	if converted == nil {
		return // the null sentinel renders as the stable literal null
	}
	lit := strings.TrimSuffix(strings.TrimPrefix(first, fmt.Sprintf("CYPHER %s=", fuzzRole)), " ")
	reparsed, err := parseClientLiteral(lit, converted)
	if err != nil {
		t.Fatalf("client rendering %q does not parse back: %v", first, err)
	}
	if again := falkordb.BuildParamsHeader(map[string]any{fuzzRole: reparsed}); again != first {
		t.Fatalf("serialize(parse(serialize(x))) != serialize(x): %q vs %q", again, first)
	}
}

// parseClientLiteral reads the client-rendered literal back into a Go
// value. Dispatch follows the converted value's Go type so integer
// renderings stay integers and negative zero survives the trip. Arrays
// and the null sentinel have no textual re-parse: re-parsing them would
// re-implement the client's renderer as a second oracle, so they keep the
// deterministic-marshaling check only and pass through unchanged.
func parseClientLiteral(lit string, converted any) (any, error) {
	switch converted.(type) {
	case string:
		return strconv.Unquote(lit)
	case bool:
		return strconv.ParseBool(lit)
	case int, int64:
		return strconv.ParseInt(lit, 10, 64)
	case float64:
		return strconv.ParseFloat(lit, 64)
	default:
		return converted, nil
	}
}

// FuzzToParam drives the string-scalar conversion boundary: no input may
// panic, accepted values must stay within the client's supported set and
// re-serialize stably, and any future rejection must be a Validation-kind
// error with actionable detail.
func FuzzToParam(f *testing.F) {
	for _, seed := range adversarialSeeds() {
		f.Add(seed)
	}
	f.Fuzz(func(t *testing.T, raw string) {
		if len(raw) > maxFuzzLen {
			t.Skip("input above the size cap")
		}
		got, err := driver.ToParam(raw, fuzzRole)
		if err != nil {
			fuzzRejection(t, err)
			return
		}
		assertSerializeStable(t, got)
	})
}

// FuzzToParamComposite reaches the composite branches of the boundary:
// the fuzz string is JSON-decoded into any, yielding maps, arrays and
// nested values the mutation engine could not invent as plain Go values.
// A decoded map MUST be rejected - a silently flattened map is the
// parameter-splice failure this target exists to catch - while the JSON
// scalars bool, float64 and string MUST be accepted.
func FuzzToParamComposite(f *testing.F) {
	for _, seed := range adversarialJSONSeeds() {
		f.Add(seed)
	}
	f.Fuzz(func(t *testing.T, raw string) {
		if len(raw) > maxFuzzLen {
			t.Skip("input above the size cap")
		}
		var decoded any
		if json.Unmarshal([]byte(raw), &decoded) != nil {
			t.Skip("not decodable JSON - the scalar target covers raw strings")
		}
		switch value := decoded.(type) {
		case map[string]any:
			_, err := driver.ToParam(value, fuzzRole)
			if err == nil {
				t.Fatalf("decoded map accepted: the client would silently flatten %v into the query header", raw)
			}
			fuzzRejection(t, err)
		case bool, float64, string:
			got, err := driver.ToParam(value, fuzzRole)
			if err != nil {
				t.Fatalf("JSON scalar %T must be accepted, got %v", value, err)
			}
			assertSerializeStable(t, got)
		default:
			_, err := driver.ToParam(value, fuzzRole)
			if err == nil {
				return
			}
			fuzzRejection(t, err)
		}
	})
}

// FuzzAssertLabel drives the driver-side identifier guard against the
// spec's own regex: AssertLabel must accept exactly the strings the spec
// allows and reject everything else with a Validation-kind error.
func FuzzAssertLabel(f *testing.F) {
	for _, seed := range adversarialSeeds() {
		f.Add(seed)
	}
	f.Fuzz(func(t *testing.T, s string) {
		if len(s) > maxFuzzLen {
			t.Skip("input above the size cap")
		}
		err := driver.AssertLabel(s)
		if valid := specLabelPattern.MatchString(s); valid != (err == nil) {
			t.Fatalf("AssertLabel(%q) = %v, spec oracle says valid=%v", s, err, valid)
		}
		if err != nil {
			fuzzRejection(t, err)
		}
	})
}
