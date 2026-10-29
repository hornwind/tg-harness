package ctxbuild

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"
)

// sampleRules returns count rule files with deterministic Name/Content values,
// already sorted by Name ascending (the contract loadRulesIndex guarantees).
func sampleRules(count int) []Rule {
	rules := make([]Rule, 0, count)
	for i := range count {
		name := fmt.Sprintf("rule-%02d", i)
		content := fmt.Sprintf("content for rule %d", i)
		rules = append(rules, Rule{Name: name, Content: content})
	}
	return rules
}

// assertLeafMapsEqual fails the test if the two name-to-hash maps differ on
// any key in leafNames. Used by determinism and round-trip tests.
func assertLeafMapsEqual(t *testing.T, want, got map[string][]byte) {
	t.Helper()
	for _, name := range leafNames {
		if !slices.Equal(want[name], got[name]) {
			t.Fatalf("leaf %q mismatch: want %x, got %x", name, want[name], got[name])
		}
	}
}

// TestComputeContextMerkle_Determinism verifies that identical inputs produce
// identical root and leaf hashes across repeated calls. The hash function is
// concurrency-safe (fresh digest per call), so there is no hidden state that
// could make results drift between invocations.
func TestComputeContextMerkle_Determinism(t *testing.T) {
	t.Parallel()
	rules := sampleRules(3)
	root1, leaves1, err := computeContextMerkle("system", "agent", "skills", rules, "")
	if err != nil {
		t.Fatalf("first call failed: %v", err)
	}
	root2, leaves2, err := computeContextMerkle("system", "agent", "skills", rules, "")
	if err != nil {
		t.Fatalf("second call failed: %v", err)
	}
	if !slices.Equal(root1, root2) {
		t.Fatalf("root not deterministic: %x vs %x", root1, root2)
	}
	assertLeafMapsEqual(t, leaves1, leaves2)
}

// TestComputeContextMerkle_OrderSensitivity verifies that swapping two
// component values between the system_prompt and agent_reminder positions
// produces a different root. This confirms the leaf order is load-bearing and
// that per-position assignment matters, not just the multiset of values.
func TestComputeContextMerkle_OrderSensitivity(t *testing.T) {
	t.Parallel()
	rootA, _, err := computeContextMerkle("alpha", "beta", "gamma", nil, "")
	if err != nil {
		t.Fatalf("call A failed: %v", err)
	}
	rootB, _, err := computeContextMerkle("beta", "alpha", "gamma", nil, "")
	if err != nil {
		t.Fatalf("call B failed: %v", err)
	}
	if slices.Equal(rootA, rootB) {
		t.Fatalf("swapping system_prompt and agent_reminder did not change root: %x", rootA)
	}
}

// TestComputeContextMerkle_ZeroRules verifies that an empty rules slice still
// yields a 32-byte root and a 5-entry leaves map, and that the rules leaf is
// exactly sha256 of the empty pre-image (the constant "no rules" baseline).
// The rules leaf is always present so the tree can distinguish "no rules" from
// any populated set.
func TestComputeContextMerkle_ZeroRules(t *testing.T) {
	t.Parallel()
	root, leaves, err := computeContextMerkle("system", "agent", "skills", nil, "")
	if err != nil {
		t.Fatalf("compute failed: %v", err)
	}
	if got := len(root); got != 32 {
		t.Fatalf("root length: want 32, got %d", got)
	}
	if got := len(leaves); got != 5 {
		t.Fatalf("leaves count: want 5, got %d", got)
	}
	emptyHash := sha256.Sum256([]byte{})
	if !slices.Equal(leaves["rules"], emptyHash[:]) {
		t.Fatalf("rules leaf for 0 rules: want sha256(\"\") = %x, got %x", emptyHash[:], leaves["rules"])
	}
}

// TestComputeContextMerkle_FivePlusRules verifies that 5 rule files produce a
// valid 32-byte root with a 5-entry leaves map. The rules are concatenated in
// the given (pre-sorted) order into a single leaf, so the tree topology stays
// fixed at 5 leaves regardless of rule count.
func TestComputeContextMerkle_FivePlusRules(t *testing.T) {
	t.Parallel()
	rules := sampleRules(5)
	root, leaves, err := computeContextMerkle("system", "agent", "skills", rules, "")
	if err != nil {
		t.Fatalf("compute failed: %v", err)
	}
	if got := len(root); got != 32 {
		t.Fatalf("root length: want 32, got %d", got)
	}
	if got := len(leaves); got != 5 {
		t.Fatalf("leaves count: want 5, got %d", got)
	}
	// Same sorted input must be deterministic.
	root2, _, err := computeContextMerkle("system", "agent", "skills", rules, "")
	if err != nil {
		t.Fatalf("repeat call failed: %v", err)
	}
	if !slices.Equal(root, root2) {
		t.Fatalf("5-rule root not deterministic: %x vs %x", root, root2)
	}
}

// TestComputeContextMerkle_RulesSorting verifies that the function is stable
// given already-sorted input: two calls with the same sorted slice produce the
// same root. The function itself does NOT sort (it hashes in the order given);
// the caller loadRulesIndex is responsible for pre-sorting. The reversed-order
// assertion documents that contract: feeding unsorted input changes the root.
func TestComputeContextMerkle_RulesSorting(t *testing.T) {
	t.Parallel()
	sorted := sampleRules(4)
	rootSorted1, _, err := computeContextMerkle("system", "agent", "skills", sorted, "")
	if err != nil {
		t.Fatalf("first sorted call failed: %v", err)
	}
	rootSorted2, _, err := computeContextMerkle("system", "agent", "skills", sorted, "")
	if err != nil {
		t.Fatalf("second sorted call failed: %v", err)
	}
	if !slices.Equal(rootSorted1, rootSorted2) {
		t.Fatalf("sorted rules not stable: %x vs %x", rootSorted1, rootSorted2)
	}
	// Reversed input must produce a different root (order-sensitive contract).
	reversed := slices.Clone(sorted)
	slices.Reverse(reversed)
	rootReversed, _, err := computeContextMerkle("system", "agent", "skills", reversed, "")
	if err != nil {
		t.Fatalf("reversed call failed: %v", err)
	}
	if slices.Equal(rootSorted1, rootReversed) {
		t.Fatalf("reversed-order rules produced same root as sorted; function should be order-sensitive")
	}
}

// TestComputeContextMerkle_FiveLeafDeterministic verifies the five-leaf tree:
// leafNames carries tool_catalog appended last, two computations of identical
// inputs (catalog included) produce the identical root and per-leaf hashes,
// and the tree still yields a 32-byte root despite the odd leaf count
// (go-merkletree duplicates the last node at odd levels).
func TestComputeContextMerkle_FiveLeafDeterministic(t *testing.T) {
	t.Parallel()
	wantNames := []string{"system_prompt", "agent_reminder", "skills_reminder", "rules", "tool_catalog"}
	if !slices.Equal(leafNames, wantNames) {
		t.Fatalf("leafNames: want %v, got %v", wantNames, leafNames)
	}

	rules := sampleRules(2)
	root1, leaves1, err := computeContextMerkle("system", "agent", "skills", rules, "catalog-A")
	if err != nil {
		t.Fatalf("first call failed: %v", err)
	}
	root2, leaves2, err := computeContextMerkle("system", "agent", "skills", rules, "catalog-A")
	if err != nil {
		t.Fatalf("second call failed: %v", err)
	}
	if got := len(root1); got != 32 {
		t.Fatalf("root length: want 32, got %d", got)
	}
	if got := len(leaves1); got != 5 {
		t.Fatalf("leaves count: want 5, got %d", got)
	}
	if !slices.Equal(root1, root2) {
		t.Fatalf("root not deterministic: %x vs %x", root1, root2)
	}
	assertLeafMapsEqual(t, leaves1, leaves2)
}

// TestComputeContextMerkle_DistinctCatalogs verifies that changing only the
// catalog changes the tool_catalog leaf and the root while the first four
// leaves keep their hashes: each leaf is the SHA-256 of its raw input, so the
// per-leaf values are independent of tree shape.
func TestComputeContextMerkle_DistinctCatalogs(t *testing.T) {
	t.Parallel()
	rules := sampleRules(2)
	rootA, leavesA, err := computeContextMerkle("system", "agent", "skills", rules, "catalog-A")
	if err != nil {
		t.Fatalf("call A failed: %v", err)
	}
	rootB, leavesB, err := computeContextMerkle("system", "agent", "skills", rules, "catalog-B")
	if err != nil {
		t.Fatalf("call B failed: %v", err)
	}

	wantA := sha256.Sum256([]byte("catalog-A"))
	if !slices.Equal(leavesA["tool_catalog"], wantA[:]) {
		t.Fatalf("tool_catalog leaf: want sha256(catalog-A) = %x, got %x", wantA[:], leavesA["tool_catalog"])
	}
	if slices.Equal(leavesA["tool_catalog"], leavesB["tool_catalog"]) {
		t.Fatalf("distinct catalogs produced identical tool_catalog leaf: %x", leavesA["tool_catalog"])
	}
	for _, name := range leafNames[:4] {
		if !slices.Equal(leavesA[name], leavesB[name]) {
			t.Fatalf("leaf %q must not depend on the catalog: %x vs %x", name, leavesA[name], leavesB[name])
		}
	}
	if slices.Equal(rootA, rootB) {
		t.Fatalf("distinct catalogs produced identical root: %x", rootA)
	}
}

// TestComputeContextMerkle_EmptyCatalogStable verifies that an absent catalog
// (empty option string) is hashed as-is: the leaf is sha256("") and repeated
// computations yield the same root.
func TestComputeContextMerkle_EmptyCatalogStable(t *testing.T) {
	t.Parallel()
	root1, leaves1, err := computeContextMerkle("system", "agent", "skills", nil, "")
	if err != nil {
		t.Fatalf("first call failed: %v", err)
	}
	root2, _, err := computeContextMerkle("system", "agent", "skills", nil, "")
	if err != nil {
		t.Fatalf("second call failed: %v", err)
	}
	if !slices.Equal(root1, root2) {
		t.Fatalf("empty-catalog root not stable: %x vs %x", root1, root2)
	}
	emptyHash := sha256.Sum256([]byte{})
	if !slices.Equal(leaves1["tool_catalog"], emptyHash[:]) {
		t.Fatalf("empty-catalog leaf: want sha256(\"\") = %x, got %x", emptyHash[:], leaves1["tool_catalog"])
	}
}

// TestEncodeDecodeMerkleEnvelope_RoundTrip verifies that encoding a merkle
// root and leaves then decoding the result reproduces the identical root,
// leaves, and version. This is the core storage contract: what Build writes is
// what CommitCompaction reads back.
func TestEncodeDecodeMerkleEnvelope_RoundTrip(t *testing.T) {
	t.Parallel()
	root, leaves, err := computeContextMerkle("system", "agent", "skills", sampleRules(2), "")
	if err != nil {
		t.Fatalf("compute failed: %v", err)
	}
	encoded, err := encodeMerkleEnvelope(root, leaves)
	if err != nil {
		t.Fatalf("encode failed: %v", err)
	}
	v, decodedRoot, decodedLeaves, err := decodeMerkleEnvelope(encoded)
	if err != nil {
		t.Fatalf("decode failed: %v", err)
	}
	if v != merkleEnvelopeVersionCurrent {
		t.Fatalf("version: want %d, got %d", merkleEnvelopeVersionCurrent, v)
	}
	if !slices.Equal(root, decodedRoot) {
		t.Fatalf("root round-trip mismatch: %x vs %x", root, decodedRoot)
	}
	assertLeafMapsEqual(t, leaves, decodedLeaves)
}

// TestEncodeDecodeMerkleEnvelope_V2FiveLeavesRoundTrip verifies the v2 wire
// shape: encode writes all five leaf hashes and decode reproduces them and
// the root, tool_catalog included.
func TestEncodeDecodeMerkleEnvelope_V2FiveLeavesRoundTrip(t *testing.T) {
	t.Parallel()
	root, leaves, err := computeContextMerkle("system", "agent", "skills", sampleRules(2), "catalog-X")
	if err != nil {
		t.Fatalf("compute failed: %v", err)
	}
	encoded, err := encodeMerkleEnvelope(root, leaves)
	if err != nil {
		t.Fatalf("encode failed: %v", err)
	}
	v, decodedRoot, decodedLeaves, err := decodeMerkleEnvelope(encoded)
	if err != nil {
		t.Fatalf("decode failed: %v", err)
	}
	if v != merkleEnvelopeVersionCurrent {
		t.Fatalf("version: want %d, got %d", merkleEnvelopeVersionCurrent, v)
	}
	if !slices.Equal(root, decodedRoot) {
		t.Fatalf("root round-trip mismatch: %x vs %x", root, decodedRoot)
	}
	if got := len(decodedLeaves); got != 5 {
		t.Fatalf("decoded leaves count: want 5, got %d", got)
	}
	if _, ok := decodedLeaves["tool_catalog"]; !ok {
		t.Fatal("decoded leaves missing tool_catalog")
	}
	assertLeafMapsEqual(t, leaves, decodedLeaves)
}

// TestDecodeMerkleEnvelope_VersionTable is the decode version contract: the
// legacy version is accepted with contents ignored (migration path), the
// current version is accepted with full leaf validation, anything outside the
// accepted set fails closed, malformed JSON never reaches the version logic,
// and a current envelope missing a leaf key fails closed.
func TestDecodeMerkleEnvelope_VersionTable(t *testing.T) {
	t.Parallel()
	zeroHex := hex.EncodeToString(make([]byte, 32))
	fullLeaves := func() map[string]string {
		m := make(map[string]string, len(leafNames))
		for _, name := range leafNames {
			m[name] = zeroHex
		}
		return m
	}

	t.Run("LegacyV1AcceptedContentsIgnored", func(t *testing.T) {
		t.Parallel()
		// Root and leaves are deliberately unparsable: the legacy path must
		// return before either is touched.
		env := merkleEnvelopeData{
			V:      merkleEnvelopeVersionLegacy,
			Root:   "not-hex",
			Leaves: map[string]string{},
		}
		data, err := json.Marshal(env)
		if err != nil {
			t.Fatalf("marshal failed: %v", err)
		}
		v, root, leaves, err := decodeMerkleEnvelope(data)
		if err != nil {
			t.Fatalf("legacy envelope should decode without parsing contents: %v", err)
		}
		if v != merkleEnvelopeVersionLegacy {
			t.Fatalf("version: want %d, got %d", merkleEnvelopeVersionLegacy, v)
		}
		if root != nil {
			t.Fatalf("root: want nil for legacy envelope, got %x", root)
		}
		if leaves != nil {
			t.Fatalf("leaves: want nil for legacy envelope, got %v", leaves)
		}
	})

	t.Run("CurrentV2AcceptedAllLeafKeys", func(t *testing.T) {
		t.Parallel()
		env := merkleEnvelopeData{
			V:      merkleEnvelopeVersionCurrent,
			Root:   zeroHex,
			Leaves: fullLeaves(),
		}
		data, err := json.Marshal(env)
		if err != nil {
			t.Fatalf("marshal failed: %v", err)
		}
		v, root, leaves, err := decodeMerkleEnvelope(data)
		if err != nil {
			t.Fatalf("current envelope with all leaf keys should decode: %v", err)
		}
		if v != merkleEnvelopeVersionCurrent {
			t.Fatalf("version: want %d, got %d", merkleEnvelopeVersionCurrent, v)
		}
		want := make([]byte, 32)
		if !slices.Equal(root, want) {
			t.Fatalf("root: want %x, got %x", want, root)
		}
		if len(leaves) != len(leafNames) {
			t.Fatalf("leaves count: want %d, got %d", len(leafNames), len(leaves))
		}
		for _, name := range leafNames {
			if !slices.Equal(leaves[name], want) {
				t.Fatalf("leaf %q: want %x, got %x", name, want, leaves[name])
			}
		}
	})

	t.Run("UnsupportedVersions", func(t *testing.T) {
		t.Parallel()
		for _, badV := range []int{0, 3} {
			env := merkleEnvelopeData{
				V:      badV,
				Root:   zeroHex,
				Leaves: fullLeaves(),
			}
			data, err := json.Marshal(env)
			if err != nil {
				t.Fatalf("marshal failed: %v", err)
			}
			_, _, _, err = decodeMerkleEnvelope(data)
			if err == nil {
				t.Fatalf("version %d: expected unsupported-version error, got nil", badV)
			}
			if !strings.Contains(err.Error(), "unsupported merkle envelope version") {
				t.Fatalf("version %d: error should mention unsupported version, got: %v", badV, err)
			}
			if !strings.Contains(err.Error(), fmt.Sprintf("got %d", badV)) {
				t.Fatalf("version %d: error should report the stored version, got: %v", badV, err)
			}
		}
	})

	t.Run("MalformedJSON", func(t *testing.T) {
		t.Parallel()
		_, _, _, err := decodeMerkleEnvelope([]byte("{not json"))
		if err == nil {
			t.Fatal("expected error for malformed input, got nil")
		}
		if !strings.Contains(err.Error(), "failed to decode merkle envelope") {
			t.Fatalf("error should mention decode failure, got: %v", err)
		}
	})

	t.Run("CurrentV2MissingLeafKey", func(t *testing.T) {
		t.Parallel()
		leaves := fullLeaves()
		delete(leaves, "rules")
		env := merkleEnvelopeData{
			V:      merkleEnvelopeVersionCurrent,
			Root:   zeroHex,
			Leaves: leaves,
		}
		data, err := json.Marshal(env)
		if err != nil {
			t.Fatalf("marshal failed: %v", err)
		}
		_, _, _, err = decodeMerkleEnvelope(data)
		if err == nil {
			t.Fatal("expected error for current envelope missing a leaf key, got nil")
		}
		if !strings.Contains(err.Error(), "missing") {
			t.Fatalf("error should mention the missing leaf, got: %v", err)
		}
		if !strings.Contains(err.Error(), "rules") {
			t.Fatalf("error should name the missing leaf, got: %v", err)
		}
	})
}

// TestDecodeMerkleEnvelope_CurrentV2MissingToolCatalog verifies that a v2
// envelope lacking the tool_catalog key fails closed: the five-leaf contract
// is mandatory for the current version, so a partial envelope must never be
// silently compared against a five-leaf root.
func TestDecodeMerkleEnvelope_CurrentV2MissingToolCatalog(t *testing.T) {
	t.Parallel()
	zeroHex := hex.EncodeToString(make([]byte, 32))
	leaves := make(map[string]string, len(leafNames))
	for _, name := range leafNames {
		leaves[name] = zeroHex
	}
	delete(leaves, "tool_catalog")
	env := merkleEnvelopeData{
		V:      merkleEnvelopeVersionCurrent,
		Root:   zeroHex,
		Leaves: leaves,
	}
	data, err := json.Marshal(env)
	if err != nil {
		t.Fatalf("marshal failed: %v", err)
	}
	_, _, _, err = decodeMerkleEnvelope(data)
	if err == nil {
		t.Fatal("expected error for v2 envelope missing tool_catalog, got nil")
	}
	if !strings.Contains(err.Error(), "missing") {
		t.Fatalf("error should mention the missing leaf, got: %v", err)
	}
	if !strings.Contains(err.Error(), "tool_catalog") {
		t.Fatalf("error should name tool_catalog, got: %v", err)
	}
}

// TestDecodeMerkleEnvelope_BadVersion verifies that envelope versions outside
// the accepted set are rejected with a descriptive error. v0 and v3 exercise
// both sides of the accepted range. The version check fires before hex
// decoding, so a newer format fails closed rather than silently comparing
// against a differently-structured root.
func TestDecodeMerkleEnvelope_BadVersion(t *testing.T) {
	t.Parallel()
	for _, badV := range []int{0, 3} {
		t.Run(fmt.Sprintf("V%d", badV), func(t *testing.T) {
			t.Parallel()
			badEnv := merkleEnvelopeData{
				V:    badV,
				Root: "00",
				Leaves: map[string]string{
					"system_prompt":   "00",
					"agent_reminder":  "00",
					"skills_reminder": "00",
					"rules":           "00",
				},
			}
			data, err := json.Marshal(badEnv)
			if err != nil {
				t.Fatalf("failed to marshal bad-version envelope: %v", err)
			}
			_, _, _, err = decodeMerkleEnvelope(data)
			if err == nil {
				t.Fatalf("expected error for version %d, got nil", badV)
			}
			if !strings.Contains(err.Error(), "unsupported merkle envelope version") {
				t.Fatalf("error should mention unsupported version, got: %v", err)
			}
			if !strings.Contains(err.Error(), fmt.Sprintf("got %d", badV)) {
				t.Fatalf("error should report got %d, got: %v", badV, err)
			}
		})
	}
}

// TestDecodeMerkleEnvelope_MalformedJSON verifies that invalid JSON is rejected
// with a descriptive error that names the operation and points to recovery.
func TestDecodeMerkleEnvelope_MalformedJSON(t *testing.T) {
	t.Parallel()
	// Each case is syntactically invalid JSON (not just semantically wrong):
	// json.Unmarshal must fail on each before the version or hex guards run.
	cases := [][]byte{
		[]byte("{not json"),
		[]byte(""),
		[]byte("{"),
	}
	for i, data := range cases {
		_, _, _, err := decodeMerkleEnvelope(data)
		if err == nil {
			t.Fatalf("case %d: expected error for malformed input %q, got nil", i, data)
		}
		if !strings.Contains(err.Error(), "failed to decode merkle envelope") {
			t.Fatalf("case %d: error should mention decode failure, got: %v", i, err)
		}
	}
}

// TestEncodeMerkleEnvelope_Format verifies the wire format: the JSON has the
// current envelope version, a hex-encoded root of 64 characters (32 bytes),
// and one 64-char hex leaf hash for each name in leafNames. A 64-char hex
// string is the SHA-256 fingerprint length; anything else indicates corruption.
func TestEncodeMerkleEnvelope_Format(t *testing.T) {
	t.Parallel()
	root, leaves, err := computeContextMerkle("system", "agent", "skills", nil, "")
	if err != nil {
		t.Fatalf("compute failed: %v", err)
	}
	encoded, err := encodeMerkleEnvelope(root, leaves)
	if err != nil {
		t.Fatalf("encode failed: %v", err)
	}
	var raw map[string]any
	if err := json.Unmarshal(encoded, &raw); err != nil {
		t.Fatalf("encoded output is not valid JSON: %v", err)
	}
	v, ok := raw["v"].(float64)
	if !ok {
		t.Fatalf("missing or non-numeric v field: %v", raw["v"])
	}
	if v != merkleEnvelopeVersionCurrent {
		t.Fatalf("version: want %d, got %v", merkleEnvelopeVersionCurrent, v)
	}
	rootHex, ok := raw["root"].(string)
	if !ok {
		t.Fatalf("missing or non-string root field: %v", raw["root"])
	}
	if len(rootHex) != 64 {
		t.Fatalf("root hex length: want 64 chars, got %d", len(rootHex))
	}
	if _, err := hex.DecodeString(rootHex); err != nil {
		t.Fatalf("root is not valid hex: %v", err)
	}
	leavesRaw, ok := raw["leaves"].(map[string]any)
	if !ok {
		t.Fatalf("missing or non-object leaves field: %T", raw["leaves"])
	}
	for _, name := range leafNames {
		leafHex, ok := leavesRaw[name].(string)
		if !ok {
			t.Fatalf("leaf %q missing or non-string: %v", name, leavesRaw[name])
		}
		if len(leafHex) != 64 {
			t.Fatalf("leaf %q hex length: want 64 chars, got %d", name, len(leafHex))
		}
		if _, err := hex.DecodeString(leafHex); err != nil {
			t.Fatalf("leaf %q is not valid hex: %v", name, err)
		}
	}
}

// seedEnvelope computes a merkle envelope from the given components and stores
// it under KeyMerkleTree in the bucket. Used by "unchanged" and "changed"
// tests to pre-seed the stored baseline that detectContextChange reads back.
func seedEnvelope(t *testing.T, bucket *MockContextBucket, systemPrompt, agentReminder, skillsReminder string, rules []Rule, toolCatalog string) {
	t.Helper()
	root, leaves, err := computeContextMerkle(systemPrompt, agentReminder, skillsReminder, rules, toolCatalog)
	if err != nil {
		t.Fatalf("computeContextMerkle failed: %v", err)
	}
	envelope, err := encodeMerkleEnvelope(root, leaves)
	if err != nil {
		t.Fatalf("encodeMerkleEnvelope failed: %v", err)
	}
	if err := bucket.Set(KeyMerkleTree, envelope); err != nil {
		t.Fatalf("bucket.Set failed: %v", err)
	}
}

// TestDetectContextChange_SeedCase verifies that the absence of a stored
// envelope (KeyMerkleTree missing) triggers the seed path: no change reported,
// no culprit, a non-nil newEnvelope for the caller to persist, a 32-byte
// currentRoot, and a nil storedRoot.
func TestDetectContextChange_SeedCase(t *testing.T) {
	t.Parallel()
	bucket := NewMockContextBucket()
	rules := sampleRules(2)

	changed, culprit, newEnvelope, currentRoot, storedRoot, err := detectContextChange(
		bucket, "system", "agent", "skills", rules, "", true,
	)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if changed {
		t.Fatal("changed: want false for seed case")
	}
	if culprit != "" {
		t.Fatalf("culprit: want empty for seed case, got %q", culprit)
	}
	if newEnvelope == nil {
		t.Fatal("newEnvelope: want non-nil for seed case")
	}
	if len(currentRoot) != 32 {
		t.Fatalf("currentRoot length: want 32, got %d", len(currentRoot))
	}
	if storedRoot != nil {
		t.Fatalf("storedRoot: want nil for seed case, got %d bytes", len(storedRoot))
	}
}

// TestDetectContextChange_EmptyHistory verifies that when historyNonEmpty is
// false, the function returns the seed-like result (changed=false, storedRoot
// nil) even if every static-context component differs from the stored baseline.
// Compaction must never fire on a first message.
func TestDetectContextChange_EmptyHistory(t *testing.T) {
	t.Parallel()
	bucket := NewMockContextBucket()
	seedEnvelope(t, bucket, "systemA", "agentA", "skillsA", sampleRules(3), "")

	changed, culprit, newEnvelope, currentRoot, storedRoot, err := detectContextChange(
		bucket, "systemB", "agentB", "skillsB", sampleRules(2), "", false,
	)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if changed {
		t.Fatal("changed: want false when history is empty")
	}
	if culprit != "" {
		t.Fatalf("culprit: want empty when history is empty, got %q", culprit)
	}
	if newEnvelope == nil {
		t.Fatal("newEnvelope: want non-nil")
	}
	if len(currentRoot) != 32 {
		t.Fatalf("currentRoot length: want 32, got %d", len(currentRoot))
	}
	if storedRoot != nil {
		t.Fatalf("storedRoot: want nil for empty-history seed case, got %d bytes", len(storedRoot))
	}
}

// TestDetectContextChange_Unchanged verifies that matching stored envelope with
// non-empty history returns changed=false, culprit="", and a non-nil
// storedRoot (the decoded root from the envelope).
func TestDetectContextChange_Unchanged(t *testing.T) {
	t.Parallel()
	bucket := NewMockContextBucket()
	rules := sampleRules(3)
	seedEnvelope(t, bucket, "system", "agent", "skills", rules, "")

	changed, culprit, newEnvelope, currentRoot, storedRoot, err := detectContextChange(
		bucket, "system", "agent", "skills", rules, "", true,
	)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if changed {
		t.Fatal("changed: want false for unchanged context")
	}
	if culprit != "" {
		t.Fatalf("culprit: want empty for unchanged context, got %q", culprit)
	}
	if newEnvelope == nil {
		t.Fatal("newEnvelope: want non-nil")
	}
	if len(currentRoot) != 32 {
		t.Fatalf("currentRoot length: want 32, got %d", len(currentRoot))
	}
	if len(storedRoot) != 32 {
		t.Fatalf("storedRoot length: want 32 for unchanged case, got %d", len(storedRoot))
	}
}

// TestDetectContextChange_SystemPromptChanged verifies that changing only the
// system_prompt component yields changed=true with culprit="system_prompt".
func TestDetectContextChange_SystemPromptChanged(t *testing.T) {
	t.Parallel()
	bucket := NewMockContextBucket()
	rules := sampleRules(2)
	seedEnvelope(t, bucket, "systemA", "agent", "skills", rules, "")

	changed, culprit, _, _, _, err := detectContextChange(
		bucket, "systemB", "agent", "skills", rules, "", true,
	)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !changed {
		t.Fatal("changed: want true")
	}
	if culprit != "system_prompt" {
		t.Fatalf("culprit: want %q, got %q", "system_prompt", culprit)
	}
}

// TestDetectContextChange_AgentReminderChanged verifies that changing only the
// agent_reminder component yields changed=true with culprit="agent_reminder".
func TestDetectContextChange_AgentReminderChanged(t *testing.T) {
	t.Parallel()
	bucket := NewMockContextBucket()
	rules := sampleRules(2)
	seedEnvelope(t, bucket, "system", "agentA", "skills", rules, "")

	changed, culprit, _, _, _, err := detectContextChange(
		bucket, "system", "agentB", "skills", rules, "", true,
	)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !changed {
		t.Fatal("changed: want true")
	}
	if culprit != "agent_reminder" {
		t.Fatalf("culprit: want %q, got %q", "agent_reminder", culprit)
	}
}

// TestDetectContextChange_SkillsReminderChanged verifies that changing only the
// skills_reminder component yields changed=true with culprit="skills_reminder".
func TestDetectContextChange_SkillsReminderChanged(t *testing.T) {
	t.Parallel()
	bucket := NewMockContextBucket()
	rules := sampleRules(2)
	seedEnvelope(t, bucket, "system", "agent", "skillsA", rules, "")

	changed, culprit, _, _, _, err := detectContextChange(
		bucket, "system", "agent", "skillsB", rules, "", true,
	)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !changed {
		t.Fatal("changed: want true")
	}
	if culprit != "skills_reminder" {
		t.Fatalf("culprit: want %q, got %q", "skills_reminder", culprit)
	}
}

// TestDetectContextChange_RulesChanged verifies that changing only the rules
// (different count alters the preimage) yields changed=true with
// culprit="rules".
func TestDetectContextChange_RulesChanged(t *testing.T) {
	t.Parallel()
	bucket := NewMockContextBucket()
	seedEnvelope(t, bucket, "system", "agent", "skills", sampleRules(2), "")

	changed, culprit, _, _, _, err := detectContextChange(
		bucket, "system", "agent", "skills", sampleRules(3), "", true,
	)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !changed {
		t.Fatal("changed: want true")
	}
	if culprit != "rules" {
		t.Fatalf("culprit: want %q, got %q", "rules", culprit)
	}
}

// TestDetectContextChange_MultipleChanged verifies that when two components
// differ, the culprit is the one that appears FIRST in the leafNames slice.
// system_prompt is checked before rules, so it wins even though both changed.
func TestDetectContextChange_MultipleChanged(t *testing.T) {
	t.Parallel()
	bucket := NewMockContextBucket()
	seedEnvelope(t, bucket, "systemA", "agent", "skills", sampleRules(2), "")

	// Both system_prompt and rules differ; system_prompt must be reported
	// because it is first in the fixed leafNames iteration order.
	changed, culprit, _, _, _, err := detectContextChange(
		bucket, "systemB", "agent", "skills", sampleRules(3), "", true,
	)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !changed {
		t.Fatal("changed: want true")
	}
	if culprit != "system_prompt" {
		t.Fatalf("culprit: want %q (first in leafNames), got %q", "system_prompt", culprit)
	}
}

// TestDetectContextChange_ToolCatalogChanged verifies that a stored v2
// envelope whose tool_catalog leaf is the only difference yields changed=true
// with culprit="tool_catalog": the fixed-order culprit scan covers the fifth
// leaf, so a catalog modification routes the chat into compaction.
func TestDetectContextChange_ToolCatalogChanged(t *testing.T) {
	t.Parallel()
	bucket := NewMockContextBucket()
	rules := sampleRules(2)
	seedEnvelope(t, bucket, "system", "agent", "skills", rules, "catalog-A")

	changed, culprit, newEnvelope, currentRoot, storedRoot, err := detectContextChange(
		bucket, "system", "agent", "skills", rules, "catalog-B", true,
	)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !changed {
		t.Fatal("changed: want true when only the catalog differs")
	}
	if culprit != "tool_catalog" {
		t.Fatalf("culprit: want %q, got %q", "tool_catalog", culprit)
	}
	if newEnvelope == nil {
		t.Fatal("newEnvelope: want non-nil")
	}
	if len(currentRoot) != 32 {
		t.Fatalf("currentRoot length: want 32, got %d", len(currentRoot))
	}
	if len(storedRoot) != 32 {
		t.Fatalf("storedRoot length: want 32 in changed case, got %d", len(storedRoot))
	}
}

// TestDetectContextChange_LegacyV1Migration verifies the v1 migration path: a
// stored legacy envelope with non-empty history is never compared against the
// current root. Detection returns the seed-shaped result so Build re-baselines
// without compaction: not changed, empty culprit, nil stored root, and a
// fresh current-version envelope for the caller to persist. The fixture is a
// hand-crafted literal because the seeding helpers emit the current version.
func TestDetectContextChange_LegacyV1Migration(t *testing.T) {
	t.Parallel()
	bucket := NewMockContextBucket()
	zeroHex := hex.EncodeToString(make([]byte, 32))
	legacyEnv := merkleEnvelopeData{
		V:    merkleEnvelopeVersionLegacy,
		Root: zeroHex,
		Leaves: map[string]string{
			"system_prompt":   zeroHex,
			"agent_reminder":  zeroHex,
			"skills_reminder": zeroHex,
			"rules":           zeroHex,
		},
	}
	data, err := json.Marshal(legacyEnv)
	if err != nil {
		t.Fatalf("marshal failed: %v", err)
	}
	if err := bucket.Set(KeyMerkleTree, data); err != nil {
		t.Fatalf("bucket.Set failed: %v", err)
	}

	changed, culprit, newEnvelope, currentRoot, storedRoot, err := detectContextChange(
		bucket, "system", "agent", "skills", sampleRules(2), "", true,
	)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if changed {
		t.Fatal("changed: want false for legacy migration regardless of history length")
	}
	if culprit != "" {
		t.Fatalf("culprit: want empty for legacy migration, got %q", culprit)
	}
	if storedRoot != nil {
		t.Fatalf("storedRoot: want nil for legacy migration, got %d bytes", len(storedRoot))
	}
	if len(currentRoot) != 32 {
		t.Fatalf("currentRoot length: want 32, got %d", len(currentRoot))
	}
	if newEnvelope == nil {
		t.Fatal("newEnvelope: want non-nil for legacy migration")
	}
	v, _, _, err := decodeMerkleEnvelope(newEnvelope)
	if err != nil {
		t.Fatalf("returned envelope must decode: %v", err)
	}
	if v != merkleEnvelopeVersionCurrent {
		t.Fatalf("returned envelope version: want %d, got %d", merkleEnvelopeVersionCurrent, v)
	}
}

// TestDetectContextChange_CorruptedEnvelope verifies that a stored value that
// is not valid JSON causes a descriptive decode error rather than a silent
// seed or false-unchanged.
func TestDetectContextChange_CorruptedEnvelope(t *testing.T) {
	t.Parallel()
	bucket := NewMockContextBucket()
	if err := bucket.Set(KeyMerkleTree, []byte("{not valid json")); err != nil {
		t.Fatalf("bucket.Set failed: %v", err)
	}

	_, _, _, _, _, err := detectContextChange(
		bucket, "system", "agent", "skills", sampleRules(2), "", true,
	)
	if err == nil {
		t.Fatal("expected error for corrupted envelope (invalid JSON), got nil")
	}
	if !strings.Contains(err.Error(), "failed to decode merkle envelope") {
		t.Fatalf("error should mention decode failure, got: %v", err)
	}
}

// TestDetectContextChange_CorruptedEnvelope_Structure verifies that a stored
// envelope that is valid JSON but structurally invalid (wrong version, or a
// missing leaf key) is rejected with a descriptive error. This is the fail-
// closed contract: a newer or partial envelope must never be silently compared
// against the current root.
func TestDetectContextChange_CorruptedEnvelope_Structure(t *testing.T) {
	t.Parallel()

	zeroHex := hex.EncodeToString(make([]byte, 32))

	t.Run("WrongVersion", func(t *testing.T) {
		t.Parallel()
		bucket := NewMockContextBucket()
		badEnv := merkleEnvelopeData{
			V:    3,
			Root: zeroHex,
			Leaves: map[string]string{
				"system_prompt":   zeroHex,
				"agent_reminder":  zeroHex,
				"skills_reminder": zeroHex,
				"rules":           zeroHex,
			},
		}
		data, err := json.Marshal(badEnv)
		if err != nil {
			t.Fatalf("marshal failed: %v", err)
		}
		if err := bucket.Set(KeyMerkleTree, data); err != nil {
			t.Fatalf("bucket.Set failed: %v", err)
		}

		_, _, _, _, _, err = detectContextChange(
			bucket, "system", "agent", "skills", sampleRules(2), "", true,
		)
		if err == nil {
			t.Fatal("expected error for wrong version, got nil")
		}
		if !strings.Contains(err.Error(), "unsupported merkle envelope version") {
			t.Fatalf("error should mention unsupported version, got: %v", err)
		}
	})

	t.Run("MissingRulesLeaf", func(t *testing.T) {
		t.Parallel()
		bucket := NewMockContextBucket()
		badEnv := merkleEnvelopeData{
			V:    merkleEnvelopeVersionCurrent,
			Root: zeroHex,
			Leaves: map[string]string{
				"system_prompt":   zeroHex,
				"agent_reminder":  zeroHex,
				"skills_reminder": zeroHex,
				// "rules" intentionally absent: decode must fail closed.
			},
		}
		data, err := json.Marshal(badEnv)
		if err != nil {
			t.Fatalf("marshal failed: %v", err)
		}
		if err := bucket.Set(KeyMerkleTree, data); err != nil {
			t.Fatalf("bucket.Set failed: %v", err)
		}

		_, _, _, _, _, err = detectContextChange(
			bucket, "system", "agent", "skills", sampleRules(2), "", true,
		)
		if err == nil {
			t.Fatal("expected error for missing rules leaf, got nil")
		}
		if !strings.Contains(err.Error(), "missing") {
			t.Fatalf("error should mention missing leaf, got: %v", err)
		}
	})
}

// TestDetectContextChange_ReturnsRoots asserts the root-return contract on
// each success path: currentRoot is always 32 bytes, and storedRoot is nil in
// both seed cases (missing envelope, empty history) but 32 bytes when a stored
// envelope was decoded (changed case).
func TestDetectContextChange_ReturnsRoots(t *testing.T) {
	t.Parallel()

	t.Run("Seed", func(t *testing.T) {
		t.Parallel()
		bucket := NewMockContextBucket()
		_, _, _, currentRoot, storedRoot, err := detectContextChange(
			bucket, "system", "agent", "skills", nil, "", true,
		)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(currentRoot) != 32 {
			t.Fatalf("currentRoot length: want 32, got %d", len(currentRoot))
		}
		if storedRoot != nil {
			t.Fatalf("storedRoot: want nil in seed case, got %d bytes", len(storedRoot))
		}
	})

	t.Run("EmptyHistory", func(t *testing.T) {
		t.Parallel()
		bucket := NewMockContextBucket()
		seedEnvelope(t, bucket, "system", "agent", "skills", nil, "")
		_, _, _, currentRoot, storedRoot, err := detectContextChange(
			bucket, "different", "different", "different", sampleRules(2), "", false,
		)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(currentRoot) != 32 {
			t.Fatalf("currentRoot length: want 32, got %d", len(currentRoot))
		}
		if storedRoot != nil {
			t.Fatalf("storedRoot: want nil in empty-history case, got %d bytes", len(storedRoot))
		}
	})

	t.Run("Changed", func(t *testing.T) {
		t.Parallel()
		bucket := NewMockContextBucket()
		seedEnvelope(t, bucket, "systemA", "agent", "skills", nil, "")
		_, _, _, currentRoot, storedRoot, err := detectContextChange(
			bucket, "systemB", "agent", "skills", nil, "", true,
		)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(currentRoot) != 32 {
			t.Fatalf("currentRoot length: want 32, got %d", len(currentRoot))
		}
		if len(storedRoot) != 32 {
			t.Fatalf("storedRoot length: want 32 in changed case, got %d", len(storedRoot))
		}
	})
}
