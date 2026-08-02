package ctxbuild

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/txaty/go-merkletree"
)

// merkleEnvelopeData is the JSON-serializable representation of the merkle
// envelope persisted under KeyMerkleTree. The root and each leaf hash are
// hex-encoded so the envelope survives BoltDB's byte-slice storage and can be
// inspected with standard bbolt tooling without decoding binary first.
type merkleEnvelopeData struct {
	V      int               `json:"v"`
	Root   string            `json:"root"`
	Leaves map[string]string `json:"leaves"`
}

// leafNames defines the canonical leaf order for merkle tree construction.
// The order is: system_prompt, agent_reminder, skills_reminder, rules.
// This order is part of the persistent on-disk format and must never change:
// the stored envelope keys per-leaf hashes by these names, so any reordering
// would silently invalidate cross-restart change detection.
var leafNames = []string{"system_prompt", "agent_reminder", "skills_reminder", "rules"}

// merkleLeaf adapts a byte slice to the merkletree.DataBlock interface so a
// raw pre-image can be fed to the tree builder. Serialize returns the bytes
// unchanged; the library hashes them via the configured HashFunc.
type merkleLeaf []byte

// Serialize implements merkletree.DataBlock.
func (l merkleLeaf) Serialize() ([]byte, error) { return l, nil }

// computeContextMerkle builds a SHA-256 Merkle tree over the four static
// context components and returns the root hash plus a map from leaf name to
// leaf hash. The tree always has exactly four leaves regardless of rule count:
// rule files are concatenated into a single leaf, so adding or removing a rule
// changes the root without changing the tree topology.
//
// Hashing is delegated to github.com/txaty/go-merkletree using
// DefaultHashFuncParallel, which allocates a fresh SHA-256 digest per call and
// is therefore safe under concurrent builds. The library computes
// leaf = H(data), node01 = H(l0||l1), node23 = H(l2||l3), root = H(node01||node23),
// which is byte-identical to the intended reference structure when
// SortSiblingPairs and DisableLeafHashing are left at their zero defaults.
func computeContextMerkle(systemPrompt, agentReminder, skillsReminder string, rules []Rule) (root []byte, leaves map[string][]byte, err error) {
	rulesPreimage := buildRulesPreimage(rules)

	blocks := []merkletree.DataBlock{
		merkleLeaf([]byte(systemPrompt)),
		merkleLeaf([]byte(agentReminder)),
		merkleLeaf([]byte(skillsReminder)),
		merkleLeaf([]byte(rulesPreimage)),
	}

	tree, err := merkletree.New(
		&merkletree.Config{
			HashFunc: merkletree.DefaultHashFuncParallel,
			Mode:     merkletree.ModeTreeBuild,
		},
		blocks,
	)
	if err != nil {
		return nil, nil, fmt.Errorf(
			"failed to build static-context merkle tree: %w. This indicates a programming error in the leaf adapter or tree configuration, not a data problem",
			err,
		)
	}

	leaves = make(map[string][]byte, len(leafNames))
	for i, name := range leafNames {
		leaves[name] = tree.Leaves[i]
	}
	return tree.Root, leaves, nil
}

// buildRulesPreimage concatenates the sorted rule files into the single byte
// slice that becomes the rules leaf. Each rule contributes the pre-image
// "<name>\n---\n<content>\n===\n". The "---" and "===" guards prevent
// collisions that would arise if one rule's content ended mid-line where
// another's name begins. An empty (or nil) slice yields the empty string, so
// the rules leaf for "no rules configured" is sha256("") -- a constant
// baseline that lets the tree distinguish "no rules" from any populated set.
func buildRulesPreimage(rules []Rule) string {
	var sb strings.Builder
	for _, r := range rules {
		fmt.Fprintf(&sb, "%s\n---\n%s\n===\n", r.Name, r.Content)
	}
	return sb.String()
}

// encodeMerkleEnvelope serializes a merkle root and its per-leaf hashes into
// the versioned JSON envelope stored under KeyMerkleTree. The envelope version
// is pinned to 1; any future format change must bump it and teach
// decodeMerkleEnvelope the new layout so old data fails closed rather than
// silently comparing against a differently-structured root.
func encodeMerkleEnvelope(root []byte, leaves map[string][]byte) ([]byte, error) {
	envelope := merkleEnvelopeData{
		V:      1,
		Root:   hex.EncodeToString(root),
		Leaves: make(map[string]string, len(leafNames)),
	}
	for _, name := range leafNames {
		envelope.Leaves[name] = hex.EncodeToString(leaves[name])
	}
	return json.Marshal(envelope)
}

// decodeMerkleEnvelope parses the JSON envelope stored under KeyMerkleTree and
// returns the version, the decoded root, and the decoded per-leaf hashes. It
// rejects unsupported versions (fail-closed: a newer format must not be
// silently compared against the current root) and returns descriptive errors
// for malformed JSON or bad hex so the caller can surface the cause without
// inspecting raw bytes. Every error path includes a recovery recommendation.
func decodeMerkleEnvelope(data []byte) (v int, root []byte, leaves map[string][]byte, err error) {
	var envelope merkleEnvelopeData
	if err = json.Unmarshal(data, &envelope); err != nil {
		return 0, nil, nil, fmt.Errorf(
			"failed to decode merkle envelope: stored value is not valid JSON. Cause: %w. Reset the static-context fingerprint to recover",
			err,
		)
	}

	if envelope.V != 1 {
		return 0, nil, nil, fmt.Errorf(
			"unsupported merkle envelope version: got %d, want 1. The stored envelope was written by a newer or incompatible code path; migrate the format or reset the static-context fingerprint",
			envelope.V,
		)
	}

	root, err = hex.DecodeString(envelope.Root)
	if err != nil {
		return 0, nil, nil, fmt.Errorf(
			"failed to decode merkle root %q: not a valid hex string. Cause: %w. The stored envelope is corrupt; reset the static-context fingerprint",
			envelope.Root, err,
		)
	}

	leaves = make(map[string][]byte, len(leafNames))
	for _, name := range leafNames {
		hexStr, ok := envelope.Leaves[name]
		if !ok {
			return 0, nil, nil, fmt.Errorf(
				"failed to decode merkle envelope: leaf %q is missing. The on-disk data is incomplete; reset the static-context fingerprint",
				name,
			)
		}
		leafHash, err := hex.DecodeString(hexStr)
		if err != nil {
			return 0, nil, nil, fmt.Errorf(
				"failed to decode merkle leaf %q value %q: not a valid hex string. Cause: %w. The stored envelope is corrupt; reset the static-context fingerprint",
				name, hexStr, err,
			)
		}
		leaves[name] = leafHash
	}

	return envelope.V, root, leaves, nil
}

// detectContextChange compares the current static-context merkle root against
// the envelope stored under KeyMerkleTree. It reports whether the context
// changed since the last Build and, if so, which component is responsible.
//
// The function performs no storage writes; it reads KeyMerkleTree only. The
// caller (Build) is responsible for writing newEnvelope as the baseline in the
// seed case.
//
// Cases:
//   - Seed (no stored envelope, or first message with empty history): returns
//     changed=false and storedRoot=nil. The caller writes newEnvelope.
//   - Unchanged (roots match): returns changed=false with storedRoot non-nil.
//   - Changed (roots differ, history non-empty): returns changed=true and
//     culprit set to the first differing leaf in the fixed leafNames order
//     (system_prompt, agent_reminder, skills_reminder, rules).
//
// A Get error from storage is treated as a seed case (seed fresh rather than
// blocking the user on a transiently unreadable bucket). A decode error
// (corrupted envelope that was successfully read) is fatal and propagated.
func detectContextChange(
	ctxBkt models.ContextBucket,
	systemPrompt, agentReminder, skillsReminder string,
	rules []Rule,
	historyNonEmpty bool,
) (changed bool, culprit string, newEnvelope []byte, currentRoot []byte, storedRoot []byte, err error) {
	root, leaves, computeErr := computeContextMerkle(systemPrompt, agentReminder, skillsReminder, rules)
	if computeErr != nil {
		return false, "", nil, nil, nil, computeErr
	}

	envelope, encodeErr := encodeMerkleEnvelope(root, leaves)
	if encodeErr != nil {
		return false, "", nil, nil, nil, encodeErr
	}

	storedData, getErr := ctxBkt.Get(KeyMerkleTree)
	if getErr != nil || len(storedData) == 0 {
		if getErr != nil {
			logging.GetLogger().
				WithError(getErr).
				WithString("key", KeyMerkleTree).
				Warn("failed to read stored merkle envelope; seeding a fresh baseline")
		}
		// No baseline exists: seed case. storedRoot is nil because nothing
		// was decoded; the caller writes newEnvelope as the fresh baseline.
		return false, "", envelope, root, nil, nil
	}

	_, decodedRoot, storedLeaves, decodeErr := decodeMerkleEnvelope(storedData)
	if decodeErr != nil {
		return false, "", nil, nil, nil, decodeErr
	}

	if !historyNonEmpty {
		// First message: never trigger compaction. storedRoot is nil so the
		// caller cannot mistake this for an unchanged-but-decoded state.
		return false, "", envelope, root, nil, nil
	}

	if bytes.Equal(root, decodedRoot) {
		return false, "", envelope, root, decodedRoot, nil
	}

	// Roots differ: find the first leaf that mismatched, iterating in the
	// fixed leafNames order so attribution is deterministic regardless of
	// Go's randomized map iteration.
	for _, name := range leafNames {
		if !bytes.Equal(leaves[name], storedLeaves[name]) {
			return true, name, envelope, root, decodedRoot, nil
		}
	}

	// Fallback: roots differ but no individual leaf does. Should not happen
	// with correct hash logic; report changed without a specific culprit.
	return true, "", envelope, root, decodedRoot, nil
}
