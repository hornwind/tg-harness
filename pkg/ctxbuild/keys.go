package ctxbuild

import (
	"encoding/binary"
	"fmt"
)

// Storage key constants for per-chat context data. These are nested inside the
// chat's BoltDB bucket (named with the raw Telegram ID per the bucket-naming
// convention); they name top-level keys within that bucket.
const (
	KeyCompactedContext   = "compacted_context"
	KeyPinnedMemory       = "pinned_memory"
	KeyContextLength      = "context_length"
	KeyLoadedSkills       = "loaded_skills"
	KeyAccumulationPrefix = "accumulation"
	// KeyMerkleTree stores the JSON-encoded merkle envelope used for
	// static-context change detection.
	KeyMerkleTree = "merkle_tree"
	// KeyTasks holds the versioned JSON envelope of the shared per-chat
	// task list; written only by the task tools.
	KeyTasks = "tasks"
)

// encodeContextLength encodes a token count as an 8-byte big-endian uint64.
// n must be non-negative; negative values are treated as zero.
func encodeContextLength(n int) []byte {
	buf := make([]byte, 8)
	v := uint64(n)
	if n < 0 {
		v = 0
	}
	binary.BigEndian.PutUint64(buf, v)
	return buf
}

// decodeContextLength decodes an 8-byte big-endian uint64 into a token count.
// Returns an actionable error if the byte slice is shorter than 8 bytes:
// the caller (or LLM) learns what failed, why, and what to do next.
func decodeContextLength(b []byte) (int, error) {
	if len(b) < 8 {
		return 0, fmt.Errorf(
			"context length decode failed: expected 8 bytes, got %d. The stored value may be corrupted; resetting to baseline is recommended",
			len(b),
		)
	}
	return int(binary.BigEndian.Uint64(b)), nil
}

// KeyAccumulationAckIntent is the raw chat-bucket key holding a consuming
// turn's accumulation acknowledgment intent (consumed record identities and
// stage). Shared by the message handler (writer) and the worker's discovery
// eligibility check (reader) so one storage contract has one definition.
const KeyAccumulationAckIntent = "accumulation_ack_intent"
