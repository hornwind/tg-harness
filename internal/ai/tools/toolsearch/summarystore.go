package toolsearch

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
)

// ToolSummariesBucket is the top-level bbolt bucket holding cached
// generated summaries. It is NOT a chat bucket (chat buckets keep exact
// Telegram IDs) and has no nested context structure.
const ToolSummariesBucket = "tool_summaries"

// SummaryRecord is one cached generated summary together with the source
// fingerprint of the tool definition it was generated from. A record whose
// fingerprint no longer matches the current definition is regenerated.
type SummaryRecord struct {
	Summary    string
	SourceHash string
}

// SummaryStore persists SummaryRecords keyed by the exact registry name of
// the summarized tool. It is pure storage: generation and read-path
// content validation live above it.
type SummaryStore interface {
	// Get returns the cached record for an exact registry name. A corrupt or
	// unknown-version record reports found=false. err is non-nil only for
	// storage-level failures (self-contained, actionable message).
	Get(name string) (rec SummaryRecord, found bool, err error)
	// Put commits one record atomically in its own write transaction.
	Put(name string, rec SummaryRecord) error
}

// SourceFingerprint returns the hex-encoded SHA-256 of the canonical JSON
// serialization of the tool name, description, and parameter schema, or an
// error when the parameters cannot be serialized at all (NaN, channels,
// functions). Callers treat that error as a plain cache miss: the candidate
// flows into generation, whose prompt build fails on the same parameters
// and resolves the deterministic fallback without any model call.
// json.Marshal sorts map keys, so Go map-iteration order cannot change the
// hash; the struct fixes the top-level field order. Only these three
// fields are hashed: summarizer-prompt or remote behavior changes leave
// the fingerprint untouched.
func SourceFingerprint(name, description string, parameters map[string]any) (string, error) {
	payload := struct {
		Name        string         `json:"name"`
		Description string         `json:"description"`
		Parameters  map[string]any `json:"parameters"`
	}{
		Name:        name,
		Description: description,
		Parameters:  parameters,
	}
	data, err := json.Marshal(payload)
	if err != nil {
		return "", fmt.Errorf("cannot fingerprint tool %q: parameters are not JSON-serializable; regenerate the tool schema with JSON-compatible values: %w", name, err)
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:]), nil
}
