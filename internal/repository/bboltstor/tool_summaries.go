package bboltstor

import (
	"encoding/json"
	"fmt"

	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"go.etcd.io/bbolt"
)

// summaryEnvelopeVersion is the only envelope version this build writes
// and reads; records carrying any other version decode as missing.
const summaryEnvelopeVersion = 1

// summaryEnvelope is the persisted JSON shape of one cached summary:
// {"v":1,"summary":"...","source_hash":"..."}.
type summaryEnvelope struct {
	V          int    `json:"v"`
	Summary    string `json:"summary"`
	SourceHash string `json:"source_hash"`
}

// ToolSummaryStore persists generated tool summaries in the top-level
// tool_summaries bucket, keyed by exact registry name. The bucket is
// created on first write through plain top-level creation; it never
// receives the reserved context-bucket child structure.
type ToolSummaryStore struct {
	repo *Repository
}

// check interface
var _ toolsearch.SummaryStore = (*ToolSummaryStore)(nil)

// NewToolSummaryStore returns the toolsearch.SummaryStore backed by the
// repository's top-level tool_summaries bucket.
func NewToolSummaryStore(repo *Repository) *ToolSummaryStore {
	return &ToolSummaryStore{repo: repo}
}

// Get returns the cached record for the exact registry name. The value is
// decoded inside the read transaction, so no transaction-lifetime bytes
// escape. A corrupt or unknown-version record reports found=false with a
// nil error; err is non-nil only for storage-level failures.
func (s *ToolSummaryStore) Get(name string) (toolsearch.SummaryRecord, bool, error) {
	var (
		rec   toolsearch.SummaryRecord
		found bool
	)
	err := s.repo.DB.View(func(tx *bbolt.Tx) error {
		bucket := tx.Bucket([]byte(toolsearch.ToolSummariesBucket))
		if bucket == nil {
			return nil
		}
		raw := bucket.Get([]byte(name))
		if raw == nil {
			return nil
		}
		var env summaryEnvelope
		if err := json.Unmarshal(raw, &env); err != nil {
			log.WithString("bucket", toolsearch.ToolSummariesBucket).
				WithString("tool", name).
				WithInt("record_bytes", len(raw)).
				Debug("corrupt tool summary record treated as missing; it will be regenerated")
			return nil //nolint:nilerr // corrupt record decodes as missing so the summary regenerates
		}
		if env.V != summaryEnvelopeVersion {
			log.WithString("bucket", toolsearch.ToolSummariesBucket).
				WithString("tool", name).
				WithInt("record_version", env.V).
				Debug("tool summary record with unknown version treated as missing; it will be regenerated")
			return nil
		}
		rec = toolsearch.SummaryRecord{Summary: env.Summary, SourceHash: env.SourceHash}
		found = true
		return nil
	})
	if err != nil {
		return toolsearch.SummaryRecord{}, false, fmt.Errorf(
			"failed to read cached summary for tool %q from bucket %q: %s. Check that the database is open and readable, then retry; the cache is regenerable, so deleting the record or bucket is also safe",
			name, toolsearch.ToolSummariesBucket, err,
		)
	}
	return rec, found, nil
}

// Put commits one record atomically in its own write transaction, creating
// the top-level tool_summaries bucket on first use.
func (s *ToolSummaryStore) Put(name string, rec toolsearch.SummaryRecord) error {
	if name == "" {
		return fmt.Errorf(
			"cannot store tool summary: the tool name key is empty. Pass the exact registry name of the summarized tool",
		)
	}
	data, err := json.Marshal(summaryEnvelope{
		V:          summaryEnvelopeVersion,
		Summary:    rec.Summary,
		SourceHash: rec.SourceHash,
	})
	if err != nil {
		return fmt.Errorf(
			"cannot store tool summary for tool %q: the record failed to serialize to JSON: %s. This indicates a bug in the summary storage layer, not a transient failure",
			name, err,
		)
	}
	err = s.repo.DB.Update(func(tx *bbolt.Tx) error {
		bucket, err := tx.CreateBucketIfNotExists([]byte(toolsearch.ToolSummariesBucket))
		if err != nil {
			return err
		}
		return bucket.Put([]byte(name), data)
	})
	if err != nil {
		return fmt.Errorf(
			"failed to store summary for tool %q in bucket %q: %s. The record was not committed and other records are untouched. Check that the database is open and writable, then retry",
			name, toolsearch.ToolSummariesBucket, err,
		)
	}
	return nil
}
