package ctxbuild

import (
	"context"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// Manager owns all conversation-context management for the bot, separated from
// API handlers. It assembles the message history sent to the LLM, manages
// compaction (splitting the work with the caller, who produces the summary),
// and exposes a few small utilities (accumulation cleanup, wiki-index append,
// a minimal-context constructor). The package imports the langchaingo llms package for
// types only (MessageContent) and performs no LLM call.
type Manager interface {
	Build(ctx context.Context, chatID int64) (*BuildResult, error)
	PrepareCompaction(ctx context.Context, chatID int64, percentage int) (*CompactionPlan, error)
	CommitCompaction(ctx context.Context, chatID int64, summary string, plan *CompactionPlan) error
	CompactContextWithPinnedMemory(ctx context.Context, chatID int64, memory string) (*CompactionPlan, error)
	CleanupAccumulation(ctx context.Context, chatID int64) error
	AppendWikiIndexToContext(chatID int64)
	BuildMinimal(systemPrompt, userPrompt string) []llms.MessageContent
	Close() error
}

// BuildStatus is the discriminated-union tag for BuildResult.
type BuildStatus int

const (
	// BuildStatusReady means BuildResult.Messages is populated and ready to send.
	BuildStatusReady BuildStatus = iota
	// BuildStatusPendingCompaction means BuildResult.PendingCompaction is set;
	// the caller must summarize the plan and call CommitCompaction, then Build again.
	BuildStatusPendingCompaction
)

// String returns a log-friendly name for the status.
func (s BuildStatus) String() string {
	switch s {
	case BuildStatusReady:
		return "ready"
	case BuildStatusPendingCompaction:
		return "pending_compaction"
	default:
		return "unknown"
	}
}

// Composition records how BuildResult.Messages are owned by construction:
// protected configured sections, pinned memory, prior summary, configured
// examples, and inherited conversation. The counts describe contiguous
// messages in emission order. Composition is metadata only and never enters
// model messages or persisted records.
type Composition struct {
	ProtectedStatic       int
	ProtectedPinnedMemory int
	EligiblePriorSummary  int
	ProtectedExamples     int
	EligibleInherited     int
}

// BuildResult is a discriminated union: exactly one of Messages or
// PendingCompaction is populated, selected by Status.
type BuildResult struct {
	Status            BuildStatus
	Messages          []llms.MessageContent // populated when Status == BuildStatusReady
	PendingCompaction *CompactionPlan       // populated when Status == BuildStatusPendingCompaction
	Composition       Composition           // construction ownership of Messages
}

// CompactionPlan describes a proposed compaction: the head to summarize, the
// tail to keep verbatim, and the percentage that triggered the split.
type CompactionPlan struct {
	ChatID     int64
	Head       []*models.Message // to summarize (may include a prior compacted_context synthetic)
	Tail       []*models.Message // to keep verbatim, after trimLeadingToolResponses
	Percentage int
	// MerkleEnvelope carries the JSON-encoded merkle envelope from Build to
	// CommitCompaction. Only Build (fully-optioned manager) sets this field.
	// When nil (the zero value), CommitCompaction skips the envelope write,
	// which is correct for token/tool compaction paths that use the
	// under-optioned newCtxManager and must not touch the stored envelope.
	MerkleEnvelope []byte

	// Snapshot-bound commit data. Head is the summarizer input; archiveHead
	// holds only raw snapshot rows (no synthetic previous summary).
	expectedHistory []*models.Message
	expectedValues  map[string][]byte
	revision        string
	archiveHead     []*models.Message
	updates         map[string][]byte
	snapshotBound   bool
}

// Rule is a single loaded rule file: its filename stem (no .md) and contents.
type Rule struct {
	Name    string
	Content string
}

// RulesIndex is the sorted set of currently loaded rules. Change detection
// across Build calls is handled by the merkle tree gate in manager.go, which
// hashes the rules pre-image as one of its leaves.
type RulesIndex struct {
	Rules []Rule // sorted by Name ascending
}
