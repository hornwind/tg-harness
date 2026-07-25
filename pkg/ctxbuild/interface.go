package ctxbuild

import (
	"context"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/tmc/langchaingo/llms"
)

// Manager owns all conversation-context management for the bot, separated from
// API handlers. It assembles the message history sent to the LLM, manages
// compaction (splitting the work with the caller, who produces the summary),
// and exposes a few small utilities (accumulation cleanup, wiki-index append,
// subagent builders). The package imports the langchaingo llms package for
// types only (MessageContent) and performs no LLM call.
type Manager interface {
	Build(ctx context.Context, chatID int64) (*BuildResult, error)
	PrepareCompaction(ctx context.Context, chatID int64, percentage int) (*CompactionPlan, error)
	CommitCompaction(ctx context.Context, chatID int64, summary string, plan *CompactionPlan) error
	CompactContextWithPinnedMemory(ctx context.Context, chatID int64, memory string) (*CompactionPlan, error)
	CleanupAccumulation(ctx context.Context, chatID int64) error
	AppendWikiIndexToContext(chatID int64)
	BuildMinimal(systemPrompt, userPrompt string) []llms.MessageContent
	BuildForked(ctx context.Context, chatID int64, systemPrompt, userPrompt string) ([]llms.MessageContent, error)
	Close() error
}

// SubagentBuilder is the narrower interface used by subagent construction
// (BuildMinimal for fresh context, BuildForked for a chat-derived fork).
type SubagentBuilder interface {
	BuildMinimal(systemPrompt, userPrompt string) []llms.MessageContent
	BuildForked(ctx context.Context, chatID int64, systemPrompt, userPrompt string) ([]llms.MessageContent, error)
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

// BuildResult is a discriminated union: exactly one of Messages or
// PendingCompaction is populated, selected by Status.
type BuildResult struct {
	Status            BuildStatus
	Messages          []llms.MessageContent // populated when Status == BuildStatusReady
	PendingCompaction *CompactionPlan       // populated when Status == BuildStatusPendingCompaction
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
