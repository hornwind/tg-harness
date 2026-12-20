// Package context owns all conversation-context management for the bot,
// separated from API handlers. It assembles the LLM message history for each
// turn from the persistent store, manages compaction (splitting the work with
// the caller, who produces the summary via its own LLM), and exposes small
// utilities for accumulation cleanup, wiki-index injection, and minimal
// subagent context construction.
//
// # Dependency boundary
//
// The module is deliberately LLM-free and template-engine-free: it imports
// langchaingo only for message types, never for LLM calls or prompt rendering.
// Section text is placed via fixed string formatting. Allowed and forbidden
// imports:
//
//	Allowed imports:
//	  - internal/models
//	  - internal/messagestorage (pure record codec and validation)
//	  - github.com/hornwind/tg-harness/pkg/langchaingo/llms (types only)
//	  - pkg/logging
//	  - Go stdlib (including maps and slices)
//
//	Forbidden imports:
//	  - pkg/config, pkg/utils
//	  - any internal/ai/*, internal/repository/*, internal/cron/*, internal/wiki/*
//
// # Compaction model
//
// Compaction is a two-phase, caller-driven operation because this package does
// not call the LLM. Build reads history, summary and merkle baseline through a
// coherent snapshot; when static context changes it returns a [BuildResult]
// with Status == [BuildStatusPendingCompaction] and a [*CompactionPlan]. The
// caller summarizes plan.Head with its own LLM, commits with
// Manager.CommitCompaction (atomic history/summary/incarnation/baseline switch
// after raw-snapshot validation), and calls Build again:
//
//	result, err := mgr.Build(ctx, chatID)
//	if err != nil { /* handle */ }
//	if result.Status == BuildStatusPendingCompaction {
//	    summary := callerLLMSummarize(result.PendingCompaction.Head)
//	    if err := mgr.CommitCompaction(ctx, chatID, summary, result.PendingCompaction); err != nil { /* handle */ }
//	    result, err = mgr.Build(ctx, chatID)
//	    if err != nil { /* handle */ }
//	}
//	// use result.Messages
//
// Active replay projects validated stored records directly into
// llms.MessageContent. Trusted configured prompts and instructions are system
// messages; stored historical system rows, prior summaries, pinned memory and
// wiki/model notes remain unprivileged user content. Stored instructions are
// never replayed. The storage bucket must expose [CompactionStateStore].
//
// # Storage layout
//
// All per-chat data lives in a BoltDB bucket named with the raw Telegram ID
// (no prefix; see .claude/rules/boltdb-bucket-naming.md). The keys within that
// bucket are the [KeyCompactedContext], [KeyPinnedMemory], [KeyContextLength],
// [KeyLoadedSkills] constants, plus the [KeyAccumulationPrefix]
// namespace for transient accumulated messages.
package ctxbuild
