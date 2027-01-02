package aletheia

import (
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

// Dependencies holds the explicit shared services and compaction policy used
// by a Solver. Every pointer and the compaction archive directory are
// required; a Solver never falls back to global instances.
type Dependencies struct {
	Backend    *core.Backend
	Registry   *core.BackendRegistry
	Pool       *agentpool.AgentPool
	Compaction config.CompactionConfig
}

// Toolset declares the tools a role may call and the executor that performs
// calls. Each tool must have type "function". New snapshots non-nil parameters
// as JSON objects. Tools keep caller order. A toolset without declared tools disables
// tool use for the role.
type Toolset struct {
	Tools    []llms.Tool
	Executor lightweight.ToolExecutor
	Catalog  string
}

// Request carries the problem statement and an optional candidate for Solve or
// Verify. Candidate may be nil on Solve to generate from scratch; Verify
// requires a candidate with non-blank content.
type Request struct {
	Problem   string
	Context   string
	Criteria  string
	Candidate *Candidate
}

// Candidate is a proposed answer to a Request.
type Candidate struct {
	Content string
}

// Verdict is the verifier's decision about a candidate.
type Verdict string

const (
	// Approve accepts the candidate as correct.
	Approve Verdict = "approve"
	// Revise asks the reviser to repair concrete defects in the candidate.
	Revise Verdict = "revise"
	// Restart asks for a fresh candidate using another approach.
	Restart Verdict = "restart"
	// InconclusiveVerdict reports that a reliable judgment is not possible.
	InconclusiveVerdict Verdict = "inconclusive"
)

// Verification pairs the verifier's verdict with its explanation.
type Verification struct {
	Verdict  Verdict
	Feedback string
}

// Status describes the terminal outcome of a completed solver run.
type Status string

const (
	// Approved means the final candidate was verified and approved.
	Approved Status = "approved"
	// Rejected means a verification-only run ended without approval.
	Rejected Status = "rejected"
	// Unsolved means the generator reported it could not solve the problem.
	Unsolved Status = "unsolved"
	// Inconclusive means the verifier could not reach a reliable judgment.
	Inconclusive Status = "inconclusive"
	// Exhausted means the run stopped at its step budget before finishing.
	Exhausted Status = "exhausted"
)

// Usage holds token totals attributed to each solver role and to compaction
// summary generation.
type Usage struct {
	Generator  lightweight.TokenUsage
	Verifier   lightweight.TokenUsage
	Reviser    lightweight.TokenUsage
	Compaction lightweight.TokenUsage
}

// Result is the outcome of Solve or Verify. Status is empty when an error is
// returned.
type Result struct {
	Status         Status
	Candidate      *Candidate
	Verification   *Verification
	Explanation    string
	Steps          int
	Usage          Usage
	ObserverErrors []error
}

// RolePrompt customizes the base instructions and adds role-specific
// instructions for one role.
type RolePrompt struct {
	Base         string
	Instructions string
}
