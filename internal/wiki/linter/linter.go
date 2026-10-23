// Package linter provides structural and semantic health checks for wiki pages.
// It implements the LangChainTool interface so it can be invoked as an AI tool.
package linter

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strconv"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// Severity represents the severity level of a lint finding.
type Severity string

const (
	SeverityError      Severity = "error"
	SeverityWarning    Severity = "warning"
	SeveritySuggestion Severity = "suggestion"
)

// LintFinding represents a single issue found during linting.
type LintFinding struct {
	Severity Severity // error, warning, or suggestion
	Code     string   // e.g., "E01", "W01", "S01"
	File     string   // wiki page or resource with the issue
	Message  string   // human-readable description
}

// Linter implements the LangChainTool interface for wiki health checking.
type Linter struct{}

// NewLinter creates a new Linter instance.
func NewLinter() *Linter {
	return &Linter{}
}

// Name returns the tool name for LangChain integration.
func (l *Linter) Name() string {
	return "wiki_linter"
}

// Description returns the tool description for AI understanding.
func (l *Linter) Description() string {
	return `Run structural and semantic health checks on the wiki knowledge base for the current chat.
Checks include broken wikilinks, missing frontmatter, orphan pages, sparse pages, and more.
Returns a formatted report and writes it to _lint-report.md.`
}

// GetOpenAISchema returns the OpenAI function calling schema for this tool.
func (l *Linter) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        l.Name(),
			Description: l.Description(),
			Parameters: map[string]interface{}{
				"type":       "object",
				"properties": map[string]interface{}{},
			},
		},
	}
}

// ValidateParameters validates the input parameters for the linter tool.
// The linter takes no parameters (chatID is derived from context).
func (l *Linter) ValidateParameters(_ map[string]interface{}) error {
	return nil
}

// HasRequestScopedState indicates whether this tool maintains request-scoped state.
// Returns false -- the linter derives all state from context and config.
func (l *Linter) HasRequestScopedState() bool {
	return false
}

// Call is the main entry point for the linter tool.
// It resolves the chat ID from context, runs all checks, formats the report,
// writes it to disk, and returns the report string.
func (l *Linter) Call(ctx context.Context, _ string) (string, error) {
	// 1. Resolve chatID from context
	chatID, ok := requeststate.GetChatIDFromContext(ctx)
	if !ok {
		return "", fmt.Errorf(
			"wiki_linter failed: could not determine chat ID from request context. This tool requires a chat-specific request. Ensure the request context carries a valid request ID.",
		)
	}

	// 2. Resolve wiki directory
	cfg := config.GetConfig()
	if cfg == nil {
		return "", fmt.Errorf(
			"wiki_linter failed: configuration not initialized. Ensure the application config is loaded before calling this tool.",
		)
	}
	wikiDir := cfg.ChatWiki.WikiDir
	chatWikiDir := filepath.Join(wikiDir, strconv.FormatInt(chatID, 10))

	// 3. Check if directory exists
	if _, err := os.Stat(chatWikiDir); os.IsNotExist(err) {
		return "No wiki available for this chat. Run the compiler first.", nil
	}

	// 4. Run structural checks
	findings := RunStructuralChecks(chatWikiDir)

	// 5. Run semantic check (skipped gracefully if backend unavailable).
	// The agent-purpose backend is resolved here so the check itself
	// consumes an injectable surface.
	backend, err := core.GetBackendRegistry().GetBackendByPurpose("agent")
	var semanticFindings []LintFinding
	if err != nil || !backend.IsAvailable() {
		logging.GetLogger().
			WithError(err).
			Info("Semantic check skipped: agent backend unavailable")
		semanticFindings = []LintFinding{{
			Severity: SeverityWarning,
			Code:     "W04",
			File:     "",
			Message:  "Semantic contradiction check skipped: agent backend not available. Structural checks still ran.",
		}}
	} else {
		semanticFindings = RunSemanticCheck(ctx, chatWikiDir, semanticCheckBackend{b: backend})
	}
	findings = append(findings, semanticFindings...)

	// 6. Format report
	report := FormatReport(findings)

	// 7. Write report to _lint-report.md
	if err := WriteReport(chatWikiDir, report); err != nil {
		logging.GetLogger().
			WithError(err).
			WithString("chatWikiDir", chatWikiDir).
			Warn("Failed to write lint report")
	}

	return report, nil
}

// semanticCheckBackend adapts the registry's concrete backend to the
// semantic check's narrow surface; the concrete GetLLM returns the provider
// client type, so the interface needs this thin wrapper.
type semanticCheckBackend struct{ b *core.Backend }

func (a semanticCheckBackend) GetLLM() llms.Model                 { return a.b.GetLLM() }
func (a semanticCheckBackend) GetThinkingMode() llms.ThinkingMode { return a.b.GetThinkingMode() }
