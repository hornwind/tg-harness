package linter

import (
	"context"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// semanticFakeLLM records the option set of the GenerateContent call the
// semantic check makes and answers with the no-contradictions text the
// check accepts.
type semanticFakeLLM struct {
	mu   sync.Mutex
	opts []llms.CallOption
}

func (f *semanticFakeLLM) GenerateContent(_ context.Context, _ []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	f.mu.Lock()
	f.opts = options
	f.mu.Unlock()
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "No contradictions found."}}}, nil
}

func (f *semanticFakeLLM) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	resp, err := f.GenerateContent(ctx, []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, prompt)}, options...)
	if err != nil {
		return "", err
	}
	return resp.Choices[0].Content, nil
}

// semanticFakeBackend is a semanticBackend stub returning a fixed
// non-default mode.
type semanticFakeBackend struct {
	llm  *semanticFakeLLM
	mode llms.ThinkingMode
}

func (f semanticFakeBackend) GetLLM() llms.Model                 { return f.llm }
func (f semanticFakeBackend) GetThinkingMode() llms.ThinkingMode { return f.mode }

// TestRunSemanticCheck_PassesBackendThinkingMode injects a fake backend
// and asserts the semantic call carries exactly one mode option equal to
// the fake's mode. The temp wiki must hold at least one parseable page:
// the check early-returns before any LLM call otherwise.
func TestRunSemanticCheck_PassesBackendThinkingMode(t *testing.T) {
	wikiDir := setupWikiDir(t)
	writePage(t, wikiDir, "concepts/go.md",
		"title: Go\nsources:\n  - a.jsonl",
		"Go is a language.",
	)

	fake := &semanticFakeLLM{}
	backend := semanticFakeBackend{llm: fake, mode: llms.ThinkingModeLow}

	findings := RunSemanticCheck(t.Context(), wikiDir, backend)
	assert.Empty(t, findings, "the accepted no-contradictions answer must yield no findings")

	require.Len(t, fake.opts, 1, "semantic call must carry exactly one option (the thinking mode)")
	holder := &llms.CallOptions{}
	fake.opts[0](holder)
	think := llms.GetThinkingConfig(holder)
	require.NotNil(t, think)
	assert.Equal(t, llms.ThinkingModeLow, think.Mode)
}
