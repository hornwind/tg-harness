package compiler

import (
	"context"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// spawnLLm is a fake llms.Model that records the option set of every
// GenerateContent call; its scripted answer has no tool calls, so the agent
// loop returns after the first call.
type spawnLLm struct {
	mu   sync.Mutex
	opts [][]llms.CallOption
}

func (f *spawnLLm) GenerateContent(_ context.Context, _ []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	f.mu.Lock()
	f.opts = append(f.opts, options)
	f.mu.Unlock()
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "answer"}}}, nil
}

func (f *spawnLLm) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	resp, err := f.GenerateContent(ctx, []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, prompt)}, options...)
	if err != nil {
		return "", err
	}
	return resp.Choices[0].Content, nil
}

func (f *spawnLLm) optSets() [][]llms.CallOption {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([][]llms.CallOption(nil), f.opts...)
}

// spawnProvider is a toolprovider.Provider stub: no tools, never invoked
// (the scripted response carries no tool calls).
type spawnProvider struct{}

func (spawnProvider) GetFilteredToolSchemas(_ ...string) []llms.Tool { return nil }
func (spawnProvider) ProcessToolCall(_ context.Context, _ llms.ToolCall) (interface{}, error) {
	return "unused", nil
}

// countModeOpts applies each option to a fresh holder in isolation and
// counts how many materialize the given mode. Only a WithThinkingMode
// option does; budget and return-thinking options seed the provider-default
// mode instead, and tools options carry no thinking config at all.
func countModeOpts(opts []llms.CallOption, mode llms.ThinkingMode) int {
	count := 0
	for _, opt := range opts {
		holder := &llms.CallOptions{}
		opt(holder)
		if cfg := llms.GetThinkingConfig(holder); cfg != nil && cfg.Mode == mode {
			count++
		}
	}
	return count
}

// TestSpawnCompilerAgent_CarriesResolvedMode pins the compiler agent's
// option set: exactly one thinking-mode option, equal to the mode the
// resolver delivered alongside the LLM.
func TestSpawnCompilerAgent_CarriesResolvedMode(t *testing.T) {
	llm := &spawnLLm{}
	mode := llms.ThinkingModeLow

	_, err := spawnCompilerAgent(t.Context(), llm, mode, 0, spawnProvider{}, int64(4311), "system", "user")
	require.NoError(t, err)

	sets := llm.optSets()
	require.Len(t, sets, 1, "a plain scripted answer ends the loop after one call")
	assert.Equal(t, 1, countModeOpts(sets[0], mode))
}
