package summaryroute

import (
	"errors"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
)

func TestInvalidSingleGenerationIsTerminal(t *testing.T) {
	pool := agentpool.New(agentpool.WithMaxWorkers(1))
	t.Cleanup(pool.StopAndWait)

	model, err := openai.New(
		openai.WithToken("test-key"),
		openai.WithModel("gpt-4"),
		openai.WithBaseURL("http://127.0.0.1:1/v1"),
	)
	require.NoError(t, err)

	op := &Operation{
		pool: pool,
		candidates: []candidate{{
			target: Target{
				Name:     "invalid",
				Source:   SourceConfiguredSummarization,
				Capacity: 1000,
				Options:  []llms.CallOption{llms.WithTools([]llms.Tool{{Type: "function"}})},
				Timeout:  time.Second,
			},
			model: model,
		}},
	}

	_, err = op.Generate(t.Context(), []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeHuman, "body"),
	}, nil)

	require.ErrorIs(t, err, agentpool.ErrInvalidSingleGeneration)
	var attemptErr *AttemptError
	assert.False(t, errors.As(err, &attemptErr), "invalid single generation is terminal, not a fallback failure")
	assert.Empty(t, op.Failures())
	target, ok := op.Current()
	require.True(t, ok)
	assert.Equal(t, "invalid", target.Name)
	assert.False(t, op.Exhausted())
}

type timeoutOnlyError struct {
	timeout bool
}

func (e timeoutOnlyError) Error() string {
	return "transport timeout"
}

func (e timeoutOnlyError) Timeout() bool {
	return e.timeout
}

func TestIsTimeoutErrorMatchesTimeoutInterface(t *testing.T) {
	assert.True(t, isTimeoutError(timeoutOnlyError{timeout: true}))
	assert.False(t, isTimeoutError(timeoutOnlyError{timeout: false}))
	assert.False(t, isTimeoutError(errors.New("plain failure")))
}
