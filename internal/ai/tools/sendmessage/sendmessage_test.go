package sendmessage

import (
	"context"
	"errors"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestArgumentsAndAuthority(t *testing.T) {
	tool := New()
	for _, input := range []string{`{}`, `null`, `{"text":1}`, `{"text":" "}`, `{"text":"hi","chat_id":1}`, `{"text":"hi"} {}`, `[]`} {
		_, err := tool.Call(t.Context(), input)
		require.Error(t, err, input)
	}
	_, err := tool.Call(t.Context(), `{"text":"hi"}`)
	require.ErrorContains(t, err, "interactive")
}
func TestAcceptanceAndMasking(t *testing.T) {
	tool := New()
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	ctx = Bind(ctx, func(ctx context.Context, text string) error { require.Equal(t, " hi ", text); cancel(); return nil })
	masked, sender := Consume(ctx)
	require.NotNil(t, sender)
	_, err := tool.Call(masked, `{"text":" hi "}`)
	require.Error(t, err)
	result, err := tool.Call(ctx, `{"text":" hi "}`)
	require.NoError(t, err)
	require.JSONEq(t, `{"status":"queued"}`, result)
	_, err = tool.Call(ctx, `{"text":"hi"}`)
	require.ErrorIs(t, err, context.Canceled)
}
func TestQueueFailure(t *testing.T) {
	cause := errors.New("full")
	ctx := Bind(t.Context(), func(context.Context, string) error { return cause })
	_, err := New().Call(ctx, `{"text":"hi"}`)
	require.ErrorIs(t, err, cause)
}
