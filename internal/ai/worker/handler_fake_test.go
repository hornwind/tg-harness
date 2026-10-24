package worker

import (
	"context"
	"reflect"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// fakeHandler implements chatHandler with per-method configurable behavior.
// A nil func returns a benign zero value so a test configures only the
// method it exercises; every other method stays callable.
type fakeHandler struct {
	immediateFunc    func(ctx context.Context, chatID int64, c *models.Carriage) (*models.Carriage, error)
	internalFunc     func(ctx context.Context, chatID int64, c *models.Carriage) error
	replyFunc        func(ctx context.Context, chatID int64, c *models.Carriage) (*models.Carriage, error)
	cleanupFunc      func(ctx context.Context, chatID int64) error
	accumulationFunc func(ctx context.Context, chatID int64) (*models.Carriage, error)
}

var _ chatHandler = (*fakeHandler)(nil)

func (f *fakeHandler) HandleImmediateResponse(ctx context.Context, chatID int64, c *models.Carriage) (*models.Carriage, error) {
	if f.immediateFunc == nil {
		return c, nil
	}
	return f.immediateFunc(ctx, chatID, c)
}

func (f *fakeHandler) HandleInternalThinking(ctx context.Context, chatID int64, c *models.Carriage) error {
	if f.internalFunc == nil {
		return nil
	}
	return f.internalFunc(ctx, chatID, c)
}

func (f *fakeHandler) HandleReplyResponse(ctx context.Context, chatID int64, c *models.Carriage) (*models.Carriage, error) {
	if f.replyFunc == nil {
		return c, nil
	}
	return f.replyFunc(ctx, chatID, c)
}

func (f *fakeHandler) CleanupAccumulation(ctx context.Context, chatID int64) error {
	if f.cleanupFunc == nil {
		return nil
	}
	return f.cleanupFunc(ctx, chatID)
}

func (f *fakeHandler) HandleAccumulationResponse(ctx context.Context, chatID int64) (*models.Carriage, error) {
	if f.accumulationFunc == nil {
		return nil, nil //nolint:nilnil // mirrors the real handler: empty accumulation is a nil carriage, not an error
	}
	return f.accumulationFunc(ctx, chatID)
}

// The seam must stay minimal: exactly the five entry points the worker
// dispatches. The production wiring proves satisfaction, not minimality, so
// a future sixth method must fail here first.
func TestChatHandler_ExactlyFiveMethods(t *testing.T) {
	handlerType := reflect.TypeFor[chatHandler]()
	require.Equal(t, 5, handlerType.NumMethod())

	names := make(map[string]bool, 5)
	for i := range handlerType.NumMethod() {
		names[handlerType.Method(i).Name] = true
	}
	for _, want := range []string{
		"HandleImmediateResponse",
		"HandleInternalThinking",
		"HandleReplyResponse",
		"CleanupAccumulation",
		"HandleAccumulationResponse",
	} {
		assert.True(t, names[want], "chatHandler must keep the %s method", want)
	}
}
