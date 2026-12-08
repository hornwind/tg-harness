// Package steering carries the sole chat turn reader to the main handler.
package steering

import (
	"context"
	"github.com/hornwind/tg-harness/internal/models"
)

type Poll func(context.Context, func(*models.Carriage) bool) ([]*models.Carriage, error)
type contextKey struct{}

func Bind(ctx context.Context, poll Poll) context.Context {
	return context.WithValue(ctx, contextKey{}, poll)
}

// Consume prevents nested generations from inheriting queue admission.
func Consume(ctx context.Context) (context.Context, Poll) {
	poll, _ := ctx.Value(contextKey{}).(Poll)
	return Bind(ctx, nil), poll
}
