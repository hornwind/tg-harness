package delegatetask

import (
	"context"
	"errors"
)

type depthKey struct{}

func depth(ctx context.Context) int {
	d, _ := ctx.Value(depthKey{}).(int)
	return d
}
func childContext(ctx context.Context, maxDepth int) (context.Context, error) {
	d := depth(ctx)
	if d < 0 || d >= maxDepth {
		return nil, errors.New("delegate_task reached the configured delegation depth limit; continue locally")
	}
	return context.WithValue(ctx, depthKey{}, d+1), nil
}

// InheritDepth preserves only delegation depth across a detached session boundary.
func InheritDepth(dst, src context.Context) context.Context {
	return context.WithValue(dst, depthKey{}, depth(src))
}
