package memory

import (
	"context"
	"errors"
	"time"

	grapherr "github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// errorKind maps an engine error onto the five-kind taxonomy. Matching is
// errors.AsType[*grapherr.Error]; a nil error or one that wraps no
// taxonomy kind is an unknown dependency failure, so it takes the
// Transport label. The retry table already treats transport as retryable,
// and labeling an unknown cause as a query failure hides a dependency
// problem behind a query diagnosis. Kind never decides mutation outcome;
// the durable marker does. Kind only routes the retry table once a fresh
// reread proved the marker explicitly false.
func errorKind(err error) grapherr.Kind {
	if ge, ok := errors.AsType[*grapherr.Error](err); ok {
		return ge.Kind
	}
	return grapherr.KindTransport
}

// kindName renders one taxonomy kind for the journal's last_error_kind
// field and log lines.
func kindName(k grapherr.Kind) string {
	switch k {
	case grapherr.KindReadiness:
		return "readiness"
	case grapherr.KindValidation:
		return "validation"
	case grapherr.KindCancelled:
		return "canceled"
	case grapherr.KindTransport:
		return "transport"
	default:
		return "query"
	}
}

// shutdownCancelled reports whether a cancellation-kind failure was caused by
// service shutdown rather than the per-job deadline. Shutdown requeues
// without counting the attempt; every other cancellation is terminal.
// Cancellation is traced to the shutdown context by its Err: a live
// shutdown context can never have produced the cancellation. A pure
// DeadlineExceeded is always the per-job timeout (the shutdown context
// carries no deadline), so it is never shutdown even after cancel.
func shutdownCancelled(err error, shutdownCtx context.Context) bool {
	if shutdownCtx.Err() == nil {
		return false
	}
	if errors.Is(err, context.DeadlineExceeded) && !errors.Is(err, context.Canceled) {
		return false
	}
	return errorKind(err) == grapherr.KindCancelled || errors.Is(err, context.Canceled)
}

// retryDelay is the bounded exponential backoff after failedAttempts
// completed attempts: base doubled per prior attempt, capped. Overflow is
// impossible: the cap is checked before every doubling and real caps are
// far below the int64 ceiling.
func retryDelay(base, cap time.Duration, failedAttempts int) time.Duration {
	if failedAttempts < 1 {
		failedAttempts = 1
	}
	d := base
	for range failedAttempts - 1 {
		if d >= cap {
			return cap
		}
		d *= 2
	}
	return min(d, cap)
}
