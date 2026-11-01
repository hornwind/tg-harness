package grapherr_test

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// TestValidationErrorWithCause pins the cause-carrying Validation
// constructor: kind stays Validation, the cause stays reachable for
// errors.Is/As, and the message stays self-contained with recovery
// guidance after the cause.
func TestValidationErrorWithCause(t *testing.T) {
	t.Parallel()
	err := grapherr.NewValidationErrorWithCause("embed-batch", "the response body is not a decodable embeddings payload", errors.New("unexpected EOF"))
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok {
		t.Fatalf("%v is not a *grapherr.Error", err)
	}
	if ge.Kind != grapherr.KindValidation {
		t.Errorf("kind = %v, want Validation", ge.Kind)
	}
	if ge.Cause == nil || !strings.Contains(err.Error(), ge.Cause.Error()) {
		t.Errorf("message %q must carry the wrapped cause", err)
	}
	if strings.HasSuffix(err.Error(), ge.Cause.Error()) {
		t.Errorf("message %q must end with recovery guidance, not the bare cause", err)
	}
	// A typed decode cause must stay matchable through the wrapper.
	var se *json.SyntaxError
	if !errors.As(grapherr.NewValidationErrorWithCause("op", "detail", &json.SyntaxError{}), &se) {
		t.Error("errors.As must reach a typed cause through the wrapper")
	}
}
