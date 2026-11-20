package bolt

import (
	"errors"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// scopePtr returns a pointer to a copy of a group scope, the shape callers
// use to express "no filter" (nil) versus an explicit scope.
func scopePtr(value string) *string { return &value }

func TestResolvePartitionTable(t *testing.T) {
	tests := []struct {
		name string
		in   *string
		want string
	}{
		{name: "nil scope", in: nil, want: reservedPartition},
		{name: "underscore", in: scopePtr("_"), want: reservedPartition},
		{name: "explicit nonempty", in: scopePtr("chat-123"), want: "chat-123"},
		{name: "explicit empty", in: scopePtr(""), want: ""},
		{name: "default_db is an ordinary partition", in: scopePtr("default_db"), want: "default_db"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := ResolvePartition(tc.in); got != tc.want {
				t.Fatalf("ResolvePartition = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestResolvePartitionMapsBeforeValidation(t *testing.T) {
	malformed := "chat 123!"

	// The mapping itself never validates: the malformed scope keeps its
	// characters verbatim and reaches validation as it is.
	if got := ResolvePartition(&malformed); got != malformed {
		t.Fatalf("ResolvePartition = %q, want the malformed scope verbatim %q", got, malformed)
	}

	// Validation is the layer that rejects it, mapping having already
	// happened.
	err := ValidateGroupScope(ResolvePartition(&malformed))
	if err == nil {
		t.Fatal("ValidateGroupScope accepted a malformed group scope")
	}
	if !strings.Contains(err.Error(), malformed) {
		t.Fatalf("rejection does not name the scope: %v", err)
	}
}

func TestValidateGroupScope(t *testing.T) {
	tests := []struct {
		name    string
		groupID string
		wantErr bool
	}{
		{name: "empty is a real partition", groupID: ""},
		{name: "reserved default", groupID: reservedPartition},
		{name: "plain id", groupID: "chat-123"},
		{name: "space and punctuation", groupID: "chat 123!", wantErr: true},
		{name: "dot", groupID: "chat.123", wantErr: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidateGroupScope(tc.groupID)
			if !tc.wantErr {
				if err != nil {
					t.Fatalf("ValidateGroupScope rejected %q: %v", tc.groupID, err)
				}
				return
			}
			if err == nil {
				t.Fatalf("ValidateGroupScope accepted %q", tc.groupID)
			}
			typed, ok := errors.AsType[*grapherr.Error](err)
			if !ok {
				t.Fatalf("error is not a typed graph error: %v", err)
			}
			if typed.Kind != grapherr.KindValidation {
				t.Fatalf("error kind = %d, want validation", typed.Kind)
			}
			for _, fragment := range []string{tc.groupID, reservedPartition, "Correct the group ID"} {
				if !strings.Contains(err.Error(), fragment) {
					t.Fatalf("rejection lacks %q: %v", fragment, err)
				}
			}
		})
	}
}
