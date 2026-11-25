package requeststate

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestGraphToolsGrantAbsentReadsFalse(t *testing.T) {
	assert.False(t, GraphToolsGrantFromContext(t.Context()))
}

func TestGraphToolsGrantRoundTrip(t *testing.T) {
	assert.True(t, GraphToolsGrantFromContext(WithGraphToolsGrant(t.Context())))
}

// A wrong-typed value under the key must read as no grant, never as a grant
// and never panic.
func TestGraphToolsGrantWrongTypeReadsFalse(t *testing.T) {
	ctx := context.WithValue(t.Context(), graphToolsGrantKey, "yes")
	assert.False(t, GraphToolsGrantFromContext(ctx))
}
