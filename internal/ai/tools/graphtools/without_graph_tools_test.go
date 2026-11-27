package graphtools

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

// TestWithoutGraphTools pins the shared-list helper the dispatching surfaces
// use: exactly the graph names leave, the remaining names keep their order,
// a list without graph names comes back equal, and the input is never
// aliased.
func TestWithoutGraphTools(t *testing.T) {
	t.Run("removes exactly the graph names and keeps the rest in order", func(t *testing.T) {
		in := []string{"delegate_task", "add_memory", "agent", "search_nodes", "attach_files", "delete_entity_node"}
		original := append([]string(nil), in...)
		want := []string{"delegate_task", "agent", "attach_files"}

		got := WithoutGraphTools(in)

		assert.Equal(t, want, got)
		assert.Equal(t, original, in, "the input must be left untouched")
	})

	t.Run("every graph name is removed", func(t *testing.T) {
		in := append([]string{"keep_a"}, ToolNames()...)
		in = append(in, "keep_b")

		got := WithoutGraphTools(in)

		assert.Equal(t, []string{"keep_a", "keep_b"}, got)
		for _, name := range ToolNames() {
			assert.NotContains(t, got, name)
		}
	})

	t.Run("list without graph names comes back equal", func(t *testing.T) {
		in := []string{"delegate_task", "agent", "attach_files"}

		got := WithoutGraphTools(in)

		assert.Equal(t, in, got)
		got[0] = "mutated"
		assert.Equal(t, []string{"delegate_task", "agent", "attach_files"}, in, "an equal result must still be a copy")
	})

	t.Run("never aliases the input", func(t *testing.T) {
		in := []string{"delegate_task", "add_memory", "agent"}

		got := WithoutGraphTools(in)

		assert.Equal(t, []string{"delegate_task", "agent"}, got)
		got[0] = "mutated"
		assert.Equal(t, []string{"delegate_task", "add_memory", "agent"}, in, "mutating the result must not reach the input")
	})
}
