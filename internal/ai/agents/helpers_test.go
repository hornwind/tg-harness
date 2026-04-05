package agents

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestFormatAgentsMetadata_Empty(t *testing.T) {
	assert.Equal(t, "", FormatAgentsMetadata(nil))
	assert.Equal(t, "", FormatAgentsMetadata([]AgentMeta{}))
}

func TestFormatAgentsMetadata_SortedByName(t *testing.T) {
	input := []AgentMeta{
		{Name: "zeta", Description: "last"},
		{Name: "alpha", Description: "first"},
		{Name: "middle", Description: "mid"},
	}
	expected := "- alpha: first\n- middle: mid\n- zeta: last\n"
	assert.Equal(t, expected, FormatAgentsMetadata(input))
}

func TestFormatAgentsMetadata_AlreadySorted(t *testing.T) {
	input := []AgentMeta{
		{Name: "alpha", Description: "first"},
		{Name: "beta", Description: "second"},
	}
	expected := "- alpha: first\n- beta: second\n"
	assert.Equal(t, expected, FormatAgentsMetadata(input))
}