package skills

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestFormatSkillsMetadata_Empty(t *testing.T) {
	assert.Equal(t, "", FormatSkillsMetadata(nil))
	assert.Equal(t, "", FormatSkillsMetadata([]SkillMeta{}))
}

func TestFormatSkillsMetadata_SortedByName(t *testing.T) {
	input := []SkillMeta{
		{Name: "zeta", Description: "last"},
		{Name: "alpha", Description: "first"},
		{Name: "middle", Description: "mid"},
	}
	expected := "- alpha: first\n- middle: mid\n- zeta: last\n"
	assert.Equal(t, expected, FormatSkillsMetadata(input))
}

func TestFormatSkillsMetadata_AlreadySorted(t *testing.T) {
	input := []SkillMeta{
		{Name: "alpha", Description: "first"},
		{Name: "beta", Description: "second"},
	}
	expected := "- alpha: first\n- beta: second\n"
	assert.Equal(t, expected, FormatSkillsMetadata(input))
}