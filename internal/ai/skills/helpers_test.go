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

func TestRenderSkillsReminder(t *testing.T) {
	t.Run("normal input with multiple skills", func(t *testing.T) {
		skillsList := "- verify: Verify code changes\n- debug: Debug issues\n"
		result, err := RenderSkillsReminder("./skills", skillsList)
		assert.NoError(t, err)
		assert.Contains(t, result, "<system-reminder>")
		assert.Contains(t, result, "</system-reminder>")
		assert.Contains(t, result, "./skills")
		assert.Contains(t, result, "- verify: Verify code changes")
		assert.Contains(t, result, "- debug: Debug issues")
	})

	t.Run("empty skillsList", func(t *testing.T) {
		result, err := RenderSkillsReminder("./skills", "")
		assert.NoError(t, err)
		assert.Contains(t, result, "<system-reminder>")
		assert.Contains(t, result, "</system-reminder>")
		assert.Contains(t, result, "./skills")
	})

	t.Run("exact output format", func(t *testing.T) {
		skillsList := "- verify: Verify code changes\n- debug: Debug issues\n"
		expected := `<system-reminder>
The following skills are available for use with the Skill tool:
Skills are located at ./skills/<skill-name>/SKILL.md. To use a skill, call the load_skill tool with the skill_name parameter. Each skill directory may contain additional files beyond SKILL.md.

- verify: Verify code changes
- debug: Debug issues

</system-reminder>`
		result, err := RenderSkillsReminder("./skills", skillsList)
		assert.NoError(t, err)
		assert.Equal(t, expected, result)
	})
}