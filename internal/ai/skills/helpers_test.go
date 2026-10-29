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
		result, err := RenderSkillsReminder("/custom/skills", skillsList)
		assert.NoError(t, err)
		assert.Contains(t, result, "<system-reminder>")
		assert.Contains(t, result, "</system-reminder>")
		assert.Contains(t, result, "Skills are located at /custom/skills/<skill-name>/SKILL.md.")
		assert.Contains(t, result, "- verify: Verify code changes")
		assert.Contains(t, result, "- debug: Debug issues")
	})

	t.Run("empty skillsList", func(t *testing.T) {
		result, err := RenderSkillsReminder("./skills", "")
		assert.NoError(t, err)
		assert.Contains(t, result, "<system-reminder>")
		assert.Contains(t, result, "</system-reminder>")
	})

	t.Run("exact output format", func(t *testing.T) {
		skillsList := "- verify: Verify code changes\n- debug: Debug issues\n"
		expected := `<system-reminder>
The following skills are available. Each line lists a skill name and a short description.
Skills are located at ./skills/<skill-name>/SKILL.md.

- verify: Verify code changes
- debug: Debug issues


Working with skills:
- Before acting on a task that matches a skill's description, or that names a skill, call the load_skill tool with the skill_name parameter, then follow the returned instructions.
- The list above contains summaries only. Do not infer or follow a skill's instructions before you load it.
- If a skill's full content is already in this conversation (an earlier load_skill result or a <loaded_skill> block), do not load it again.
- After context rotation, earlier skill content is removed from the conversation. If you still need a skill whose content is gone, call load_skill again.
- If a load fails because the skill name was not found, the error lists the available skill names; retry with one of those exact names.
</system-reminder>`
		result, err := RenderSkillsReminder("./skills", skillsList)
		assert.NoError(t, err)
		assert.Equal(t, expected, result)
	})
}
