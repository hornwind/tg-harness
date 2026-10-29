package skills

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"text/template"

	"github.com/hornwind/tg-harness/internal/models"
)

const loadedSkillsKey = "loaded_skills"

// GetLoadedSkills retrieves the list of loaded skill names from chat's KV storage.
// Returns an empty LoadedSkills if no skills have been loaded or on error.
func GetLoadedSkills(ctx context.Context, repo Repository, chatID int64) (*LoadedSkills, error) {
	// Get ContextBucket
	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := repo.GetCtxBucket(bucketName)
	if err != nil {
		return nil, fmt.Errorf("failed to get context bucket: %w", err)
	}

	// Read loaded skills
	data, err := ctxBkt.Get(loadedSkillsKey)
	if err != nil {
		// Key doesn't exist - return empty
		return &LoadedSkills{Skills: []string{}}, nil //nolint:nilerr // Skill read failures fall back to an empty list so context building can continue.
	}

	// Handle nil/empty
	if len(data) == 0 {
		return &LoadedSkills{Skills: []string{}}, nil
	}

	// Unmarshal
	var loaded LoadedSkills
	if err := json.Unmarshal(data, &loaded); err != nil {
		// Corrupted JSON - return empty, will be overwritten on next save
		log.WithError(err).
			WithInt64("chatID", chatID).
			Warn("corrupted loaded_skills JSON, returning empty")
		return &LoadedSkills{Skills: []string{}}, nil
	}

	return &loaded, nil
}

// SaveLoadedSkills persists the list of loaded skill names to chat's KV storage.
func SaveLoadedSkills(ctx context.Context, repo Repository, chatID int64, loaded *LoadedSkills) error {
	// Get ContextBucket
	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := repo.GetCtxBucket(bucketName)
	if err != nil {
		return fmt.Errorf("failed to get context bucket: %w", err)
	}

	// Marshal
	data, err := json.Marshal(loaded)
	if err != nil {
		return fmt.Errorf("failed to marshal loaded_skills: %w", err)
	}

	// Save
	if err := ctxBkt.Set(loadedSkillsKey, data); err != nil {
		return fmt.Errorf("failed to save loaded_skills: %w", err)
	}

	return nil
}

// GetLoadedSkillsFromBucket retrieves loaded skills directly from a ContextBucket.
// This is a convenience function when you already have the bucket.
func GetLoadedSkillsFromBucket(ctxBkt models.ContextBucket) (*LoadedSkills, error) {
	// Read loaded skills
	data, err := ctxBkt.Get(loadedSkillsKey)
	if err != nil {
		// Key doesn't exist - return empty
		return &LoadedSkills{Skills: []string{}}, nil //nolint:nilerr // Skill read failures fall back to an empty list so context building can continue.
	}

	// Handle nil/empty
	if len(data) == 0 {
		return &LoadedSkills{Skills: []string{}}, nil
	}

	// Unmarshal
	var loaded LoadedSkills
	if err := json.Unmarshal(data, &loaded); err != nil {
		// Corrupted JSON - return empty
		log.WithError(err).Warn("corrupted loaded_skills JSON, returning empty")
		return &LoadedSkills{Skills: []string{}}, nil
	}

	return &loaded, nil
}

// FormatSkillsMetadata formats skill metadata into a human-readable string
// for system prompt injection.
//
// Output format: "- name: description\n" for each skill
// Returns empty string if no skills are available.
func FormatSkillsMetadata(skillMeta []SkillMeta) string {
	if len(skillMeta) == 0 {
		return ""
	}

	sort.Slice(skillMeta, func(i, j int) bool { return skillMeta[i].Name < skillMeta[j].Name })

	var sb strings.Builder
	for _, meta := range skillMeta {
		sb.WriteString("- ")
		sb.WriteString(meta.Name)
		sb.WriteString(": ")
		sb.WriteString(meta.Description)
		sb.WriteString("\n")
	}
	return sb.String()
}

const skillsReminderTemplate = `<system-reminder>
The following skills are available. Each line lists a skill name and a short description.
Skills are located at {{ .SkillsPath }}/<skill-name>/SKILL.md.

{{ .SkillsList }}

Working with skills:
- Before acting on a task that matches a skill's description, or that names a skill, call the load_skill tool with the skill_name parameter, then follow the returned instructions.
- The list above contains summaries only. Do not infer or follow a skill's instructions before you load it.
- If a skill's full content is already in this conversation (an earlier load_skill result or a <loaded_skill> block), do not load it again.
- After context rotation, earlier skill content is removed from the conversation. If you still need a skill whose content is gone, call load_skill again.
- If a load fails because the skill name was not found, the error lists the available skill names; retry with one of those exact names.
</system-reminder>`

// RenderSkillsReminder renders the skills system_reminder message using a Go template.
// skillsPath is the base path to the skills directory.
// skillsList is the formatted list of skills (typically from FormatSkillsMetadata).
func RenderSkillsReminder(skillsPath, skillsList string) (string, error) {
	tmpl, err := template.New("skillsReminder").Parse(skillsReminderTemplate)
	if err != nil {
		return "", fmt.Errorf("failed to parse skills reminder template: %w", err)
	}

	var buf strings.Builder
	data := struct {
		SkillsPath string
		SkillsList string
	}{
		SkillsPath: skillsPath,
		SkillsList: skillsList,
	}

	if err := tmpl.Execute(&buf, data); err != nil {
		return "", fmt.Errorf("failed to render skills reminder template: %w", err)
	}

	return buf.String(), nil
}
