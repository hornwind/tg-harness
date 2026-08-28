package skills

import (
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// fixturesPath is the absolute path to test fixtures
var fixturesPath string

func init() {
	// Find project root relative to this test file
	// Test file is at: internal/ai/skills/loader_test.go
	// Fixtures are at: ../../../tests/fixtures/skills/
	// Project root is 4 directories up from this file
	fixturesPath = filepath.Join("..", "..", "..", "..", "tests", "fixtures", "skills")
}

func TestGetLoader_Singleton(t *testing.T) {
	// Note: Can't easily reset singleton in tests, but can verify same instance
	loader1 := GetLoader()
	loader2 := GetLoader()
	assert.Same(t, loader1, loader2, "GetLoader should return same instance")
}

func TestSkillLoader_Scan(t *testing.T) {
	t.Run("handles missing directory gracefully", func(t *testing.T) {
		loader := &SkillLoader{
			registry:  &SkillRegistry{},
			SkillsDir: "/nonexistent/path/that/does/not/exist",
		}
		err := loader.Scan()
		assert.NoError(t, err, "Scan should not error on missing directory")
		assert.Empty(t, loader.GetMeta(), "Should have empty registry")
	})

	t.Run("loads valid skill", func(t *testing.T) {
		loader := &SkillLoader{
			registry:  &SkillRegistry{},
			SkillsDir: "../../../tests/fixtures/skills",
		}
		err := loader.Scan()
		require.NoError(t, err)

		meta := loader.GetMeta()
		assert.NotEmpty(t, meta, "Should have loaded skills")

		// Find valid-skill
		var found bool
		for _, m := range meta {
			if m.Name == "valid-skill" {
				found = true
				assert.Equal(t, "A valid skill for testing purposes", m.Description)
				assert.NotEmpty(t, m.FilePath)
				break
			}
		}
		assert.True(t, found, "Should have found valid-skill")
	})

	t.Run("handles missing frontmatter", func(t *testing.T) {
		loader := &SkillLoader{
			registry:  &SkillRegistry{},
			SkillsDir: "../../../tests/fixtures/skills",
		}
		err := loader.Scan()
		require.NoError(t, err)

		// Should not include skill without frontmatter
		_, ok := loader.registry.Get("no-frontmatter")
		assert.False(t, ok, "Should not load skill without frontmatter")
	})

	t.Run("handles invalid YAML", func(t *testing.T) {
		loader := &SkillLoader{
			registry:  &SkillRegistry{},
			SkillsDir: "../../../tests/fixtures/skills",
		}
		err := loader.Scan()
		require.NoError(t, err)

		_, ok := loader.registry.Get("invalid-yaml")
		assert.False(t, ok, "Should not load skill with invalid YAML")
	})

	t.Run("handles missing name field", func(t *testing.T) {
		loader := &SkillLoader{
			registry:  &SkillRegistry{},
			SkillsDir: "../../../tests/fixtures/skills",
		}
		err := loader.Scan()
		require.NoError(t, err)

		// Should not include skill without name
		for _, m := range loader.GetMeta() {
			assert.NotEqual(t, "", m.Name, "All loaded skills must have a name")
		}
	})

	t.Run("truncates long description", func(t *testing.T) {
		loader := &SkillLoader{
			registry:  &SkillRegistry{},
			SkillsDir: "../../../tests/fixtures/skills",
		}
		err := loader.Scan()
		require.NoError(t, err)

		meta, ok := loader.registry.Get("long-description")
		require.True(t, ok, "Should have loaded long-description skill")
		assert.LessOrEqual(t, len(meta.Description), 2048, "Description should be truncated")
	})

	t.Run("atomic replacement", func(t *testing.T) {
		loader := &SkillLoader{
			registry:  &SkillRegistry{},
			SkillsDir: "../../../tests/fixtures/skills",
		}

		// First scan
		err := loader.Scan()
		require.NoError(t, err)
		count1 := len(loader.GetMeta())

		// Second scan should replace, not add
		err = loader.Scan()
		require.NoError(t, err)
		count2 := len(loader.GetMeta())

		assert.Equal(t, count1, count2, "Multiple scans should replace, not accumulate")
	})

	t.Run("loads skill with extended metadata", func(t *testing.T) {
		loader := &SkillLoader{
			registry:  &SkillRegistry{},
			SkillsDir: "../../../tests/fixtures/skills",
		}
		err := loader.Scan()
		require.NoError(t, err)

		// gws-gmail has version and nested metadata.openclaw.* fields
		meta, ok := loader.registry.Get("gws-gmail")
		require.True(t, ok, "Should have loaded gws-gmail with extended metadata")
		assert.Equal(t, "gws-gmail", meta.Name)
		assert.Equal(t, "Gmail: Send, read, and manage email.", meta.Description)
		assert.NotEmpty(t, meta.FilePath)
	})

	t.Run("handles duplicate skill names", func(t *testing.T) {
		loader := &SkillLoader{
			registry:  &SkillRegistry{},
			SkillsDir: "../../../tests/fixtures/skills",
		}
		err := loader.Scan()
		require.NoError(t, err)

		// When two skills have the same name, the later one should overwrite
		meta, ok := loader.registry.Get("duplicate-name")
		require.True(t, ok, "Should have one skill with duplicate-name")

		// The second one (duplicate-name-b) should have won
		assert.Contains(t, meta.FilePath, "duplicate-name-b",
			"Later skill should overwrite earlier one with same name")
	})
}

func TestSkillLoader_GetMeta(t *testing.T) {
	t.Run("returns empty slice for unscanned loader", func(t *testing.T) {
		loader := &SkillLoader{
			registry:  &SkillRegistry{},
			SkillsDir: "./skills",
		}
		meta := loader.GetMeta()
		assert.Empty(t, meta)
	})

	t.Run("returns all loaded skills", func(t *testing.T) {
		loader := &SkillLoader{
			registry: &SkillRegistry{},
		}
		newMap := map[string]*SkillMeta{
			"skill1": {Name: "skill1", Description: "First"},
			"skill2": {Name: "skill2", Description: "Second"},
		}
		loader.registry.ReplaceAll(newMap)

		meta := loader.GetMeta()
		assert.Len(t, meta, 2)
	})
}

func TestSkillLoader_GetSkill(t *testing.T) {
	t.Run("returns error for non-existent skill", func(t *testing.T) {
		loader := &SkillLoader{
			registry: &SkillRegistry{},
		}
		newMap := map[string]*SkillMeta{
			"existing": {Name: "existing", Description: "Exists"},
		}
		loader.registry.ReplaceAll(newMap)

		skill, err := loader.GetSkill("nonexistent")
		assert.Nil(t, skill)
		assert.Error(t, err)

		var notFoundErr *SkillNotFoundError
		assert.ErrorAs(t, err, &notFoundErr)
		assert.Equal(t, "nonexistent", notFoundErr.Name)
		assert.Contains(t, notFoundErr.AvailableSkills, "existing")
	})

	t.Run("returns skill content for existing skill", func(t *testing.T) {
		loader := &SkillLoader{
			registry:  &SkillRegistry{},
			SkillsDir: "../../../tests/fixtures/skills",
		}
		// Must scan first to populate FilePath
		require.NoError(t, loader.Scan())

		skill, err := loader.GetSkill("valid-skill")
		require.NoError(t, err)
		assert.NotNil(t, skill)
		assert.Equal(t, "valid-skill", skill.Name)
		assert.NotEmpty(t, skill.Description)
		assert.NotEmpty(t, skill.Content)
		assert.Contains(t, skill.Content, "---", "Should include frontmatter")
		assert.Contains(t, skill.Content, "Usage", "Should include body content")
	})

	t.Run("error message includes available skills", func(t *testing.T) {
		loader := &SkillLoader{
			registry: &SkillRegistry{},
		}
		newMap := map[string]*SkillMeta{
			"skill-a": {Name: "skill-a", Description: "A"},
			"skill-b": {Name: "skill-b", Description: "B"},
		}
		loader.registry.ReplaceAll(newMap)

		_, err := loader.GetSkill("unknown")
		require.Error(t, err)
		errStr := err.Error()
		assert.Contains(t, errStr, "skill-a")
		assert.Contains(t, errStr, "skill-b")
	})
}

func TestSkillLoader_ListAvailable(t *testing.T) {
	t.Run("excludes loaded skills", func(t *testing.T) {
		loader := &SkillLoader{
			registry: &SkillRegistry{},
		}
		newMap := map[string]*SkillMeta{
			"skill1": {Name: "skill1", Description: "First"},
			"skill2": {Name: "skill2", Description: "Second"},
			"skill3": {Name: "skill3", Description: "Third"},
		}
		loader.registry.ReplaceAll(newMap)

		loaded := []string{"skill1", "skill3"}
		available := loader.ListAvailable(loaded)

		assert.Len(t, available, 1)
		assert.Equal(t, "skill2", available[0].Name)
	})

	t.Run("returns all when nothing loaded", func(t *testing.T) {
		loader := &SkillLoader{
			registry: &SkillRegistry{},
		}
		newMap := map[string]*SkillMeta{
			"skill1": {Name: "skill1", Description: "First"},
		}
		loader.registry.ReplaceAll(newMap)

		available := loader.ListAvailable([]string{})
		assert.Len(t, available, 1)
	})

	t.Run("returns empty when all loaded", func(t *testing.T) {
		loader := &SkillLoader{
			registry: &SkillRegistry{},
		}
		newMap := map[string]*SkillMeta{
			"skill1": {Name: "skill1", Description: "First"},
		}
		loader.registry.ReplaceAll(newMap)

		available := loader.ListAvailable([]string{"skill1"})
		assert.Empty(t, available)
	})
}

func TestSkillRegistry(t *testing.T) {
	t.Run("Get returns nil for empty registry", func(t *testing.T) {
		r := &SkillRegistry{}
		meta, ok := r.Get("test")
		assert.False(t, ok)
		assert.Nil(t, meta)
	})

	t.Run("Get returns metadata for existing skill", func(t *testing.T) {
		r := &SkillRegistry{}
		newMap := map[string]*SkillMeta{
			"test": {Name: "test", Description: "Test skill"},
		}
		r.ReplaceAll(newMap)

		meta, ok := r.Get("test")
		assert.True(t, ok)
		assert.Equal(t, "test", meta.Name)
	})

	t.Run("GetAll returns copy", func(t *testing.T) {
		r := &SkillRegistry{}
		newMap := map[string]*SkillMeta{
			"test": {Name: "test", Description: "Test"},
		}
		r.ReplaceAll(newMap)

		all := r.GetAll()
		assert.Len(t, all, 1)

		// Modifying returned slice should not affect registry
		all[0].Name = "modified"
		meta, _ := r.Get("test")
		assert.Equal(t, "test", meta.Name, "Original should be unchanged")
	})

	t.Run("ReplaceAll atomically replaces", func(t *testing.T) {
		r := &SkillRegistry{}

		map1 := map[string]*SkillMeta{
			"skill1": {Name: "skill1", Description: "First"},
		}
		r.ReplaceAll(map1)
		_, ok1 := r.Get("skill1")
		assert.True(t, ok1)

		map2 := map[string]*SkillMeta{
			"skill2": {Name: "skill2", Description: "Second"},
		}
		r.ReplaceAll(map2)

		_, ok1after := r.Get("skill1")
		_, ok2 := r.Get("skill2")
		assert.False(t, ok1after, "Old skill should be gone")
		assert.True(t, ok2, "New skill should exist")
	})
}

func TestSkillNotFoundError(t *testing.T) {
	t.Run("formats error with available skills", func(t *testing.T) {
		err := &SkillNotFoundError{
			Name:            "test",
			AvailableSkills: []string{"a", "b"},
		}
		errStr := err.Error()
		assert.Contains(t, errStr, "test")
		assert.Contains(t, errStr, "a")
		assert.Contains(t, errStr, "b")
	})

	t.Run("handles no available skills", func(t *testing.T) {
		err := &SkillNotFoundError{
			Name:            "test",
			AvailableSkills: []string{},
		}
		assert.Contains(t, err.Error(), "No skills available")
	})
}

func TestExtractContent(t *testing.T) {
	t.Run("removes frontmatter", func(t *testing.T) {
		full := `---
name: test
description: Test skill
---

## Usage
This is the body content.`
		body := extractContent(full)
		assert.Equal(t, "## Usage\nThis is the body content.", body)
		assert.NotContains(t, body, "---")
		assert.NotContains(t, body, "name:")
	})

	t.Run("handles content without frontmatter", func(t *testing.T) {
		full := "Just content without frontmatter"
		body := extractContent(full)
		assert.Equal(t, full, body)
	})
}
