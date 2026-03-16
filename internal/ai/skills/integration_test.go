//go:build integration
// +build integration

package skills

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// MockContextBucket implements models.ContextBucket for testing
type MockContextBucket struct {
	data   map[string][]byte
	getErr error
	setErr error
}

func NewMockContextBucket() *MockContextBucket {
	return &MockContextBucket{data: make(map[string][]byte)}
}

func (m *MockContextBucket) Get(key string) ([]byte, error) {
	if m.getErr != nil {
		return nil, m.getErr
	}
	return m.data[key], nil
}

func (m *MockContextBucket) Set(key string, value []byte) error {
	if m.setErr != nil {
		return m.setErr
	}
	if m.data == nil {
		m.data = make(map[string][]byte)
	}
	m.data[key] = value
	return nil
}

func (m *MockContextBucket) Delete(key string) error {
	delete(m.data, key)
	return nil
}

// Stub methods to satisfy models.ContextBucket interface
func (m *MockContextBucket) CreateNestedBucket(bucketName string) error {
	return nil
}

func (m *MockContextBucket) StoreMessages(prefix string, messages []models.Message) error {
	return nil
}

func (m *MockContextBucket) GetCurrentContext(prefix string) ([]*models.Message, error) {
	return nil, nil
}

func (m *MockContextBucket) StoreAndSwitchContext(prefix string, ctxMsgs []*models.Message) error {
	return nil
}

func (m *MockContextBucket) GetLastMessage(prefix string) (*models.Message, error) {
	return nil, nil
}

func (m *MockContextBucket) ShrinkTo(prefix string, keepLastN int) error {
	return nil
}

// MockRepository implements Repository for testing
type MockRepository struct {
	bucket *MockContextBucket
	err    error
}

func NewMockRepository() *MockRepository {
	return &MockRepository{bucket: NewMockContextBucket()}
}

func (m *MockRepository) GetCtxBucket(name string) (models.ContextBucket, error) {
	if m.err != nil {
		return nil, m.err
	}
	return m.bucket, nil
}

// TestToolCallToPersistence tests the full tool call -> KV persistence flow
func TestToolCallToPersistence(t *testing.T) {
	// Setup
	tempDir := t.TempDir()
	skillPath := filepath.Join(tempDir, "test-skill", "SKILL.md")
	require.NoError(t, os.MkdirAll(filepath.Dir(skillPath), 0755))
	require.NoError(t, os.WriteFile(skillPath, []byte(`---
name: test-skill
description: A test skill
---

## Usage
Test content here.
`), 0644))

	loader := &SkillLoader{
		registry:  &SkillRegistry{},
		skillsDir: tempDir,
	}
	require.NoError(t, loader.Scan())

	repo := NewMockRepository()
	tool := NewLoadSkillTool(loader, repo)

	ctx := context.Background()
	requestID := requeststate.GenerateRequestID(12345)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)

	// Test 1: First call - should load and persist
	t.Run("first call loads and persists", func(t *testing.T) {
		result, err := tool.Call(ctx, `{"skill_name": "test-skill"}`)
		require.NoError(t, err)
		assert.Contains(t, result, "loaded successfully")
		assert.Contains(t, result, "Test content")

		// Verify persistence
		data, err := repo.bucket.Get("loaded_skills")
		require.NoError(t, err)
		require.NotNil(t, data)

		var loaded LoadedSkills
		require.NoError(t, json.Unmarshal(data, &loaded))
		assert.Contains(t, loaded.Skills, "test-skill")
	})

	// Test 2: Second call - should note already loaded
	t.Run("second call notes already loaded", func(t *testing.T) {
		result, err := tool.Call(ctx, `{"skill_name": "test-skill"}`)
		require.NoError(t, err)
		assert.Contains(t, result, "already loaded")
	})

	// Test 3: Non-existent skill returns error
	t.Run("non-existent skill returns error", func(t *testing.T) {
		_, err := tool.Call(ctx, `{"skill_name": "nonexistent"}`)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "not found")
	})
}

// TestSystemPromptIntegration tests skill injection in system prompt
func TestSystemPromptIntegration(t *testing.T) {
	// Setup loader with test skills
	tempDir := t.TempDir()

	skills := []struct {
		name        string
		description string
		content     string
	}{
		{"skill-a", "First skill", "Content A"},
		{"skill-b", "Second skill", "Content B"},
	}

	for _, s := range skills {
		path := filepath.Join(tempDir, s.name, "SKILL.md")
		require.NoError(t, os.MkdirAll(filepath.Dir(path), 0755))
		require.NoError(t, os.WriteFile(path, []byte(`---
name: `+s.name+`
description: `+s.description+`
---

`+s.content), 0644))
	}

	loader := &SkillLoader{
		registry:  &SkillRegistry{},
		skillsDir: tempDir,
	}
	require.NoError(t, loader.Scan())

	t.Run("GetMeta returns all skills", func(t *testing.T) {
		meta := loader.GetMeta()
		assert.Len(t, meta, 2)

		names := make(map[string]bool)
		for _, m := range meta {
			names[m.Name] = true
		}
		assert.True(t, names["skill-a"])
		assert.True(t, names["skill-b"])
	})

	t.Run("ListAvailable excludes loaded", func(t *testing.T) {
		loaded := []string{"skill-a"}
		available := loader.ListAvailable(loaded)
		assert.Len(t, available, 1)
		assert.Equal(t, "skill-b", available[0].Name)
	})
}

// TestContextRotationCleanup tests KV cleanup during context rotation
func TestContextRotationCleanup(t *testing.T) {
	repo := NewMockRepository()
	bucket := repo.bucket

	// Setup: pre-populate with loaded skills
	loaded := LoadedSkills{Skills: []string{"skill-a", "skill-b"}}
	data, err := json.Marshal(loaded)
	require.NoError(t, err)
	require.NoError(t, bucket.Set("loaded_skills", data))

	t.Run("clears loaded_skills on rotation", func(t *testing.T) {
		// Simulate context rotation cleanup
		// This would be called from handlers.go context rotation logic
		require.NoError(t, bucket.Delete("loaded_skills"))

		// Verify cleared
		data, err := bucket.Get("loaded_skills")
		require.NoError(t, err)
		assert.Nil(t, data)
	})
}

// TestErrorRecovery tests graceful error handling
func TestErrorRecovery(t *testing.T) {
	loader := &SkillLoader{
		registry:  &SkillRegistry{},
		skillsDir: "/nonexistent",
	}
	// Empty registry - Scan handles missing directory gracefully

	repo := NewMockRepository()
	tool := NewLoadSkillTool(loader, repo)

	ctx := context.Background()
	requestID := requeststate.GenerateRequestID(12345)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)

	t.Run("handles empty registry gracefully", func(t *testing.T) {
		_, err := tool.Call(ctx, `{"skill_name": "any-skill"}`)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "not found")
	})

	t.Run("handles invalid skill name", func(t *testing.T) {
		_, err := tool.Call(ctx, `{"skill_name": "invalid name!"}`)
		require.Error(t, err)

		var toolErr *ToolExecutionError
		assert.True(t, errors.As(err, &toolErr))
	})

	t.Run("handles missing parameter", func(t *testing.T) {
		_, err := tool.Call(ctx, `{}`)
		require.Error(t, err)

		var toolErr *ToolExecutionError
		require.True(t, errors.As(err, &toolErr))
		assert.ErrorIs(t, toolErr.Err, ErrMissingSkillName)
	})
}
