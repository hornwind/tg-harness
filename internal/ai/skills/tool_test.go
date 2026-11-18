package skills

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// mockSkillLoader implements SkillLoader behavior for testing
type mockSkillLoader struct {
	skills map[string]*Skill
}

func (m *mockSkillLoader) GetSkill(name string) (*Skill, error) {
	if skill, ok := m.skills[name]; ok {
		return skill, nil
	}
	// Return SkillNotFoundError with available skills
	available := make([]string, 0, len(m.skills))
	for name := range m.skills {
		available = append(available, name)
	}
	return nil, &SkillNotFoundError{
		Name:            name,
		AvailableSkills: available,
	}
}

// mockContextBucket implements models.ContextBucket for testing
type mockContextBucket struct {
	data   map[string][]byte
	getErr error
	setErr error
}

func (m *mockContextBucket) Get(key string) ([]byte, error) {
	if m.getErr != nil {
		return nil, m.getErr
	}
	return m.data[key], nil
}

func (m *mockContextBucket) Set(key string, value []byte) error {
	if m.setErr != nil {
		return m.setErr
	}
	if m.data == nil {
		m.data = make(map[string][]byte)
	}
	m.data[key] = value
	return nil
}

// Stub methods to satisfy interface
func (m *mockContextBucket) CreateNestedBucket(bucketName string) error {
	return nil
}

func (m *mockContextBucket) StoreMessages(prefix string, messages []models.Message) error {
	return nil
}

func (m *mockContextBucket) GetCurrentContext(prefix string) ([]*models.Message, error) {
	return nil, nil
}

func (m *mockContextBucket) StoreAndSwitchContext(prefix string, ctxMsgs []*models.Message) error {
	return nil
}

func (m *mockContextBucket) GetLastMessage(prefix string) (*models.Message, error) {
	return nil, nil //nolint:nilnil // mirrors the real bucket: nil message with nil error when the context is empty
}

func (m *mockContextBucket) ShrinkTo(prefix string, keepLastN int) error {
	return nil
}

// mockRepository implements Repository for testing
type mockRepository struct {
	bucket *mockContextBucket
	err    error
}

func (m *mockRepository) GetCtxBucket(name string) (models.ContextBucket, error) {
	if m.err != nil {
		return nil, m.err
	}
	return m.bucket, nil
}

// --- Tests ---

func TestLoadSkillTool_Interface(t *testing.T) {
	tool := NewLoadSkillTool(nil, nil)

	t.Run("Name", func(t *testing.T) {
		assert.Equal(t, "load_skill", tool.Name())
	})

	t.Run("Description", func(t *testing.T) {
		expected := `Load a skill by name to get its full instructions.

A skill is a reusable knowledge module for a specific kind of task. The skills available in this
conversation are listed in the skills system-reminder, one name and description per line.

Call this tool when the current task matches a listed skill's description, or when the user names
a skill, before taking task actions. Do not call it for a skill whose content is already in the
conversation.

Parameters:
- skill_name: the exact skill name from the skills list`
		assert.Equal(t, expected, tool.Description())
	})

	t.Run("HasRequestScopedState", func(t *testing.T) {
		assert.False(t, tool.HasRequestScopedState())
	})

	t.Run("GetOpenAISchema", func(t *testing.T) {
		schema := tool.GetOpenAISchema()
		assert.Equal(t, "function", schema.Type)
		assert.Equal(t, "load_skill", schema.Function.Name)
		assert.NotNil(t, schema.Function.Parameters)
		assert.Equal(t, tool.Description(), schema.Function.Description)
		params, ok := schema.Function.Parameters.(map[string]any)
		require.True(t, ok)
		properties, ok := params["properties"].(map[string]any)
		require.True(t, ok)
		skillName, ok := properties["skill_name"].(map[string]any)
		require.True(t, ok)
		assert.Equal(t, "The exact skill name from the skills list.", skillName["description"])
	})
}

func TestLoadSkillTool_ValidateParameters(t *testing.T) {
	tool := NewLoadSkillTool(nil, nil)

	tests := []struct {
		name    string
		params  map[string]any
		wantErr error
	}{
		{
			name:    "valid alphanumeric",
			params:  map[string]any{"skill_name": "valid123"},
			wantErr: nil,
		},
		{
			name:    "valid with hyphen",
			params:  map[string]any{"skill_name": "valid-skill"},
			wantErr: nil,
		},
		{
			name:    "valid with underscore",
			params:  map[string]any{"skill_name": "valid_skill"},
			wantErr: nil,
		},
		{
			name:    "missing skill_name",
			params:  map[string]any{},
			wantErr: ErrMissingSkillName,
		},
		{
			name:    "empty skill_name",
			params:  map[string]any{"skill_name": ""},
			wantErr: ErrInvalidSkillName,
		},
		{
			name:    "invalid characters",
			params:  map[string]any{"skill_name": "invalid skill!"},
			wantErr: ErrInvalidSkillName,
		},
		{
			name:    "too long",
			params:  map[string]any{"skill_name": strings.Repeat("a", 65)},
			wantErr: ErrInvalidSkillName,
		},
		{
			name:    "wrong type",
			params:  map[string]any{"skill_name": 123},
			wantErr: ErrInvalidSkillName,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tool.ValidateParameters(tt.params)
			if tt.wantErr != nil {
				assert.ErrorIs(t, err, tt.wantErr)
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

func TestLoadSkillTool_Call_Success(t *testing.T) {
	loader := &mockSkillLoader{
		skills: map[string]*Skill{
			"test-skill": {
				SkillMeta: SkillMeta{Name: "test-skill", Description: "Test"},
				Content:   "## Test Skill\n\nThis is test content.",
			},
		},
	}

	bucket := &mockContextBucket{data: make(map[string][]byte)}
	repo := &mockRepository{bucket: bucket}

	tool := NewLoadSkillTool(loader, repo)

	// Create context with chatID using requeststate pattern
	ctx := context.Background()
	requestID := requeststate.GenerateRequestID(123456)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)

	t.Run("first load succeeds", func(t *testing.T) {
		// Reset bucket
		bucket.data = make(map[string][]byte)

		input := `{"skill_name": "test-skill"}`
		result, err := tool.Call(ctx, input)

		assert.NoError(t, err)
		assert.Contains(t, result, "test-skill")
		assert.Contains(t, result, "loaded successfully")
		assert.Contains(t, result, "This is test content")

		// Verify KV storage
		data := bucket.data["loaded_skills"]
		require.NotNil(t, data)
		var loaded LoadedSkills
		require.NoError(t, json.Unmarshal(data, &loaded))
		assert.Contains(t, loaded.Skills, "test-skill")
	})

	t.Run("already loaded returns content", func(t *testing.T) {
		// Reset bucket
		bucket.data = make(map[string][]byte)

		input := `{"skill_name": "test-skill"}`
		// First call
		_, _ = tool.Call(ctx, input)
		// Second call serves the pointer stub: no body
		stub, err := tool.Call(ctx, input)
		assert.NoError(t, err)
		assert.Contains(t, stub, "already loaded")
		assert.NotContains(t, stub, "This is test content")
		// Third call self-heals with the full body
		result, err := tool.Call(ctx, input)
		assert.NoError(t, err)
		assert.Contains(t, result, "already loaded")
		assert.Contains(t, result, "This is test content")
	})
}

func TestLoadSkillTool_Call_StripsFrontmatter(t *testing.T) {
	loader := &mockSkillLoader{
		skills: map[string]*Skill{
			"test-skill": {
				SkillMeta: SkillMeta{Name: "test-skill", Description: "Test"},
				Content:   "---\nname: test-skill\ndescription: Test\n---\n\n## Body\nSecret body text.",
			},
			"ephemeral-skill": {
				SkillMeta: SkillMeta{Name: "ephemeral-skill", Description: "Test", Ephemeral: true},
				Content:   "---\nname: ephemeral-skill\ndescription: Test\n---\n\n## Body\nSecret body text.",
			},
		},
	}

	bucket := &mockContextBucket{data: make(map[string][]byte)}
	repo := &mockRepository{bucket: bucket}

	tool := NewLoadSkillTool(loader, repo)

	// Create context with chatID using requeststate pattern
	ctx := context.Background()
	requestID := requeststate.GenerateRequestID(123456)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)

	t.Run("first load returns body without frontmatter", func(t *testing.T) {
		// Reset bucket
		bucket.data = make(map[string][]byte)

		result, err := tool.Call(ctx, `{"skill_name": "test-skill"}`)

		assert.NoError(t, err)
		assert.Contains(t, result, "loaded successfully")
		assert.Contains(t, result, "Secret body text")
		assert.NotContains(t, result, "description: Test")
		assert.NotContains(t, result, "name: test-skill")
	})

	t.Run("already loaded returns body without frontmatter", func(t *testing.T) {
		// Reset bucket
		bucket.data = make(map[string][]byte)

		input := `{"skill_name": "test-skill"}`
		// First call primes the KV entry so the second reports already loaded
		_, _ = tool.Call(ctx, input)
		// Second call serves the pointer stub: no body, no frontmatter
		stub, err := tool.Call(ctx, input)
		assert.NoError(t, err)
		assert.Contains(t, stub, "already loaded")
		assert.NotContains(t, stub, "Secret body text")
		assert.NotContains(t, stub, "description: Test")
		// Third call self-heals with the stripped body
		result, err := tool.Call(ctx, input)
		assert.NoError(t, err)
		assert.Contains(t, result, "already loaded")
		assert.Contains(t, result, "Secret body text")
		assert.NotContains(t, result, "description: Test")
	})

	t.Run("ephemeral load returns body without frontmatter", func(t *testing.T) {
		// Reset bucket
		bucket.data = make(map[string][]byte)

		result, err := tool.Call(ctx, `{"skill_name": "ephemeral-skill"}`)

		assert.NoError(t, err)
		assert.Contains(t, result, "ephemeral - not persisted")
		assert.Contains(t, result, "Secret body text")
		assert.NotContains(t, result, "description: Test")

		// Verify KV storage does NOT contain the skill
		data := bucket.data["loaded_skills"]
		assert.Nil(t, data, "ephemeral skill should not be persisted to KV storage")
	})
}

func TestLoadSkillTool_Call_EmptyBodyAfterStrip(t *testing.T) {
	loader := &mockSkillLoader{
		skills: map[string]*Skill{
			"empty-body": {
				SkillMeta: SkillMeta{Name: "empty-body", Description: "e"},
				Content:   "---\nname: empty-body\ndescription: e\n---\n",
			},
		},
	}

	bucket := &mockContextBucket{data: make(map[string][]byte)}
	tool := NewLoadSkillTool(loader, &mockRepository{bucket: bucket})

	ctx := context.Background()
	requestID := requeststate.GenerateRequestID(123456)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)

	result, err := tool.Call(ctx, `{"skill_name": "empty-body"}`)

	assert.NoError(t, err)
	assert.Contains(t, result, "loaded successfully")
	assert.Contains(t, result, "empty-body")

	_, body, found := strings.Cut(result, "Content:\n\n")
	require.True(t, found)
	assert.Empty(t, body, "content section should be empty when the skill is frontmatter-only")
}

func TestLoadSkillTool_Call_Errors(t *testing.T) {
	loader := &mockSkillLoader{
		skills: map[string]*Skill{
			"existing": {SkillMeta: SkillMeta{Name: "existing"}, Content: "content"},
		},
	}

	tool := NewLoadSkillTool(loader, &mockRepository{bucket: &mockContextBucket{}})
	ctx := context.Background()
	requestID := requeststate.GenerateRequestID(123456)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)

	t.Run("skill not found", func(t *testing.T) {
		input := `{"skill_name": "nonexistent"}`
		result, err := tool.Call(ctx, input)

		assert.Empty(t, result)
		assert.Error(t, err)

		var toolErr *ToolExecutionError
		assert.True(t, errors.As(err, &toolErr))

		// Should include available skills
		assert.Contains(t, err.Error(), "existing")
	})

	t.Run("chatID not in context", func(t *testing.T) {
		input := `{"skill_name": "existing"}`
		result, err := tool.Call(context.Background(), input)

		assert.Empty(t, result)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "chat ID not found")
	})

	t.Run("invalid JSON input", func(t *testing.T) {
		input := `{invalid json}`
		result, err := tool.Call(ctx, input)

		assert.Empty(t, result)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "parse input")
	})

	t.Run("context canceled", func(t *testing.T) {
		ctx, cancel := context.WithCancel(ctx)
		cancel()

		input := `{"skill_name": "existing"}`
		result, err := tool.Call(ctx, input)

		assert.Empty(t, result)
		assert.Error(t, err)
	})
}

func TestLoadSkillTool_KVPersistence(t *testing.T) {
	loader := &mockSkillLoader{
		skills: map[string]*Skill{
			"skill1": {SkillMeta: SkillMeta{Name: "skill1"}, Content: "content1"},
			"skill2": {SkillMeta: SkillMeta{Name: "skill2"}, Content: "content2"},
		},
	}

	bucket := &mockContextBucket{data: make(map[string][]byte)}
	repo := &mockRepository{bucket: bucket}
	tool := NewLoadSkillTool(loader, repo)

	ctx := context.Background()
	requestID := requeststate.GenerateRequestID(123456)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)

	t.Run("loads multiple skills", func(t *testing.T) {
		bucket.data = make(map[string][]byte)

		_, _ = tool.Call(ctx, `{"skill_name": "skill1"}`)
		_, _ = tool.Call(ctx, `{"skill_name": "skill2"}`)

		var loaded LoadedSkills
		require.NoError(t, json.Unmarshal(bucket.data["loaded_skills"], &loaded))
		assert.Len(t, loaded.Skills, 2)
		assert.Contains(t, loaded.Skills, "skill1")
		assert.Contains(t, loaded.Skills, "skill2")
	})

	t.Run("handles corrupted JSON", func(t *testing.T) {
		bucket.data = map[string][]byte{
			"loaded_skills": []byte(`{invalid json}`),
		}

		result, err := tool.Call(ctx, `{"skill_name": "skill1"}`)

		// Should succeed despite corrupted data
		assert.NoError(t, err)
		assert.NotEmpty(t, result)

		// Should have overwritten with valid JSON
		var loaded LoadedSkills
		require.NoError(t, json.Unmarshal(bucket.data["loaded_skills"], &loaded))
		assert.Contains(t, loaded.Skills, "skill1")
	})

	t.Run("handles nil data", func(t *testing.T) {
		bucket.data = make(map[string][]byte)
		// Don't set loaded_skills key

		result, err := tool.Call(ctx, `{"skill_name": "skill1"}`)

		assert.NoError(t, err)
		assert.NotEmpty(t, result)
	})

	t.Run("KV error is non-fatal", func(t *testing.T) {
		bucket := &mockContextBucket{
			data:   make(map[string][]byte),
			setErr: fmt.Errorf("KV error"),
		}
		repo := &mockRepository{bucket: bucket}
		tool := NewLoadSkillTool(loader, repo)

		result, err := tool.Call(ctx, `{"skill_name": "skill1"}`)

		// Should still return content despite KV error
		assert.NoError(t, err)
		assert.Contains(t, result, "content1")
	})
}

func TestIsValidSkillName(t *testing.T) {
	tests := []struct {
		name  string
		input string
		want  bool
	}{
		{"alphanumeric", "skill123", true},
		{"with hyphen", "skill-name", true},
		{"with underscore", "skill_name", true},
		{"mixed", "skill_name-123", true},
		{"empty", "", false},
		{"spaces", "skill name", false},
		{"special chars", "skill!", false},
		{"unicode", "skill\u0430", false},
		{"too long", strings.Repeat("a", 65), false},
		{"max length", strings.Repeat("a", 64), true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, isValidSkillName(tt.input))
		})
	}
}

func TestLoadSkillTool_EphemeralSkill(t *testing.T) {
	loader := &mockSkillLoader{
		skills: map[string]*Skill{
			"ephemeral-skill": {
				SkillMeta: SkillMeta{Name: "ephemeral-skill", Description: "Ephemeral", Ephemeral: true},
				Content:   "## Ephemeral Skill\n\nThis should not persist.",
			},
			"persistent-skill": {
				SkillMeta: SkillMeta{Name: "persistent-skill", Description: "Persistent", Ephemeral: false},
				Content:   "## Persistent Skill\n\nThis should persist.",
			},
		},
	}

	bucket := &mockContextBucket{data: make(map[string][]byte)}
	repo := &mockRepository{bucket: bucket}

	tool := NewLoadSkillTool(loader, repo)

	ctx := context.Background()
	requestID := requeststate.GenerateRequestID(123456)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)

	t.Run("ephemeral skill NOT persisted to KV storage", func(t *testing.T) {
		bucket.data = make(map[string][]byte)

		input := `{"skill_name": "ephemeral-skill"}`
		result, err := tool.Call(ctx, input)

		assert.NoError(t, err)
		assert.Contains(t, result, "ephemeral-skill")
		assert.Contains(t, result, "ephemeral - not persisted")
		assert.Contains(t, result, "This should not persist")

		// Verify KV storage does NOT contain the skill
		data := bucket.data["loaded_skills"]
		assert.Nil(t, data, "ephemeral skill should not be persisted to KV storage")
	})

	t.Run("non-ephemeral skill IS persisted", func(t *testing.T) {
		bucket.data = make(map[string][]byte)

		input := `{"skill_name": "persistent-skill"}`
		result, err := tool.Call(ctx, input)

		assert.NoError(t, err)
		assert.Contains(t, result, "persistent-skill")
		assert.Contains(t, result, "loaded successfully")
		assert.NotContains(t, result, "ephemeral")

		// Verify KV storage contains the skill
		data := bucket.data["loaded_skills"]
		require.NotNil(t, data)
		var loaded LoadedSkills
		require.NoError(t, json.Unmarshal(data, &loaded))
		assert.Contains(t, loaded.Skills, "persistent-skill")
	})

	t.Run("multiple loads of ephemeral skill (no already loaded message)", func(t *testing.T) {
		bucket.data = make(map[string][]byte)

		input := `{"skill_name": "ephemeral-skill"}`

		// First load
		result1, err1 := tool.Call(ctx, input)
		assert.NoError(t, err1)
		assert.Contains(t, result1, "ephemeral - not persisted")
		assert.NotContains(t, result1, "already loaded")

		// Second load - should still show ephemeral message, not "already loaded"
		result2, err2 := tool.Call(ctx, input)
		assert.NoError(t, err2)
		assert.Contains(t, result2, "ephemeral - not persisted")
		assert.NotContains(t, result2, "already loaded")

		// Verify KV storage still empty after multiple loads
		data := bucket.data["loaded_skills"]
		assert.Nil(t, data, "ephemeral skill should not be persisted after multiple loads")
	})
}

// seedLoadedSkills pre-seeds the chat's loaded_skills KV entry so the next
// load of each named skill reports already loaded.
func seedLoadedSkills(t *testing.T, bucket *mockContextBucket, skillNames ...string) {
	t.Helper()
	data, err := json.Marshal(LoadedSkills{Skills: skillNames})
	require.NoError(t, err)
	bucket.data["loaded_skills"] = data
}

// classifyStubResponse maps a load_skill response to its serve class by
// marker substring: "stub" for the pointer stub, "body" for any full-body
// serve. The stub marker is "reminder"; the body marker is "Content:" with a
// capital C (the stub only carries lowercase "the content:"). "already
// loaded" appears in BOTH classes and is NOT a valid classifier.
func classifyStubResponse(result string) string {
	switch {
	case strings.Contains(result, "reminder"):
		return "stub"
	case strings.Contains(result, "Content:"):
		return "body"
	default:
		return "other"
	}
}

func TestLoadSkillTool_StubResponse(t *testing.T) {
	loader := &mockSkillLoader{
		skills: map[string]*Skill{
			"test-skill": {
				SkillMeta: SkillMeta{Name: "test-skill", Description: "Test"},
				Content:   "---\nname: test-skill\ndescription: Test\n---\n\n## Test Skill\nThis is test content.",
			},
			"ephemeral-skill": {
				SkillMeta: SkillMeta{Name: "ephemeral-skill", Description: "Test", Ephemeral: true},
				Content:   "## Ephemeral\nEphemeral body text.",
			},
		},
	}

	ctx := context.Background()
	requestID := requeststate.GenerateRequestID(123456)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)

	t.Run("KV hit serves stub without body", func(t *testing.T) {
		bucket := &mockContextBucket{data: make(map[string][]byte)}
		tool := NewLoadSkillTool(loader, &mockRepository{bucket: bucket})
		seedLoadedSkills(t, bucket, "test-skill")

		result, err := tool.Call(ctx, `{"skill_name": "test-skill"}`)

		assert.NoError(t, err)
		assert.Contains(t, result, "already loaded")
		assert.NotContains(t, result, "Content:")
		assert.NotContains(t, result, "description:")
		assert.NotContains(t, result, "This is test content")
	})

	t.Run("KV cleared by compaction serves full body", func(t *testing.T) {
		bucket := &mockContextBucket{data: make(map[string][]byte)}
		tool := NewLoadSkillTool(loader, &mockRepository{bucket: bucket})
		seedLoadedSkills(t, bucket, "test-skill")

		stub, err := tool.Call(ctx, `{"skill_name": "test-skill"}`)
		require.NoError(t, err)
		assert.Equal(t, "stub", classifyStubResponse(stub))

		// Compaction clears loaded_skills: the next load takes the first-load
		// path and serves the full stripped body again.
		bucket.data = make(map[string][]byte)

		result, err := tool.Call(ctx, `{"skill_name": "test-skill"}`)
		require.NoError(t, err)
		assert.Contains(t, result, "loaded successfully")
		assert.Contains(t, result, "This is test content")
		assert.NotContains(t, result, "description: Test")
	})

	t.Run("ephemeral path writes no KV and never stubs", func(t *testing.T) {
		bucket := &mockContextBucket{data: make(map[string][]byte)}
		tool := NewLoadSkillTool(loader, &mockRepository{bucket: bucket})

		for range 2 {
			result, err := tool.Call(ctx, `{"skill_name": "ephemeral-skill"}`)
			assert.NoError(t, err)
			assert.Contains(t, result, "ephemeral - not persisted")
			assert.NotContains(t, result, "already loaded")
		}

		assert.Nil(t, bucket.data["loaded_skills"], "ephemeral loads must not write loaded_skills")
	})
}

func TestLoadSkillTool_SelfHeal(t *testing.T) {
	loader := &mockSkillLoader{
		skills: map[string]*Skill{
			"test-skill": {
				SkillMeta: SkillMeta{Name: "test-skill", Description: "Test"},
				Content:   "## Test Skill\nThis is test content.",
			},
		},
	}

	ctx := context.Background()
	requestID := requeststate.GenerateRequestID(123456)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)

	input := `{"skill_name": "test-skill"}`

	t.Run("stub body stub alternation on pre-seeded KV", func(t *testing.T) {
		bucket := &mockContextBucket{data: make(map[string][]byte)}
		tool := NewLoadSkillTool(loader, &mockRepository{bucket: bucket})
		seedLoadedSkills(t, bucket, "test-skill")

		classes := make([]string, 4)
		for i := range classes {
			result, err := tool.Call(ctx, input)
			require.NoError(t, err)
			classes[i] = classifyStubResponse(result)
		}

		assert.Equal(t, []string{"stub", "body", "stub", "body"}, classes)
	})

	t.Run("fresh instance over same KV recovers like a restart", func(t *testing.T) {
		bucket := &mockContextBucket{data: make(map[string][]byte)}
		repo := &mockRepository{bucket: bucket}
		seedLoadedSkills(t, bucket, "test-skill")

		toolA := NewLoadSkillTool(loader, repo)
		stub, err := toolA.Call(ctx, input)
		require.NoError(t, err)
		assert.Equal(t, "stub", classifyStubResponse(stub))

		// New tool over the same KV: the in-process mark is gone, so the
		// first call stubs again (the false stub a restart produces), and
		// the second self-heals with the full body.
		toolB := NewLoadSkillTool(loader, repo)
		stubAgain, err := toolB.Call(ctx, input)
		require.NoError(t, err)
		assert.Equal(t, "stub", classifyStubResponse(stubAgain))

		body, err := toolB.Call(ctx, input)
		require.NoError(t, err)
		assert.Equal(t, "body", classifyStubResponse(body))
		assert.Contains(t, body, "was already loaded. Content:")
		assert.Contains(t, body, "This is test content")
	})
}

func TestLoadSkillTool_ConcurrentBurst(t *testing.T) {
	loader := &mockSkillLoader{
		skills: map[string]*Skill{
			"test-skill": {
				SkillMeta: SkillMeta{Name: "test-skill", Description: "Test"},
				Content:   "## Test Skill\nThis is test content.",
			},
		},
	}
	bucket := &mockContextBucket{data: make(map[string][]byte)}
	tool := NewLoadSkillTool(loader, &mockRepository{bucket: bucket})
	seedLoadedSkills(t, bucket, "test-skill")

	ctx := context.Background()
	requestID := requeststate.GenerateRequestID(123456)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)

	input := `{"skill_name": "test-skill"}`

	const callers = 2
	results := make([]string, callers)
	errs := make([]error, callers)
	var wg sync.WaitGroup
	for i := range callers {
		wg.Go(func() {
			results[i], errs[i] = tool.Call(ctx, input)
		})
	}
	wg.Wait()

	// Atomic check-and-mark: exactly one stub and one body, in any order.
	// "No two consecutive stubs" is not asserted here - that holds for
	// serialized per-chat sequences only and is covered by the alternation
	// subtest.
	var stubs, bodies int
	for i := range callers {
		assert.NoError(t, errs[i])
		switch classifyStubResponse(results[i]) {
		case "stub":
			stubs++
		case "body":
			bodies++
		}
	}
	assert.Equal(t, 1, stubs, "exactly one stub response, results: %v", results)
	assert.Equal(t, 1, bodies, "exactly one body response, results: %v", results)
}

func TestLoadSkillTool_StubLifecycle(t *testing.T) {
	loader := &mockSkillLoader{
		skills: map[string]*Skill{
			"test-skill": {
				SkillMeta: SkillMeta{Name: "test-skill", Description: "Test"},
				Content:   "## Test Skill\nThis is test content.",
			},
		},
	}

	ctx := context.Background()
	requestID := requeststate.GenerateRequestID(123456)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)

	input := `{"skill_name": "test-skill"}`

	t.Run("B4 repeat lifecycle: KV present means stub exactly", func(t *testing.T) {
		bucket := &mockContextBucket{data: make(map[string][]byte)}
		tool := NewLoadSkillTool(loader, &mockRepository{bucket: bucket})
		seedLoadedSkills(t, bucket, "test-skill")

		// Scripted call sequence and its expected serve classes: the first
		// repeat serves the stub (full body NOT re-sent), the second
		// self-heals.
		script := []string{input, input}
		want := []string{"stub", "body"}
		got := make([]string, len(script))
		for i, in := range script {
			result, err := tool.Call(ctx, in)
			require.NoError(t, err)
			got[i] = classifyStubResponse(result)
		}
		assert.Equal(t, want, got)
	})

	t.Run("B5 post-compaction: full body once, immediate second call stubs", func(t *testing.T) {
		bucket := &mockContextBucket{data: make(map[string][]byte)}
		tool := NewLoadSkillTool(loader, &mockRepository{bucket: bucket})
		seedLoadedSkills(t, bucket, "test-skill")

		stub, err := tool.Call(ctx, input)
		require.NoError(t, err)
		assert.Equal(t, "stub", classifyStubResponse(stub))

		// Compaction clears loaded_skills between the stub and its self-heal.
		bucket.data = make(map[string][]byte)

		body, err := tool.Call(ctx, input)
		require.NoError(t, err)
		assert.Equal(t, "body", classifyStubResponse(body))
		assert.Contains(t, body, "loaded successfully")

		// The immediate repeat stubs: the first-load serve cleared the
		// outstanding mark and re-wrote the KV entry.
		again, err := tool.Call(ctx, input)
		require.NoError(t, err)
		assert.Equal(t, "stub", classifyStubResponse(again))
	})
}

// tupleValue returns the current counter value for one exact label tuple.
// Calling WithLabelValues lazily creates the series at 0, which keeps the
// before/after delta pattern valid.
func tupleValue(chatID, result string) float64 {
	return testutil.ToFloat64(metrics.ToolCallsTotal.WithLabelValues(chatID, "load_skill", result))
}

// sumLoadSkillCalls sums every tool_calls_total sample whose tool label is
// load_skill, across all chat_id and result values.
func sumLoadSkillCalls(t *testing.T) float64 {
	t.Helper()
	mfs, err := prometheus.DefaultGatherer.Gather()
	require.NoError(t, err)
	var sum float64
	for _, mf := range mfs {
		if mf.GetName() != "tool_calls_total" {
			continue
		}
		for _, m := range mf.GetMetric() {
			for _, lp := range m.GetLabel() {
				if lp.GetName() == "tool" && lp.GetValue() == "load_skill" {
					sum += m.GetCounter().GetValue()
				}
			}
		}
	}
	return sum
}

// TestLoadSkillTool_MetricIncrements drives every exit of the instrumented
// Call and asserts each invocation increments metrics.ToolCallsTotal exactly
// once with the exact expected label tuple. Every subtest uses before/after
// deltas because all subtests share chat_id 123456 in the global default
// registry; the whole-vector sum guards against double counting.
func TestLoadSkillTool_MetricIncrements(t *testing.T) {
	loader := &mockSkillLoader{
		skills: map[string]*Skill{
			"test-skill":      {SkillMeta: SkillMeta{Name: "test-skill", Description: "Test"}, Content: "content"},
			"ephemeral-skill": {SkillMeta: SkillMeta{Name: "ephemeral-skill", Description: "Ephemeral", Ephemeral: true}, Content: "content"},
		},
	}
	bucket := &mockContextBucket{data: make(map[string][]byte)}
	tool := NewLoadSkillTool(loader, &mockRepository{bucket: bucket})

	ctx := context.Background()
	requestID := requeststate.GenerateRequestID(123456)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)

	t.Run("fresh load", func(t *testing.T) {
		bucket.data = make(map[string][]byte)
		beforeTuple := tupleValue("123456", "loaded")
		beforeAll := sumLoadSkillCalls(t)

		_, err := tool.Call(ctx, `{"skill_name": "test-skill"}`)

		require.NoError(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "loaded"))
		assert.Equal(t, beforeAll+1, sumLoadSkillCalls(t), "exactly one increment per invocation")
	})

	t.Run("second call on already loaded skill", func(t *testing.T) {
		bucket.data = make(map[string][]byte)

		beforeTuple := tupleValue("123456", "loaded")
		beforeAll := sumLoadSkillCalls(t)
		_, err := tool.Call(ctx, `{"skill_name": "test-skill"}`)
		require.NoError(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "loaded"))
		assert.Equal(t, beforeAll+1, sumLoadSkillCalls(t), "exactly one increment per invocation")

		beforeTuple = tupleValue("123456", "already_loaded")
		beforeAll = sumLoadSkillCalls(t)
		_, err = tool.Call(ctx, `{"skill_name": "test-skill"}`)
		require.NoError(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "already_loaded"))
		assert.Equal(t, beforeAll+1, sumLoadSkillCalls(t), "exactly one increment per invocation")
	})

	t.Run("ephemeral skill", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "ephemeral")
		beforeAll := sumLoadSkillCalls(t)

		_, err := tool.Call(ctx, `{"skill_name": "ephemeral-skill"}`)

		require.NoError(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "ephemeral"))
		assert.Equal(t, beforeAll+1, sumLoadSkillCalls(t), "exactly one increment per invocation")
	})

	t.Run("skill not found", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "error")
		beforeAll := sumLoadSkillCalls(t)

		_, err := tool.Call(ctx, `{"skill_name": "nonexistent"}`)

		require.Error(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "error"))
		assert.Equal(t, beforeAll+1, sumLoadSkillCalls(t), "exactly one increment per invocation")
	})

	t.Run("invalid JSON attributes to the real chat", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "error")
		beforeAll := sumLoadSkillCalls(t)

		_, err := tool.Call(ctx, `{invalid json}`)

		require.Error(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "error"))
		assert.Equal(t, beforeAll+1, sumLoadSkillCalls(t), "exactly one increment per invocation")
	})

	t.Run("validation failure", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "error")
		beforeAll := sumLoadSkillCalls(t)

		_, err := tool.Call(ctx, `{}`)

		require.Error(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "error"))
		assert.Equal(t, beforeAll+1, sumLoadSkillCalls(t), "exactly one increment per invocation")
	})

	t.Run("context canceled", func(t *testing.T) {
		canceledCtx, cancel := context.WithCancel(ctx)
		cancel()
		beforeTuple := tupleValue("123456", "error")
		beforeAll := sumLoadSkillCalls(t)

		_, err := tool.Call(canceledCtx, `{"skill_name": "test-skill"}`)

		require.Error(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "error"))
		assert.Equal(t, beforeAll+1, sumLoadSkillCalls(t), "exactly one increment per invocation")
	})

	t.Run("bare context labels unknown", func(t *testing.T) {
		beforeTuple := tupleValue("unknown", "error")
		beforeAll := sumLoadSkillCalls(t)

		_, err := tool.Call(context.Background(), `{"skill_name": "test-skill"}`)

		require.Error(t, err)
		assert.Contains(t, err.Error(), "chat ID not found")
		assert.Equal(t, beforeTuple+1, tupleValue("unknown", "error"))
		assert.Equal(t, beforeAll+1, sumLoadSkillCalls(t), "exactly one increment per invocation")
	})

	t.Run("persist failure still counts loaded", func(t *testing.T) {
		failBucket := &mockContextBucket{
			data:   make(map[string][]byte),
			setErr: errors.New("kv write failed"),
		}
		failTool := NewLoadSkillTool(loader, &mockRepository{bucket: failBucket})
		beforeTuple := tupleValue("123456", "loaded")
		beforeAll := sumLoadSkillCalls(t)

		_, err := failTool.Call(ctx, `{"skill_name": "test-skill"}`)

		require.NoError(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "loaded"))
		assert.Equal(t, beforeAll+1, sumLoadSkillCalls(t), "exactly one increment per invocation")
	})
}

// Strict structured-output mode also demands additionalProperties:false,
// which this schema does not declare. With Strict set, a provider that
// enforces the mode rejects the tool definition on every request, even when
// the tool is never called.
func TestLoadSkillTool_OpenAISchema_NotStrict(t *testing.T) {
	tool := NewLoadSkillTool(nil, nil)
	schema := tool.GetOpenAISchema()

	require.NotNil(t, schema.Function)
	assert.False(t, schema.Function.Strict)
}
