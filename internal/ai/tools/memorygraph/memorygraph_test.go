package memorygraph

import (
	"context"
	"testing"

	"github.com/hornwind/tg-harness/tests"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestMemoryGraphInterface validates the MemoryGraph interface contract
func TestMemoryGraphInterface(t *testing.T) {
	// Verify that the MemoryGraph interface has the expected methods
	var _ MemoryGraph = (*MockMemoryGraph)(nil)
}

// TestErrorTypes validates that all defined error types are properly created
func TestErrorTypes(t *testing.T) {
	// Test ErrEntityNotFound
	assert.Error(t, ErrEntityNotFound)
	assert.Equal(t, "entity not found", ErrEntityNotFound.Error())

	// Test ErrInvalidQuery
	assert.Error(t, ErrInvalidQuery)
	assert.Equal(t, "invalid query", ErrInvalidQuery.Error())

	// Test ErrStorageFailed
	assert.Error(t, ErrStorageFailed)
	assert.Equal(t, "storage operation failed", ErrStorageFailed.Error())
}

// TestMemoryGraphMethodSignatures validates that interface methods have correct signatures
func TestMemoryGraphMethodSignatures(t *testing.T) {
	config := tests.GetUnitTestConfig()
	helper := tests.NewTestHelper(t, config)
	ctx := helper.CreateTestContext()

	mock := &MockMemoryGraph{}

	// Test SearchEntities method signature
	_, err := mock.SearchEntities(ctx, "test query")
	assert.NoError(t, err)

	// Test ListEntities method signature
	_, err = mock.ListEntities(ctx, "")
	assert.NoError(t, err)
	_, err = mock.ListEntities(ctx, "person")
	assert.NoError(t, err)

	// Test GetEntity method signature
	entity, err := mock.GetEntity(ctx, "test-id-123", false)
	assert.NoError(t, err)
	assert.NotNil(t, entity)

	entity, err = mock.GetEntity(ctx, "Test Entity Name", true)
	assert.NoError(t, err)
	assert.NotNil(t, entity)

	// Test AddObservations method signature
	observations := []string{"observation 1", "observation 2"}
	err = mock.AddObservations(ctx, "test entity", observations)
	assert.NoError(t, err)

	// Test FindRelatedEntities method signature
	_, err = mock.FindRelatedEntities(ctx, "test entity", "test_relation")
	assert.NoError(t, err)

	// Test CreateKnowledge method signature
	entities := []Entity{
		{ID: "test-1", Name: "Test Entity", EntityType: "test"},
	}
	relations := []Relation{
		{ID: "rel-1", FromEntityID: "test-1", ToEntityID: "test-2", RelationType: "test_relation"},
	}
	err = mock.CreateKnowledge(ctx, entities, relations)
	assert.NoError(t, err)
}

// TestMemoryGraphParameterValidation tests parameter validation for interface methods
func TestMemoryGraphParameterValidation(t *testing.T) {
	config := tests.GetUnitTestConfig()
	helper := tests.NewTestHelper(t, config)
	ctx := helper.CreateTestContext()

	mock := &MockMemoryGraph{}

	t.Run("SearchEntities with invalid parameters", func(t *testing.T) {
		// Test with empty query
		_, err := mock.SearchEntities(ctx, "")
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "invalid query")

		// Test with cancelled context
		cancelledCtx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err = mock.SearchEntities(cancelledCtx, "test query")
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "context canceled")
	})

	t.Run("AddObservations with invalid parameters", func(t *testing.T) {
		// Test with empty entity name
		err := mock.AddObservations(ctx, "", []string{"observation"})
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "invalid query")

		// Test with nil observations
		err = mock.AddObservations(ctx, "test entity", nil)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "invalid query")

		// Test with cancelled context
		cancelledCtx, cancel := context.WithCancel(context.Background())
		cancel()
		err = mock.AddObservations(cancelledCtx, "test entity", []string{"observation"})
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "context canceled")
	})

	t.Run("FindRelatedEntities with invalid parameters", func(t *testing.T) {
		// Test with empty entity name
		_, err := mock.FindRelatedEntities(ctx, "", "test_relation")
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "invalid query")

		// Test with empty relation type
		_, err = mock.FindRelatedEntities(ctx, "test entity", "")
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "invalid query")

		// Test with cancelled context
		cancelledCtx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err = mock.FindRelatedEntities(cancelledCtx, "test entity", "test_relation")
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "context canceled")
	})

	t.Run("CreateKnowledge with invalid parameters", func(t *testing.T) {
		// Test with nil entities
		err := mock.CreateKnowledge(ctx, nil, []Relation{})
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "storage operation failed")

		// Test with nil relations
		err = mock.CreateKnowledge(ctx, []Entity{}, nil)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "storage operation failed")

		// Test with cancelled context
		cancelledCtx, cancel := context.WithCancel(context.Background())
		cancel()
		err = mock.CreateKnowledge(cancelledCtx, []Entity{}, []Relation{})
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "context canceled")
	})
}

// TestMemoryGraphContextCancellation tests context cancellation behavior
func TestMemoryGraphContextCancellation(t *testing.T) {
	mock := &MockMemoryGraph{}

	// Create a cancelled context
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	// Test SearchEntities with cancelled context
	_, err := mock.SearchEntities(ctx, "test query")
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "context canceled")

	// Test AddObservations with cancelled context
	err = mock.AddObservations(ctx, "test entity", []string{"observation"})
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "context canceled")

	// Test FindRelatedEntities with cancelled context
	_, err = mock.FindRelatedEntities(ctx, "test entity", "test_relation")
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "context canceled")

	// Test CreateKnowledge with cancelled context
	entities := []Entity{{ID: "test-1", Name: "Test", EntityType: "test"}}
	relations := []Relation{{ID: "rel-1", FromEntityID: "test-1", ToEntityID: "test-2", RelationType: "test"}}
	err = mock.CreateKnowledge(ctx, entities, relations)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "context canceled")
}

// TestMemoryGraphSuccessfulOperations tests successful operation scenarios
func TestMemoryGraphSuccessfulOperations(t *testing.T) {
	config := tests.GetUnitTestConfig()
	helper := tests.NewTestHelper(t, config)
	ctx := helper.CreateTestContext()

	mock := &MockMemoryGraph{}

	t.Run("SearchEntities success", func(t *testing.T) {
		entities, err := mock.SearchEntities(ctx, "machine learning")
		require.NoError(t, err)
		assert.NotNil(t, entities)
		assert.GreaterOrEqual(t, len(entities), 0)
	})

	t.Run("ListEntities success", func(t *testing.T) {
		// Test listing all entities
		entities, err := mock.ListEntities(ctx, "")
		require.NoError(t, err)
		assert.NotNil(t, entities)
		assert.GreaterOrEqual(t, len(entities), 0)

		// Test listing entities by type
		persons, err := mock.ListEntities(ctx, "person")
		require.NoError(t, err)
		assert.NotNil(t, persons)
		assert.GreaterOrEqual(t, len(persons), 0)
	})

	t.Run("GetEntity success", func(t *testing.T) {
		// Test getting entity by ID
		entity, err := mock.GetEntity(ctx, "test-id-123", false)
		require.NoError(t, err)
		assert.NotNil(t, entity)
		assert.Equal(t, "test-id-123", entity.ID)

		// Test getting entity by name
		entity, err = mock.GetEntity(ctx, "Test Entity Name", true)
		require.NoError(t, err)
		assert.NotNil(t, entity)
		assert.Equal(t, "Test Entity Name", entity.Name)
	})

	t.Run("AddObservations success", func(t *testing.T) {
		observations := []string{"joined the chat", "asked about AI"}
		err := mock.AddObservations(ctx, "Test User", observations)
		require.NoError(t, err)
	})

	t.Run("FindRelatedEntities success", func(t *testing.T) {
		entities, err := mock.FindRelatedEntities(ctx, "Test User", "works_with")
		require.NoError(t, err)
		assert.NotNil(t, entities)
		assert.GreaterOrEqual(t, len(entities), 0)
	})

	t.Run("CreateKnowledge success", func(t *testing.T) {
		entities := []Entity{
			{ID: "user-1", Name: "John Doe", EntityType: "person"},
			{ID: "team-1", Name: "AI Team", EntityType: "team"},
		}
		relations := []Relation{
			{ID: "rel-1", FromEntityID: "user-1", ToEntityID: "team-1", RelationType: "member_of"},
		}

		err := mock.CreateKnowledge(ctx, entities, relations)
		require.NoError(t, err)
	})
}

// TestMemoryGraphErrorConditions tests error condition scenarios
func TestMemoryGraphErrorConditions(t *testing.T) {
	config := tests.GetUnitTestConfig()
	helper := tests.NewTestHelper(t, config)
	ctx := helper.CreateTestContext()

	mock := &MockMemoryGraph{ForceErrors: true}

	t.Run("SearchEntities error conditions", func(t *testing.T) {
		// Test entity not found error
		_, err := mock.SearchEntities(ctx, "nonexistent entity")
		assert.Error(t, err)
		assert.Equal(t, ErrEntityNotFound, err)

		// Test invalid query error
		_, err = mock.SearchEntities(ctx, "")
		assert.Error(t, err)
		assert.Equal(t, ErrInvalidQuery, err)
	})

	t.Run("AddObservations error conditions", func(t *testing.T) {
		err := mock.AddObservations(ctx, "nonexistent entity", []string{"test observation"})
		assert.Error(t, err)
		assert.Equal(t, ErrEntityNotFound, err)
	})

	t.Run("FindRelatedEntities error conditions", func(t *testing.T) {
		_, err := mock.FindRelatedEntities(ctx, "nonexistent entity", "test_relation")
		assert.Error(t, err)
		assert.Equal(t, ErrEntityNotFound, err)
	})

	t.Run("CreateKnowledge error conditions", func(t *testing.T) {
		entities := []Entity{{ID: "invalid", Name: "", EntityType: "test"}}
		relations := []Relation{{ID: "rel-1", FromEntityID: "invalid", ToEntityID: "invalid", RelationType: "test"}}

		err := mock.CreateKnowledge(ctx, entities, relations)
		assert.Error(t, err)
		assert.Equal(t, ErrStorageFailed, err)
	})
}

// MockMemoryGraph provides a mock implementation of the MemoryGraph interface for testing
type MockMemoryGraph struct {
	ForceErrors bool
	Entities    []Entity
	Relations   []Relation
}

// SearchEntities mock implementation
func (m *MockMemoryGraph) SearchEntities(ctx context.Context, query string) ([]Entity, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	if query == "" {
		return nil, ErrInvalidQuery
	}

	if m.ForceErrors {
		if query == "nonexistent entity" {
			return nil, ErrEntityNotFound
		}
	}

	// Return mock entities for testing
	return []Entity{
		{ID: "entity-1", Name: "Mock Entity 1", EntityType: "test", Observations: []string{query}},
		{ID: "entity-2", Name: "Mock Entity 2", EntityType: "test", Observations: []string{query}},
	}, nil
}

// ListEntities mock implementation
func (m *MockMemoryGraph) ListEntities(ctx context.Context, entityType string) ([]Entity, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	if m.ForceErrors {
		return nil, ErrStorageFailed
	}

	// Create mock entities
	mockEntities := []Entity{
		{ID: "person-1", Name: "John Doe", EntityType: "person", Observations: []string{"test observation"}},
		{ID: "person-2", Name: "Jane Smith", EntityType: "person", Observations: []string{"test observation"}},
		{ID: "org-1", Name: "AI Research Lab", EntityType: "organization", Observations: []string{"test observation"}},
		{ID: "project-1", Name: "Chat Bot Project", EntityType: "project", Observations: []string{"test observation"}},
	}

	// Filter by entity type if specified
	if entityType != "" {
		var filtered []Entity
		for _, entity := range mockEntities {
			if entity.EntityType == entityType {
				filtered = append(filtered, entity)
			}
		}
		return filtered, nil
	}

	return mockEntities, nil
}

// GetEntity mock implementation
func (m *MockMemoryGraph) GetEntity(ctx context.Context, identifier string, byName bool) (*Entity, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	if identifier == "" {
		return nil, ErrInvalidQuery
	}

	if m.ForceErrors {
		return nil, ErrEntityNotFound
	}

	// Create mock entities for lookup
	mockEntities := []Entity{
		{ID: "test-id-123", Name: "Test Entity Name", EntityType: "test", Observations: []string{"test observation"}},
		{ID: "user-456", Name: "John Doe", EntityType: "person", Observations: []string{"test observation"}},
	}

	if byName {
		// Search by name
		for _, entity := range mockEntities {
			if entity.Name == identifier {
				return &entity, nil
			}
		}
	} else {
		// Search by ID
		for _, entity := range mockEntities {
			if entity.ID == identifier {
				return &entity, nil
			}
		}
	}

	return nil, ErrEntityNotFound
}

// AddObservations mock implementation
func (m *MockMemoryGraph) AddObservations(ctx context.Context, entityName string, observations []string) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	if entityName == "" {
		return ErrInvalidQuery
	}

	if observations == nil {
		return ErrInvalidQuery
	}

	if m.ForceErrors {
		return ErrEntityNotFound
	}

	// Mock successful addition
	return nil
}

// FindRelatedEntities mock implementation
func (m *MockMemoryGraph) FindRelatedEntities(ctx context.Context, entityName string, relationType string) ([]Entity, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	if entityName == "" {
		return nil, ErrInvalidQuery
	}

	if relationType == "" {
		return nil, ErrInvalidQuery
	}

	if m.ForceErrors {
		return nil, ErrEntityNotFound
	}

	// Return mock related entities
	return []Entity{
		{ID: "related-1", Name: "Related Entity 1", EntityType: "test", Observations: []string{relationType}},
	}, nil
}

// CreateKnowledge mock implementation
func (m *MockMemoryGraph) CreateKnowledge(ctx context.Context, entities []Entity, relations []Relation) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	if entities == nil {
		return ErrStorageFailed
	}

	if relations == nil {
		return ErrStorageFailed
	}

	if m.ForceErrors {
		return ErrStorageFailed
	}

	// Mock successful creation
	return nil
}
