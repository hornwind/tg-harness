package memorygraph

import (
	"context"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestSimpleMockMemoryGraph_BasicFunctionality tests basic CRUD operations
func TestSimpleMockMemoryGraph_BasicFunctionality(t *testing.T) {
	mock := NewMockMemoryGraph()
	ctx := context.Background()

	// Test CreateKnowledge with entities and relations
	entities := []Entity{
		{ID: "user-1", Name: "Alice", EntityType: "person"},
		{ID: "team-1", Name: "Engineering Team", EntityType: "team"},
	}

	relations := []Relation{
		{ID: "rel-1", FromEntityID: "user-1", ToEntityID: "team-1", RelationType: "member_of"},
	}

	err := mock.CreateKnowledge(ctx, entities, relations)
	require.NoError(t, err)

	// Test GetEntity by ID
	entity, err := mock.GetEntity(ctx, "user-1", false)
	require.NoError(t, err)
	assert.Equal(t, "Alice", entity.Name)
	assert.Equal(t, "person", entity.EntityType)

	// Test GetEntity by name
	entity, err = mock.GetEntity(ctx, "Alice", true)
	require.NoError(t, err)
	assert.Equal(t, "user-1", entity.ID)

	// Test ListEntities
	allEntities, err := mock.ListEntities(ctx, "")
	require.NoError(t, err)
	assert.Len(t, allEntities, 2)

	personEntities, err := mock.ListEntities(ctx, "person")
	require.NoError(t, err)
	assert.Len(t, personEntities, 1)
	assert.Equal(t, "Alice", personEntities[0].Name)

	// Test AddObservations
	err = mock.AddObservations(ctx, "Alice", []string{"joined the team", "wrote some code"})
	require.NoError(t, err)

	// Verify observations were added
	entity, err = mock.GetEntity(ctx, "Alice", true)
	require.NoError(t, err)
	assert.Len(t, entity.Observations, 2)

	// Test FindRelatedEntities
	related, err := mock.FindRelatedEntities(ctx, "Alice", "member_of")
	require.NoError(t, err)
	assert.Len(t, related, 1)
	assert.Equal(t, "Engineering Team", related[0].Name)

	// Test SearchEntities
	results, err := mock.SearchEntities(ctx, "Alice")
	require.NoError(t, err)
	assert.Len(t, results, 1)

	results, err = mock.SearchEntities(ctx, "Engineering")
	require.NoError(t, err)
	assert.Len(t, results, 1)

	results, err = mock.SearchEntities(ctx, "joined")
	require.NoError(t, err)
	assert.Len(t, results, 1)
}

// TestSimpleMockMemoryGraph_ThreadSafety tests concurrent operations for thread safety
func TestSimpleMockMemoryGraph_ThreadSafety(t *testing.T) {
	mock := NewMockMemoryGraph()
	ctx := context.Background()

	// Create initial entities
	entities := make([]Entity, 100)
	for i := 0; i < 100; i++ {
		entities[i] = Entity{
			ID:         "entity-" + string(rune(i)),
			Name:       "Entity " + string(rune(i)),
			EntityType: "test",
		}
	}

	err := mock.CreateKnowledge(ctx, entities, []Relation{})
	require.NoError(t, err)

	var wg sync.WaitGroup
	numGoroutines := 50
	operationsPerGoroutine := 20

	// Concurrent read operations
	for i := 0; i < numGoroutines; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for j := 0; j < operationsPerGoroutine; j++ {
				// Mix of different read operations
				if j%4 == 0 {
					_, _ = mock.GetEntity(ctx, entities[id%len(entities)].ID, false)
				} else if j%4 == 1 {
					_, _ = mock.GetEntity(ctx, entities[id%len(entities)].Name, true)
				} else if j%4 == 2 {
					_, _ = mock.ListEntities(ctx, "")
				} else {
					_, _ = mock.SearchEntities(ctx, "Entity")
				}
			}
		}(i)
	}

	// Concurrent write operations
	for i := 0; i < numGoroutines/2; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for j := 0; j < operationsPerGoroutine; j++ {
				observations := []string{"observation " + string(rune(j))}
				_ = mock.AddObservations(ctx, entities[id%len(entities)].Name, observations)
			}
		}(i)
	}

	// Wait for all operations to complete
	wg.Wait()

	// Verify final state
	finalEntities, err := mock.ListEntities(ctx, "")
	require.NoError(t, err)
	assert.Len(t, finalEntities, 100)
}

// TestSimpleMockMemoryGraph_ErrorConditions tests error handling
func TestSimpleMockMemoryGraph_ErrorConditions(t *testing.T) {
	mock := NewMockMemoryGraph()
	ctx := context.Background()

	// Test empty entity name
	err := mock.AddObservations(ctx, "", []string{"test"})
	assert.Error(t, err)
	assert.Equal(t, ErrInvalidQuery, err)

	// Test nil observations
	err = mock.AddObservations(ctx, "Alice", nil)
	assert.Error(t, err)
	assert.Equal(t, ErrInvalidQuery, err)

	// Test empty observations
	err = mock.AddObservations(ctx, "Alice", []string{})
	assert.Error(t, err)
	assert.Equal(t, ErrInvalidQuery, err)

	// Test empty identifier
	_, err = mock.GetEntity(ctx, "", false)
	assert.Error(t, err)
	assert.Equal(t, ErrInvalidQuery, err)

	// Test entity not found
	_, err = mock.GetEntity(ctx, "nonexistent", false)
	assert.Error(t, err)
	assert.Equal(t, ErrEntityNotFound, err)

	// Test empty search query
	_, err = mock.SearchEntities(ctx, "")
	assert.Error(t, err)
	assert.Equal(t, ErrInvalidQuery, err)

	// Test empty relation type
	_, err = mock.FindRelatedEntities(ctx, "Alice", "")
	assert.Error(t, err)
	assert.Equal(t, ErrInvalidQuery, err)

	// Test nil entities/relations in CreateKnowledge
	err = mock.CreateKnowledge(ctx, nil, []Relation{})
	assert.Error(t, err)
	assert.Equal(t, ErrStorageFailed, err)

	err = mock.CreateKnowledge(ctx, []Entity{}, nil)
	assert.Error(t, err)
	assert.Equal(t, ErrStorageFailed, err)
}

// TestSimpleMockMemoryGraph_ContextCancellation tests context cancellation
func TestSimpleMockMemoryGraph_ContextCancellation(t *testing.T) {
	mock := NewMockMemoryGraph()

	// Create cancelled context
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	// Test operations with cancelled context
	_, err := mock.GetEntity(ctx, "test", false)
	assert.Error(t, err)
	assert.Equal(t, context.Canceled, err)

	_, err = mock.ListEntities(ctx, "")
	assert.Error(t, err)
	assert.Equal(t, context.Canceled, err)

	_, err = mock.SearchEntities(ctx, "test")
	assert.Error(t, err)
	assert.Equal(t, context.Canceled, err)

	err = mock.AddObservations(ctx, "test", []string{"obs"})
	assert.Error(t, err)
	assert.Equal(t, context.Canceled, err)

	_, err = mock.FindRelatedEntities(ctx, "test", "relation")
	assert.Error(t, err)
	assert.Equal(t, context.Canceled, err)

	err = mock.CreateKnowledge(ctx, []Entity{}, []Relation{})
	assert.Error(t, err)
	assert.Equal(t, context.Canceled, err)
}
