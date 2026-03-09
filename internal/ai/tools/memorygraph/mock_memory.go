package memorygraph

import (
	"context"
	"strings"
	"sync"
)

// SimpleMockMemoryGraph provides a simple thread-safe mock implementation of MemoryGraph
// for manual testing purposes. Uses basic in-memory storage with sync.RWMutex.
type SimpleMockMemoryGraph struct {
	mu           sync.RWMutex
	entities     map[string]Entity     // key: entity ID
	relations    map[string]Relation   // key: relation ID
	observations map[string][]string   // key: entity ID -> observations
	nameToID     map[string]string     // key: entity name -> entity ID (for lookup)
}

// NewMockMemoryGraph creates a new mock memory graph instance
func NewMockMemoryGraph() *SimpleMockMemoryGraph {
	return &SimpleMockMemoryGraph{
		entities:     make(map[string]Entity),
		relations:    make(map[string]Relation),
		observations: make(map[string][]string),
		nameToID:     make(map[string]string),
	}
}

// SearchEntities finds entities that match a simple string query
// Performs basic case-insensitive matching on entity names and observations
func (m *SimpleMockMemoryGraph) SearchEntities(ctx context.Context, query string) ([]Entity, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	m.mu.RLock()
	defer m.mu.RUnlock()

	if query == "" {
		return nil, ErrInvalidQuery
	}

	query = strings.ToLower(query)
	var results []Entity

	// Search through entities for matching names or observations
	for _, entity := range m.entities {
		// Check if query matches entity name (case-insensitive)
		if strings.Contains(strings.ToLower(entity.Name), query) {
			results = append(results, entity)
			continue
		}

		// Check if query matches any observation
		for _, obs := range entity.Observations {
			if strings.Contains(strings.ToLower(obs), query) {
				results = append(results, entity)
				break
			}
		}
	}

	return results, nil
}

// ListEntities retrieves all entities, optionally filtered by type
func (m *SimpleMockMemoryGraph) ListEntities(ctx context.Context, entityType string) ([]Entity, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	m.mu.RLock()
	defer m.mu.RUnlock()

	if entityType == "" {
		// Return all entities
		var allEntities []Entity
		for _, entity := range m.entities {
			allEntities = append(allEntities, entity)
		}
		return allEntities, nil
	}

	// Filter by entity type
	var filteredEntities []Entity
	for _, entity := range m.entities {
		if entity.EntityType == entityType {
			filteredEntities = append(filteredEntities, entity)
		}
	}

	return filteredEntities, nil
}

// GetEntity retrieves a specific entity by ID or name
func (m *SimpleMockMemoryGraph) GetEntity(ctx context.Context, identifier string, byName bool) (*Entity, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	m.mu.RLock()
	defer m.mu.RUnlock()

	if identifier == "" {
		return nil, ErrInvalidQuery
	}

	if byName {
		// Search by name using nameToID mapping
		entityID, exists := m.nameToID[identifier]
		if !exists {
			return nil, ErrEntityNotFound
		}

		entity, exists := m.entities[entityID]
		if !exists {
			return nil, ErrEntityNotFound
		}

		// Create copy with observations
		entityCopy := entity
		if observations, obsExists := m.observations[entityID]; obsExists {
			entityCopy.Observations = make([]string, len(observations))
			copy(entityCopy.Observations, observations)
		}

		return &entityCopy, nil
	} else {
		// Search by ID
		entity, exists := m.entities[identifier]
		if !exists {
			return nil, ErrEntityNotFound
		}

		// Create copy with observations
		entityCopy := entity
		if observations, obsExists := m.observations[identifier]; obsExists {
			entityCopy.Observations = make([]string, len(observations))
			copy(entityCopy.Observations, observations)
		}

		return &entityCopy, nil
	}
}

// AddObservations records new observations about an entity
func (m *SimpleMockMemoryGraph) AddObservations(ctx context.Context, entityName string, observations []string) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if entityName == "" || observations == nil || len(observations) == 0 {
		return ErrInvalidQuery
	}

	// Find entity by name
	entityID, exists := m.nameToID[entityName]
	if !exists {
		return ErrEntityNotFound
	}

	// Add observations
	currentObs := m.observations[entityID]
	for _, obs := range observations {
		if obs != "" { // Skip empty observations
			currentObs = append(currentObs, obs)
		}
	}
	m.observations[entityID] = currentObs

	// Update entity in storage (for consistency)
	if entity, entityExists := m.entities[entityID]; entityExists {
		entity.Observations = currentObs
		m.entities[entityID] = entity
	}

	return nil
}

// FindRelatedEntities discovers entities related to a given entity by relationship type
func (m *SimpleMockMemoryGraph) FindRelatedEntities(ctx context.Context, entityName string, relationType string) ([]Entity, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	m.mu.RLock()
	defer m.mu.RUnlock()

	if entityName == "" || relationType == "" {
		return nil, ErrInvalidQuery
	}

	// Find source entity by name
	sourceEntityID, exists := m.nameToID[entityName]
	if !exists {
		return nil, ErrEntityNotFound
	}

	var relatedEntities []Entity

	// Find relations from this entity
	for _, relation := range m.relations {
		// Check if relation matches our criteria
		if relation.FromEntityID == sourceEntityID && relation.RelationType == relationType {
			// Found matching relation, get the target entity
			if targetEntity, exists := m.entities[relation.ToEntityID]; exists {
				// Create copy with observations
				entityCopy := targetEntity
				if observations, obsExists := m.observations[relation.ToEntityID]; obsExists {
					entityCopy.Observations = make([]string, len(observations))
					copy(entityCopy.Observations, observations)
				}
				relatedEntities = append(relatedEntities, entityCopy)
			}
		}
	}

	return relatedEntities, nil
}

// CreateKnowledge establishes new entities and relationships in the knowledge graph
func (m *SimpleMockMemoryGraph) CreateKnowledge(ctx context.Context, entities []Entity, relations []Relation) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if entities == nil || relations == nil {
		return ErrStorageFailed
	}

	// Add entities
	for _, entity := range entities {
		// Validate entity
		if err := entity.Validate(); err != nil {
			return ErrInvalidQuery
		}

		// Store entity
		m.entities[entity.ID] = entity
		m.nameToID[entity.Name] = entity.ID

		// Initialize observations if entity has them
		if len(entity.Observations) > 0 {
			if _, exists := m.observations[entity.ID]; !exists {
				m.observations[entity.ID] = make([]string, 0)
			}
			m.observations[entity.ID] = append(m.observations[entity.ID], entity.Observations...)
		}
	}

	// Add relations
	for _, relation := range relations {
		// Validate relation
		if err := relation.Validate(); err != nil {
			return ErrInvalidQuery
		}

		// Check if referenced entities exist
		if _, fromExists := m.entities[relation.FromEntityID]; !fromExists {
			return ErrInvalidQuery
		}
		if _, toExists := m.entities[relation.ToEntityID]; !toExists {
			return ErrInvalidQuery
		}

		// Store relation
		m.relations[relation.ID] = relation
	}

	return nil
}