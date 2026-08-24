// Package memory-graph provides simplified data structures for representing
// entities, relationships, and observations in a memory graph system.
//
// # Core Architecture
//
// The package implements three fundamental data structures for building
// and managing memory graphs:
//
//   - Entity: Represents distinct objects, concepts, or individuals
//   - Relation: Defines connections and relationships between entities
//   - Observation: Records temporal observations and interactions
//
// # Data Structure Design
//
// The package follows a simplified design philosophy with:
//
//   - String-based identifiers for easy serialization
//   - Minimal validation for core required fields
//   - JSON serialization support for persistence
//   - String representation methods for debugging
//
// # Entity Structure
//
// Entity represents the core node in the memory graph with basic identification
// and observation tracking:
//
//	type Entity struct {
//	    ID           string   `json:"id"`           // Unique identifier
//	    Name         string   `json:"name"`         // Human-readable name
//	    EntityType   string   `json:"entity_type"`  // Type classification
//	    Observations []string `json:"observations"` // Associated observations
//	}
//
//	// Create a new entity
//	entity := &Entity{
//	    ID:         "user-123",
//	    Name:       "Alice Johnson",
//	    EntityType: "person",
//	    Observations: []string{"joined the chat", "asked about AI"},
//	}
//
// # Relation Structure
//
// Relation defines connections between entities with typed relationships:
//
//	type Relation struct {
//	    ID          string `json:"id"`           // Unique identifier
//	    FromEntityID string `json:"from_entity"` // Source entity ID
//	    ToEntityID   string `json:"to_entity"`   // Target entity ID
//	    RelationType string `json:"relation_type"` // Type of relationship
//	}
//
//	// Create relationship between entities
//	relation := &Relation{
//	    ID:          "rel-456",
//	    FromEntityID: "user-123",
//	    ToEntityID:   "team-789",
//	    RelationType: "member_of",
//	}
//
// # Observation Structure
//
// Observation captures temporal data and interactions:
//
//	type Observation struct {
//	    ID       string `json:"id"`         // Unique identifier
//	    EntityID string `json:"entity_id"`  // Associated entity ID
//	    Content  string `json:"content"`    // Observation content
//	}
//
//	// Record an observation
//	observation := &Observation{
//	    ID:       "obs-789",
//	    EntityID: "user-123",
//	    Content:  "expressed interest in machine learning",
//	}
//
// # Validation and Error Handling
//
// Each struct includes a Validate() method that performs basic validation:
//
//   - Entity: Requires non-empty ID, Name, and EntityType
//
//   - Relation: Requires non-empty ID, FromEntityID, and ToEntityID
//
//   - Observation: Requires non-empty ID and EntityID
//
//     // Validate entity data
//     if err := entity.Validate(); err != nil {
//     return fmt.Errorf("invalid entity: %w", err)
//     }
//
// # JSON Serialization
//
// All data structures support JSON marshaling/unmarshaling with proper
// field tags and follow the alias pattern for consistent serialization:
//
//	// Serialize to JSON
//	data, err := json.Marshal(entity)
//	if err != nil {
//	    return err
//	}
//
//	// Deserialize from JSON
//	var entity Entity
//	if err := json.Unmarshal(data, &entity); err != nil {
//	    return err
//	}
//
// # String Representation
//
// Each struct provides a String() method for debugging and logging:
//
//	// Debug output
//	fmt.Printf("Entity: %v\n", entity.String())
//
// # Thread Safety and Performance
//
// The data structures are simple POD types that are thread-safe for
// concurrent reads. Modifications should be protected by appropriate
// synchronization mechanisms in the calling code.
//
// # Integration Patterns
//
// The package is designed to integrate with:
//
//   - Repository pattern for persistent storage
//   - JSON-based configuration and data exchange
//   - AI systems for entity extraction and relationship inference
//   - Logging systems via structured string representations
//
// # Usage Example
//
//	// Create entities
//	user := &Entity{
//		ID:         "user-1",
//		Name:       "John Doe",
//		EntityType: "person",
//		Observations: []string{"joined", "asked question"},
//	}
//
//	// Create relationships
//	rel := &Relation{
//		ID:          "rel-1",
//		FromEntityID: "user-1",
//		ToEntityID:   "team-1",
//		RelationType: "member_of",
//	}
//
//	// Validate and store
//	if err := user.Validate(); err != nil {
//		return fmt.Errorf("invalid user: %w", err)
//	}
//	if err := rel.Validate(); err != nil {
//		return fmt.Errorf("invalid relation: %w", err)
//	}
package memorygraph

import (
	"encoding/json"
	"fmt"

	"github.com/go-playground/validator/v10"
)

// Global validator instance
var validate = validator.New(validator.WithRequiredStructEnabled())

// use go-validation skill for implementing validation
// Entity represents a distinct object, concept, or individual in the memory graph.
type Entity struct {
	ID           string   `json:"id" validate:"required"`            // Unique identifier for the entity
	Name         string   `json:"name" validate:"required"`          // Human-readable name
	EntityType   string   `json:"entity_type" validate:"required"`   // Type classification of the entity
	Observations []string `json:"observations" validate:"omitempty"` // Associated observations
}

// Relation represents a connection between two entities in the memory graph.
type Relation struct {
	ID           string `json:"id" validate:"required"`          // Unique identifier for the relation
	FromEntityID string `json:"from_entity" validate:"required"` // ID of the source entity
	ToEntityID   string `json:"to_entity" validate:"required"`   // ID of the target entity
	RelationType string `json:"relation_type"`                   // Type of relationship (optional)
}

// Observation represents a temporal observation or interaction with an entity.
type Observation struct {
	ID       string `json:"id" validate:"required"`        // Unique identifier for the observation
	EntityID string `json:"entity_id" validate:"required"` // ID of the associated entity
	Content  string `json:"content" validate:"required"`   // Content of the observation
}

// alias types for JSON marshaling to avoid recursion
type aliasEntity Entity
type aliasRelation Relation
type aliasObservation Observation

// MarshalJSON implements custom JSON marshaling for Entity
func (e *Entity) MarshalJSON() ([]byte, error) {
	return json.Marshal(aliasEntity(*e))
}

// UnmarshalJSON implements custom JSON unmarshaling for Entity
func (e *Entity) UnmarshalJSON(data []byte) error {
	var entity aliasEntity
	if err := json.Unmarshal(data, &entity); err != nil {
		return err
	}
	*e = Entity(entity)
	return nil
}

// MarshalJSON implements custom JSON marshaling for Relation
func (r *Relation) MarshalJSON() ([]byte, error) {
	return json.Marshal(aliasRelation(*r))
}

// UnmarshalJSON implements custom JSON unmarshaling for Relation
func (r *Relation) UnmarshalJSON(data []byte) error {
	var relation aliasRelation
	if err := json.Unmarshal(data, &relation); err != nil {
		return err
	}
	*r = Relation(relation)
	return nil
}

// MarshalJSON implements custom JSON marshaling for Observation
func (o *Observation) MarshalJSON() ([]byte, error) {
	return json.Marshal(aliasObservation(*o))
}

// UnmarshalJSON implements custom JSON unmarshaling for Observation
func (o *Observation) UnmarshalJSON(data []byte) error {
	var observation aliasObservation
	if err := json.Unmarshal(data, &observation); err != nil {
		return err
	}
	*o = Observation(observation)
	return nil
}

// String returns a string representation of the Entity for debugging
func (e Entity) String() string {
	return fmt.Sprintf("Entity{ID: %s, Name: %s, Type: %s, Observations: %d}",
		e.ID, e.Name, e.EntityType, len(e.Observations))
}

// Validate performs validation on the Entity fields using go-playground/validator
func (e *Entity) Validate() error {
	return validate.Struct(e)
}

// Validate performs validation on the Relation fields using go-playground/validator
func (r *Relation) Validate() error {
	return validate.Struct(r)
}

// Validate performs validation on the Observation fields using go-playground/validator
func (o *Observation) Validate() error {
	return validate.Struct(o)
}

// String returns a string representation of the Relation for debugging
func (r Relation) String() string {
	return fmt.Sprintf("Relation{ID: %s, From: %s, To: %s, Type: %s}",
		r.ID, r.FromEntityID, r.ToEntityID, r.RelationType)
}

// String returns a string representation of the Observation for debugging
func (o Observation) String() string {
	return fmt.Sprintf("Observation{ID: %s, Entity: %s, Content: %s}",
		o.ID, o.EntityID, o.Content)
}
