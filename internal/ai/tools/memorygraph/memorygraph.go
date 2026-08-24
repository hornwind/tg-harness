// Package memory-graph provides the core MemoryGraph interface for AI-driven
// semantic operations and knowledge management.
//
// # MemoryGraph Interface Architecture
//
// The MemoryGraph interface provides six simplified semantic operations designed
// specifically for AI agents to manage knowledge graphs with natural language
// queries and simple entity-centric operations.
//
// # Core Operations
//
// The interface focuses on AI-friendly operations:
//
//   - SearchEntities: Find entities using simple string queries
//   - ListEntities: Retrieve all entities, optionally filtered by type
//   - GetEntity: Retrieve specific entity by ID or name
//   - AddObservations: Record new observations about entities
//   - FindRelatedEntities: Discover entities by relationship type
//   - CreateKnowledge: Establish new entities and relationships
//
// # Design Principles
//
// The MemoryGraph interface follows these key design principles:
//
//   - AI-First Design: String-based queries and entity names for natural language processing
//   - Context Support: All methods accept context.Context for cancellation and timeouts
//   - Simple Error Handling: Clear error types with descriptive messages
//   - Focused Operations: Exactly 6 methods covering core AI knowledge management needs
//
// # Error Types
//
// The package defines specific error types for common failure scenarios:
//
//   - ErrEntityNotFound: Entity does not exist in the graph
//   - ErrInvalidQuery: Query string is invalid or malformed
//   - ErrStorageFailed: Underlying storage operation failed
//
// # Usage Patterns
//
// The interface is designed for AI agent workflows:
//
//	// Search for entities related to a topic
//	entities, err := mg.SearchEntities(ctx, "machine learning")
//	if err != nil {
//		return fmt.Errorf("search failed: %w", err)
//	}
//
//	// Add new observations about discovered entities
//	for _, entity := range entities {
//		err := mg.AddObservations(ctx, entity.Name, []string{
//			"discussed reinforcement learning",
//			"mentioned neural networks",
//		})
//		if err != nil {
//			log.WithError(err).Warn("failed to add observations")
//		}
//	}
//
//	// Find related entities through relationships
//	related, err := mg.FindRelatedEntities(ctx, entity.Name, "works_with")
//	if err != nil {
//		return fmt.Errorf("finding related entities failed: %w", err)
//	}
//
//	// Create new knowledge from entities and relationships
//	err = mg.CreateKnowledge(ctx, newEntities, newRelations)
//	if err != nil {
//		return fmt.Errorf("knowledge creation failed: %w", err)
//	}
//
// # Integration with Existing Systems
//
// The MemoryGraph interface integrates with the existing project architecture:
//
//   - Entity, Relation, Observation structs from entities.go
//   - Repository pattern for persistent storage
//   - Structured logging via pkg/logging package
//   - Context-aware operations following internal/models patterns
//   - JSON serialization support for persistence and API communication
//
// # Thread Safety and Performance
//
// Interface implementations should be:
//
//   - Thread-safe for concurrent read operations
//   - Context-aware for cancellation and timeout handling
//   - Efficient for AI agent workloads with batch operations
//   - Resource-conscious with proper cleanup and garbage collection
//
// # Implementation Guidelines
//
// When implementing the MemoryGraph interface:
//
//   - Use structured logging for important operations and errors
//   - Validate all input parameters before processing
//   - Handle context cancellation gracefully
//   - Provide meaningful error messages with specific error types
//   - Consider performance for large-scale knowledge graphs
package memorygraph

import (
	"context"
	"errors"
)

// Define specific error types for MemoryGraph operations
var (
	// ErrEntityNotFound is returned when an entity cannot be found in the graph
	ErrEntityNotFound = errors.New("entity not found")

	// ErrInvalidQuery is returned when a search query is invalid or malformed
	ErrInvalidQuery = errors.New("invalid query")

	// ErrStorageFailed is returned when underlying storage operations fail
	ErrStorageFailed = errors.New("storage operation failed")
)

// MemoryGraph provides AI-friendly semantic operations for knowledge graph management.
// The interface focuses on six core operations that enable AI agents to search,
// retrieve, observe, relate, and create knowledge in a simplified, intuitive manner.
//
// The interface design prioritizes:
//   - Natural language query support with string-based searches
//   - Entity-centric operations for AI agent workflows
//   - Context-aware operations for proper cancellation and timeout handling
//   - Simple, focused method signatures without complex parameters
type MemoryGraph interface {
	// SearchEntities finds entities in the knowledge graph that match a natural language query.
	// The query parameter accepts natural language search terms and returns matching entities
	// with their observations and metadata. This is the primary discovery mechanism for AI agents.
	//
	// Parameters:
	//   - ctx: Context for cancellation and timeout handling
	//   - query: Natural language search string (e.g., "machine learning researchers")
	//
	// Returns:
	//   - []Entity: Slice of matching entities with their observations
	//   - error: ErrInvalidQuery if query is malformed, ErrStorageFailed on storage errors
	//
	// Example:
	//   entities, err := mg.SearchEntities(ctx, "AI researchers specializing in NLP")
	SearchEntities(ctx context.Context, query string) ([]Entity, error)

	// ListEntities retrieves all entities from the knowledge graph, optionally filtered by entity type.
	// This provides direct access to the complete entity collection for administrative operations,
	// bulk processing, or comprehensive analysis by AI agents.
	//
	// Parameters:
	//   - ctx: Context for cancellation and timeout handling
	//   - entityType: Optional filter for entity type. Empty string returns all entities.
	//
	// Returns:
	//   - []Entity: Slice of all entities (or filtered by type) with their observations
	//   - error: ErrStorageFailed on storage errors
	//
	// Example:
	//   allEntities, err := mg.ListEntities(ctx, "")
	//   persons, err := mg.ListEntities(ctx, "person")
	ListEntities(ctx context.Context, entityType string) ([]Entity, error)

	// GetEntity retrieves a specific entity by its unique identifier or human-readable name.
	// This provides direct entity access when the exact ID or name is known, bypassing
	// the search functionality for precise lookups.
	//
	// Parameters:
	//   - ctx: Context for cancellation and timeout handling
	//   - identifier: Either the unique entity ID or human-readable name
	//   - byName: If true, searches by human-readable name; if false, searches by ID
	//
	// Returns:
	//   - *Entity: Pointer to the found entity with all observations, or nil if not found
	//   - error: ErrEntityNotFound if entity doesn't exist, ErrStorageFailed on storage errors
	//
	// Example:
	//   entityByID, err := mg.GetEntity(ctx, "user-123", false)
	//   entityByName, err := mg.GetEntity(ctx, "Dr. Jane Smith", true)
	GetEntity(ctx context.Context, identifier string, byName bool) (*Entity, error)

	// AddObservations records new observations about a specific entity in the knowledge graph.
	// This enables AI agents to continuously learn and update entity information through
	// interaction and analysis. Entity names are resolved using case-insensitive matching.
	//
	// Parameters:
	//   - ctx: Context for cancellation and timeout handling
	//   - entityName: Human-readable name of the entity (case-insensitive lookup)
	//   - observations: Slice of observation strings to add to the entity
	//
	// Returns:
	//   - error: ErrEntityNotFound if entity doesn't exist, ErrStorageFailed on storage errors
	//
	// Example:
	//   err := mg.AddObservations(ctx, "Dr. Jane Smith", []string{
	//     "published paper on transformer models",
	//     "mentioned interest in multimodal AI",
	//   })
	AddObservations(ctx context.Context, entityName string, observations []string) error

	// FindRelatedEntities discovers entities that have relationships of a specific type
	// with a given entity. This enables AI agents to navigate the knowledge graph and
	// explore connections between entities. The relationship type determines the
	// direction and nature of the search.
	//
	// Parameters:
	//   - ctx: Context for cancellation and timeout handling
	//   - entityName: Human-readable name of the source entity
	//   - relationType: Type of relationship to search for (e.g., "works_with", "member_of")
	//
	// Returns:
	//   - []Entity: Slice of entities related by the specified relationship type
	//   - error: ErrEntityNotFound if source entity doesn't exist, ErrStorageFailed on errors
	//
	// Example:
	//   collaborators, err := mg.FindRelatedEntities(ctx, "Dr. Jane Smith", "collaborates_with")
	FindRelatedEntities(ctx context.Context, entityName string, relationType string) ([]Entity, error)

	// CreateKnowledge establishes new entities and relationships in the knowledge graph.
	// This is the primary method for AI agents to expand the knowledge base with
	// newly discovered information, learned concepts, or inferred relationships.
	//
	// Parameters:
	//   - ctx: Context for cancellation and timeout handling
	//   - entities: Slice of entities to create in the knowledge graph
	//   - relations: Slice of relationships to establish between entities
	//
	// Returns:
	//   - error: ErrStorageFailed if creation operations fail, validation errors for invalid data
	//
	// Example:
	//   entities := []Entity{
	//     {ID: "person-1", Name: "Dr. Jane Smith", EntityType: "person"},
	//     {ID: "org-1", Name: "AI Research Lab", EntityType: "organization"},
	//   }
	//   relations := []Relation{
	//     {ID: "rel-1", FromEntityID: "person-1", ToEntityID: "org-1", RelationType: "works_at"},
	//   }
	//   err := mg.CreateKnowledge(ctx, entities, relations)
	CreateKnowledge(ctx context.Context, entities []Entity, relations []Relation) error
}
