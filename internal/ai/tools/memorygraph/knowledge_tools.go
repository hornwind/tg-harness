package memorygraph

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// CreateKnowledgeTool implements the create_knowledge tool for establishing
// new entities and relationships in the knowledge graph.
type CreateKnowledgeTool struct {
	memoryGraph MemoryGraph
}

// NewCreateKnowledgeTool creates a new create knowledge tool
func NewCreateKnowledgeTool(mg MemoryGraph) *CreateKnowledgeTool {
	return &CreateKnowledgeTool{
		memoryGraph: mg,
	}
}

// Name returns the tool name
func (t *CreateKnowledgeTool) Name() string {
	return "create_knowledge"
}

// Description returns the tool description for AI understanding
func (t *CreateKnowledgeTool) Description() string {
	return "Create new entities and relationships in the knowledge graph. " +
		"Use this tool to add new people, organizations, concepts, and establish " +
		"connections between them. All entities must have an ID, name, and type."
}

// GetOpenAISchema returns the OpenAI function calling schema
func (t *CreateKnowledgeTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        "create_knowledge",
			Description: t.Description(),
			Parameters: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"entities": map[string]interface{}{
						"type": "array",
						"items": map[string]interface{}{
							"type": "object",
							"properties": map[string]interface{}{
								"id": map[string]interface{}{
									"type":        "string",
									"description": "Unique identifier for the entity",
								},
								"name": map[string]interface{}{
									"type":        "string",
									"description": "Human-readable name of the entity",
								},
								"entity_type": map[string]interface{}{
									"type":        "string",
									"description": "Type classification of the entity (e.g., 'person', 'organization', 'concept')",
								},
								"observations": map[string]interface{}{
									"type": "array",
									"items": map[string]interface{}{
										"type": "string",
									},
									"description": "Optional initial observations about the entity",
								},
							},
							"required": []string{"id", "name", "entity_type"},
						},
						"description": "List of entities to create in the knowledge graph",
						"minItems":    1,
					},
					"relations": map[string]interface{}{
						"type": "array",
						"items": map[string]interface{}{
							"type": "object",
							"properties": map[string]interface{}{
								"id": map[string]interface{}{
									"type":        "string",
									"description": "Unique identifier for the relation",
								},
								"from_entity": map[string]interface{}{
									"type":        "string",
									"description": "ID of the source entity",
								},
								"to_entity": map[string]interface{}{
									"type":        "string",
									"description": "ID of the target entity",
								},
								"relation_type": map[string]interface{}{
									"type":        "string",
									"description": "Type of relationship (e.g., 'works_at', 'member_of', 'collaborates_with')",
								},
							},
							"required": []string{"id", "from_entity", "to_entity"},
						},
						"description": "List of relationships to establish between entities",
						"minItems":    0,
					},
				},
				"required": []string{"entities"},
			},
		},
	}
}

// ValidateParameters validates the tool parameters
func (t *CreateKnowledgeTool) ValidateParameters(params map[string]interface{}) error {
	if params == nil {
		return fmt.Errorf("parameters cannot be nil")
	}

	// Check required entities parameter
	entities, exists := params["entities"]
	if !exists {
		return fmt.Errorf("missing required parameter: entities")
	}

	entitiesSlice, ok := entities.([]interface{})
	if !ok {
		return fmt.Errorf("entities parameter must be an array")
	}

	if len(entitiesSlice) == 0 {
		return fmt.Errorf("entities parameter cannot be empty")
	}

	// Validate each entity
	for i, entity := range entitiesSlice {
		entityMap, ok := entity.(map[string]interface{})
		if !ok {
			return fmt.Errorf("entity at index %d must be an object", i)
		}

		// Check required fields
		requiredFields := []string{"id", "name", "entity_type"}
		for _, field := range requiredFields {
			if value, exists := entityMap[field]; !exists {
				return fmt.Errorf("entity at index %d missing required field: %s", i, field)
			} else if _, ok := value.(string); !ok {
				return fmt.Errorf("entity at index %d field %s must be a string", i, field)
			} else if value.(string) == "" {
				return fmt.Errorf("entity at index %d field %s cannot be empty", i, field)
			}
		}

		// Validate optional observations
		if obs, exists := entityMap["observations"]; exists {
			obsSlice, ok := obs.([]interface{})
			if !ok {
				return fmt.Errorf("entity at index %d observations must be an array", i)
			}
			for j, observation := range obsSlice {
				if _, ok := observation.(string); !ok {
					return fmt.Errorf("observation at index %d:%d must be a string", i, j)
				}
			}
		}
	}

	// Validate optional relations parameter
	if relations, exists := params["relations"]; exists {
		relationsSlice, ok := relations.([]interface{})
		if !ok {
			return fmt.Errorf("relations parameter must be an array")
		}

		for i, relation := range relationsSlice {
			relationMap, ok := relation.(map[string]interface{})
			if !ok {
				return fmt.Errorf("relation at index %d must be an object", i)
			}

			// Check required fields
			requiredFields := []string{"id", "from_entity", "to_entity"}
			for _, field := range requiredFields {
				if value, exists := relationMap[field]; !exists {
					return fmt.Errorf("relation at index %d missing required field: %s", i, field)
				} else if _, ok := value.(string); !ok {
					return fmt.Errorf("relation at index %d field %s must be a string", i, field)
				} else if value.(string) == "" {
					return fmt.Errorf("relation at index %d field %s cannot be empty", i, field)
				}
			}
		}
	}

	return nil
}

// ExecuteWithContext executes the create knowledge tool
func (t *CreateKnowledgeTool) ExecuteWithContext(ctx context.Context, params map[string]interface{}) (interface{}, error) {
	// Extract parameters
	entitiesInterface := params["entities"].([]interface{})
	relationsInterface := []interface{}{}
	if rel, exists := params["relations"]; exists {
		relationsInterface = rel.([]interface{})
	}

	// Convert entities to Entity structs
	entities := make([]Entity, len(entitiesInterface))
	for i, entityInterface := range entitiesInterface {
		entityMap := entityInterface.(map[string]interface{})
		observations := []string{}
		if obs, exists := entityMap["observations"]; exists {
			obsSlice := obs.([]interface{})
			observations = make([]string, len(obsSlice))
			for j, obs := range obsSlice {
				observations[j] = obs.(string)
			}
		}

		entities[i] = Entity{
			ID:           entityMap["id"].(string),
			Name:         entityMap["name"].(string),
			EntityType:   entityMap["entity_type"].(string),
			Observations: observations,
		}
	}

	// Convert relations to Relation structs
	relations := make([]Relation, len(relationsInterface))
	for i, relationInterface := range relationsInterface {
		relationMap := relationInterface.(map[string]interface{})
		relationType := ""
		if rt, exists := relationMap["relation_type"]; exists {
			relationType = rt.(string)
		}

		relations[i] = Relation{
			ID:           relationMap["id"].(string),
			FromEntityID: relationMap["from_entity"].(string),
			ToEntityID:   relationMap["to_entity"].(string),
			RelationType: relationType,
		}
	}

	// Log operation
	log := logging.GetLogger()
	log.WithString("tool", "create_knowledge").
		WithInt("entity_count", len(entities)).
		WithInt("relation_count", len(relations)).
		Info("Executing create knowledge tool")

	// Check if memory graph is available
	if t.memoryGraph == nil {
		return map[string]interface{}{
			"success":           false,
			"message":           "Memory graph not available - placeholder implementation",
			"created_entities":  0,
			"created_relations": 0,
		}, nil
	}

	// Execute operation
	err := t.memoryGraph.CreateKnowledge(ctx, entities, relations)
	if err != nil {
		log.WithString("tool", "create_knowledge").
			WithError(err).
			Error("Create knowledge failed")
		return nil, fmt.Errorf("knowledge creation failed: %w", err)
	}

	log.WithString("tool", "create_knowledge").
		WithInt("created_entities", len(entities)).
		WithInt("created_relations", len(relations)).
		Info("Create knowledge completed successfully")

	return map[string]interface{}{
		"success":           true,
		"message":           "Knowledge created successfully",
		"created_entities":  len(entities),
		"created_relations": len(relations),
		"entities":          entities,
		"relations":         relations,
	}, nil
}

// Call implements the tools.Tool interface
func (t *CreateKnowledgeTool) Call(ctx context.Context, input string) (string, error) {
	// Parse input as JSON parameters
	var params map[string]interface{}
	if err := json.Unmarshal([]byte(input), &params); err != nil {
		return "", fmt.Errorf("failed to parse input parameters: %w", err)
	}

	// Execute tool
	result, err := t.ExecuteWithContext(ctx, params)
	if err != nil {
		return "", err
	}

	// Convert result to JSON
	resultJSON, err := json.Marshal(result)
	if err != nil {
		return "", fmt.Errorf("failed to marshal result: %w", err)
	}

	return string(resultJSON), nil
}

// IsDisposable indicates whether this tool maintains request-scoped state
func (t *CreateKnowledgeTool) IsDisposable() bool {
	return false // Memory graph tools are stateless across requests
}

// QueryGraphTool implements the query_graph tool for performing
// complex graph traversal and relationship queries.
type QueryGraphTool struct {
	memoryGraph MemoryGraph
}

// NewQueryGraphTool creates a new query graph tool
func NewQueryGraphTool(mg MemoryGraph) *QueryGraphTool {
	return &QueryGraphTool{
		memoryGraph: mg,
	}
}

// Name returns the tool name
func (t *QueryGraphTool) Name() string {
	return "query_graph"
}

// Description returns the tool description for AI understanding
func (t *QueryGraphTool) Description() string {
	return "Perform complex graph traversal and relationship queries. " +
		"Use this tool to find related entities, trace connections, and explore " +
		"relationship patterns in the knowledge graph."
}

// GetOpenAISchema returns the OpenAI function calling schema
func (t *QueryGraphTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        "query_graph",
			Description: t.Description(),
			Parameters: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"query_type": map[string]interface{}{
						"type":        "string",
						"enum":        []string{"related", "path", "neighbors", "all_entities", "entity_by_name"},
						"description": "Type of graph query to perform. Options: 'related' (find entities related to a given entity), 'path' (find path between entities), 'neighbors' (find direct neighbors), 'all_entities' (list all entities), 'entity_by_name' (get specific entity by name)",
					},
					"entity_name": map[string]interface{}{
						"type":        "string",
						"description": "Name of the entity to query for 'related', 'neighbors', and 'entity_by_name' query types",
					},
					"relation_type": map[string]interface{}{
						"type":        "string",
						"description": "Optional filter for relation type (for 'related' queries)",
					},
					"from_entity": map[string]interface{}{
						"type":        "string",
						"description": "Starting entity name (for 'path' queries)",
					},
					"to_entity": map[string]interface{}{
						"type":        "string",
						"description": "Target entity name (for 'path' queries)",
					},
					"entity_type": map[string]interface{}{
						"type":        "string",
						"description": "Filter entities by type (for 'all_entities' and 'neighbors' queries)",
					},
					"limit": map[string]interface{}{
						"type":        "integer",
						"description": "Maximum number of results to return. Defaults to 20",
						"minimum":     0,
						"maximum":     100,
					},
				},
				"required": []string{"query_type"},
			},
		},
	}
}

// ValidateParameters validates the tool parameters
func (t *QueryGraphTool) ValidateParameters(params map[string]interface{}) error {
	if params == nil {
		return fmt.Errorf("parameters cannot be nil")
	}

	// Check required query_type parameter
	queryType, exists := params["query_type"]
	if !exists {
		return fmt.Errorf("missing required parameter: query_type")
	}

	queryTypeStr, ok := queryType.(string)
	if !ok {
		return fmt.Errorf("query_type parameter must be a string")
	}

	if queryTypeStr == "" {
		return fmt.Errorf("query_type parameter cannot be empty")
	}

	// Validate query_type value
	validTypes := []string{"related", "path", "neighbors", "all_entities", "entity_by_name"}
	isValid := false
	for _, validType := range validTypes {
		if queryTypeStr == validType {
			isValid = true
			break
		}
	}
	if !isValid {
		return fmt.Errorf("invalid query_type: %s. Valid types: %v", queryTypeStr, validTypes)
	}

	// Validate required parameters based on query type
	switch queryTypeStr {
	case "related", "neighbors", "entity_by_name":
		if _, exists := params["entity_name"]; !exists {
			return fmt.Errorf("entity_name parameter required for %s queries", queryTypeStr)
		}
		if entityName, exists := params["entity_name"]; !exists || entityName.(string) == "" {
			return fmt.Errorf("entity_name parameter cannot be empty for %s queries", queryTypeStr)
		}
	case "path":
		if _, exists := params["from_entity"]; !exists {
			return fmt.Errorf("from_entity parameter required for path queries")
		}
		if _, exists := params["to_entity"]; !exists {
			return fmt.Errorf("to_entity parameter required for path queries")
		}
	}

	// Validate optional limit parameter
	if limit, exists := params["limit"]; exists {
		switch v := limit.(type) {
		case int:
			if v < 0 {
				return fmt.Errorf("limit cannot be negative")
			}
		case float64:
			if v < 0 {
				return fmt.Errorf("limit cannot be negative")
			}
		default:
			return fmt.Errorf("limit parameter must be a number")
		}
	}

	return nil
}

// ExecuteWithContext executes the query graph tool
func (t *QueryGraphTool) ExecuteWithContext(ctx context.Context, params map[string]interface{}) (interface{}, error) {
	// Extract parameters
	queryType := params["query_type"].(string)
	limit := 20 // default limit

	if l, exists := params["limit"]; exists {
		switch v := l.(type) {
		case int:
			limit = v
		case float64:
			limit = int(v)
		}
	}

	// Log operation
	log := logging.GetLogger()
	log.WithString("tool", "query_graph").
		WithString("query_type", queryType).
		WithInt("limit", limit).
		Info("Executing query graph tool")

	// Check if memory graph is available
	if t.memoryGraph == nil {
		return map[string]interface{}{
			"query_type": queryType,
			"results":    []interface{}{},
			"count":      0,
			"message":    "Memory graph not available - placeholder implementation",
		}, nil
	}

	var result interface{}

	// Execute query based on type
	switch queryType {
	case "all_entities":
		entityType := ""
		if et, exists := params["entity_type"]; exists {
			entityType = et.(string)
		}
		entities, err := t.memoryGraph.ListEntities(ctx, entityType)
		if err != nil {
			return nil, fmt.Errorf("list entities failed: %w", err)
		}

		// Apply limit
		if limit > 0 && len(entities) > limit {
			entities = entities[:limit]
		}

		result = map[string]interface{}{
			"query_type":  queryType,
			"entity_type": entityType,
			"entities":    entities,
			"count":       len(entities),
		}

	case "entity_by_name":
		entityName := params["entity_name"].(string)
		entity, err := t.memoryGraph.GetEntity(ctx, entityName, true) // byName = true
		if err != nil {
			return map[string]interface{}{
				"query_type":  queryType,
				"entity_name": entityName,
				"entity":      nil,
				"found":       false,
				"message":     "Entity not found",
			}, nil
		}

		result = map[string]interface{}{
			"query_type":  queryType,
			"entity_name": entityName,
			"entity":      entity,
			"found":       true,
		}

	case "related", "neighbors":
		entityName := params["entity_name"].(string)
		relationType := ""
		if rt, exists := params["relation_type"]; exists {
			relationType = rt.(string)
		}

		// Use FindRelatedEntities for these query types
		entities, err := t.memoryGraph.FindRelatedEntities(ctx, entityName, relationType)
		if err != nil {
			return nil, fmt.Errorf("find related entities failed: %w", err)
		}

		// Apply limit
		if limit > 0 && len(entities) > limit {
			entities = entities[:limit]
		}

		result = map[string]interface{}{
			"query_type":    queryType,
			"entity_name":   entityName,
			"relation_type": relationType,
			"entities":      entities,
			"count":         len(entities),
		}

	default:
		// Handle unsupported query types
		result = map[string]interface{}{
			"query_type": queryType,
			"results":    []interface{}{},
			"count":      0,
			"message":    fmt.Sprintf("Query type %s not yet implemented", queryType),
		}
	}

	log.WithString("tool", "query_graph").
		WithString("query_type", queryType).
		WithAny("result_count", result).
		Info("Query graph completed successfully")

	return result, nil
}

// Call implements the tools.Tool interface
func (t *QueryGraphTool) Call(ctx context.Context, input string) (string, error) {
	// Parse input as JSON parameters
	var params map[string]interface{}
	if err := json.Unmarshal([]byte(input), &params); err != nil {
		return "", fmt.Errorf("failed to parse input parameters: %w", err)
	}

	// Execute tool
	result, err := t.ExecuteWithContext(ctx, params)
	if err != nil {
		return "", err
	}

	// Convert result to JSON
	resultJSON, err := json.Marshal(result)
	if err != nil {
		return "", fmt.Errorf("failed to marshal result: %w", err)
	}

	return string(resultJSON), nil
}

// IsDisposable indicates whether this tool maintains request-scoped state
func (t *QueryGraphTool) IsDisposable() bool {
	return false // Memory graph tools are stateless across requests
}
