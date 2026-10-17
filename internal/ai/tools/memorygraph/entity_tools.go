package memorygraph

import (
	"context"
	"encoding/json"
	"fmt"
	"strconv"

	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// SearchEntitiesTool implements the search_entities tool for finding entities
// in the knowledge graph using natural language queries.
type SearchEntitiesTool struct {
	memoryGraph MemoryGraph
}

// NewSearchEntitiesTool creates a new search entities tool
func NewSearchEntitiesTool(mg MemoryGraph) *SearchEntitiesTool {
	return &SearchEntitiesTool{
		memoryGraph: mg,
	}
}

// Name returns the tool name
func (t *SearchEntitiesTool) Name() string {
	return "search_entities"
}

// Description returns the tool description for AI understanding
func (t *SearchEntitiesTool) Description() string {
	return "Search for entities in the knowledge graph using natural language queries. " +
		"Supports filtering by entity type and limiting results. " +
		"Use this tool when you need to find specific entities, people, organizations, " +
		"or concepts stored in the knowledge graph."
}

// GetOpenAISchema returns the OpenAI function calling schema
func (t *SearchEntitiesTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        "search_entities",
			Description: t.Description(),
			Parameters: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"query": map[string]interface{}{
						"type":        "string",
						"description": "Natural language search query to find matching entities. Examples: 'machine learning researchers', 'AI companies', 'people interested in NLP'",
					},
					"entity_type": map[string]interface{}{
						"type":        "string",
						"description": "Optional filter for entity type. If specified, only entities of this type will be returned. Examples: 'person', 'organization', 'concept', 'location'",
					},
					"limit": map[string]interface{}{
						"type":        "integer",
						"description": "Maximum number of results to return. Defaults to 10 if not specified. Use 0 for no limit.",
						"minimum":     0,
						"maximum":     100,
					},
				},
				"required": []string{"query"},
			},
		},
	}
}

// ValidateParameters validates the tool parameters
func (t *SearchEntitiesTool) ValidateParameters(params map[string]interface{}) error {
	if params == nil {
		return fmt.Errorf("parameters cannot be nil")
	}

	// Check required query parameter
	query, exists := params["query"]
	if !exists {
		return fmt.Errorf("missing required parameter: query")
	}

	queryStr, ok := query.(string)
	if !ok {
		return fmt.Errorf("query parameter must be a string")
	}

	if queryStr == "" {
		return fmt.Errorf("query parameter cannot be empty")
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
		case string:
			if intVal, err := strconv.Atoi(v); err == nil {
				if intVal < 0 {
					return fmt.Errorf("limit cannot be negative")
				}
			}
		default:
			return fmt.Errorf("limit parameter must be a number")
		}
	}

	// Validate optional entity_type parameter
	if entityType, exists := params["entity_type"]; exists {
		if _, ok := entityType.(string); !ok {
			return fmt.Errorf("entity_type parameter must be a string")
		}
	}

	return nil
}

// ExecuteWithContext executes the search entities tool
func (t *SearchEntitiesTool) ExecuteWithContext(ctx context.Context, params map[string]interface{}) (interface{}, error) {
	// Extract parameters
	query := params["query"].(string)
	entityType := ""
	limit := 10 // default limit

	if et, exists := params["entity_type"]; exists {
		entityType = et.(string)
	}

	if l, exists := params["limit"]; exists {
		switch v := l.(type) {
		case int:
			limit = v
		case float64:
			limit = int(v)
		case string:
			if intVal, err := strconv.Atoi(v); err == nil {
				limit = intVal
			}
		}
	}

	// Log operation
	log := logging.GetLogger()
	log.WithString("tool", "search_entities").
		WithString("query", query).
		WithString("entity_type", entityType).
		WithInt("limit", limit).
		Info("Executing search entities tool")

	// Check if memory graph is available
	if t.memoryGraph == nil {
		return map[string]interface{}{
			"entities": []interface{}{},
			"count":    0,
			"message":  "Memory graph not available - placeholder implementation",
		}, nil
	}

	// Execute search
	entities, err := t.memoryGraph.SearchEntities(ctx, query)
	if err != nil {
		log.WithString("tool", "search_entities").
			WithError(err).
			Error("Search entities failed")
		return nil, fmt.Errorf("search failed: %w", err)
	}

	// Filter by entity type if specified
	if entityType != "" {
		filtered := make([]Entity, 0)
		for _, entity := range entities {
			if entity.EntityType == entityType {
				filtered = append(filtered, entity)
			}
		}
		entities = filtered
	}

	// Apply limit
	if limit > 0 && len(entities) > limit {
		entities = entities[:limit]
	}

	// Convert to JSON-serializable format
	result := make([]map[string]interface{}, len(entities))
	for i, entity := range entities {
		result[i] = map[string]interface{}{
			"id":           entity.ID,
			"name":         entity.Name,
			"entity_type":  entity.EntityType,
			"observations": entity.Observations,
		}
	}

	log.WithString("tool", "search_entities").
		WithInt("result_count", len(result)).
		Info("Search entities completed successfully")

	return map[string]interface{}{
		"entities": result,
		"count":    len(result),
		"query":    query,
	}, nil
}

// Call implements the tools.Tool interface
func (t *SearchEntitiesTool) Call(ctx context.Context, input string) (string, error) {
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
func (t *SearchEntitiesTool) IsDisposable() bool {
	return false // Memory graph tools are stateless across requests
}

// AddObservationsTool implements the add_observations tool for recording
// new observations about entities in the knowledge graph.
type AddObservationsTool struct {
	memoryGraph MemoryGraph
}

// NewAddObservationsTool creates a new add observations tool
func NewAddObservationsTool(mg MemoryGraph) *AddObservationsTool {
	return &AddObservationsTool{
		memoryGraph: mg,
	}
}

// Name returns the tool name
func (t *AddObservationsTool) Name() string {
	return "add_observations"
}

// Description returns the tool description for AI understanding
func (t *AddObservationsTool) Description() string {
	return "Add new observations about a specific entity in the knowledge graph. " +
		"Use this tool to record new information, behaviors, interactions, or attributes " +
		"about existing entities. Entity names are matched case-insensitively."
}

// GetOpenAISchema returns the OpenAI function calling schema
func (t *AddObservationsTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        "add_observations",
			Description: t.Description(),
			Parameters: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"entity_name": map[string]interface{}{
						"type":        "string",
						"description": "Human-readable name of the entity to add observations to. The entity must already exist in the knowledge graph.",
					},
					"observations": map[string]interface{}{
						"type": "array",
						"items": map[string]interface{}{
							"type": "string",
						},
						"description": "List of observation strings to add to the entity. Each observation should be a concise statement about the entity.",
						"minItems":    1,
					},
				},
				"required": []string{"entity_name", "observations"},
			},
		},
	}
}

// ValidateParameters validates the tool parameters
func (t *AddObservationsTool) ValidateParameters(params map[string]interface{}) error {
	if params == nil {
		return fmt.Errorf("parameters cannot be nil")
	}

	// Check required entity_name parameter
	entityName, exists := params["entity_name"]
	if !exists {
		return fmt.Errorf("missing required parameter: entity_name")
	}

	entityNameStr, ok := entityName.(string)
	if !ok {
		return fmt.Errorf("entity_name parameter must be a string")
	}

	if entityNameStr == "" {
		return fmt.Errorf("entity_name parameter cannot be empty")
	}

	// Check required observations parameter
	observations, exists := params["observations"]
	if !exists {
		return fmt.Errorf("missing required parameter: observations")
	}

	observationsSlice, ok := observations.([]interface{})
	if !ok {
		return fmt.Errorf("observations parameter must be an array")
	}

	if len(observationsSlice) == 0 {
		return fmt.Errorf("observations parameter cannot be empty")
	}

	// Validate each observation
	for i, obs := range observationsSlice {
		obsStr, ok := obs.(string)
		if !ok {
			return fmt.Errorf("observation at index %d must be a string", i)
		}
		if obsStr == "" {
			return fmt.Errorf("observation at index %d cannot be empty", i)
		}
	}

	return nil
}

// ExecuteWithContext executes the add observations tool
func (t *AddObservationsTool) ExecuteWithContext(ctx context.Context, params map[string]interface{}) (interface{}, error) {
	// Extract parameters
	entityName := params["entity_name"].(string)
	observationsInterface := params["observations"].([]interface{})

	// Convert observations to string slice
	observations := make([]string, len(observationsInterface))
	for i, obs := range observationsInterface {
		observations[i] = obs.(string)
	}

	// Log operation
	log := logging.GetLogger()
	log.WithString("tool", "add_observations").
		WithString("entity_name", entityName).
		WithInt("observation_count", len(observations)).
		Info("Executing add observations tool")

	// Check if memory graph is available
	if t.memoryGraph == nil {
		return map[string]interface{}{
			"success":     false,
			"message":     "Memory graph not available - placeholder implementation",
			"entity_name": entityName,
			"added_count": 0,
		}, nil
	}

	// Execute operation
	err := t.memoryGraph.AddObservations(ctx, entityName, observations)
	if err != nil {
		log.WithString("tool", "add_observations").
			WithError(err).
			Error("Add observations failed")
		return nil, fmt.Errorf("failed to add observations: %w", err)
	}

	log.WithString("tool", "add_observations").
		WithString("entity_name", entityName).
		WithInt("added_count", len(observations)).
		Info("Add observations completed successfully")

	return map[string]interface{}{
		"success":      true,
		"message":      "Observations added successfully",
		"entity_name":  entityName,
		"added_count":  len(observations),
		"observations": observations,
	}, nil
}

// Call implements the tools.Tool interface
func (t *AddObservationsTool) Call(ctx context.Context, input string) (string, error) {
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
func (t *AddObservationsTool) IsDisposable() bool {
	return false // Memory graph tools are stateless across requests
}
