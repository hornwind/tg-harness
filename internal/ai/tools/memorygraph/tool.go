// Package memorygraph provides the unified MemoryGraphTool implementation
// that integrates with the new Tool interface from internal/ai/tools.
//
// This file implements a unified tool that supports multiple memory graph
// operations through a single interface with action-based routing.
//
// # Architecture
//
// MemoryGraphTool implements the tools.Tool interface from internal/ai/tools/tool.go
// and uses the RepositoryProvider interface for dependency injection. This enables
// the tool to access the data repository without direct coupling to concrete
// implementations.
//
// # Action-Based Routing
//
// The tool uses an "action" parameter to route to different operations:
//
//   - "add": Add observations to an entity (AddObservations)
//   - "get": Get an entity by name (GetEntity)
//   - "search": Search for entities (SearchEntities)
//
// # Usage Example
//
//	// Create the tool with repository provider
//	tool := NewMemoryGraphTool(repoProvider)
//
//	// Execute add action
//	result, err := tool.Execute(ctx, map[string]any{
//	    "action": "add",
//	    "entity": "John Doe",
//	    "relation": "works_at",
//	    "value": "AI Research Lab",
//	})
//
//	// Execute get action
//	result, err := tool.Execute(ctx, map[string]any{
//	    "action": "get",
//	    "entity": "John Doe",
//	})
//
//	// Execute search action
//	result, err := tool.Execute(ctx, map[string]any{
//	    "action": "search",
//	    "entity": "John",
//	})
package memorygraph

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// MemoryGraphTool implements the Tool interface for unified memory graph operations.
// This tool provides a single entry point for multiple memory graph operations through
// action-based routing, making it easier for AI agents to interact with the knowledge graph.
//
// The tool supports three main actions:
//   - "add": Add observations or create entity-relation-observation triples
//   - "get": Retrieve entity information by name
//   - "search": Search for entities matching a query
//
// # Note on Import Cycle Avoidance
//
// This tool does not import the tools package to avoid import cycles. Instead,
// it implements the Tool interface methods directly. The tool can be registered
// with the tool registry using type assertion or wrapper functions.
type MemoryGraphTool struct {
	// repoProvider provides access to the data repository
	// This is optional and can be nil for stateless operations
	// Using any type to avoid import cycle with tools package
	repoProvider any

	// memoryGraph is the underlying MemoryGraph interface for operations
	// This is optional and can be nil for placeholder implementations
	memoryGraph MemoryGraph
}

// NewMemoryGraphTool creates a new MemoryGraphTool with the given dependencies.
//
// Parameters:
//   - repoProvider: Repository provider for data access (can be nil, use any type)
//
// Returns:
//   - *MemoryGraphTool: A new tool instance ready for use
//
// The tool will work with nil dependencies by returning placeholder responses.
// This allows the tool to be registered and used even when the full
// memory graph infrastructure is not available.
func NewMemoryGraphTool(repoProvider any) *MemoryGraphTool {
	return &MemoryGraphTool{
		repoProvider: repoProvider,
		memoryGraph:  nil, // Will be set when available
	}
}

// SetMemoryGraph sets the underlying MemoryGraph implementation.
// This allows the memory graph to be injected after tool creation.
func (t *MemoryGraphTool) SetMemoryGraph(mg MemoryGraph) {
	t.memoryGraph = mg
}

// toolExecutionError wraps execution errors with tool context.
// This is a local version to avoid import cycle with tools package.
type toolExecutionError struct {
	// ToolName is the name of the tool that failed
	ToolName string

	// Err is the underlying error that caused the execution failure
	Err error
}

// Error returns a formatted error message including tool name and error details.
func (e *toolExecutionError) Error() string {
	return fmt.Sprintf("tool execution failed for '%s': %v", e.ToolName, e.Err)
}

// Unwrap returns the underlying error for use with errors.Is() and errors.As().
func (e *toolExecutionError) Unwrap() error {
	return e.Err
}

// Name returns the unique identifier for this tool.
func (t *MemoryGraphTool) Name() string {
	return "memory_graph"
}

// Description returns a human-readable description of what this tool does.
//
// The description is used by AI models to understand when and how to use
// the tool. It includes information about supported actions and parameters.
//
// Implements tools.Tool interface.
func (t *MemoryGraphTool) Description() string {
	return "Unified tool for memory graph operations supporting add, get, and search actions. " +
		"Use 'add' to record entity-relation-observation triples, 'get' to retrieve entity " +
		"information by name, and 'search' to find entities matching a query. " +
		"All actions require an 'entity' parameter. The 'add' action also requires 'relation' " +
		"and 'value' parameters to record what the entity is related to and the observation value."
}

// Execute executes the tool with the given context and arguments.
//
// The args map must contain an "action" key with one of the following values:
//   - "add": Add entity-relation-observation triple (requires: entity, relation, value)
//   - "get": Get entity by name (requires: entity)
//   - "search": Search for entities (requires: entity as search query)
//
// Parameters:
//   - ctx: Context for cancellation and timeout handling
//   - args: Map of argument names to values
//
// Returns:
//   - string: JSON-encoded result of the operation
//   - error: Error if execution fails
//
// Implements tools.Tool interface.
func (t *MemoryGraphTool) Execute(ctx context.Context, args map[string]any) (string, error) {
	// Validate args
	if args == nil {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("arguments cannot be nil"),
		}
	}

	// Extract and validate action parameter
	actionRaw, exists := args["action"]
	if !exists {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("missing required parameter: action"),
		}
	}

	action, ok := actionRaw.(string)
	if !ok {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("action parameter must be a string"),
		}
	}

	if action == "" {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("action parameter cannot be empty"),
		}
	}

	// Get repository if provider is available
	var repo interface{}
	if t.repoProvider != nil {
		// Note: repoProvider is any type to avoid import cycle
		// If it implements GetRepository(), call it
		if rp, ok := t.repoProvider.(interface{ GetRepository() interface{} }); ok {
			repo = rp.GetRepository()
		}
	}

	// Route to appropriate action handler
	switch action {
	case "add":
		return t.executeAdd(ctx, args, repo)
	case "get":
		return t.executeGet(ctx, args, repo)
	case "search":
		return t.executeSearch(ctx, args, repo)
	default:
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("unknown action: %s (valid actions: add, get, search)", action),
		}
	}
}

// executeAdd handles the "add" action to add entity-relation-observation triples.
//
// Required parameters:
//   - entity: The entity name (string)
//   - relation: The relation type (string)
//   - value: The observation value (string)
func (t *MemoryGraphTool) executeAdd(ctx context.Context, args map[string]any, repo any) (string, error) {
	log := logging.GetLogger()

	// Extract and validate entity parameter
	entityRaw, exists := args["entity"]
	if !exists {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("add action missing required parameter: entity"),
		}
	}

	entity, ok := entityRaw.(string)
	if !ok {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("entity parameter must be a string"),
		}
	}

	if entity == "" {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("entity parameter cannot be empty"),
		}
	}

	// Extract and validate relation parameter
	relationRaw, exists := args["relation"]
	if !exists {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("add action missing required parameter: relation"),
		}
	}

	relation, ok := relationRaw.(string)
	if !ok {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("relation parameter must be a string"),
		}
	}

	if relation == "" {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("relation parameter cannot be empty"),
		}
	}

	// Extract and validate value parameter
	valueRaw, exists := args["value"]
	if !exists {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("add action missing required parameter: value"),
		}
	}

	value, ok := valueRaw.(string)
	if !ok {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("value parameter must be a string"),
		}
	}

	if value == "" {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("value parameter cannot be empty"),
		}
	}

	log.WithString("tool", t.Name()).
		WithString("action", "add").
		WithString("entity", entity).
		WithString("relation", relation).
		WithString("value", value).
		Info("Executing memory_graph add action")

	// Check if memory graph is available
	if t.memoryGraph == nil {
		// Return placeholder response
		result := map[string]interface{}{
			"action":   "add",
			"success":  false,
			"message":  "Memory graph not available - placeholder implementation",
			"entity":   entity,
			"relation": relation,
			"value":    value,
		}
		return t.marshalResult(result)
	}

	// Create observation from entity, relation, and value
	observation := fmt.Sprintf("%s %s", relation, value)
	err := t.memoryGraph.AddObservations(ctx, entity, []string{observation})
	if err != nil {
		log.WithString("tool", t.Name()).
			WithError(err).
			Error("Add observations failed")
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("failed to add observation: %w", err),
		}
	}

	result := map[string]interface{}{
		"action":      "add",
		"success":     true,
		"message":     "Observation added successfully",
		"entity":      entity,
		"relation":    relation,
		"value":       value,
		"observation": observation,
	}

	log.WithString("tool", t.Name()).
		WithString("entity", entity).
		Info("Add action completed successfully")

	return t.marshalResult(result)
}

// executeGet handles the "get" action to retrieve entity information by name.
//
// Required parameters:
//   - entity: The entity name to retrieve (string)
func (t *MemoryGraphTool) executeGet(ctx context.Context, args map[string]any, repo any) (string, error) {
	log := logging.GetLogger()

	// Extract and validate entity parameter
	entityRaw, exists := args["entity"]
	if !exists {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("get action missing required parameter: entity"),
		}
	}

	entity, ok := entityRaw.(string)
	if !ok {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("entity parameter must be a string"),
		}
	}

	if entity == "" {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("entity parameter cannot be empty"),
		}
	}

	log.WithString("tool", t.Name()).
		WithString("action", "get").
		WithString("entity", entity).
		Info("Executing memory_graph get action")

	// Check if memory graph is available
	if t.memoryGraph == nil {
		// Return placeholder response
		result := map[string]interface{}{
			"action":  "get",
			"success": false,
			"message": "Memory graph not available - placeholder implementation",
			"entity":  entity,
			"found":   false,
		}
		return t.marshalResult(result)
	}

	// Get entity by name
	foundEntity, err := t.memoryGraph.GetEntity(ctx, entity, true) // byName = true
	if err != nil {
		if err == ErrEntityNotFound {
			result := map[string]interface{}{
				"action":  "get",
				"success": false,
				"message": "Entity not found",
				"entity":  entity,
				"found":   false,
			}
			return t.marshalResult(result)
		}
		log.WithString("tool", t.Name()).
			WithError(err).
			Error("Get entity failed")
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("failed to get entity: %w", err),
		}
	}

	result := map[string]interface{}{
		"action":  "get",
		"success": true,
		"message": "Entity retrieved successfully",
		"entity":  entity,
		"found":   true,
		"data":    foundEntity,
	}

	log.WithString("tool", t.Name()).
		WithString("entity", entity).
		Info("Get action completed successfully")

	return t.marshalResult(result)
}

// executeSearch handles the "search" action to find entities matching a query.
//
// Required parameters:
//   - entity: The search query (string)
func (t *MemoryGraphTool) executeSearch(ctx context.Context, args map[string]any, repo any) (string, error) {
	log := logging.GetLogger()

	// Extract and validate entity parameter (used as search query)
	queryRaw, exists := args["entity"]
	if !exists {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("search action missing required parameter: entity (query)"),
		}
	}

	query, ok := queryRaw.(string)
	if !ok {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("entity (query) parameter must be a string"),
		}
	}

	if query == "" {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("entity (query) parameter cannot be empty"),
		}
	}

	log.WithString("tool", t.Name()).
		WithString("action", "search").
		WithString("query", query).
		Info("Executing memory_graph search action")

	// Check if memory graph is available
	if t.memoryGraph == nil {
		// Return placeholder response
		result := map[string]interface{}{
			"action":   "search",
			"success":  false,
			"message":  "Memory graph not available - placeholder implementation",
			"query":    query,
			"count":    0,
			"entities": []Entity{},
		}
		return t.marshalResult(result)
	}

	// Search for entities
	entities, err := t.memoryGraph.SearchEntities(ctx, query)
	if err != nil {
		log.WithString("tool", t.Name()).
			WithError(err).
			Error("Search entities failed")
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("failed to search entities: %w", err),
		}
	}

	result := map[string]interface{}{
		"action":   "search",
		"success":  true,
		"message":  fmt.Sprintf("Found %d entities", len(entities)),
		"query":    query,
		"count":    len(entities),
		"entities": entities,
	}

	log.WithString("tool", t.Name()).
		WithString("query", query).
		WithInt("count", len(entities)).
		Info("Search action completed successfully")

	return t.marshalResult(result)
}

// marshalResult converts a result map to JSON string
func (t *MemoryGraphTool) marshalResult(result map[string]interface{}) (string, error) {
	data, err := json.Marshal(result)
	if err != nil {
		return "", &toolExecutionError{
			ToolName: t.Name(),
			Err:      fmt.Errorf("failed to marshal result: %w", err),
		}
	}
	return string(data), nil
}

// GetOpenAISchema returns the OpenAI function calling schema for this tool.
//
// The schema defines the tool name, description, and parameter structure
// for use with OpenAI's function calling API. It includes validation rules
// for all required and optional parameters.
//
// Implements tools.Tool interface.
func (t *MemoryGraphTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.Name(),
			Description: t.Description(),
			Parameters: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"action": map[string]interface{}{
						"type":        "string",
						"description": "The action to perform. Valid actions: 'add' to add entity-relation-observation triples, 'get' to retrieve entity information by name, 'search' to find entities matching a query.",
						"enum":        []string{"add", "get", "search"},
					},
					"entity": map[string]interface{}{
						"type":        "string",
						"description": "The entity name (for 'add' and 'get' actions) or search query (for 'search' action). This parameter is required for all actions.",
					},
					"relation": map[string]interface{}{
						"type":        "string",
						"description": "The relation type (required for 'add' action). Examples: 'works_at', 'member_of', 'collaborates_with', 'located_in'.",
					},
					"value": map[string]interface{}{
						"type":        "string",
						"description": "The observation value (required for 'add' action). This describes what the entity is related to through the specified relation.",
					},
				},
				"required": []string{"action", "entity"},
				"anyOf": []interface{}{
					map[string]interface{}{
						"properties": map[string]interface{}{
							"action": map[string]interface{}{
								"const": "add",
							},
						},
						"required": []string{"relation", "value"},
					},
				},
			},
		},
	}
}
