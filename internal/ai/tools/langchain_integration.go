// Package tools provides LangChain tool integration for entity management operations.
// This package implements the LangChain tool interface with OpenAI function calling
// support for memory graph operations.
//
// # Architecture Overview
//
// The package provides a complete tool integration system that bridges LangChain's
// tool interface with the existing MemoryGraph interface, enabling AI agents to
// perform knowledge graph operations through natural language tool calls.
//
// # Core Components
//
//   - LangChainToolRegistry: Singleton registry for managing LangChain tools
//   - LangChainTool: Interface for LangChain-compatible tool implementations
//   - ToolExecutor: Engine for executing tool calls with repository integration
//   - EntityManagementTools: Four core tools for knowledge graph operations
//
// # Tool Definitions
//
// The package implements four primary tools corresponding to MemoryGraph operations:
//
//   - search_entities: Find entities using natural language queries
//   - add_observations: Record new observations about entities
//   - create_knowledge: Establish new entities and relationships
//   - query_graph: Perform complex graph traversal and relationship queries
//
// # Integration Patterns
//
//   - Singleton registry pattern following internal/ai/core/registry.go
//   - Structured logging using pkg/logging package
//   - Configuration integration via pkg/config
//   - Repository pattern integration with models.Repository
//   - Context-aware operations with proper cancellation support
//   - Thread-safe operations using sync.RWMutex
//
// # Error Handling
//
// The package defines specific error types for tool operations:
//
//   - ErrToolNotFound: Tool is not registered in the system
//   - ErrInvalidParameters: Tool call parameters are invalid or missing
//   - ErrExecutionFailed: Tool execution failed due to runtime errors
//
// # Usage Example
//
//	// Initialize the tool registry
//	registry := tools.GetLangChainToolRegistry()
//
//	// Create tool executor with repository
//	executor, err := tools.NewToolExecutor(repo)
//	if err != nil {
//		return fmt.Errorf("failed to create tool executor: %w", err)
//	}
//
//	// Execute a tool call
//	result, err := executor.ExecuteTool(ctx, "search_entities", map[string]interface{}{
//		"query": "machine learning researchers",
//		"entity_type": "person",
//		"limit": 10,
//	})
//	if err != nil {
//		return fmt.Errorf("tool execution failed: %w", err)
//	}
//
//	// Get OpenAI tool definitions for function calling
//	tools := registry.GetOpenAITools()
//	response, err := llm.GenerateContent(ctx, messages, llms.WithTools(tools))
package tools

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/agents/aletheia"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/skills"
	"github.com/hornwind/tg-harness/internal/ai/tools/attachfiles"
	"github.com/hornwind/tg-harness/internal/ai/tools/contextstatus"
	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	"github.com/hornwind/tg-harness/internal/ai/tools/filesystem"
	"github.com/hornwind/tg-harness/internal/ai/tools/imageagent"
	"github.com/hornwind/tg-harness/internal/ai/tools/imagegeneration"
	"github.com/hornwind/tg-harness/internal/ai/tools/mcpintegration"
	"github.com/hornwind/tg-harness/internal/ai/tools/memorygraph"
	"github.com/hornwind/tg-harness/internal/ai/tools/orchestrator"
	"github.com/hornwind/tg-harness/internal/ai/tools/scheduler"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendmessage"
	"github.com/hornwind/tg-harness/internal/ai/tools/sequentialthinking"
	"github.com/hornwind/tg-harness/internal/ai/tools/shell"
	"github.com/hornwind/tg-harness/internal/ai/tools/tasktool"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/internal/ai/tools/vision"
	"github.com/hornwind/tg-harness/internal/ai/tools/websearch"
	"github.com/hornwind/tg-harness/internal/cron"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/internal/wiki/linter"
	"github.com/hornwind/tg-harness/internal/wiki/query"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	toolstmc "github.com/hornwind/tg-harness/pkg/langchaingo/tools"
	"github.com/hornwind/tg-harness/pkg/logging"
	"go.etcd.io/bbolt"
)

// langchaingoToolAdapter wraps a LangChainTool to implement langchaingo's tools.Tool interface.
// This is used internally to adapt our tools for the aletheia agent system.
type langchaingoToolAdapter struct {
	tool LangChainTool
}

// Name returns the tool's name.
func (a *langchaingoToolAdapter) Name() string {
	return a.tool.Name()
}

// Description returns the tool's description.
func (a *langchaingoToolAdapter) Description() string {
	return a.tool.Description()
}

// Call executes the tool with the given input.
func (a *langchaingoToolAdapter) Call(ctx context.Context, input string) (string, error) {
	return a.tool.Call(ctx, input)
}

// GetOpenAISchema returns the OpenAI function calling schema for the wrapped tool.
// This method enables lcgagent.Agent to use the correct tool schema instead of
// falling back to the generic __arg1 schema.
func (a *langchaingoToolAdapter) GetOpenAISchema() llms.Tool {
	return a.tool.GetOpenAISchema()
}

// aletheiaExcludedToolNames are withheld from Aletheia agents at the tool
// provider boundary: the graph memory tools execute only in the main
// conversation, and the verification loop runs a non-main scope.
var aletheiaExcludedToolNames = []string{
	// Image generation can start billed provider work; the verification
	// loop runs a non-main scope and must not see it.
	"image_generation",
	"add_memory",
	"search_nodes",
	"search_memory_facts",
	"get_episodes",
	"delete_entity_edge",
	"get_episode_entities",
	"delete_episode",
	"add_triplet",
	"delete_entity_node",
}

// aletheiaTools adapts the live registry for the Aletheia tool provider,
// skipping excluded names before lazy factories are resolved.
func (te *ToolExecutor) aletheiaTools() []toolstmc.Tool {
	toolNames := te.registry.ListTools()
	result := make([]toolstmc.Tool, 0, len(toolNames))
	for _, name := range toolNames {
		if slices.Contains(aletheiaExcludedToolNames, name) {
			continue
		}
		tool, err := te.registry.GetTool(name)
		if err != nil {
			continue
		}
		result = append(result, &langchaingoToolAdapter{tool})
	}
	return result
}

var (
	// Global LangChain tool registry instance
	globalLangChainToolRegistry *LangChainToolRegistry

	// once ensures the global registry is initialized only once
	once sync.Once

	// Package logger
	log = logging.GetLogger()
)

// Define specific error types for tool operations
var (
	// ErrToolNotFound is returned when a requested tool is not registered
	ErrToolNotFound = fmt.Errorf("tool not found")

	// ErrInvalidParameters is returned when tool parameters are invalid
	ErrInvalidParameters = fmt.Errorf("invalid tool parameters")

	// ErrExecutionFailed is returned when tool execution fails
	ErrExecutionFailed = fmt.Errorf("tool execution failed")
)

// ToolExecutionError wraps execution errors with tool context.
//
// This error type provides additional context about which tool failed and why.
// It implements both error and unwrapper interfaces for proper error handling.
//
// # Usage
//
// Wrap execution errors with tool context:
//
//	return "", &ToolExecutionError{
//		ToolName: toolName,
//		Err:      fmt.Errorf("invalid argument 'limit': must be positive"),
//	}
//
// # Checking Error Type
//
// Use errors.As() to check for ToolExecutionError:
//
//	var execErr *ToolExecutionError
//	if errors.As(err, &execErr) {
//		log.Printf("Tool %s failed: %v", execErr.ToolName, execErr.Err)
//	}
type ToolExecutionError struct {
	// ToolName is the name of the tool that failed
	ToolName string

	// Err is the underlying error that caused the execution failure
	Err error
}

// Error returns a formatted error message including tool name and error details.
func (e *ToolExecutionError) Error() string {
	return fmt.Sprintf("tool execution failed for '%s': %v", e.ToolName, e.Err)
}

// Unwrap returns the underlying error for use with errors.Is() and errors.As().
func (e *ToolExecutionError) Unwrap() error {
	return e.Err
}

// LangChainTool defines the interface for all tools in this system.
// It directly implements LangChain's tools.Tool interface with extended methods.
type LangChainTool interface {
	// LangChain's tools.Tool methods (core interface)
	Name() string
	Description() string
	Call(ctx context.Context, input string) (string, error)

	// Extended methods for OpenAI integration
	GetOpenAISchema() llms.Tool
	ValidateParameters(params map[string]interface{}) error
	HasRequestScopedState() bool
}

// ToolFactory enables deferred tool creation for breaking circular dependencies.
// The factory pattern allows tools to be registered without being instantiated
// immediately, enabling lazy initialization and dependency injection via closures.
type ToolFactory func() (LangChainTool, error)

// LangChainToolRegistry manages LangChain tool instances with thread-safe operations.
// This follows the singleton registry pattern used in internal/ai/core/registry.go
type LangChainToolRegistry struct {
	// tools stores the registered tools by name
	tools map[string]LangChainTool

	// factories stores tool factory functions for deferred tool creation
	factories map[string]ToolFactory

	// mu protects concurrent access to the tools and factories maps
	mu sync.RWMutex
}

// NewLangChainToolRegistry creates a new LangChain tool registry instance
func NewLangChainToolRegistry() *LangChainToolRegistry {
	return &LangChainToolRegistry{
		tools:     make(map[string]LangChainTool),
		factories: make(map[string]ToolFactory),
	}
}

// GetLangChainToolRegistry returns the global LangChain tool registry singleton instance.
// This method uses sync.Once to ensure the registry is initialized only once,
// even when called from multiple goroutines concurrently.
func GetLangChainToolRegistry() *LangChainToolRegistry {
	once.Do(func() {
		globalLangChainToolRegistry = NewLangChainToolRegistry()
		log.Info("global LangChain tool registry created")
	})
	return globalLangChainToolRegistry
}

// RegisterTool registers a new LangChain tool with the registry.
// If a tool with the same name already exists, it will be overwritten with
// a warning log entry.
func (tr *LangChainToolRegistry) RegisterTool(tool LangChainTool) error {
	if tool == nil {
		return fmt.Errorf("cannot register nil tool")
	}

	name := tool.Name()
	if name == "" {
		return fmt.Errorf("tool name cannot be empty")
	}

	tr.mu.Lock()
	defer tr.mu.Unlock()

	if _, exists := tr.tools[name]; exists {
		log.Warnf("tool %s already exists, overwriting", name)
	}

	tr.tools[name] = tool
	log.Infof("tool %s registered successfully", name)
	return nil
}

// RegisterToolFactory registers a factory for deferred tool creation.
// Factories allow tools to be created on-demand with full control over
// initialization and dependency injection. The factory is NOT executed
// at registration time - it will only be called when the tool is requested.
func (tr *LangChainToolRegistry) RegisterToolFactory(name string, factory ToolFactory) error {
	if factory == nil {
		return fmt.Errorf("cannot register nil factory")
	}
	if name == "" {
		return fmt.Errorf("factory name cannot be empty")
	}

	tr.mu.Lock()
	defer tr.mu.Unlock()

	if _, exists := tr.factories[name]; exists {
		log.Warnf("tool factory %s already exists, overwriting", name)
	}

	// Check if tool (not factory) exists with same name and remove it
	if _, exists := tr.tools[name]; exists {
		log.Warnf("tool %s exists, deleting and replacing with factory", name)
		delete(tr.tools, name)
	}

	tr.factories[name] = factory
	log.Infof("tool factory %s registered successfully", name)
	return nil
}

// GetTool retrieves a tool by name, resolving factories if needed.
// This method implements the double-checked locking pattern for efficient
// concurrent access. First attempts to retrieve from cache with a read lock.
// If not found, checks for a registered factory to create the tool on-demand.
func (tr *LangChainToolRegistry) GetTool(name string) (LangChainTool, error) {
	if name == "" {
		return nil, fmt.Errorf("tool name cannot be empty")
	}

	// First check: read lock for cache lookup
	tr.mu.RLock()
	tool, exists := tr.tools[name]
	if exists {
		tr.mu.RUnlock()
		log.Debugf("tool %s retrieved successfully", name)
		return tool, nil
	}

	// Tool not in cache, check for factory
	factory, hasFactory := tr.factories[name]

	if !hasFactory {
		tr.mu.RUnlock()
		log.Debugf("tool %s not found", name)
		return nil, fmt.Errorf("%w: %s", ErrToolNotFound, name)
	}

	tr.mu.RUnlock()

	// Acquire write lock for tool creation and caching
	tr.mu.Lock()
	defer tr.mu.Unlock()

	// Double-check: another goroutine might have created it while we waited
	if tool, exists := tr.tools[name]; exists {
		log.Debugf("Tool '%s' found in cache after lock acquisition", name)
		return tool, nil
	}

	// Create tool via factory
	log.Infof("Creating tool '%s' via factory", name)
	createdTool, err := factory()

	if err != nil {
		log.WithError(err).WithString("tool", name).Error("Failed to create tool via factory")
		return nil, fmt.Errorf("factory failed for tool '%s': %w", name, err)
	}

	if createdTool == nil {
		return nil, fmt.Errorf("factory returned nil tool for '%s'", name)
	}

	// Cache the created tool
	tr.tools[name] = createdTool
	delete(tr.factories, name)
	log.Debugf("Tool '%s' created and cached successfully", name)

	return createdTool, nil
}

// ListTools returns all registered LangChain tool names
func (tr *LangChainToolRegistry) ListTools() []string {
	tr.mu.RLock()
	defer tr.mu.RUnlock()

	toolNames := make([]string, 0, len(tr.tools))
	for name := range tr.tools {
		toolNames = append(toolNames, name)
	}
	// Deterministic emission: map iteration order is randomized per call, and
	// consumers downstream build wire payloads from this order; sort so the
	// array is a pure function of the registered set.
	slices.Sort(toolNames)

	// log.Debugf("listed %d tools: %v", len(toolNames), toolNames)
	return toolNames
}

// GetOpenAITools returns all tool schemas, resolving factories first.
// This method performs lazy initialization by resolving all registered factories,
// caching the resulting tools, and then generating OpenAI schemas for all tools.
func (tr *LangChainToolRegistry) GetOpenAITools() []llms.Tool {
	tr.mu.Lock()
	defer tr.mu.Unlock()

	// Resolve all pending factories
	for name, factory := range tr.factories {
		log.WithString("tool_name", name).Info("resolving tool factory for GetOpenAITools")

		tool, err := factory()
		if err != nil {
			log.WithString("tool", name).WithError(err).Error("Failed to resolve tool factory")
			continue
		}

		if tool == nil {
			log.WithString("tool", name).Error("tool factory returned nil")
			continue
		}

		tr.tools[name] = tool
		log.WithString("tool_name", name).Info("tool resolved successfully")
	}

	// Clear factories after resolution
	factoryCount := len(tr.factories)
	if factoryCount > 0 {
		for name := range tr.factories {
			delete(tr.factories, name)
		}
		log.WithInt("factories_cleared", factoryCount).Info("cleared resolved factories")
	}

	// Generate OpenAI schemas for all cached tools.
	// Collect keys, sort, then emit schemas in key order so repeated calls
	// produce identical arrays while the registry is unchanged.
	names := make([]string, 0, len(tr.tools))
	for name := range tr.tools {
		names = append(names, name)
	}
	slices.Sort(names)

	openAITools := make([]llms.Tool, 0, len(tr.tools))
	for _, name := range names {
		openAITools = append(openAITools, tr.tools[name].GetOpenAISchema())
	}

	log.WithInt("tool_count", len(openAITools)).Info("generated OpenAI tool definitions")
	return openAITools
}

// RemoveTool removes a LangChain tool from the registry
func (tr *LangChainToolRegistry) RemoveTool(name string) error {
	if name == "" {
		return fmt.Errorf("tool name cannot be empty")
	}

	tr.mu.Lock()
	defer tr.mu.Unlock()

	if _, exists := tr.tools[name]; !exists {
		return fmt.Errorf("%w: %s", ErrToolNotFound, name)
	}

	delete(tr.tools, name)
	log.Infof("tool %s removed successfully", name)
	return nil
}

// ToolExecutor handles the execution of LangChain tools with repository integration.
// This provides the bridge between LangChain tool calls and the existing MemoryGraph interface.
type ToolExecutor struct {
	repo        models.Repository
	registry    *LangChainToolRegistry
	memoryGraph memorygraph.MemoryGraph
	config      *config.Config

	// activeSet is a per-executor override of the FINAL deferred-tool set:
	// deferredTools reads it first and falls back to the package-level
	// active set, which is where production startup publishes via
	// toolsearch.SetActive. The field exists for per-executor injection
	// (tests); production never stores into it.
	activeSet atomic.Pointer[toolsearch.DeferredSet]

	// shellCloser releases the shell service's CRI connection at shutdown; nil
	// when the shell feature is disabled or no shell service was constructed.
	shellCloser io.Closer
}

// NewToolExecutor creates a new tool executor with the given repository
func NewToolExecutor(repo models.Repository) (*ToolExecutor, error) {
	if repo == nil {
		return nil, fmt.Errorf("repository cannot be nil")
	}

	registry := GetLangChainToolRegistry()
	config := config.GetConfig()

	executor := &ToolExecutor{
		repo:     repo,
		registry: registry,
		config:   config,
	}

	// Initialize tools
	if err := executor.initializeTools(); err != nil {
		return nil, fmt.Errorf("failed to initialize entity tools: %w", err)
	}

	log.Info("tool executor created successfully")
	return executor, nil
}

// SetMemoryGraph sets the MemoryGraph implementation for tool execution
func (te *ToolExecutor) SetMemoryGraph(mg memorygraph.MemoryGraph) {
	te.memoryGraph = mg
	log.Info("memory graph implementation set for tool executor")
}

// deferredTools returns the active deferred-tool set for schema emission:
// this executor's startup-finalized set when present, otherwise the
// package-level active set. nil means the feature is inactive and every
// schema path keeps its legacy byte-identical behavior.
func (te *ToolExecutor) deferredTools() *toolsearch.DeferredSet {
	if d := te.activeSet.Load(); d != nil {
		return d
	}
	return toolsearch.ActiveSet()
}

// deferredSchemas rebuilds the schema array for an active deferred set: the
// live eager schemas minus FINAL members (registry emission is name-sorted,
// and filtering preserves that order), with the discovery pair appended
// deterministically after them. The eager portion is recomputed from the
// live registry on every call so late handler registrations still appear;
// only deferred disclosure data comes from the frozen set.

// isDiscoveryPairName reports whether the name is one of the two discovery
// pair tools whose canonical declarations deferredSchemas appends itself.
func isDiscoveryPairName(name string) bool {
	return slices.Contains(discoveryPairOrder, name)
}

func deferredSchemas(d *toolsearch.DeferredSet, schemas []llms.Tool) []llms.Tool {
	eager := make([]llms.Tool, 0, len(schemas)+2)
	for _, schema := range schemas {
		// A schema without a function definition passes through untouched,
		// exactly as the legacy path emitted it.
		if schema.Function == nil {
			eager = append(eager, schema)
			continue
		}
		// The pair stays registered in the live registry so dispatch by name
		// keeps working; its canonical declarations are appended after this
		// loop, so the registry copies are dropped here to keep each name
		// exactly once in the array.
		if isDiscoveryPairName(schema.Function.Name) || d.IsDeferred(schema.Function.Name) {
			continue
		}
		eager = append(eager, schema)
	}
	return append(eager, d.PairDeclarations()...)
}

// GetToolSchemas returns tool schemas in OpenAI format with optional filtering.
// Without options, returns all registered tools (backward compatible).
// With options, filters tools based on include/exclude criteria.
//
// Filter logic:
//  1. If includeOnly is set, restrict to those tools only
//  2. Then remove any tools in exclude set
//
// Non-existent tool names are logged as warnings but don't cause errors.
//
// Example:
//
//	// All tools (backward compatible)
//	allTools := executor.GetToolSchemas()
//
//	// Only thinking tools for summarization
//	thinkingTools := executor.GetToolSchemas(
//	    tools.WithTools("sequentialthinking", "plan", "criticize"),
//	)
//
//	// All tools except image generation
//	filteredTools := executor.GetToolSchemas(
//	    tools.WithoutTools("image_generation"),
//	)
func (te *ToolExecutor) GetToolSchemas(opts ...ToolFilterOption) []llms.Tool {
	allTools := te.registry.GetOpenAITools()

	// When the deferred-tool feature is active, the eager portion is the
	// live registry minus FINAL membership with the discovery pair
	// appended; both retrieval paths filter identically, and the caller
	// options below still apply after the pair so an explicit exclusion can
	// remove it. Inactive, the array is untouched.
	if d := te.deferredTools(); d != nil {
		allTools = deferredSchemas(d, allTools)
	}

	// Backward compatibility: no options = return all tools
	if len(opts) == 0 {
		return allTools
	}

	// Apply filter options to configuration
	cfg := &toolFilterConfig{}
	for _, opt := range opts {
		opt(cfg)
	}

	// Build map of available tool names for O(1) lookup
	availableTools := make(map[string]llms.Tool, len(allTools))
	for _, tool := range allTools {
		availableTools[tool.Function.Name] = tool
	}

	// Log warnings for non-existent tools in includeOnly
	if cfg.includeOnly != nil {
		for name := range cfg.includeOnly {
			if _, exists := availableTools[name]; !exists {
				log.Warnf("WithTools: tool '%s' not found in registry", name)
			}
		}
	}

	// Excluding an absent tool is a documented no-op; keep this at debug level
	// so conditionally registered tools do not warn on every filtered call.
	for name := range cfg.exclude {
		if _, exists := availableTools[name]; !exists {
			log.WithString("tool", name).Debug("WithoutTools: tool not found in registry")
		}
	}

	// Apply filtering logic
	// Emit in ascending name order: iteration over availableTools is
	// randomized per call, and the filtered array reaches the wire.
	filteredNames := make([]string, 0, len(availableTools))
	for name := range availableTools {
		filteredNames = append(filteredNames, name)
	}
	slices.Sort(filteredNames)

	var result []llms.Tool
	for _, name := range filteredNames {
		tool := availableTools[name]
		// If includeOnly is set, restrict to those tools
		if cfg.includeOnly != nil {
			if !cfg.includeOnly[name] {
				continue
			}
		}
		// Then remove any tools in exclude set
		if cfg.exclude != nil && cfg.exclude[name] {
			continue
		}
		result = append(result, tool)
	}
	result = orderDiscoveryPairLast(result)

	log.WithInt("filtered_count", len(result)).
		WithInt("total_count", len(allTools)).
		Debug("Filtered tool schemas")

	return result
}

// discoveryPairOrder is the canonical closing order of the discovery pair:
// the no-options path appends exactly this sequence after the eager
// natives, so the filtered paths must close with it too or the delegate
// fork and cron surfaces would diverge from the main array after this
// function's alphabetical name sort.
var discoveryPairOrder = []string{"search_tools", "call_tool"}

// orderDiscoveryPairLast moves the discovery pair to the end of a filtered
// array in canonical order, leaving every other entry's relative order
// untouched. With the feature inactive no pair names occur and the array is
// returned as built.
func orderDiscoveryPairLast(tools []llms.Tool) []llms.Tool {
	pair := map[string]bool{}
	for _, name := range discoveryPairOrder {
		pair[name] = true
	}
	hasPair := false
	for _, tool := range tools {
		if tool.Function != nil && pair[tool.Function.Name] {
			hasPair = true
			break
		}
	}
	if !hasPair {
		return tools
	}
	ordered := make([]llms.Tool, 0, len(tools))
	for _, tool := range tools {
		if tool.Function == nil || !pair[tool.Function.Name] {
			ordered = append(ordered, tool)
		}
	}
	for _, want := range discoveryPairOrder {
		for _, tool := range tools {
			if tool.Function != nil && tool.Function.Name == want {
				ordered = append(ordered, tool)
			}
		}
	}
	return ordered
}

// GetFilteredToolSchemas returns tool schemas excluding the specified tool names.
// This is a convenience method that wraps GetToolSchemas with WithoutTools.
// It provides a simpler interface for packages that cannot import filter_options.go
// due to import cycles.
//
// Example:
//
//	// Get all tools except Task and aletheia
//	filteredTools := executor.GetFilteredToolSchemas("Task", "aletheia")
func (te *ToolExecutor) GetFilteredToolSchemas(excludeTools ...string) []llms.Tool {
	return te.GetToolSchemas(WithoutTools(excludeTools...))
}

// GetRepository returns the underlying repository for storage access.
// Used by tools that need to read chat context (e.g., agent tool fork_context).
func (te *ToolExecutor) GetRepository() models.Repository {
	return te.repo
}

// ProcessToolCall processes an OpenAI tool call and returns the result
func (te *ToolExecutor) ProcessToolCall(ctx context.Context, toolCall llms.ToolCall) (interface{}, error) {
	// Get tool from registry
	tool, err := te.registry.GetTool(toolCall.FunctionCall.Name)
	if err != nil {
		return nil, fmt.Errorf("tool not found: %w", err)
	}

	// Direct Call() invocation - JSON string passed directly
	resultJSON, err := tool.Call(ctx, toolCall.FunctionCall.Arguments)
	if err != nil {
		return nil, fmt.Errorf("tool execution failed: %w", err)
	}

	// Decode the result for callers without routing JSON numbers through
	// float64: UseNumber keeps each numeric literal exact. The second Decode
	// preserves the single-value strictness json.Unmarshal had, so trailing
	// non-whitespace content still falls back to the raw result.
	dec := json.NewDecoder(strings.NewReader(resultJSON))
	dec.UseNumber()
	var result any
	if err := dec.Decode(&result); err != nil {
		return resultJSON, nil //nolint:nilerr // Tools may return plain text; decoding failure preserves the raw successful result.
	}
	var trailing any
	if err := dec.Decode(&trailing); !errors.Is(err, io.EOF) {
		return resultJSON, nil //nolint:nilerr // Trailing non-whitespace content preserves the raw successful result.
	}

	return result, nil
}

// resolveVisionFetchConfig returns the vision URL-fetch user agent and download
// timeout, applying hardcoded fallbacks for empty or invalid config. A blank or
// whitespace-only user agent falls back to a bot-identifying string; a zero or
// negative timeout falls back to 30 seconds.
func resolveVisionFetchConfig(cfg *config.Config) (string, time.Duration) {
	userAgent := cmp.Or(strings.TrimSpace(cfg.VisionFetchUserAgent), "Mozilla/5.0 (compatible; VisionTool/1.0)")
	seconds := cfg.VisionFetchTimeoutSeconds
	if seconds <= 0 {
		seconds = 30
	}
	return userAgent, time.Duration(seconds) * time.Second
}

// initializeTools creates and registers the core tools
func (te *ToolExecutor) initializeTools() error {
	// Image generation configuration: startup validation owns the
	// enabled-and-incomplete failure. The executor only registers the tool
	// when the nested section is enabled; otherwise neither the adapter nor
	// the tool is constructed.
	imageGenConfig := te.config.GetImageGenerationConfig()
	filesystemConfig := te.config.GetFilesystemConfig()

	// Vision URL-fetch configuration: read the two flat config fields with
	// hardcoded fallbacks, then pass them to the vision tool constructor.
	visionFetchUserAgent, visionFetchTimeout := resolveVisionFetchConfig(te.config)

	// Create entity management tools
	entityTools := []LangChainTool{
		// memorygraph.NewSearchEntitiesTool(te.memoryGraph),
		// memorygraph.NewAddObservationsTool(te.memoryGraph),
		// memorygraph.NewCreateKnowledgeTool(te.memoryGraph),
		// memorygraph.NewQueryGraphTool(te.memoryGraph),
		sequentialthinking.NewSequentialThinkingTool(),
		// thinkingtool.NewPlanTool(),
		// thinkingtool.NewCriticizeTool(),
		websearch.NewWebSearchTool(),
		// context_status: reports this execution's context utilization.
		// Stateless adapter; the mutable observation and watermark live on
		// the execution-bound tracker read from the call context.
		contextstatus.New(),
		sendmessage.New(),
		// vision_analyze: resolves its backend via GetBackendByPurpose(models.ModelPurposeVision).
		// A backend with purpose "vision" must be present in config (see internal/ai/core/fillregistry.go)
		// for the tool to function; otherwise Call returns an actionable "no vision model configured" error.
		vision.NewVisionTool(visionFetchUserAgent, visionFetchTimeout),
		// attach_files: registers attachments under the current request ID.
		// The constructor falls back to ./images when the configured
		// allowed-dirs list is empty. Subagent and orchestrator toolsets
		// exclude this tool by name in their own packages.
		attachfiles.NewAttachFilesTool(te.config.AttachFilesAllowedDirs, requeststate.GetSharedManager()),
	}

	if imageGenConfig.Enabled {
		imagesDir := te.config.ImagesDir
		if imagesDir == "" {
			imagesDir = "/tmp/generated_images"
		}
		// The raw image_generation_tool is private to the image agent; only
		// the main-facing image_generation tool is registered.
		rawTool := imagegeneration.NewImageGenerationTool(*imageGenConfig, imagesDir)
		entityTools = append(entityTools, imageagent.NewImageGenerationTool(imageagent.Config{
			RawTool:        rawTool,
			FetchUserAgent: visionFetchUserAgent,
			FetchTimeout:   visionFetchTimeout,
			Pool:           agentpool.GetManager().Pool(),
			QueueSource:    queuepool.GetQueuePool(),
		}))
	}

	var filesystemService *filesystem.Service
	if filesystemConfig.Enabled {
		filesystemService = filesystem.NewService(filesystemConfig.AllowedDirectories)
		groups := [][]filesystem.Tool{
			filesystem.NewReadTools(filesystemService),
			filesystem.NewSearchTools(filesystemService),
			filesystem.NewWriteTools(filesystemService),
		}
		for _, group := range groups {
			for _, tool := range group {
				entityTools = append(entityTools, tool)
			}
		}
	}

	// Register all tools in LangChainToolRegistry
	for _, tool := range entityTools {
		if err := te.registry.RegisterTool(tool); err != nil {
			return fmt.Errorf("failed to register tool %s: %w", tool.Name(), err)
		}
	}

	log.Infof("registered %d tools in LangChainToolRegistry", len(entityTools))

	// Native shell tools are constructed and registered only when explicitly
	// enabled. A disabled section is a complete no-op: no validation, CRI
	// connection, startup recovery, or registration happens.
	if err := te.registerShellTools(filesystemService); err != nil {
		return err
	}

	// Register delegate_task tool for synchronous subagent delegation
	// The delegate_task tool enables the main AI model to delegate a quick,
	// well-scoped task to a subagent and wait synchronously for its result.
	// It requires the executor reference for tool filtering and execution.
	delegateTaskTool := delegatetask.NewDelegateTaskTool(te)
	if err := te.registry.RegisterTool(delegateTaskTool); err != nil {
		return fmt.Errorf("failed to register tool %s: %w", delegateTaskTool.Name(), err)
	}
	log.Infof("registered delegate_task tool: %s", delegateTaskTool.Name())

	// Register the task tool group: one shared task list per chat, backed by
	// the chat's context bucket. Global singletons; per-chat behavior is
	// resolved from the request context inside each Call.
	for _, taskTool := range tasktool.NewTools(te.repo) {
		if err := te.registry.RegisterTool(taskTool); err != nil {
			return fmt.Errorf("failed to register tool %s: %w", taskTool.Name(), err)
		}
	}
	log.Infof("registered %d task tools in LangChainToolRegistry", len(tasktool.ToolNames))

	// Register the orchestrator surface: the agent tool spawns async
	// orchestration sessions; the two control tools share its state (the
	// semaphores, in-flight map, and crash-leak sweeper live in this single
	// construction). Reverting this block disables the feature cleanly -
	// all session state is in-memory.
	orchestratorTool := orchestrator.NewTool(te)
	if err := te.registry.RegisterTool(orchestratorTool); err != nil {
		return fmt.Errorf("failed to register tool %s: %w", orchestratorTool.Name(), err)
	}
	log.Infof("registered orchestrator agent tool: %s", orchestratorTool.Name())

	orchestratorStatusTool := orchestrator.NewStatusTool(orchestratorTool)
	if err := te.registry.RegisterTool(orchestratorStatusTool); err != nil {
		return fmt.Errorf("failed to register tool %s: %w", orchestratorStatusTool.Name(), err)
	}
	log.Infof("registered orchestrator status tool: %s", orchestratorStatusTool.Name())

	orchestratorStopTool := orchestrator.NewStopTool(orchestratorTool)
	if err := te.registry.RegisterTool(orchestratorStopTool); err != nil {
		return fmt.Errorf("failed to register tool %s: %w", orchestratorStopTool.Name(), err)
	}
	log.Infof("registered orchestrator stop tool: %s", orchestratorStopTool.Name())

	// Register schedule_reminder tool
	// Create adapter to bridge models.Repository to scheduler.Repository interface
	reminderTool := scheduler.NewTool(
		&schedulerRepoAdapter{repo: te.repo},
		cron.GetTriggerChan(),
	)
	if err := te.registry.RegisterTool(reminderTool); err != nil {
		return fmt.Errorf("failed to register tool %s: %w", reminderTool.Name(), err)
	}
	log.Infof("registered schedule_reminder tool: %s", reminderTool.Name())

	// Register load_skill tool for dynamic skill loading
	// This tool enables the AI to load specialized knowledge modules on-demand
	loadSkillTool := skills.NewLoadSkillTool(skills.GetLoader(), te.repo)
	if err := te.registry.RegisterTool(loadSkillTool); err != nil {
		return fmt.Errorf("failed to register tool %s: %w", loadSkillTool.Name(), err)
	}
	log.Infof("tool %s registered successfully", loadSkillTool.Name())

	// Register aletheia tool if enabled
	if te.config.GetAletheiaConfig().Enabled {
		aletheiaTool := aletheia.NewTool(te.config.GetAletheiaConfig())
		if err := te.registry.RegisterTool(aletheiaTool); err != nil {
			return fmt.Errorf("failed to register tool %s: %w", aletheiaTool.Name(), err)
		}
		log.Infof("registered aletheia tool: %s", aletheiaTool.Name())
	}

	// Initialize MCP servers if enabled using bridge function to avoid import cycle
	initializedServers, err := mcpintegration.InitializeFromConfig(te.config.MCP)
	if err != nil {
		log.WithError(err).Warn("Failed to initialize some MCP servers")
	}
	if len(initializedServers) > 0 {
		log.Infof("Initialized %d MCP servers: %v", len(initializedServers), initializedServers)
	} else if te.config.MCP.Enabled {
		log.Warn("No MCP servers were successfully initialized")
	}

	// Register individual MCP tools from successfully initialized servers
	registry := mcpintegration.GetMCPClientRegistry()
	for _, serverName := range initializedServers {
		client, err := registry.Get(serverName)
		if err != nil {
			log.WithError(err).WithString("server", serverName).Warn("Failed to get MCP client")
			continue
		}

		// Bound the startup ListTools call so a hung MCP server cannot
		// block bot startup. Skip this server's tools on timeout or error;
		// init continues with the remaining servers.
		serverCfg := te.config.MCP.Servers[serverName]
		listToolsCtx, listToolsCancel := context.WithTimeout(
			context.Background(), serverCfg.GetTimeout())
		mcpTools, err := client.ListTools(listToolsCtx)
		listToolsCancel()
		if err != nil {
			log.WithString("component", "mcp").
				WithString("server", serverName).
				WithError(err).
				Warn("MCP startup ListTools failed or timed out; skipping this server's tools")
			continue
		}

		for _, mcpTool := range mcpTools {
			adapter := mcpintegration.NewMCPToolAdapter(client, mcpTool)
			if err := te.registry.RegisterTool(adapter); err != nil {
				log.WithError(err).
					WithString("server", serverName).
					WithString("tool", mcpTool.Name).
					Warn("Failed to register MCP tool")
			}
		}

		log.WithString("server", serverName).
			WithInt("count", len(mcpTools)).
			Info("Registered MCP tools")
	}

	// Tool provider for aletheia agents: the live registry minus the
	// main-conversation-only tools, accessed via GetAllTools().
	aletheia.SetToolProvider(te.aletheiaTools)
	log.Info("tool provider configured for aletheia agents")

	// Register wiki tools
	wikiLinter := linter.NewLinter()
	if err := te.registry.RegisterTool(wikiLinter); err != nil {
		return fmt.Errorf("failed to register tool %s: %w", wikiLinter.Name(), err)
	}
	log.Infof("registered wiki linter tool: %s", wikiLinter.Name())

	wikiQuery := query.NewQuery()
	if err := te.registry.RegisterTool(wikiQuery); err != nil {
		return fmt.Errorf("failed to register tool %s: %w", wikiQuery.Name(), err)
	}
	log.Infof("registered wiki query tool: %s", wikiQuery.Name())
	query.SetToolProvider(NewWikiQueryProvider(te))

	// Deferred-tool finalization runs only after every ordinary registration
	// above, including the wiki builtins and lazy factory resolution. A
	// disabled feature is a full no-op: legacy arrays and contexts.
	runToolSearchStartup(te, log)

	// Warn when a still-configured external shell server registers legacy
	// tool names, independently of whether native shell tools are enabled.
	warnLegacyShellTools()

	return nil
}

// legacyShellToolPrefix is the external MCP shell tool name prefix. This
// detector literal is the single production occurrence of the prefix.
const legacyShellToolPrefix = "mcp_shell_"

// registerShellTools constructs and registers the two native shell tools when
// the raw shell configuration is enabled, attempts bounded startup recovery,
// and stores the service closer for executor teardown.
func (te *ToolExecutor) registerShellTools(filesystemService *filesystem.Service) error {
	shellConfig := te.config.GetShellConfig()
	if shellConfig == nil || !shellConfig.Enabled {
		return nil
	}
	effective, err := shellConfig.Effective()
	if err != nil {
		return fmt.Errorf("failed to resolve shell configuration: %w", err)
	}
	service, err := shell.NewService(shell.ServiceOptions{
		Config:     effective,
		Filesystem: filesystemService,
		BotID:      GetBotID(),
	})
	if err != nil {
		return err
	}

	tools := shell.NewTools(service)
	registered := make([]string, 0, len(tools))
	for _, tool := range tools {
		if err := te.registry.RegisterTool(tool); err != nil {
			for _, name := range registered {
				_ = te.RemoveTool(name)
			}
			_ = service.Close()
			return fmt.Errorf("failed to register tool %s: %w", tool.Name(), err)
		}
		registered = append(registered, tool.Name())
	}

	te.shellCloser = service
	te.startShellService(service)
	return nil
}

// startShellService runs the bounded startup recovery synchronously and logs
// the outcome. Failures never abort initialization: tools stay registered and
// the next authorized valid execute_command retries recovery.
func (te *ToolExecutor) startShellService(service *shell.Service) {
	if err := service.Startup(context.Background()); err != nil {
		log.WithString("component", "shell").
			WithString("stage", "startup").
			WithString("outcome", "failed").
			WithError(err).
			Warn("shell startup check failed; shell tools remain registered and the next authorized valid execute_command will retry")
		return
	}
	log.WithString("component", "shell").
		WithString("stage", "startup").
		WithString("outcome", "success").
		Info("shell startup check succeeded; shell tools are available and ready")
}

// warnLegacyShellTools logs one structured warning when legacy external MCP
// shell tool names are still registered. It never fails initialization or
// removes tools.
func warnLegacyShellTools() {
	legacyNames := make([]string, 0)
	for _, name := range GetLangChainToolRegistry().ListTools() {
		if strings.HasPrefix(name, legacyShellToolPrefix) {
			legacyNames = append(legacyNames, name)
		}
	}
	if len(legacyNames) == 0 {
		return
	}
	slices.Sort(legacyNames)
	log.WithString("component", "shell").
		WithInt("count", len(legacyNames)).
		WithAny("tools", legacyNames).
		Warn("legacy MCP shell tools still registered; retire the external MCP shell server and stale tool-search overrides")
}

// wikiQueryProvider adapts a ToolExecutor for the wiki query surface. The
// schema view is the complete live registry minus the caller-passed
// exclusions - the pre-deferral-feature wiki behavior - so permitted
// deferred tools stay visible to wiki agents as eager native
// declarations. It never engages the deferral-filtered schema path and
// never appends the discovery pair. Dispatch delegates to the wrapped
// executor unchanged, preserving its decode-once result handling.
type wikiQueryProvider struct {
	executor *ToolExecutor
}

// NewWikiQueryProvider wraps the executor for injection as the wiki query
// tool provider at initializeTools time.
func NewWikiQueryProvider(te *ToolExecutor) *wikiQueryProvider {
	return &wikiQueryProvider{executor: te}
}

func (p *wikiQueryProvider) GetFilteredToolSchemas(excludeTools ...string) []llms.Tool {
	allTools := p.executor.registry.GetOpenAITools()
	excludeSet := make(map[string]bool, len(excludeTools))
	for _, name := range excludeTools {
		excludeSet[name] = true
	}
	var filtered []llms.Tool
	for _, tool := range allTools {
		if tool.Function != nil && !excludeSet[tool.Function.Name] {
			filtered = append(filtered, tool)
		}
	}
	return filtered
}

func (p *wikiQueryProvider) ProcessToolCall(ctx context.Context, toolCall llms.ToolCall) (any, error) {
	return p.executor.ProcessToolCall(ctx, toolCall)
}

// dbHolder is the storage surface the summary cache needs. The concrete
// bbolt repository exposes it; the models.Repository interface does not, so
// the startup resolves it through a structural assertion.
type dbHolder interface {
	GetDB() *bbolt.DB
}

// registryNameResolver answers the call_tool bridge's registry-membership
// check over the live registry's resolved name list.
type registryNameResolver struct {
	executor *ToolExecutor
}

func (r registryNameResolver) Resolve(name string) bool {
	return slices.Contains(r.executor.ListTools(), name)
}

// pairToolCore is the execution surface both discovery-pair tools expose;
// pairTool supplies the two registry-shape methods around it. Argument
// validation lives inside each tool's Call (rejections come back as ok:false
// result envelopes, never Go errors), and neither tool holds
// request-scoped state.
type pairToolCore interface {
	Name() string
	Description() string
	Call(ctx context.Context, input string) (string, error)
	GetOpenAISchema() llms.Tool
}

type pairTool struct{ inner pairToolCore }

func (p pairTool) Name() string        { return p.inner.Name() }
func (p pairTool) Description() string { return p.inner.Description() }
func (p pairTool) Call(ctx context.Context, input string) (string, error) {
	return p.inner.Call(ctx, input)
}
func (p pairTool) GetOpenAISchema() llms.Tool                        { return p.inner.GetOpenAISchema() }
func (p pairTool) ValidateParameters(_ map[string]interface{}) error { return nil }
func (p pairTool) HasRequestScopedState() bool                       { return false }

// startupDeadline bounds the synchronous summary-resolution window. A
// variable over the package constant solely so the startup smoke test can
// run the production spawn path with an already-spent window; production
// always sees the full GenerationStartupDeadline.
var startupDeadline = toolsearch.GenerationStartupDeadline

// runToolSearchStartup finalizes the deferred-tool feature: derive the
// candidate list, resolve summaries (cache, generation, deterministic
// fallback), compute FINAL, publish the active set, and register the
// discovery pair only when FINAL is nonempty. A search result budget at
// or below the envelope reserve is restored to the default before FINAL
// is sized, and the same restored value reaches the runtime tool through
// the set's effective budget, so FINAL is not emptied and the pair
// registers.
func runToolSearchStartup(te *ToolExecutor, logger *logging.Logger) (toolsearch.ResolveStats, time.Duration) {
	start := time.Now()
	cfgRoot := config.GetConfig()
	if cfgRoot == nil {
		return toolsearch.ResolveStats{}, time.Since(start)
	}
	cfg := cfgRoot.GetToolSearchConfig()
	if cfg == nil || !cfg.Enabled {
		return toolsearch.ResolveStats{}, time.Since(start)
	}

	// The summary cache needs the bbolt handle behind the repository. When
	// the repository does not expose one, summaries resolve with a nil
	// store: no cache reads, no writes, startup continues normally.
	var store toolsearch.SummaryStore
	if holder, ok := te.repo.(dbHolder); ok {
		store = bboltstor.NewToolSummaryStore(bboltstor.NewRepository(holder.GetDB()))
	} else {
		logger.WithString("component", "toolsearch").
			Warn("tool summary cache unavailable: the repository does not expose a bbolt database; generated summaries will not persist across restarts")
	}

	// The candidate list is derived exactly once per startup and feeds
	// summary resolution and finalization identically, so the two cannot
	// diverge and every derivation warning fires a single time.
	cands := toolsearch.DeriveCandidates(te, *cfg)

	var gen *toolsearch.SummaryGenerator
	if llm, ok := toolsearch.ResolveSummaryBackend(); ok {
		gen = toolsearch.NewSummaryGenerator(llm)
	}
	genCtx, cancel := context.WithTimeout(context.Background(), startupDeadline)
	defer cancel()
	resolved, stats, skipped := toolsearch.ResolveSummaries(genCtx, store, gen, cands)

	set := toolsearch.Finalize(*cfg, cands, resolved, orchestrator.ExcludedTools())
	toolsearch.SetActive(set)
	if !set.IsEmpty() {
		// The pair registers only here, after finalization, so it can never
		// become a snapshot candidate (the never-deferrable set already
		// pins both names regardless).
		if err := te.registry.RegisterTool(pairTool{inner: toolsearch.NewSearchTool(set, toolsearch.NewLexicalSearcher(), *cfg, set.EffectiveResultBudget())}); err != nil {
			logger.WithString("component", "toolsearch").WithError(err).Error("failed to register search_tools")
		}
		if err := te.registry.RegisterTool(pairTool{inner: toolsearch.NewCallTool(set, te, registryNameResolver{executor: te})}); err != nil {
			logger.WithString("component", "toolsearch").WithError(err).Error("failed to register call_tool")
		}
	}

	elapsed := time.Since(start)
	logger.WithString("component", "toolsearch").
		WithInt("cache_hit", stats.CacheHit).
		WithInt("generated", stats.Generated).
		WithInt("fallback", stats.Fallback).
		WithInt("skipped", stats.Skipped).
		WithInt64("duration_ms", elapsed.Milliseconds()).
		Info("toolsearch startup completed")

	// Boot listing: one Info line per tool so the active/deferred split is
	// human-readable. The gate must run before any deferred-name access: the
	// eligible-names accessor dereferences a nil set, and an empty FINAL is
	// already reported by the counts above. Reading the served array through
	// the no-options schema path regenerates the registry schemas once and
	// adds one adjacent Info line at this seam.
	if !set.IsEmpty() {
		for _, entry := range visibilityEntries(te.GetToolSchemas(), set) {
			if entry.kind == visibilityDeferred {
				logger.WithString("component", "toolsearch").
					WithString("name", entry.name).
					WithString("summary", entry.summary).
					Info("deferred tool")
				continue
			}
			logger.WithString("component", "toolsearch").
				WithString("name", entry.name).
				Info("active tool")
		}
	}

	// Deadline-skipped candidates finish in one bounded background pass that
	// persists cache records for the next restart; the live feature views
	// stay frozen for the process lifetime and process exit simply drops
	// the goroutine.
	if len(skipped) > 0 && gen != nil {
		logger.WithString("component", "toolsearch").
			WithInt("skipped", len(skipped)).
			Debug("toolsearch background continuation spawned")
		go func() {
			bgCtx, bgCancel := context.WithTimeout(context.Background(), toolsearch.GenerationBackgroundDeadline)
			defer bgCancel()
			toolsearch.ContinueSkippedSummaries(bgCtx, store, gen, skipped)
		}()
	}
	return stats, elapsed
}

// visibilityKind distinguishes the two blocks of the boot-time tool listing.
type visibilityKind string

const (
	visibilityActive   visibilityKind = "active"
	visibilityDeferred visibilityKind = "deferred"
)

// visibilityEntry is one line of the boot-time tool listing: an active tool
// name, or a deferred tool name with its resolved summary.
type visibilityEntry struct {
	kind    visibilityKind
	name    string
	summary string // deferred entries only
}

// visibilityEntries derives the ordered boot-time tool listing from the served
// schema array and the published deferred set: every served function name
// (the discovery pair included, FINAL members already removed by the array
// itself) as the name-sorted active block, then the name-sorted deferred
// block with each member's resolved summary. The served array is mirrored,
// never recomputed, so the listing cannot drift from what the executor
// serves. Callers must pass a non-nil set; the emission site checks the empty
// gate before calling.
func visibilityEntries(schemas []llms.Tool, set *toolsearch.DeferredSet) []visibilityEntry {
	active := make([]string, 0, len(schemas))
	for _, schema := range schemas {
		// A schema without a function definition is a legacy passthrough
		// entry with no name to list.
		if schema.Function == nil {
			continue
		}
		active = append(active, schema.Function.Name)
	}
	slices.Sort(active)

	deferred := set.Eligible(requeststate.ScopeMain)
	entries := make([]visibilityEntry, 0, len(active)+len(deferred))
	for _, name := range active {
		entries = append(entries, visibilityEntry{kind: visibilityActive, name: name})
	}
	for _, name := range deferred {
		entries = append(entries, visibilityEntry{
			kind:    visibilityDeferred,
			name:    name,
			summary: set.Summary(name),
		})
	}
	return entries
}

// GetTool returns a tool by name from the registry
func (te *ToolExecutor) GetTool(name string) (LangChainTool, error) {
	return te.registry.GetTool(name)
}

// GetOpenAISchemas exposes the registry's complete schema list with lazy
// factories resolved, for the toolsearch registry view.
func (te *ToolExecutor) GetOpenAISchemas() []llms.Tool {
	return te.registry.GetOpenAITools()
}

// GetToolView resolves one tool for the toolsearch registry view. The
// concrete LangChainTool returned by GetTool is assignable to ToolView, which
// is why this wrapper exists: Go method return types are invariant, and
// toolsearch cannot name LangChainTool without an import cycle.
func (te *ToolExecutor) GetToolView(name string) (toolsearch.ToolView, error) {
	return te.GetTool(name)
}

// Compile-time check: the executor is the cycle-free registry view consumed
// by the toolsearch package.
var _ toolsearch.RegistryView = (*ToolExecutor)(nil)

// ListTools returns all registered tool names
func (te *ToolExecutor) ListTools() []string {
	return te.registry.ListTools()
}

// RegisterTool registers a new LangChain tool with the executor's registry
func (te *ToolExecutor) RegisterTool(tool LangChainTool) error {
	return te.registry.RegisterTool(tool)
}

// RemoveTool removes a registered tool from the executor's registry.
// Startup-failure cleanup uses it to withdraw exactly the tools a failed
// feature registered; removing an absent name reports the registry's
// not-found error, which such callers treat as success.
func (te *ToolExecutor) RemoveTool(name string) error {
	return te.registry.RemoveTool(name)
}

// mcpCloseClients is the MCP teardown seam. Tests replace it to verify error
// joining with the shell closer deterministically.
var mcpCloseClients = func() error {
	return mcpintegration.GetMCPClientRegistry().CloseAll()
}

// Close releases shell CRI connections and closes MCP server connections. Both
// closers are attempted even when the first returns an error; workloads are
// left running for the next startup.
func (te *ToolExecutor) Close() error {
	var shellErr error
	if te.shellCloser != nil {
		shellErr = te.shellCloser.Close()
	}
	mcpErr := mcpCloseClients()
	switch {
	case shellErr != nil && mcpErr != nil:
		return errors.Join(shellErr, mcpErr)
	case shellErr != nil:
		return shellErr
	default:
		return mcpErr
	}
}

// schedulerRepoAdapter adapts models.Repository to scheduler.Repository interface.
// This adapter is needed because scheduler.Repository defines its own ContextBucket
// interface to avoid import cycles with the models package.
type schedulerRepoAdapter struct {
	repo models.Repository
}

// GetCtxBucket returns a ContextBucket adapter for the given bucket name.
// It uses GetRunBucket since CreateRun is now on RunBucket, not ContextBucket.
func (a *schedulerRepoAdapter) GetCtxBucket(bucketName string) (scheduler.ContextBucket, error) {
	runBucket, err := a.repo.GetRunBucket(bucketName)
	if err != nil {
		return nil, err
	}
	return &schedulerRunBucketAdapter{runBucket: runBucket}, nil
}

// schedulerRunBucketAdapter adapts models.RunBucket to scheduler.ContextBucket interface.
type schedulerRunBucketAdapter struct {
	runBucket models.RunBucket
}

// CreateRun creates a new run record using the underlying RunBucket.
func (a *schedulerRunBucketAdapter) CreateRun(run *cron.Run) error {
	return a.runBucket.CreateRun(run)
}
