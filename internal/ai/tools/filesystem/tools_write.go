package filesystem

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

const (
	toolCreateDirectory = "create_directory"
	toolWriteFile       = "write_file"
	toolMoveFile        = "move_file"
	toolEditFile        = "edit_file"
)

// NewWriteTools constructs the four write tools sharing one Service.
// Returned order is deterministic; all items implement Tool.
func NewWriteTools(service *Service) []Tool {
	return []Tool{
		&writeTool[string]{
			name:        toolCreateDirectory,
			description: "Create a new directory or ensure a directory exists. Creates all missing parent directories and succeeds silently when the directory already exists; fails when the path names an existing file, is outside the allowed directories, or is invalid. Only works within allowed directories.",
			hint:        `required string parameter "path"`,
			parameters: writeToolObjectSchema(map[string]any{
				"path": writeToolStringProperty("Path of the directory to create inside the allowed directories."),
			}, "path"),
			parse: writeParsePathParam(toolCreateDirectory),
			run: func(ctx context.Context, path string) (string, error) {
				return service.createDirectory(ctx, path)
			},
		},
		&writeTool[writeFileArgs]{
			name:        toolWriteFile,
			description: "Create a new file or completely overwrite an existing regular file with the provided content. Writes the UTF-8 content verbatim without changing line endings or adding a BOM, does not create missing parent directories, and rejects existing directories and special files. Only works within allowed directories.",
			hint:        `required string parameters "path" and "content"`,
			parameters: writeToolObjectSchema(map[string]any{
				"path":    writeToolStringProperty("Path of the regular file to write inside the allowed directories."),
				"content": writeToolStringProperty("Content to write to the file verbatim; may be an empty string."),
			}, "path", "content"),
			parse: writeParseWriteFileArgs,
			run: func(ctx context.Context, args writeFileArgs) (string, error) {
				return service.writeFile(ctx, args.path, args.content)
			},
		},
		&writeTool[writeMoveFileArgs]{
			name:        toolMoveFile,
			description: "Move or rename files and directories. Uses rename-overwrite semantics, so an existing destination file is overwritten; moving onto any existing destination directory (empty or not) fails, and cross-filesystem moves return an error. Directories can be moved, the destination parent directory is not created, and an allowed root directory or an ancestor of one cannot be moved or targeted; both source and destination must be within allowed directories.",
			hint:        `required string parameters "source" and "destination"`,
			parameters: writeToolObjectSchema(map[string]any{
				"source":      writeToolStringProperty("Source path of the file or directory to move inside the allowed directories."),
				"destination": writeToolStringProperty("Destination path inside the allowed directories; an existing destination file is overwritten, while an existing destination directory is rejected."),
			}, "source", "destination"),
			parse: writeParseMoveFileArgs,
			run: func(ctx context.Context, args writeMoveFileArgs) (string, error) {
				return service.moveFile(ctx, args.source, args.destination)
			},
		},
		&writeTool[editFileArgs]{
			name:        toolEditFile,
			description: "Make line-based edits to a regular UTF-8 text file, applying edits sequentially and returning a fenced unified diff in both dry-run and real runs. Exact text matches are replaced first, with a whitespace-tolerant line-wise fallback; replaceAll controls multiple matches and dryRun previews without writing. Requires an existing regular UTF-8 file and does not create missing files. Only works within allowed directories.",
			hint:        `required string "path", required array "edits" of objects with string fields "oldText" and "newText", and optional booleans "dryRun" and "replaceAll"`,
			parameters: writeToolObjectSchema(map[string]any{
				"path": writeToolStringProperty("Path of the regular UTF-8 text file to edit inside the allowed directories."),
				"edits": map[string]any{
					"type":        "array",
					"description": "Ordered edit operations applied sequentially to the file content.",
					"items": map[string]any{
						"type": "object",
						"properties": map[string]any{
							"oldText": writeToolStringProperty("Text to find and replace; must not be empty."),
							"newText": writeToolStringProperty("Replacement text; may be empty."),
						},
						"required": []string{"oldText", "newText"},
					},
				},
				"dryRun": map[string]any{
					"type":        "boolean",
					"description": "Preview the edits and return the fenced diff without modifying the file (default false).",
					"default":     false,
				},
				"replaceAll": map[string]any{
					"type":        "boolean",
					"description": "Replace all occurrences of each oldText instead of failing when multiple matches exist (default false).",
					"default":     false,
				},
			}, "path", "edits"),
			parse: writeParseEditFileArgs,
			run: func(ctx context.Context, args editFileArgs) (string, error) {
				return service.editFile(ctx, args.path, args.edits, args.dryRun, args.replaceAll)
			},
		},
	}
}

type writeTool[P any] struct {
	name        string
	description string
	hint        string
	parameters  map[string]any
	parse       func(map[string]any) (P, error)
	run         func(context.Context, P) (string, error)
}

func (t *writeTool[P]) Name() string { return t.name }

func (t *writeTool[P]) Description() string { return t.description }

func (t *writeTool[P]) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.name,
			Description: t.description,
			Parameters:  t.parameters,
		},
	}
}

func (t *writeTool[P]) ValidateParameters(params map[string]any) error {
	_, err := t.parseArguments(params)
	return err
}

func (t *writeTool[P]) HasRequestScopedState() bool { return false }

func (t *writeTool[P]) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, ok := requeststate.GetChatIDFromContext(ctx)
		if !ok {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	var params map[string]any
	if err := json.Unmarshal([]byte(input), &params); err != nil {
		return "", fmt.Errorf(
			"%s could not parse its JSON arguments: %v; fix the JSON syntax and retry with a JSON object matching the schema (%s)",
			t.name, err, t.hint,
		)
	}
	args, err := t.parseArguments(params)
	if err != nil {
		return "", err
	}
	output, err := t.run(ctx, args)
	if err != nil {
		return "", err
	}
	callResult = resultSuccess
	return output, nil
}

func (t *writeTool[P]) parseArguments(params map[string]any) (P, error) {
	var zero P
	if params == nil {
		return zero, fmt.Errorf(
			"%s: parameters cannot be nil; pass a JSON object matching the schema (%s) and retry",
			t.name, t.hint,
		)
	}
	return t.parse(params)
}

type writeFileArgs struct {
	path    string
	content string
}

type writeMoveFileArgs struct {
	source      string
	destination string
}

type editFileArgs struct {
	path       string
	edits      []editOperation
	dryRun     bool
	replaceAll bool
}

func writeParsePathParam(tool string) func(map[string]any) (string, error) {
	return func(params map[string]any) (string, error) {
		return writeRequireStringParam(tool, "path", params)
	}
}

func writeParseWriteFileArgs(params map[string]any) (writeFileArgs, error) {
	path, err := writeRequireStringParam(toolWriteFile, "path", params)
	if err != nil {
		return writeFileArgs{}, err
	}
	content, err := writeRequireStringParam(toolWriteFile, "content", params)
	if err != nil {
		return writeFileArgs{}, err
	}
	return writeFileArgs{path: path, content: content}, nil
}

func writeParseMoveFileArgs(params map[string]any) (writeMoveFileArgs, error) {
	source, err := writeRequireStringParam(toolMoveFile, "source", params)
	if err != nil {
		return writeMoveFileArgs{}, err
	}
	destination, err := writeRequireStringParam(toolMoveFile, "destination", params)
	if err != nil {
		return writeMoveFileArgs{}, err
	}
	return writeMoveFileArgs{source: source, destination: destination}, nil
}

func writeParseEditFileArgs(params map[string]any) (editFileArgs, error) {
	path, err := writeRequireStringParam(toolEditFile, "path", params)
	if err != nil {
		return editFileArgs{}, err
	}
	edits, err := writeParseEdits(params)
	if err != nil {
		return editFileArgs{}, err
	}
	dryRun, err := writeOptionalBoolParam(toolEditFile, "dryRun", params, false)
	if err != nil {
		return editFileArgs{}, err
	}
	replaceAll, err := writeOptionalBoolParam(toolEditFile, "replaceAll", params, false)
	if err != nil {
		return editFileArgs{}, err
	}
	return editFileArgs{
		path:       path,
		edits:      edits,
		dryRun:     dryRun,
		replaceAll: replaceAll,
	}, nil
}

func writeParseEdits(params map[string]any) ([]editOperation, error) {
	raw, exists := params["edits"]
	if !exists {
		return nil, fmt.Errorf(
			`%s: missing required parameter "edits"; provide a JSON array of objects with string fields "oldText" and "newText" and retry`,
			toolEditFile,
		)
	}
	var items []any
	switch values := raw.(type) {
	case []map[string]any:
		items = make([]any, len(values))
		for i := range values {
			items[i] = values[i]
		}
	case []any:
		items = values
	default:
		return nil, fmt.Errorf(
			`%s: parameter "edits" must be an array of objects with string fields "oldText" and "newText", got %T; provide a JSON array of edit objects and retry`,
			toolEditFile, raw,
		)
	}

	edits := make([]editOperation, 0, len(items))
	for i, item := range items {
		object, ok := item.(map[string]any)
		if !ok {
			return nil, fmt.Errorf(
				`%s: parameter "edits[%d]" must be an object with required string fields "oldText" and "newText", got %T; provide each edit as a JSON object and retry`,
				toolEditFile, i, item,
			)
		}
		oldText, err := writeRequireEditString(toolEditFile, i, "oldText", object)
		if err != nil {
			return nil, err
		}
		newText, err := writeRequireEditString(toolEditFile, i, "newText", object)
		if err != nil {
			return nil, err
		}
		if oldText == "" {
			return nil, fmt.Errorf(
				`%s: parameter "edits[%d].oldText" must not be empty; provide the non-empty text to find and replace (use newText for the replacement, including an empty string to delete) and retry`,
				toolEditFile, i,
			)
		}
		edits = append(edits, editOperation{oldText: oldText, newText: newText})
	}
	return edits, nil
}

func writeRequireStringParam(tool, name string, params map[string]any) (string, error) {
	raw, exists := params[name]
	if !exists {
		return "", fmt.Errorf(
			"%s: missing required parameter %q; provide a string value for %q and retry",
			tool, name, name,
		)
	}
	value, ok := raw.(string)
	if !ok {
		return "", fmt.Errorf(
			"%s: parameter %q must be a string, got %T; pass %q as a JSON string and retry",
			tool, name, raw, name,
		)
	}
	return value, nil
}

func writeRequireEditString(tool string, index int, field string, params map[string]any) (string, error) {
	raw, exists := params[field]
	if !exists {
		return "", fmt.Errorf(
			`%s: missing required parameter "edits[%d].%s"; provide a string value for %q in each edit and retry`,
			tool, index, field, field,
		)
	}
	value, ok := raw.(string)
	if !ok {
		return "", fmt.Errorf(
			`%s: parameter "edits[%d].%s" must be a string, got %T; pass %q as a JSON string and retry`,
			tool, index, field, raw, field,
		)
	}
	return value, nil
}

func writeOptionalBoolParam(tool, name string, params map[string]any, defaultValue bool) (bool, error) {
	raw, exists := params[name]
	if !exists {
		return defaultValue, nil
	}
	value, ok := raw.(bool)
	if !ok {
		return false, fmt.Errorf(
			"%s: parameter %q must be a boolean, got %T; pass true or false for %q and retry",
			tool, name, raw, name,
		)
	}
	return value, nil
}

func writeToolObjectSchema(properties map[string]any, required ...string) map[string]any {
	schema := map[string]any{
		"type":       "object",
		"properties": properties,
	}
	if len(required) > 0 {
		schema["required"] = required
	}
	return schema
}

func writeToolStringProperty(description string) map[string]any {
	return map[string]any{
		"type":        "string",
		"description": description,
	}
}
