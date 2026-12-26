package filesystem

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/big"
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

const (
	toolListAllowedDirectories = "list_allowed_directories"
	toolListDirectory          = "list_directory"
	toolListDirectoryWithSizes = "list_directory_with_sizes"
	toolDirectoryTree          = "directory_tree"
	toolDirectorySize          = "directory_size"
	toolGetFileInfo            = "get_file_info"
	toolReadFile               = "read_file"
	toolReadMultipleFiles      = "read_multiple_files"
	toolHeadFile               = "head_file"
	toolTailFile               = "tail_file"
	toolReadFileLines          = "read_file_lines"
)

const (
	readOutputFormatHumanReadable = "human-readable"
	readOutputFormatBytes         = "bytes"
)

// NewReadTools constructs the 11 read-only tools sharing one Service.
// Returned order is deterministic; all items implement Tool.
func NewReadTools(service *Service) []Tool {
	return []Tool{
		&readTool[struct{}]{
			name:        toolListAllowedDirectories,
			description: "List the canonical allowed directories that all filesystem tools are confined to. Read-only. Takes no parameters; returns \"Allowed directories:\" followed by one path per line, or an empty-list message when none are configured.",
			hint:        "no parameters, e.g. {}",
			parameters:  readObjectSchema(map[string]any{}),
			parse:       readParseNoArgs,
			run: func(ctx context.Context, _ struct{}) (string, error) {
				return service.listAllowedDirectories(ctx)
			},
		},
		&readTool[string]{
			name:        toolListDirectory,
			description: "List the immediate entries of a directory as [DIR] or [FILE] lines in filesystem order, including hidden entries. Read-only; the path must be an existing directory inside the allowed directories, and invalid UTF-8 names are replaced lossily.",
			hint:        `required string parameter "path"`,
			parameters: readObjectSchema(map[string]any{
				"path": readStringProperty("Path to the directory inside the allowed directories."),
			}, "path"),
			parse: readPathParamParser(toolListDirectory),
			run: func(ctx context.Context, path string) (string, error) {
				return service.listDirectory(ctx, path)
			},
		},
		&readTool[string]{
			name:        toolListDirectoryWithSizes,
			description: "List a directory's immediate entries sorted by name with [DIR] and [FILE] prefixes, human-readable sizes, and totals for files, directories, and total size. Read-only; the path must be an existing directory inside the allowed directories.",
			hint:        `required string parameter "path"`,
			parameters: readObjectSchema(map[string]any{
				"path": readStringProperty("Path to the directory inside the allowed directories."),
			}, "path"),
			parse: readPathParamParser(toolListDirectoryWithSizes),
			run: func(ctx context.Context, path string) (string, error) {
				return service.listDirectoryWithSizes(ctx, path)
			},
		},
		&readTool[readDirectoryTreeArgs]{
			name:        toolDirectoryTree,
			description: "Return a recursive JSON tree of a directory with each entry's name and type; directories always include a children array (possibly empty) and files omit it. Read-only; the path must be a directory inside the allowed directories. Optional max_depth limits traversal depth (0 lists nothing).",
			hint:        `required string parameter "path" and optional integer "max_depth" (minimum 0)`,
			parameters: readObjectSchema(map[string]any{
				"path":      readStringProperty("Path to the directory inside the allowed directories."),
				"max_depth": readNonNegativeIntProperty("Maximum traversal depth where the root's direct children are depth 1; omit for unlimited, or use 0 to list nothing."),
			}, "path"),
			parse: readParseDirectoryTreeArgs,
			run: func(ctx context.Context, args readDirectoryTreeArgs) (string, error) {
				return service.directoryTree(ctx, args.path, args.maxDepth)
			},
		},
		&readTool[readDirectorySizeArgs]{
			name:        toolDirectorySize,
			description: "Calculate the total size of all non-directory entries under a directory recursively, following in-root symlinks and guarding against cycles. Read-only; root_path must be a directory inside the allowed directories. output_format selects \"human-readable\" (default) or \"bytes\".",
			hint:        `required string parameter "root_path" and optional "output_format" ("human-readable" or "bytes")`,
			parameters: readObjectSchema(map[string]any{
				"root_path": readStringProperty("Path to the directory inside the allowed directories."),
				"output_format": map[string]any{
					"type":        "string",
					"description": "Output format: \"human-readable\" (default) or \"bytes\".",
					"enum":        []string{readOutputFormatHumanReadable, readOutputFormatBytes},
					"default":     readOutputFormatHumanReadable,
				},
			}, "root_path"),
			parse: readParseDirectorySizeArgs,
			run: func(ctx context.Context, args readDirectorySizeArgs) (string, error) {
				return service.directorySize(ctx, args.rootPath, args.outputFormat)
			},
		},
		&readTool[string]{
			name:        toolGetFileInfo,
			description: "Return size, created/modified/accessed timestamps, isDirectory, isFile, and octal permissions for a path. Read-only; follows in-root symlinks, works for the allowed root itself and any file type inside the allowed directories, and never opens special files.",
			hint:        `required string parameter "path"`,
			parameters: readObjectSchema(map[string]any{
				"path": readStringProperty("Path to the directory or file inside the allowed directories."),
			}, "path"),
			parse: readPathParamParser(toolGetFileInfo),
			run: func(ctx context.Context, path string) (string, error) {
				return service.getFileInfo(ctx, path)
			},
		},
		&readTool[readFileArgs]{
			name:        toolReadFile,
			description: "Read an entire regular UTF-8 text file inside the allowed directories. Read-only; directories and special files are rejected, invalid UTF-8 is an error, and no byte limit is applied. Optional with_line_numbers prefixes each line with a right-aligned 1-based line number.",
			hint:        `required string parameter "path" and optional boolean "with_line_numbers"`,
			parameters: readObjectSchema(map[string]any{
				"path": readStringProperty("Path to the regular file inside the allowed directories."),
				"with_line_numbers": map[string]any{
					"type":        "boolean",
					"description": "Prefix each line with a 1-based line number right-aligned to width 6 (default false).",
					"default":     false,
				},
			}, "path"),
			parse: readParseFileArgs,
			run: func(ctx context.Context, args readFileArgs) (string, error) {
				return service.readTextFile(ctx, args.path, args.withLineNumbers)
			},
		},
		&readTool[[]string]{
			name:        toolReadMultipleFiles,
			description: "Read multiple regular UTF-8 text files inside the allowed directories in input order, returning a named section per file with per-path errors instead of aborting the call. Read-only; directories and special files produce per-path errors, and no line numbering or byte limit is applied.",
			hint:        `required array parameter "paths" of strings`,
			parameters: readObjectSchema(map[string]any{
				"paths": map[string]any{
					"type":        "array",
					"description": "Paths to regular files inside the allowed directories.",
					"items": map[string]any{
						"type":        "string",
						"description": "Path to a regular file inside the allowed directories.",
					},
				},
			}, "paths"),
			parse: readParseMultipleFilesArgs,
			run: func(ctx context.Context, paths []string) (string, error) {
				return service.readMultipleFiles(ctx, paths)
			},
		},
		&readTool[readLinesArgs]{
			name:        toolHeadFile,
			description: "Return the first lines of a regular file inside the allowed directories, preserving original line endings and decoding invalid UTF-8 lossily. Read-only; directories and special files are rejected. lines 0 returns an empty string and fewer lines than requested returns the whole file.",
			hint:        `required string "path" and required integer "lines" (minimum 0)`,
			parameters: readObjectSchema(map[string]any{
				"path":  readStringProperty("Path to the regular file inside the allowed directories."),
				"lines": readNonNegativeIntProperty("Number of lines to return (minimum 0)."),
			}, "path", "lines"),
			parse: readLinesParamParser(toolHeadFile),
			run: func(ctx context.Context, args readLinesArgs) (string, error) {
				return service.headFile(ctx, args.path, args.lines)
			},
		},
		&readTool[readLinesArgs]{
			name:        toolTailFile,
			description: "Return the last logical lines of a regular file inside the allowed directories, preserving original line endings and decoding invalid UTF-8 lossily. Read-only; directories and special files are rejected. A trailing newline terminates the final line; lines 0 returns an empty string.",
			hint:        `required string "path" and required integer "lines" (minimum 0)`,
			parameters: readObjectSchema(map[string]any{
				"path":  readStringProperty("Path to the regular file inside the allowed directories."),
				"lines": readNonNegativeIntProperty("Number of lines to return (minimum 0)."),
			}, "path", "lines"),
			parse: readLinesParamParser(toolTailFile),
			run: func(ctx context.Context, args readLinesArgs) (string, error) {
				return service.tailFile(ctx, args.path, args.lines)
			},
		},
		&readTool[readFileLinesArgs]{
			name:        toolReadFileLines,
			description: "Return a range of logical lines from a regular file inside the allowed directories, starting at the 0-based offset and emitting up to limit lines (or to end of file when limit is omitted), preserving original line endings and decoding invalid UTF-8 lossily. Read-only; directories and special files are rejected.",
			hint:        `required string "path", required integer "offset" (minimum 0), and optional integer "limit" (minimum 0)`,
			parameters: readObjectSchema(map[string]any{
				"path":   readStringProperty("Path to the regular file inside the allowed directories."),
				"offset": readNonNegativeIntProperty("Number of logical lines to skip from the start (0-based, minimum 0)."),
				"limit":  readNonNegativeIntProperty("Maximum number of logical lines to return (minimum 0); omit to read to the end of the file."),
			}, "path", "offset"),
			parse: readParseFileLinesArgs,
			run: func(ctx context.Context, args readFileLinesArgs) (string, error) {
				return service.readFileLines(ctx, args.path, args.offset, args.limit)
			},
		},
	}
}

type readTool[P any] struct {
	name        string
	description string
	hint        string
	parameters  map[string]any
	parse       func(map[string]any) (P, error)
	run         func(context.Context, P) (string, error)
}

func (t *readTool[P]) Name() string { return t.name }

func (t *readTool[P]) Description() string { return t.description }

func (t *readTool[P]) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.name,
			Description: t.description,
			Parameters:  t.parameters,
		},
	}
}

func (t *readTool[P]) ValidateParameters(params map[string]any) error {
	_, err := t.parseArguments(params)
	return err
}

func (t *readTool[P]) HasRequestScopedState() bool { return false }

func (t *readTool[P]) Call(ctx context.Context, input string) (string, error) {
	if ctx == nil {
		ctx = context.TODO()
	}
	callResult := metrics.ToolResultError
	defer func() {
		chatID, ok := requeststate.GetChatIDFromContext(ctx)
		if !ok {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	if err := readCheckContext(ctx, t.name); err != nil {
		return "", err
	}
	params, err := readDecodeArguments(input)
	if err != nil {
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

func readDecodeArguments(input string) (map[string]any, error) {
	decoder := json.NewDecoder(strings.NewReader(input))
	decoder.UseNumber()
	var params map[string]any
	if err := decoder.Decode(&params); err != nil {
		return nil, err
	}
	var trailing any
	if err := decoder.Decode(&trailing); !errors.Is(err, io.EOF) {
		if err == nil {
			return nil, errors.New("unexpected trailing JSON value after the argument object")
		}
		return nil, err
	}
	return params, nil
}

func (t *readTool[P]) parseArguments(params map[string]any) (P, error) {
	var zero P
	if params == nil {
		return zero, fmt.Errorf(
			"%s: parameters cannot be nil; pass a JSON object matching the schema (%s) and retry",
			t.name, t.hint,
		)
	}
	return t.parse(params)
}

type readDirectoryTreeArgs struct {
	path     string
	maxDepth *int
}

type readDirectorySizeArgs struct {
	rootPath     string
	outputFormat string
}

type readFileArgs struct {
	path            string
	withLineNumbers bool
}

type readLinesArgs struct {
	path  string
	lines int
}

type readFileLinesArgs struct {
	path   string
	offset int
	limit  *int
}

func readParseNoArgs(_ map[string]any) (struct{}, error) {
	return struct{}{}, nil
}

func readPathParamParser(tool string) func(map[string]any) (string, error) {
	return func(params map[string]any) (string, error) {
		return readRequireStringParam(tool, "path", params)
	}
}

func readParseDirectoryTreeArgs(params map[string]any) (readDirectoryTreeArgs, error) {
	path, err := readRequireStringParam(toolDirectoryTree, "path", params)
	if err != nil {
		return readDirectoryTreeArgs{}, err
	}
	maxDepthValue, hasMaxDepth, err := readOptionalNonNegativeIntParam(toolDirectoryTree, "max_depth", params)
	if err != nil {
		return readDirectoryTreeArgs{}, err
	}
	args := readDirectoryTreeArgs{path: path}
	if hasMaxDepth {
		args.maxDepth = &maxDepthValue
	}
	return args, nil
}

func readParseDirectorySizeArgs(params map[string]any) (readDirectorySizeArgs, error) {
	rootPath, err := readRequireStringParam(toolDirectorySize, "root_path", params)
	if err != nil {
		return readDirectorySizeArgs{}, err
	}
	outputFormat, err := readOutputFormatParam(params)
	if err != nil {
		return readDirectorySizeArgs{}, err
	}
	return readDirectorySizeArgs{rootPath: rootPath, outputFormat: outputFormat}, nil
}

func readParseFileArgs(params map[string]any) (readFileArgs, error) {
	path, err := readRequireStringParam(toolReadFile, "path", params)
	if err != nil {
		return readFileArgs{}, err
	}
	withLineNumbers, err := readOptionalBoolParam(toolReadFile, "with_line_numbers", params, false)
	if err != nil {
		return readFileArgs{}, err
	}
	return readFileArgs{path: path, withLineNumbers: withLineNumbers}, nil
}

func readParseMultipleFilesArgs(params map[string]any) ([]string, error) {
	return readRequireStringSliceParam(toolReadMultipleFiles, "paths", params)
}

func readLinesParamParser(tool string) func(map[string]any) (readLinesArgs, error) {
	return func(params map[string]any) (readLinesArgs, error) {
		path, err := readRequireStringParam(tool, "path", params)
		if err != nil {
			return readLinesArgs{}, err
		}
		lines, err := readRequireNonNegativeIntParam(tool, "lines", params)
		if err != nil {
			return readLinesArgs{}, err
		}
		return readLinesArgs{path: path, lines: lines}, nil
	}
}

func readParseFileLinesArgs(params map[string]any) (readFileLinesArgs, error) {
	path, err := readRequireStringParam(toolReadFileLines, "path", params)
	if err != nil {
		return readFileLinesArgs{}, err
	}
	offset, err := readRequireNonNegativeIntParam(toolReadFileLines, "offset", params)
	if err != nil {
		return readFileLinesArgs{}, err
	}
	limitValue, hasLimit, err := readOptionalNonNegativeIntParam(toolReadFileLines, "limit", params)
	if err != nil {
		return readFileLinesArgs{}, err
	}
	args := readFileLinesArgs{path: path, offset: offset}
	if hasLimit {
		args.limit = &limitValue
	}
	return args, nil
}

func readRequireStringParam(tool, name string, params map[string]any) (string, error) {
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

func readOptionalBoolParam(tool, name string, params map[string]any, defaultValue bool) (bool, error) {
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

func readOutputFormatParam(params map[string]any) (string, error) {
	raw, exists := params["output_format"]
	if !exists {
		return readOutputFormatHumanReadable, nil
	}
	value, ok := raw.(string)
	if !ok {
		return "", fmt.Errorf(
			"%s: parameter %q must be a string, got %T; pass %q or %q and retry",
			toolDirectorySize, "output_format", raw, readOutputFormatHumanReadable, readOutputFormatBytes,
		)
	}
	switch value {
	case readOutputFormatHumanReadable, readOutputFormatBytes:
		return value, nil
	default:
		return "", fmt.Errorf(
			"%s: parameter %q must be one of %q or %q, got %q; pass %q or %q and retry",
			toolDirectorySize, "output_format", readOutputFormatHumanReadable, readOutputFormatBytes, value, readOutputFormatHumanReadable, readOutputFormatBytes,
		)
	}
}

func readRequireNonNegativeIntParam(tool, name string, params map[string]any) (int, error) {
	raw, exists := params[name]
	if !exists {
		return 0, fmt.Errorf(
			"%s: missing required parameter %q; provide a non-negative integer (minimum 0) for %q and retry",
			tool, name, name,
		)
	}
	return readParseNonNegativeInt(tool, name, raw)
}

func readOptionalNonNegativeIntParam(tool, name string, params map[string]any) (int, bool, error) {
	raw, exists := params[name]
	if !exists {
		return 0, false, nil
	}
	value, err := readParseNonNegativeInt(tool, name, raw)
	if err != nil {
		return 0, false, err
	}
	return value, true, nil
}

func readParseNonNegativeInt(tool, name string, raw any) (int, error) {
	maxInt := int64(^uint(0) >> 1)
	switch v := raw.(type) {
	case int:
		value := int64(v)
		if err := readCheckNonNegativeIntRange(tool, name, value, maxInt); err != nil {
			return 0, err
		}
		return int(value), nil
	case int64:
		if err := readCheckNonNegativeIntRange(tool, name, v, maxInt); err != nil {
			return 0, err
		}
		return int(v), nil
	case json.Number:
		return readParseJSONNumberNonNegativeInt(tool, name, v)
	case float64:
		if math.IsNaN(v) || math.IsInf(v, 0) || math.Trunc(v) != v {
			return 0, fmt.Errorf(
				"%s: parameter %q must be a non-negative integer (minimum 0), got %v; pass a whole number without a fraction and retry",
				tool, name, raw,
			)
		}
		if v < 0 {
			return 0, fmt.Errorf(
				"%s: parameter %q must be a non-negative integer (minimum 0), got %v; pass 0 or a positive whole number and retry",
				tool, name, raw,
			)
		}
		if v >= float64(maxInt) {
			return 0, readIntTooLargeError(tool, name)
		}
		return int(v), nil
	default:
		return 0, fmt.Errorf(
			"%s: parameter %q must be a non-negative integer (minimum 0), got %T; pass a JSON integer and retry",
			tool, name, raw,
		)
	}
}

func readParseJSONNumberNonNegativeInt(tool, name string, value json.Number) (int, error) {
	text := value.String()
	if !json.Valid([]byte(text)) {
		return 0, fmt.Errorf(
			"%s: parameter %q must be a non-negative integer (minimum 0), got %q; pass a whole number without a fraction and retry",
			tool, name, text,
		)
	}
	rational, ok := new(big.Rat).SetString(text)
	if !ok || !rational.IsInt() {
		return 0, fmt.Errorf(
			"%s: parameter %q must be a non-negative integer (minimum 0), got %s; pass a whole number without a fraction and retry",
			tool, name, text,
		)
	}
	if rational.Sign() < 0 {
		return 0, fmt.Errorf(
			"%s: parameter %q must be a non-negative integer (minimum 0), got %s; pass 0 or a positive whole number and retry",
			tool, name, text,
		)
	}
	if !rational.Num().IsInt64() {
		return 0, readIntTooLargeError(tool, name)
	}
	integer := rational.Num().Int64()
	if integer > int64(^uint(0)>>1) {
		return 0, readIntTooLargeError(tool, name)
	}
	return int(integer), nil
}

func readCheckNonNegativeIntRange(tool, name string, value, maxInt int64) error {
	if value < 0 {
		return fmt.Errorf(
			"%s: parameter %q must be a non-negative integer (minimum 0), got %d; pass 0 or a positive whole number and retry",
			tool, name, value,
		)
	}
	if value > maxInt {
		return readIntTooLargeError(tool, name)
	}
	return nil
}

func readIntTooLargeError(tool, name string) error {
	return fmt.Errorf(
		"%s: parameter %q is too large; pass a smaller non-negative integer and retry",
		tool, name,
	)
}

func readRequireStringSliceParam(tool, name string, params map[string]any) ([]string, error) {
	raw, exists := params[name]
	if !exists {
		return nil, fmt.Errorf(
			"%s: missing required parameter %q; provide an array of strings for %q and retry",
			tool, name, name,
		)
	}
	switch values := raw.(type) {
	case []string:
		if values == nil {
			return []string{}, nil
		}
		return values, nil
	case []any:
		out := make([]string, len(values))
		for i, item := range values {
			value, ok := item.(string)
			if !ok {
				return nil, fmt.Errorf(
					"%s: parameter %q must be an array of strings; element at index %d has type %T; pass only string paths and retry",
					tool, name, i, item,
				)
			}
			out[i] = value
		}
		return out, nil
	default:
		return nil, fmt.Errorf(
			"%s: parameter %q must be an array of strings, got %T; provide a JSON array of string paths and retry",
			tool, name, raw,
		)
	}
}

func readObjectSchema(properties map[string]any, required ...string) map[string]any {
	schema := map[string]any{
		"type":       "object",
		"properties": properties,
	}
	if len(required) > 0 {
		schema["required"] = required
	}
	return schema
}

func readStringProperty(description string) map[string]any {
	return map[string]any{
		"type":        "string",
		"description": description,
	}
}

func readNonNegativeIntProperty(description string) map[string]any {
	return map[string]any{
		"type":        "integer",
		"description": description,
		"minimum":     0,
	}
}
