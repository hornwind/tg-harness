package filesystem

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

const (
	toolSearchFiles        = "search_files"
	toolSearchFilesContent = "search_files_content"
)

const (
	searchFilesToolDescription = `Recursively search for files and directories matching a pattern inside an allowed directory. Read-only; path must be an existing directory inside the configured allowed directories, and access outside them is denied. Traversal includes hidden entries, has no gitignore, depth, or result cap, and guards against symlink cycles. The include pattern is matched case-insensitively against each entry's base name (files and directories): if it contains "*", it is used as a glob supporting *, ** (crossing / with zero-or-more segment **/), ?, character classes, {a,b} alternatives, and backslash escapes; otherwise it performs a case-insensitive substring match on the name (a pattern containing "/" cannot match a base name). Optional excludePatterns are matched case-sensitively against the path relative to the search root after the full walk: a pattern containing "*" has one leading "/" stripped, and any other pattern is wrapped as the substring-style glob *pattern*; "*" does not cross "/". Optional inclusive min_bytes and max_bytes filter non-directory entries only. Returns matching absolute display paths joined by newlines in traversal order, or "No matches found" when nothing matches.`

	searchFilesContentToolDescription = `Search the contents of files matching a name pattern inside an allowed directory. Read-only; path must be an existing directory inside the configured allowed directories (single-file paths are rejected because content search requires a directory), and access outside them is denied. Files are selected from non-directory entries only, with the same filtering as search_files: the include pattern is a case-insensitive glob supporting *, **, ?, character classes, {a,b} alternatives, and backslash escapes when it contains "*", and otherwise a case-insensitive substring match against the base name; optional excludePatterns are matched case-sensitively against paths relative to the search root after the full walk (a pattern containing "*" has one leading "/" stripped, and any other pattern is wrapped as the substring-style glob *pattern*); optional inclusive min_bytes and max_bytes filter candidate file sizes. The query is matched case-insensitively on each line: by default it is literal text, and when is_regex is true it is used as a regular expression; invalid regexes return an actionable error before scanning. Only the first match per line is reported, with 1-based line number, byte offset in the raw decoded line, and a snippet trimmed around the match (up to 30 bytes before it, at most 200 characters on UTF-8 boundaries, with "..." marking truncation). Files are decoded as UTF-8 with UTF-8 and UTF-16 BOM handling, scanning stops at the first NUL byte, non-regular and unreadable files are skipped, and a matching line with invalid UTF-8 drops that file's results. Returns a block per matching file (path line, "  line:offset: snippet" lines, blank line) or exactly "No matches found in the files content." when nothing matches.`
)

// NewSearchTools constructs the two search tools sharing one Service.
func NewSearchTools(service *Service) []Tool {
	return []Tool{
		&searchTool[searchFilesArgs]{
			name:        toolSearchFiles,
			description: searchFilesToolDescription,
			hint:        `required string "path" and "pattern", optional string array "excludePatterns", and optional integers "min_bytes" and "max_bytes" (minimum 0)`,
			parameters: searchObjectSchema(map[string]any{
				"path":            searchStringProperty("Directory to search recursively; must be an existing directory inside the configured allowed directories."),
				"pattern":         searchStringProperty(`Include pattern matched case-insensitively against each entry's base name (files and directories). If it contains "*", it is used as a glob supporting *, **, ?, character classes, {a,b} alternatives, and backslash escapes; otherwise it performs a substring match.`),
				"excludePatterns": searchStringArrayProperty(`Optional list of exclude patterns (default empty), matched case-sensitively against paths relative to the search root after the full walk: a pattern containing "*" has one leading "/" stripped and is used as-is; otherwise it is wrapped as the substring-style glob *pattern*.`),
				"min_bytes":       searchNonNegativeIntProperty("Optional inclusive minimum size in bytes for non-directory entries; directories are never filtered by size."),
				"max_bytes":       searchNonNegativeIntProperty("Optional inclusive maximum size in bytes for non-directory entries; directories are never filtered by size."),
			}, "path", "pattern"),
			parse: searchParseFilesArgs,
			run: func(ctx context.Context, args searchFilesArgs) (string, error) {
				return service.searchFiles(ctx, args.path, args.options)
			},
		},
		&searchTool[searchContentArgs]{
			name:        toolSearchFilesContent,
			description: searchFilesContentToolDescription,
			hint:        `required string "path", "pattern", and "query"; optional boolean "is_regex"; optional string array "excludePatterns"; and optional integers "min_bytes" and "max_bytes" (minimum 0)`,
			parameters: searchObjectSchema(map[string]any{
				"path":            searchStringProperty("Directory whose files are searched; must be an existing directory inside the configured allowed directories (single-file paths are not supported)."),
				"pattern":         searchStringProperty(`Include pattern matched case-insensitively against each file's base name: a glob supporting *, **, ?, character classes, {a,b} alternatives, and backslash escapes when it contains "*"; otherwise a substring match.`),
				"query":           searchStringProperty("Literal text or regular expression to search for in file contents; matching is always case-insensitive."),
				"is_regex":        searchBooleanProperty("Whether query is a regular expression (default false, literal text)."),
				"excludePatterns": searchStringArrayProperty(`Optional list of exclude patterns (default empty), matched case-sensitively against paths relative to the search root after the full walk: a pattern containing "*" has one leading "/" stripped and is used as-is; otherwise it is wrapped as the substring-style glob *pattern*.`),
				"min_bytes":       searchNonNegativeIntProperty("Optional inclusive minimum size in bytes for candidate files."),
				"max_bytes":       searchNonNegativeIntProperty("Optional inclusive maximum size in bytes for candidate files."),
			}, "path", "pattern", "query"),
			parse: searchParseContentArgs,
			run: func(ctx context.Context, args searchContentArgs) (string, error) {
				return service.searchFilesContent(ctx, args.path, args.options)
			},
		},
	}
}

type searchTool[P any] struct {
	name        string
	description string
	hint        string
	parameters  map[string]any
	parse       func(map[string]any) (P, error)
	run         func(context.Context, P) (string, error)
}

func (t *searchTool[P]) Name() string { return t.name }

func (t *searchTool[P]) Description() string { return t.description }

func (t *searchTool[P]) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.name,
			Description: t.description,
			Parameters:  t.parameters,
		},
	}
}

func (t *searchTool[P]) ValidateParameters(params map[string]any) error {
	_, err := t.parseArguments(params)
	return err
}

func (t *searchTool[P]) HasRequestScopedState() bool { return false }

func (t *searchTool[P]) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, ok := requeststate.GetChatIDFromContext(ctx)
		if !ok {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	params, err := searchDecodeArguments(input)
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

func searchDecodeArguments(input string) (map[string]any, error) {
	decoder := json.NewDecoder(strings.NewReader(input))
	decoder.UseNumber()
	var params map[string]any
	if err := decoder.Decode(&params); err != nil {
		return nil, err
	}
	var extra any
	if err := decoder.Decode(&extra); err != io.EOF {
		if err == nil {
			return nil, fmt.Errorf("unexpected data after the JSON object")
		}
		return nil, err
	}
	return params, nil
}

func (t *searchTool[P]) parseArguments(params map[string]any) (P, error) {
	var zero P
	if params == nil {
		return zero, fmt.Errorf(
			"%s: parameters cannot be nil; pass a JSON object matching the schema (%s) and retry",
			t.name, t.hint,
		)
	}
	return t.parse(params)
}

type searchFilesArgs struct {
	path    string
	options searchOptions
}

type searchContentArgs struct {
	path    string
	options contentSearchOptions
}

func searchParseFilesArgs(params map[string]any) (searchFilesArgs, error) {
	path, err := searchRequireStringParam(toolSearchFiles, "path", params)
	if err != nil {
		return searchFilesArgs{}, err
	}
	pattern, err := searchRequireStringParam(toolSearchFiles, "pattern", params)
	if err != nil {
		return searchFilesArgs{}, err
	}
	excludes, err := searchOptionalStringSliceParam(toolSearchFiles, "excludePatterns", params)
	if err != nil {
		return searchFilesArgs{}, err
	}
	minValue, hasMin, err := searchOptionalNonNegativeIntParam(toolSearchFiles, "min_bytes", params)
	if err != nil {
		return searchFilesArgs{}, err
	}
	maxValue, hasMax, err := searchOptionalNonNegativeIntParam(toolSearchFiles, "max_bytes", params)
	if err != nil {
		return searchFilesArgs{}, err
	}
	var minBytes *int64
	if hasMin {
		minBytes = &minValue
	}
	var maxBytes *int64
	if hasMax {
		maxBytes = &maxValue
	}
	options := searchOptions{
		pattern:         pattern,
		excludePatterns: excludes,
		minBytes:        minBytes,
		maxBytes:        maxBytes,
	}
	if _, err := compileSearchFilter(options); err != nil {
		return searchFilesArgs{}, fmt.Errorf("%s: %w", toolSearchFiles, err)
	}
	return searchFilesArgs{path: path, options: options}, nil
}

func searchParseContentArgs(params map[string]any) (searchContentArgs, error) {
	path, err := searchRequireStringParam(toolSearchFilesContent, "path", params)
	if err != nil {
		return searchContentArgs{}, err
	}
	pattern, err := searchRequireStringParam(toolSearchFilesContent, "pattern", params)
	if err != nil {
		return searchContentArgs{}, err
	}
	query, err := searchRequireStringParam(toolSearchFilesContent, "query", params)
	if err != nil {
		return searchContentArgs{}, err
	}
	isRegex, err := searchOptionalBoolParam(toolSearchFilesContent, "is_regex", params, false)
	if err != nil {
		return searchContentArgs{}, err
	}
	excludes, err := searchOptionalStringSliceParam(toolSearchFilesContent, "excludePatterns", params)
	if err != nil {
		return searchContentArgs{}, err
	}
	minValue, hasMin, err := searchOptionalNonNegativeIntParam(toolSearchFilesContent, "min_bytes", params)
	if err != nil {
		return searchContentArgs{}, err
	}
	maxValue, hasMax, err := searchOptionalNonNegativeIntParam(toolSearchFilesContent, "max_bytes", params)
	if err != nil {
		return searchContentArgs{}, err
	}
	var minBytes *int64
	if hasMin {
		minBytes = &minValue
	}
	var maxBytes *int64
	if hasMax {
		maxBytes = &maxValue
	}
	options := contentSearchOptions{
		searchOptions: searchOptions{
			pattern:         pattern,
			excludePatterns: excludes,
			minBytes:        minBytes,
			maxBytes:        maxBytes,
		},
		query:   query,
		isRegex: isRegex,
	}
	if _, err := compileSearchFilter(options.searchOptions); err != nil {
		return searchContentArgs{}, fmt.Errorf("%s: %w", toolSearchFilesContent, err)
	}
	if _, err := compileContentQuery(options.query, options.isRegex); err != nil {
		return searchContentArgs{}, fmt.Errorf("%s: %w", toolSearchFilesContent, err)
	}
	return searchContentArgs{path: path, options: options}, nil
}

func searchRequireStringParam(tool, name string, params map[string]any) (string, error) {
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
			"%s: parameter %q must be a string, got %s; pass %q as a JSON string and retry",
			tool, name, searchValueTypeName(raw), name,
		)
	}
	return value, nil
}

func searchOptionalBoolParam(tool, name string, params map[string]any, defaultValue bool) (bool, error) {
	raw, exists := params[name]
	if !exists {
		return defaultValue, nil
	}
	value, ok := raw.(bool)
	if !ok {
		return false, fmt.Errorf(
			"%s: parameter %q must be a boolean, got %s; pass true or false for %q and retry",
			tool, name, searchValueTypeName(raw), name,
		)
	}
	return value, nil
}

func searchOptionalStringSliceParam(tool, name string, params map[string]any) ([]string, error) {
	raw, exists := params[name]
	if !exists {
		return nil, nil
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
					"%s: parameter %q must be an array of strings; element at index %d has type %s; pass only string patterns and retry",
					tool, name, i, searchValueTypeName(item),
				)
			}
			out[i] = value
		}
		return out, nil
	default:
		return nil, fmt.Errorf(
			"%s: parameter %q must be an array of strings, got %s; provide a JSON array of pattern strings or omit the parameter and retry",
			tool, name, searchValueTypeName(raw),
		)
	}
}

// searchValueTypeName keeps wrong-type messages stable after switching JSON
// decoding to exact numbers, which would otherwise surface json.Number.
func searchValueTypeName(value any) string {
	if _, ok := value.(json.Number); ok {
		return "float64"
	}
	return fmt.Sprintf("%T", value)
}

func searchOptionalNonNegativeIntParam(tool, name string, params map[string]any) (int64, bool, error) {
	raw, exists := params[name]
	if !exists {
		return 0, false, nil
	}
	value, err := searchParseNonNegativeInt(tool, name, raw)
	if err != nil {
		return 0, false, err
	}
	return value, true, nil
}

func searchParseNonNegativeInt(tool, name string, raw any) (int64, error) {
	switch v := raw.(type) {
	case int:
		return searchCheckNonNegativeInt64(tool, name, int64(v))
	case int64:
		return searchCheckNonNegativeInt64(tool, name, v)
	case json.Number:
		return searchParseNonNegativeJSONNumber(tool, name, v)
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
		if v >= 1<<63 {
			return 0, fmt.Errorf(
				"%s: parameter %q is too large; pass a smaller non-negative integer and retry",
				tool, name,
			)
		}
		return int64(v), nil
	default:
		return 0, fmt.Errorf(
			"%s: parameter %q must be a non-negative integer (minimum 0), got %s; pass a JSON integer and retry",
			tool, name, searchValueTypeName(raw),
		)
	}
}

func searchParseNonNegativeJSONNumber(tool, name string, number json.Number) (int64, error) {
	text := number.String()
	body := text
	negative := false
	if rest, found := strings.CutPrefix(body, "-"); found {
		negative = true
		body = rest
	}
	mantissa := body
	exponentText := ""
	hasExponent := false
	if index := strings.IndexAny(body, "eE"); index >= 0 {
		hasExponent = true
		mantissa = body[:index]
		exponentText = body[index+1:]
	}
	intPart := mantissa
	fracPart := ""
	hasFraction := false
	if dot := strings.IndexByte(mantissa, '.'); dot >= 0 {
		hasFraction = true
		intPart = mantissa[:dot]
		fracPart = mantissa[dot+1:]
	}
	invalid := func() error {
		return fmt.Errorf(
			"%s: parameter %q must be a non-negative integer (minimum 0), got %s; pass a JSON integer and retry",
			tool, name, text,
		)
	}
	negativeError := func() error {
		return fmt.Errorf(
			"%s: parameter %q must be a non-negative integer (minimum 0), got %s; pass 0 or a positive whole number and retry",
			tool, name, text,
		)
	}
	fractionError := func() error {
		return fmt.Errorf(
			"%s: parameter %q must be a non-negative integer (minimum 0), got %s; pass a whole number without a fraction and retry",
			tool, name, text,
		)
	}
	tooLargeError := func() error {
		return fmt.Errorf(
			"%s: parameter %q is too large; pass a smaller non-negative integer and retry",
			tool, name,
		)
	}
	if !searchIsDigits(intPart) || (hasFraction && !searchIsDigits(fracPart)) {
		return 0, invalid()
	}
	exponent := int64(0)
	if hasExponent {
		parsed, ok := searchParseJSONExponent(exponentText, int64(len(mantissa))+64)
		if !ok {
			return 0, invalid()
		}
		exponent = parsed
	}
	normalized := strings.TrimLeft(fmt.Sprintf("%s%s", intPart, fracPart), "0")
	if normalized == "" {
		return 0, nil
	}
	scale := exponent - int64(len(fracPart))
	if scale < 0 {
		shift := -scale
		if shift >= int64(len(normalized)) {
			return 0, fractionError()
		}
		cut := len(normalized) - int(shift)
		for i := cut; i < len(normalized); i++ {
			if normalized[i] != '0' {
				return 0, fractionError()
			}
		}
		normalized = normalized[:cut]
	}
	if negative {
		return 0, negativeError()
	}
	if scale > 0 {
		if int64(len(normalized))+scale > 19 {
			return 0, tooLargeError()
		}
		normalized = fmt.Sprintf("%s%s", normalized, strings.Repeat("0", int(scale)))
	}
	if len(normalized) > 19 {
		return 0, tooLargeError()
	}
	value, err := strconv.ParseInt(normalized, 10, 64)
	if err != nil {
		if errors.Is(err, strconv.ErrRange) {
			return 0, tooLargeError()
		}
		return 0, invalid()
	}
	return value, nil
}

func searchParseJSONExponent(text string, limit int64) (int64, bool) {
	if text == "" {
		return 0, false
	}
	negative := false
	switch text[0] {
	case '+':
		text = text[1:]
	case '-':
		negative = true
		text = text[1:]
	}
	if text == "" {
		return 0, false
	}
	var value int64
	saturated := false
	for i := 0; i < len(text); i++ {
		digit := text[i]
		if digit < '0' || digit > '9' {
			return 0, false
		}
		if saturated {
			continue
		}
		numeric := int64(digit - '0')
		if value > (limit-numeric)/10 {
			saturated = true
			value = limit
			continue
		}
		value = value*10 + numeric
	}
	if negative {
		return -value, true
	}
	return value, true
}

func searchIsDigits(text string) bool {
	if text == "" {
		return false
	}
	for i := 0; i < len(text); i++ {
		if text[i] < '0' || text[i] > '9' {
			return false
		}
	}
	return true
}

func searchCheckNonNegativeInt64(tool, name string, value int64) (int64, error) {
	if value < 0 {
		return 0, fmt.Errorf(
			"%s: parameter %q must be a non-negative integer (minimum 0), got %d; pass 0 or a positive whole number and retry",
			tool, name, value,
		)
	}
	return value, nil
}

func searchObjectSchema(properties map[string]any, required ...string) map[string]any {
	return map[string]any{
		"type":       "object",
		"properties": properties,
		"required":   required,
	}
}

func searchStringProperty(description string) map[string]any {
	return map[string]any{
		"type":        "string",
		"description": description,
	}
}

func searchNonNegativeIntProperty(description string) map[string]any {
	return map[string]any{
		"type":        "integer",
		"description": description,
		"minimum":     0,
	}
}

func searchBooleanProperty(description string) map[string]any {
	return map[string]any{
		"type":        "boolean",
		"description": description,
		"default":     false,
	}
}

func searchStringArrayProperty(description string) map[string]any {
	return map[string]any{
		"type":        "array",
		"description": description,
		"items": map[string]any{
			"type": "string",
		},
		"default": []string{},
	}
}
