package shell

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"mvdan.cc/sh/v3/syntax"
)

// CommandConfig holds the configured shell settings needed to validate and
// parse a command request.
type CommandConfig struct {
	Shell          string        // configured shell name: "sh", "bash", or "zsh"
	DefaultTimeout time.Duration // configured foreground command timeout
}

// Request is a validated shell command request. The command text is kept
// exactly as submitted; parsing never normalizes it.
type Request struct {
	Command    string             // original command text, never rewritten
	Shell      string             // configured shell name
	Dialect    syntax.LangVariant // parser dialect selected from Shell
	WorkingDir string             // per-call directory override; empty means runtime default
	Background bool
	Timeout    time.Duration // effective foreground timeout; 0 for background requests

	trailingBackground bool // final top-level statement carries a shell background operator
}

type executeCommandArgs struct {
	Command    json.RawMessage `json:"command"`
	Directory  json.RawMessage `json:"directory"`
	Timeout    json.RawMessage `json:"timeout"`
	Background json.RawMessage `json:"background"`
}

const executeCommandAllowedFields = "command, directory, timeout, and background"

// ValidateExecuteCommand validates execute_command JSON arguments, parses the
// command once in the configured dialect, builds Request, and runs the fixed
// filter chain. No side effects occur before every check passes.
func ValidateExecuteCommand(ctx context.Context, input string, cfg CommandConfig) (Request, error) {
	args, err := decodeExecuteCommandArgs(input)
	if err != nil {
		return Request{}, err
	}

	command, err := decodeRequiredCommand(args.Command)
	if err != nil {
		return Request{}, err
	}
	directory, err := decodeOptionalDirectory(args.Directory)
	if err != nil {
		return Request{}, err
	}
	timeout, hasTimeout, err := decodeOptionalTimeout(args.Timeout, cfg.DefaultTimeout)
	if err != nil {
		return Request{}, err
	}
	background, err := decodeOptionalBackground(args.Background)
	if err != nil {
		return Request{}, err
	}
	if hasTimeout && background {
		return Request{}, fmt.Errorf(
			"execute_command cannot combine argument \"timeout\" with background: true; the timeout applies only to foreground commands; omit the timeout for a background command or set background to false and retry",
		)
	}

	dialect, err := dialectForShell(cfg.Shell)
	if err != nil {
		return Request{}, err
	}
	parsed, err := parseCommand(command, cfg.Shell, dialect)
	if err != nil {
		return Request{}, err
	}

	req := Request{
		Command:    command,
		Shell:      cfg.Shell,
		Dialect:    dialect,
		WorkingDir: directory,
		Background: background,
	}
	if !background {
		req.Timeout = cfg.DefaultTimeout
		if hasTimeout {
			req.Timeout = timeout
		}
	}
	req.trailingBackground = finalStatementBackground(parsed)

	if err := runFilterChain(ctx, req, productionFilterChain...); err != nil {
		return Request{}, err
	}
	return req, nil
}

// ValidateShellInfoArgs accepts only an empty JSON object and rejects
// malformed JSON, non-object values, and any parameter.
func ValidateShellInfoArgs(input string) error {
	if !utf8.ValidString(input) {
		return fmt.Errorf(
			"shell_info arguments must be valid UTF-8 JSON text; shell_info takes no parameters, so resend an empty JSON object {} encoded as valid UTF-8 and retry",
		)
	}
	trimmed := trimJSONSpace([]byte(input))
	if len(trimmed) == 0 {
		return fmt.Errorf(
			"shell_info received empty arguments; shell_info takes no parameters, so pass an empty JSON object {} and retry",
		)
	}

	decoder := json.NewDecoder(bytes.NewReader(trimmed))
	var params map[string]json.RawMessage
	if err := decoder.Decode(&params); err != nil {
		return fmt.Errorf(
			"shell_info could not parse its JSON arguments: %v; shell_info takes no parameters, so pass an empty JSON object {} and retry",
			err,
		)
	}
	if params == nil {
		return fmt.Errorf(
			"shell_info arguments must be an empty JSON object {}; shell_info takes no parameters, so pass {} and retry",
		)
	}
	if len(params) > 0 {
		keys := slices.Sorted(maps.Keys(params))
		return fmt.Errorf(
			"shell_info takes no parameters, but got %q; remove all parameters and pass an empty JSON object {} and retry",
			keys,
		)
	}

	var trailing any
	if err := decoder.Decode(&trailing); !errors.Is(err, io.EOF) {
		if err == nil {
			return fmt.Errorf(
				"shell_info received unexpected trailing data after its JSON object; shell_info takes no parameters, so pass exactly one empty JSON object {} and retry",
			)
		}
		return fmt.Errorf(
			"shell_info received invalid trailing data after its JSON object: %v; shell_info takes no parameters, so pass exactly one empty JSON object {} and retry",
			err,
		)
	}
	return nil
}

func decodeExecuteCommandArgs(input string) (executeCommandArgs, error) {
	if !utf8.ValidString(input) {
		return executeCommandArgs{}, fmt.Errorf(
			"execute_command arguments must be valid UTF-8 JSON text; resend the JSON arguments encoded as valid UTF-8 and retry",
		)
	}
	trimmed := trimJSONSpace([]byte(input))
	if len(trimmed) == 0 {
		return executeCommandArgs{}, fmt.Errorf(
			"execute_command received empty arguments; pass one JSON object with the required \"command\" string and optional directory, timeout, and background fields and retry",
		)
	}
	if trimmed[0] != '{' {
		var value any
		if err := json.Unmarshal(trimmed, &value); err != nil {
			return executeCommandArgs{}, fmt.Errorf(
				"execute_command could not parse its JSON arguments: %v; pass one JSON object with the required \"command\" field and retry",
				err,
			)
		}
		return executeCommandArgs{}, fmt.Errorf(
			"execute_command arguments must be a JSON object, got %s; pass one JSON object with the required \"command\" field and retry",
			jsonValueKind(trimmed),
		)
	}

	decoder := json.NewDecoder(bytes.NewReader(trimmed))
	openToken, err := decoder.Token()
	if err != nil {
		return executeCommandArgs{}, executeCommandJSONParseError(err)
	}
	if openToken != json.Delim('{') {
		return executeCommandArgs{}, fmt.Errorf(
			"execute_command arguments must be a JSON object; pass one JSON object with the required \"command\" field and retry",
		)
	}

	var args executeCommandArgs
	seen := make(map[string]bool, 4)
	for decoder.More() {
		keyToken, err := decoder.Token()
		if err != nil {
			return executeCommandArgs{}, executeCommandJSONParseError(err)
		}
		key, ok := keyToken.(string)
		if !ok {
			return executeCommandArgs{}, fmt.Errorf(
				"execute_command could not parse its JSON arguments: expected an object property name; pass one JSON object with only %s fields and retry",
				executeCommandAllowedFields,
			)
		}
		var raw json.RawMessage
		if err := decoder.Decode(&raw); err != nil {
			return executeCommandArgs{}, executeCommandJSONParseError(err)
		}
		if err := checkExecuteCommandFieldName(key); err != nil {
			return executeCommandArgs{}, err
		}
		if seen[key] {
			return executeCommandArgs{}, fmt.Errorf(
				"execute_command received duplicate argument %q; pass each of %s at most once and retry",
				key, executeCommandAllowedFields,
			)
		}
		seen[key] = true
		switch key {
		case "command":
			args.Command = raw
		case "directory":
			args.Directory = raw
		case "timeout":
			args.Timeout = raw
		case "background":
			args.Background = raw
		}
	}
	closeToken, err := decoder.Token()
	if err != nil {
		return executeCommandArgs{}, executeCommandJSONParseError(err)
	}
	if closeToken != json.Delim('}') {
		return executeCommandArgs{}, fmt.Errorf(
			"execute_command could not parse its JSON arguments: expected the JSON object to end; pass one JSON object with only %s fields and retry",
			executeCommandAllowedFields,
		)
	}

	var trailing any
	if err := decoder.Decode(&trailing); !errors.Is(err, io.EOF) {
		if err == nil {
			return executeCommandArgs{}, fmt.Errorf(
				"execute_command received unexpected trailing data after its JSON object; pass exactly one JSON object and retry",
			)
		}
		return executeCommandArgs{}, fmt.Errorf(
			"execute_command received invalid trailing data after its JSON object: %v; pass exactly one JSON object and retry",
			err,
		)
	}
	return args, nil
}

func executeCommandJSONParseError(err error) error {
	return fmt.Errorf(
		"execute_command could not parse its JSON arguments: %v; pass one JSON object with only %s fields and retry",
		err,
		executeCommandAllowedFields,
	)
}

func checkExecuteCommandFieldName(key string) error {
	switch key {
	case "command", "directory", "timeout", "background":
		return nil
	}
	for _, allowed := range [...]string{"command", "directory", "timeout", "background"} {
		if strings.EqualFold(key, allowed) {
			return fmt.Errorf(
				"execute_command argument %q must use the exact lowercase property name %q; allowed fields are %s; fix the property name and retry",
				key, allowed, executeCommandAllowedFields,
			)
		}
	}
	return fmt.Errorf(
		"execute_command received unknown argument %q; allowed fields are %s; remove or rename the property and retry",
		key, executeCommandAllowedFields,
	)
}

func decodeRequiredCommand(raw json.RawMessage) (string, error) {
	if raw == nil {
		return "", fmt.Errorf(
			"execute_command is missing required argument \"command\"; provide the non-empty shell command as a JSON string and retry",
		)
	}
	value, err := decodeJSONString(
		raw,
		"command",
		"provide the shell command text as a JSON string and retry",
	)
	if err != nil {
		return "", err
	}
	if strings.TrimSpace(value) == "" {
		return "", fmt.Errorf(
			"execute_command argument \"command\" must not be empty or whitespace-only; provide the shell command text as a JSON string and retry",
		)
	}
	if strings.ContainsRune(value, '\x00') {
		return "", fmt.Errorf(
			"execute_command argument \"command\" must not contain NUL bytes; remove NUL bytes from the command text and retry",
		)
	}
	return value, nil
}

func decodeOptionalDirectory(raw json.RawMessage) (string, error) {
	if raw == nil {
		return "", nil
	}
	value, err := decodeJSONString(
		raw,
		"directory",
		"omit directory to use the runtime default working directory or pass a non-empty path string and retry",
	)
	if err != nil {
		return "", err
	}
	if strings.TrimSpace(value) == "" {
		return "", fmt.Errorf(
			"execute_command argument \"directory\" must not be empty or whitespace-only; omit directory to use the runtime default working directory or pass a non-empty path and retry",
		)
	}
	if strings.ContainsRune(value, '\x00') {
		return "", fmt.Errorf(
			"execute_command argument \"directory\" must not contain NUL bytes; pass a filesystem path without NUL bytes or omit directory and retry",
		)
	}
	return value, nil
}

func decodeOptionalTimeout(raw json.RawMessage, max time.Duration) (time.Duration, bool, error) {
	if raw == nil {
		return 0, false, nil
	}
	limit := formatTimeoutLimit(max)
	value, err := decodeJSONString(
		raw,
		"timeout",
		fmt.Sprintf(
			"provide a positive Go duration string such as \"30s\" not exceeding the configured maximum %s, or omit timeout to use the default and retry",
			limit,
		),
	)
	if err != nil {
		return 0, false, err
	}
	if value == "" {
		return 0, false, fmt.Errorf(
			"execute_command argument \"timeout\" must not be empty; omit timeout to use the configured default %s or provide a positive Go duration string such as \"30s\" and retry",
			limit,
		)
	}
	duration, err := time.ParseDuration(value)
	if err != nil {
		return 0, false, fmt.Errorf(
			"execute_command argument \"timeout\" value %q is not a valid Go duration (%v); provide a positive Go duration such as \"30s\" not exceeding the configured maximum %s and retry",
			value, err, limit,
		)
	}
	if duration <= 0 {
		return 0, false, fmt.Errorf(
			"execute_command argument \"timeout\" value %q must be positive; provide a positive Go duration such as \"30s\" not exceeding the configured maximum %s and retry",
			value, limit,
		)
	}
	if duration > max {
		return 0, false, fmt.Errorf(
			"execute_command argument \"timeout\" value %q exceeds the configured maximum %s; provide a duration shorter than or equal to %s and retry",
			value, limit, limit,
		)
	}
	return duration, true, nil
}

func decodeOptionalBackground(raw json.RawMessage) (bool, error) {
	if raw == nil {
		return false, nil
	}
	trimmed := trimJSONSpace(raw)
	switch string(trimmed) {
	case "true":
		return true, nil
	case "false":
		return false, nil
	default:
		return false, fmt.Errorf(
			"execute_command argument \"background\" must be a JSON boolean (true or false), got %s; omit background for foreground execution or pass true or false and retry",
			jsonValueKind(trimmed),
		)
	}
}

func decodeJSONString(raw json.RawMessage, param, correction string) (string, error) {
	trimmed := trimJSONSpace(raw)
	kind := jsonValueKind(trimmed)
	if kind != "string" {
		return "", fmt.Errorf(
			"execute_command argument %q must be a JSON string, got %s; %s",
			param, kind, correction,
		)
	}
	var value string
	if err := json.Unmarshal(trimmed, &value); err != nil {
		return "", fmt.Errorf(
			"execute_command argument %q must be a valid JSON string (%v); %s",
			param, err, correction,
		)
	}
	return value, nil
}

// trimJSONSpace removes only the JSON whitespace characters; Unicode space
// characters such as vertical tab or NBSP are not valid JSON whitespace.
func trimJSONSpace(raw []byte) []byte {
	return bytes.Trim(raw, " \t\r\n")
}

func jsonValueKind(raw []byte) string {
	trimmed := trimJSONSpace(raw)
	if len(trimmed) == 0 {
		return "empty value"
	}
	switch trimmed[0] {
	case '{':
		return "object"
	case '[':
		return "array"
	case '"':
		return "string"
	case 't', 'f':
		return "boolean"
	case 'n':
		return "null"
	default:
		return "number"
	}
}

func formatTimeoutLimit(limit time.Duration) string {
	if limit%time.Second == 0 {
		return fmt.Sprintf("%ds", int64(limit/time.Second))
	}
	return limit.String()
}
