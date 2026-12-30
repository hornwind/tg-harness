package shell

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"mvdan.cc/sh/v3/syntax"
)

func commandArgsJSON(t *testing.T, args map[string]any) string {
	t.Helper()
	data, err := json.Marshal(args)
	require.NoError(t, err)
	return string(data)
}

func TestValidateExecuteCommandValid(t *testing.T) {
	ctx := t.Context()
	defaultCfg := CommandConfig{Shell: "bash", DefaultTimeout: 60 * time.Second}

	t.Run("minimal command uses defaults", func(t *testing.T) {
		req, err := ValidateExecuteCommand(ctx, `{"command":"true"}`, defaultCfg)
		require.NoError(t, err)
		assert.Equal(t, Request{
			Command: "true",
			Shell:   "bash",
			Dialect: syntax.LangBash,
			Timeout: 60 * time.Second,
		}, req)
	})

	t.Run("complex command text is preserved unchanged", func(t *testing.T) {
		command := "  echo 'a  b' && printf \"x&y\"\n"
		input := commandArgsJSON(t, map[string]any{"command": command})
		req, err := ValidateExecuteCommand(ctx, input, defaultCfg)
		require.NoError(t, err)
		assert.Equal(t, command, req.Command)
		assert.Equal(t, 60*time.Second, req.Timeout)
	})

	t.Run("directory override is preserved raw", func(t *testing.T) {
		directory := "relative/../dir with space"
		input := commandArgsJSON(t, map[string]any{"command": "true", "directory": directory})
		req, err := ValidateExecuteCommand(ctx, input, defaultCfg)
		require.NoError(t, err)
		assert.Equal(t, directory, req.WorkingDir)
		assert.Equal(t, 60*time.Second, req.Timeout)
	})

	t.Run("nonblank directory with surrounding spaces preserved", func(t *testing.T) {
		directory := "  relative/dir with spaces  "
		input := commandArgsJSON(t, map[string]any{"command": "true", "directory": directory})
		req, err := ValidateExecuteCommand(ctx, input, defaultCfg)
		require.NoError(t, err)
		assert.Equal(t, directory, req.WorkingDir)
	})

	t.Run("valid unicode command preserved", func(t *testing.T) {
		command := "printf 'héllo 世界'"
		input := commandArgsJSON(t, map[string]any{"command": command})
		req, err := ValidateExecuteCommand(ctx, input, defaultCfg)
		require.NoError(t, err)
		assert.Equal(t, command, req.Command)
	})

	t.Run("timeout equal or shorter than default", func(t *testing.T) {
		cases := []struct {
			name        string
			timeout     string
			wantTimeout time.Duration
		}{
			{name: "equal seconds", timeout: "60s", wantTimeout: 60 * time.Second},
			{name: "equal minutes", timeout: "1m", wantTimeout: 60 * time.Second},
			{name: "shorter seconds", timeout: "30s", wantTimeout: 30 * time.Second},
			{name: "shorter milliseconds", timeout: "1500ms", wantTimeout: 1500 * time.Millisecond},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				input := commandArgsJSON(t, map[string]any{"command": "true", "timeout": tc.timeout})
				req, err := ValidateExecuteCommand(ctx, input, defaultCfg)
				require.NoError(t, err)
				assert.Equal(t, tc.wantTimeout, req.Timeout)
			})
		}
	})

	t.Run("background defaults to false", func(t *testing.T) {
		req, err := ValidateExecuteCommand(ctx, `{"command":"true","background":false}`, defaultCfg)
		require.NoError(t, err)
		assert.False(t, req.Background)
		assert.Equal(t, 60*time.Second, req.Timeout)
	})

	t.Run("background true clears foreground timeout", func(t *testing.T) {
		req, err := ValidateExecuteCommand(ctx, `{"command":"true","background":true}`, defaultCfg)
		require.NoError(t, err)
		assert.Equal(t, Request{
			Command:    "true",
			Shell:      "bash",
			Dialect:    syntax.LangBash,
			Background: true,
			Timeout:    0,
		}, req)
	})

	t.Run("explicit background false with timeout", func(t *testing.T) {
		req, err := ValidateExecuteCommand(ctx, `{"command":"true","timeout":"30s","background":false}`, defaultCfg)
		require.NoError(t, err)
		assert.False(t, req.Background)
		assert.Equal(t, 30*time.Second, req.Timeout)
	})

	t.Run("configured shells select dialects", func(t *testing.T) {
		cases := []struct {
			shell   string
			dialect syntax.LangVariant
		}{
			{shell: "sh", dialect: syntax.LangPOSIX},
			{shell: "bash", dialect: syntax.LangBash},
			{shell: "zsh", dialect: syntax.LangZsh},
		}
		for _, tc := range cases {
			t.Run(tc.shell, func(t *testing.T) {
				cfg := CommandConfig{Shell: tc.shell, DefaultTimeout: time.Minute}
				req, err := ValidateExecuteCommand(ctx, `{"command":"echo ok"}`, cfg)
				require.NoError(t, err)
				assert.Equal(t, tc.shell, req.Shell)
				assert.Equal(t, tc.dialect, req.Dialect)
			})
		}
	})

	t.Run("exact field names accepted together", func(t *testing.T) {
		req, err := ValidateExecuteCommand(
			ctx,
			`{"command":"echo ok","directory":"/tmp","timeout":"30s","background":false,"environment":"amber"}`,
			defaultCfg,
		)
		require.NoError(t, err)
		assert.Equal(t, Request{
			Command:    "echo ok",
			WorkingDir: "/tmp",
			Shell:      "bash",
			Dialect:    syntax.LangBash,
			Timeout:    30 * time.Second,
		}, req)
	})

	t.Run("environment values are accepted by request validation", func(t *testing.T) {
		for _, environment := range []string{"", "default", "amber"} {
			input := commandArgsJSON(t, map[string]any{"command": "true", "environment": environment})
			req, err := ValidateExecuteCommand(ctx, input, defaultCfg)
			require.NoError(t, err)
			assert.Equal(t, "true", req.Command)
		}
	})
}

func TestValidateExecuteCommandInvalid(t *testing.T) {
	ctx := t.Context()
	defaultCfg := CommandConfig{Shell: "bash", DefaultTimeout: 60 * time.Second}

	cases := []struct {
		name  string
		input string
		cfg   CommandConfig
		want  []string
	}{
		{
			name:  "empty input",
			input: "",
			cfg:   defaultCfg,
			want:  []string{"execute_command", "JSON object", "command"},
		},
		{
			name:  "malformed object",
			input: `{"command":`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "could not parse", "JSON object"},
		},
		{
			name:  "malformed non-object",
			input: "not json",
			cfg:   defaultCfg,
			want:  []string{"execute_command", "could not parse"},
		},
		{
			name:  "array input",
			input: `["true"]`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "JSON object", "array"},
		},
		{
			name:  "null input",
			input: `null`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "JSON object", "null"},
		},
		{
			name:  "string input",
			input: `"true"`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "JSON object", "string"},
		},
		{
			name:  "number input",
			input: `123`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "JSON object", "number"},
		},
		{
			name:  "boolean input",
			input: `true`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "JSON object", "boolean"},
		},
		{
			name:  "trailing object",
			input: `{"command":"true"}{"command":"true"}`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "trailing", "exactly one JSON object"},
		},
		{
			name:  "trailing garbage",
			input: `{"command":"true"} trailing`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "trailing"},
		},
		{
			name:  "vertical tab around object",
			input: "\v{\"command\":\"true\"}\v",
			cfg:   defaultCfg,
			want:  []string{"execute_command", "could not parse", "JSON object"},
		},
		{
			name:  "trailing vertical tab",
			input: "{\"command\":\"true\"}\v",
			cfg:   defaultCfg,
			want:  []string{"execute_command", "trailing"},
		},
		{
			name:  "invalid utf8 inside string",
			input: "{\"command\":\"bad\xff\"}",
			cfg:   defaultCfg,
			want:  []string{"execute_command", "valid UTF-8"},
		},
		{
			name:  "unknown property",
			input: `{"command":"true","extra":1}`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "extra", "command, directory, timeout, background, and environment"},
		},
		{
			name:  "uppercase property name",
			input: `{"COMMAND":"true"}`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "COMMAND", "command", "exact lowercase", "command, directory, timeout, background, and environment"},
		},
		{
			name:  "mixed case property name",
			input: `{"command":"true","Background":true}`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "Background", "background", "exact lowercase", "command, directory, timeout, background, and environment"},
		},
		{
			name:  "duplicate property first invalid second valid",
			input: `{"command":false,"command":"true"}`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "duplicate", "command", "command, directory, timeout, background, and environment"},
		},
		{
			name:  "duplicate property both valid",
			input: `{"command":"true","command":"false"}`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "duplicate", "command"},
		},
		{
			name:  "duplicate optional property",
			input: `{"command":"true","timeout":"30s","timeout":"10s"}`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "duplicate", "timeout"},
		},
		{
			name:  "case variant after exact property",
			input: `{"command":"true","COMMAND":"true"}`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "COMMAND", "exact lowercase", `"command"`},
		},
		{
			name:  "missing command",
			input: `{}`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "missing", "command"},
		},
		{
			name:  "empty command",
			input: `{"command":""}`,
			cfg:   defaultCfg,
			want:  []string{"command", "not be empty"},
		},
		{
			name:  "whitespace command",
			input: `{"command":"   \t\n"}`,
			cfg:   defaultCfg,
			want:  []string{"command", "not be empty"},
		},
		{
			name:  "command contains NUL",
			input: `{"command":"echo\u0000hi"}`,
			cfg:   defaultCfg,
			want:  []string{"command", "NUL", "remove NUL bytes"},
		},
		{
			name:  "command wrong type number",
			input: `{"command":123}`,
			cfg:   defaultCfg,
			want:  []string{"command", "JSON string", "number"},
		},
		{
			name:  "command wrong type null",
			input: `{"command":null}`,
			cfg:   defaultCfg,
			want:  []string{"command", "JSON string", "null"},
		},
		{
			name:  "command wrong type boolean",
			input: `{"command":true}`,
			cfg:   defaultCfg,
			want:  []string{"command", "JSON string", "boolean"},
		},
		{
			name:  "command wrong type array",
			input: `{"command":["true"]}`,
			cfg:   defaultCfg,
			want:  []string{"command", "JSON string", "array"},
		},
		{
			name:  "command wrong type object",
			input: `{"command":{}}`,
			cfg:   defaultCfg,
			want:  []string{"command", "JSON string", "object"},
		},
		{
			name:  "directory empty",
			input: `{"command":"true","directory":""}`,
			cfg:   defaultCfg,
			want:  []string{"directory", "not be empty"},
		},
		{
			name:  "directory whitespace only",
			input: `{"command":"true","directory":"   "}`,
			cfg:   defaultCfg,
			want:  []string{"directory", "not be empty", "whitespace-only"},
		},
		{
			name:  "directory contains NUL",
			input: `{"command":"true","directory":"a\u0000b"}`,
			cfg:   defaultCfg,
			want:  []string{"directory", "NUL"},
		},
		{
			name:  "directory wrong type",
			input: `{"command":"true","directory":5}`,
			cfg:   defaultCfg,
			want:  []string{"directory", "JSON string", "number"},
		},
		{
			name:  "directory wrong type null",
			input: `{"command":"true","directory":null}`,
			cfg:   defaultCfg,
			want:  []string{"directory", "JSON string", "null"},
		},
		{
			name:  "timeout empty",
			input: `{"command":"true","timeout":""}`,
			cfg:   defaultCfg,
			want:  []string{"timeout", "not be empty", "60s"},
		},
		{
			name:  "timeout invalid text",
			input: `{"command":"true","timeout":"soon"}`,
			cfg:   defaultCfg,
			want:  []string{"timeout", "not a valid Go duration", "60s"},
		},
		{
			name:  "timeout invalid format",
			input: `{"command":"true","timeout":"5"}`,
			cfg:   defaultCfg,
			want:  []string{"timeout", "not a valid Go duration"},
		},
		{
			name:  "timeout zero",
			input: `{"command":"true","timeout":"0s"}`,
			cfg:   defaultCfg,
			want:  []string{"timeout", "positive", "60s"},
		},
		{
			name:  "timeout negative",
			input: `{"command":"true","timeout":"-5s"}`,
			cfg:   defaultCfg,
			want:  []string{"timeout", "positive", "60s"},
		},
		{
			name:  "timeout over default",
			input: `{"command":"true","timeout":"61s"}`,
			cfg:   defaultCfg,
			want:  []string{"timeout", "exceeds the configured maximum", "60s"},
		},
		{
			name:  "timeout over default in minutes",
			input: `{"command":"true","timeout":"2m"}`,
			cfg:   defaultCfg,
			want:  []string{"timeout", "exceeds the configured maximum", "60s"},
		},
		{
			name:  "timeout wrong type",
			input: `{"command":"true","timeout":30}`,
			cfg:   defaultCfg,
			want:  []string{"timeout", "JSON string", "number"},
		},
		{
			name:  "timeout wrong type null",
			input: `{"command":"true","timeout":null}`,
			cfg:   defaultCfg,
			want:  []string{"timeout", "JSON string", "null"},
		},
		{
			name:  "background wrong type string",
			input: `{"command":"true","background":"true"}`,
			cfg:   defaultCfg,
			want:  []string{"background", "JSON boolean", "string"},
		},
		{
			name:  "background wrong type number",
			input: `{"command":"true","background":1}`,
			cfg:   defaultCfg,
			want:  []string{"background", "JSON boolean", "number"},
		},
		{
			name:  "background wrong type null",
			input: `{"command":"true","background":null}`,
			cfg:   defaultCfg,
			want:  []string{"background", "JSON boolean", "null"},
		},
		{
			name:  "timeout with background",
			input: `{"command":"true","timeout":"30s","background":true}`,
			cfg:   defaultCfg,
			want:  []string{"timeout", "background", "foreground", "omit"},
		},
		{
			name:  "default-length timeout with background",
			input: `{"command":"true","timeout":"60s","background":true}`,
			cfg:   defaultCfg,
			want:  []string{"timeout", "background", "foreground"},
		},
		{
			name:  "environment wrong type null",
			input: `{"command":"true","environment":null}`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "environment", "string"},
		},
		{
			name:  "environment wrong type number",
			input: `{"command":"true","environment":5}`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "environment", "string"},
		},
		{
			name:  "uppercase environment property",
			input: `{"command":"true","Environment":"amber"}`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "Environment", "environment", "exact lowercase"},
		},
		{
			name:  "duplicate environment property",
			input: `{"command":"true","environment":"amber","environment":"host"}`,
			cfg:   defaultCfg,
			want:  []string{"execute_command", "duplicate", "environment"},
		},
		{
			name:  "unsupported configured shell",
			input: `{"command":"true"}`,
			cfg:   CommandConfig{Shell: "fish", DefaultTimeout: time.Minute},
			want:  []string{"fish", "sh", "bash", "zsh"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req, err := ValidateExecuteCommand(ctx, tc.input, tc.cfg)
			require.Error(t, err)
			assert.Equal(t, Request{}, req)
			for _, want := range tc.want {
				assert.Contains(t, err.Error(), want)
			}
		})
	}
}

func TestValidateShellInfoArgsValid(t *testing.T) {
	for _, input := range []string{
		"{}", " { } ", "{}\n", "{\t}\n",
		`{"environment":"default"}`,
		`{"environment":"cri"}`,
		` { "environment" : "host" } `,
	} {
		t.Run(input, func(t *testing.T) {
			require.NoError(t, ValidateShellInfoArgs(input))
		})
	}
}

func TestDecodeShellInfoArgsSelector(t *testing.T) {
	for _, tc := range []struct {
		input string
		want  string
	}{
		{input: "{}", want: ""},
		{input: `{"environment":""}`, want: ""},
		{input: `{"environment":"default"}`, want: "default"},
		{input: `{"environment":" my-shell "}`, want: " my-shell "},
	} {
		t.Run(tc.input, func(t *testing.T) {
			selector, err := decodeShellInfoArgs(tc.input)
			require.NoError(t, err)
			assert.Equal(t, tc.want, selector)
		})
	}
}

func TestValidateShellInfoArgsInvalid(t *testing.T) {
	cases := []struct {
		name  string
		input string
		want  []string
	}{
		{name: "empty", input: "", want: []string{"shell_info", "could not parse", "only environment"}},
		{name: "whitespace only", input: "   ", want: []string{"shell_info", "could not parse", "only environment"}},
		{name: "malformed", input: "{", want: []string{"shell_info", "could not parse", "only environment"}},
		{name: "array", input: "[]", want: []string{"shell_info", "JSON object", "array", "environment"}},
		{name: "null", input: "null", want: []string{"shell_info", "JSON object", "null", "environment"}},
		{name: "string", input: `"text"`, want: []string{"shell_info", "JSON object", "string", "environment"}},
		{name: "number", input: "5", want: []string{"shell_info", "JSON object", "number", "environment"}},
		{name: "boolean", input: "true", want: []string{"shell_info", "JSON object", "boolean", "environment"}},
		{
			name:  "extra property",
			input: `{"command":"true"}`,
			want:  []string{"shell_info", "unknown argument", "command", "only environment"},
		},
		{
			name:  "multiple extra properties",
			input: `{"b":2,"a":1}`,
			want:  []string{"shell_info", "unknown argument", "only environment"},
		},
		{
			name:  "uppercase environment property",
			input: `{"Environment":"cri"}`,
			want:  []string{"shell_info", "unknown argument", "Environment", "only environment"},
		},
		{
			name:  "duplicate environment property",
			input: `{"environment":"cri","environment":"host"}`,
			want:  []string{"shell_info", "duplicate argument", "environment"},
		},
		{
			name:  "environment wrong type number",
			input: `{"environment":5}`,
			want:  []string{"environment", "must be a string"},
		},
		{
			name:  "environment wrong type null",
			input: `{"environment":null}`,
			want:  []string{"environment", "must be a string"},
		},
		{
			name:  "environment wrong type boolean",
			input: `{"environment":true}`,
			want:  []string{"environment", "must be a string"},
		},
		{
			name:  "environment wrong type array",
			input: `{"environment":["cri"]}`,
			want:  []string{"environment", "must be a string"},
		},
		{name: "trailing object", input: "{}{}", want: []string{"shell_info", "trailing", "only environment"}},
		{name: "trailing scalar", input: "{} 1", want: []string{"shell_info", "trailing", "only environment"}},
		{name: "trailing garbage", input: "{} trailing", want: []string{"shell_info", "trailing", "only environment"}},
		{
			name:  "vertical tab around object",
			input: "\v{}\v",
			want:  []string{"shell_info", "could not parse", "only environment"},
		},
		{
			name:  "trailing vertical tab",
			input: "{}\v",
			want:  []string{"shell_info", "trailing", "only environment"},
		},
		{
			name:  "invalid utf8 inside string",
			input: "{\"environment\":\"bad\xff\"}",
			want:  []string{"shell_info", "valid UTF-8"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidateShellInfoArgs(tc.input)
			require.Error(t, err)
			for _, want := range tc.want {
				assert.Contains(t, err.Error(), want)
			}
		})
	}
}
func TestValidateRejectsInvalidUTF8WithoutEchoingInput(t *testing.T) {
	const sentinel = "secret-SENTINEL"

	executeInput := "{\"command\":\"secret-SENTINEL\xff\"}"
	_, err := ValidateExecuteCommand(
		t.Context(),
		executeInput,
		CommandConfig{Shell: "bash", DefaultTimeout: time.Minute},
	)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "valid UTF-8")
	assert.NotContains(t, err.Error(), sentinel)
	assert.NotContains(t, err.Error(), "\xff")

	infoInput := "{\"a\":\"secret-SENTINEL\xff\"}"
	err = ValidateShellInfoArgs(infoInput)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "valid UTF-8")
	assert.NotContains(t, err.Error(), sentinel)
	assert.NotContains(t, err.Error(), "\xff")
}
