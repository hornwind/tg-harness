package shell

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"mvdan.cc/sh/v3/syntax"
)

var errPolicyDenied = errors.New("policy denied the command")

type spyCommandFilter struct {
	calls int
	seen  []Request
	err   error
}

func (s *spyCommandFilter) Check(_ context.Context, cmd Request) error {
	s.calls++
	s.seen = append(s.seen, cmd)
	return s.err
}

func parsedRequestForShell(t *testing.T, command, shell string) Request {
	t.Helper()
	dialect, err := dialectForShell(shell)
	require.NoError(t, err)
	parsed, err := parseCommand(command, shell, dialect)
	require.NoError(t, err)
	return Request{
		Command:            command,
		Shell:              shell,
		Dialect:            dialect,
		trailingBackground: finalStatementBackground(parsed),
	}
}

func TestValidateExecuteCommandFocusedTrailingAmpersandCases(t *testing.T) {
	ctx := t.Context()
	cfg := CommandConfig{Shell: "bash", DefaultTimeout: 60 * time.Second}

	cases := []struct {
		name    string
		input   string
		command string
		wantErr bool
	}{
		{
			name:    "trailing ampersand",
			input:   `{"command":"sleep 5 &"}`,
			command: "sleep 5 &",
			wantErr: true,
		},
		{
			name:    "background then wait",
			input:   `{"command":"cmd & wait"}`,
			command: "cmd & wait",
		},
		{
			name:    "quoted ampersand",
			input:   `{"command":"echo 'a &'"}`,
			command: "echo 'a &'",
		},
		{
			name:    "subshell background",
			input:   `{"command":"(sleep 5 &)"}`,
			command: "(sleep 5 &)",
		},
		{
			name:    "logical and with comment",
			input:   `{"command":"echo a && sleep 5 & # note"}`,
			command: "echo a && sleep 5 & # note",
			wantErr: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req, err := ValidateExecuteCommand(ctx, tc.input, cfg)
			if tc.wantErr {
				require.Error(t, err)
				assert.Equal(t, Request{}, req)
				assert.Contains(t, err.Error(), "trailing top-level background operator")
				assert.Contains(t, err.Error(), "remove the trailing '&'")
				assert.Contains(t, err.Error(), "background: true")
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tc.command, req.Command)
		})
	}
}

func TestTrailingBackgroundOperatorMatrix(t *testing.T) {
	ctx := t.Context()
	cases := []struct {
		name    string
		command string
		allowed bool
	}{
		{name: "quoted ampersand", command: "echo 'a &'", allowed: true},
		{name: "double quoted ampersand", command: `echo "&"`, allowed: true},
		{name: "escaped ampersand", command: `echo a \&`, allowed: true},
		{name: "logical and", command: "make && make test", allowed: true},
		{name: "logical or", command: "make || make test", allowed: true},
		{name: "redirection", command: "cmd 2>&1", allowed: true},
		{name: "heredoc ampersand data", command: "cat <<EOF\nhello &\nEOF", allowed: true},
		{name: "background then wait", command: "cmd & wait", allowed: true},
		{name: "earlier background final foreground", command: "sleep 1 &\necho done", allowed: true},
		{name: "subshell background", command: "(sleep 5 &)", allowed: true},
		{name: "pipeline", command: "echo hi | cat", allowed: true},
		{name: "comment only", command: "# just a comment", allowed: true},
		{name: "plain command", command: "true", allowed: true},
		{name: "trailing ampersand", command: "sleep 5 &"},
		{name: "trailing ampersand comment", command: "sleep 5 & # note"},
		{name: "logical and trailing ampersand", command: "echo a && sleep 5 &"},
		{name: "logical or trailing ampersand", command: "echo a || sleep 5 &"},
		{name: "backgrounded subshell", command: "(sleep 5) &"},
		{name: "backgrounded subshell comment", command: "(sleep 5) & # note"},
		{name: "backgrounded group", command: "{ sleep 5; } &"},
		{name: "backgrounded if", command: "if true; then echo x; fi &"},
		{name: "two background statements", command: "sleep 1 & sleep 5 &"},
	}

	for _, shell := range []string{"sh", "bash", "zsh"} {
		for _, tc := range cases {
			for _, background := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/%s/background=%t", shell, tc.name, background), func(t *testing.T) {
					args := map[string]any{"command": tc.command}
					if background {
						args["background"] = true
					}
					input := commandArgsJSON(t, args)
					cfg := CommandConfig{Shell: shell, DefaultTimeout: 60 * time.Second}

					req, err := ValidateExecuteCommand(ctx, input, cfg)
					if !tc.allowed {
						require.Error(t, err)
						assert.Equal(t, Request{}, req)
						assert.Contains(t, err.Error(), "trailing top-level background operator")
						assert.Contains(t, err.Error(), "remove the trailing '&'")
						assert.Contains(t, err.Error(), "background: true")
						assert.Contains(t, err.Error(), "not run")

						filterReq := parsedRequestForShell(t, tc.command, shell)
						before := filterReq
						filterErr := backgroundOperatorFilter{}.Check(ctx, filterReq)
						require.Error(t, filterErr)
						assert.Equal(t, before, filterReq)
						assert.Equal(t, tc.command, filterReq.Command)

						policy := &spyCommandFilter{err: errPolicyDenied}
						chainErr := runFilterChain(ctx, filterReq, backgroundOperatorFilter{}, policy)
						require.Error(t, chainErr)
						assert.NotErrorIs(t, chainErr, errPolicyDenied)
						assert.Zero(t, policy.calls)
						return
					}

					require.NoError(t, err)
					assert.Equal(t, tc.command, req.Command)
					assert.Equal(t, shell, req.Shell)
					assert.Equal(t, background, req.Background)
					if background {
						assert.Zero(t, req.Timeout)
					} else {
						assert.Equal(t, 60*time.Second, req.Timeout)
					}

					filterReq := parsedRequestForShell(t, tc.command, shell)
					assert.NoError(t, backgroundOperatorFilter{}.Check(ctx, filterReq))
					assert.NoError(t, runFilterChain(ctx, filterReq, productionFilterChain...))
				})
			}
		}
	}
}

func TestParseErrorsNameShellAndDialect(t *testing.T) {
	ctx := t.Context()
	cases := []struct {
		name    string
		shell   string
		command string
		want    []string
		absent  []string
	}{
		{
			name:    "sh rejects double brackets",
			shell:   "sh",
			command: "[[ -f file ]]",
			want:    []string{"sh", "POSIX", "line 1", "column 1", "not supported", "not executed"},
			absent:  []string{"[[", "-f file"},
		},
		{
			name:    "bash reports incomplete quote",
			shell:   "bash",
			command: `echo "unclosed`,
			want:    []string{"bash", "Bash", "line 1", "column ", "incomplete input", "syntax error", "not executed"},
			absent:  []string{"unclosed"},
		},
		{
			name:    "zsh reports parse error",
			shell:   "zsh",
			command: `echo "unclosed`,
			want:    []string{"zsh", "Zsh (experimental)", "line 1", "column ", "not executed"},
			absent:  []string{"unclosed"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			input := commandArgsJSON(t, map[string]any{"command": tc.command})
			req, err := ValidateExecuteCommand(ctx, input, CommandConfig{Shell: tc.shell, DefaultTimeout: time.Minute})
			require.Error(t, err)
			assert.Equal(t, Request{}, req)
			for _, want := range tc.want {
				assert.Contains(t, err.Error(), want)
			}
			for _, absent := range tc.absent {
				assert.NotContains(t, err.Error(), absent)
			}
		})
	}
}

func TestBashAcceptsDoubleBrackets(t *testing.T) {
	req, err := ValidateExecuteCommand(
		t.Context(),
		`{"command":"[[ -f file ]]"}`,
		CommandConfig{Shell: "bash", DefaultTimeout: time.Minute},
	)
	require.NoError(t, err)
	assert.Equal(t, "[[ -f file ]]", req.Command)
	assert.Equal(t, syntax.LangBash, req.Dialect)
}

func TestProductionFilterChainOrder(t *testing.T) {
	require.Len(t, productionFilterChain, 2)
	_, firstIsMandatory := productionFilterChain[0].(backgroundOperatorFilter)
	assert.True(t, firstIsMandatory, "first filter must be the mandatory background-operator filter")
	_, secondIsAllowAll := productionFilterChain[1].(allowAll)
	assert.True(t, secondIsAllowAll, "second filter must be the allow-all policy")
}

func TestMandatoryRejectionPreventsPolicyInvocation(t *testing.T) {
	ctx := t.Context()
	req := parsedRequestForShell(t, "sleep 5 &", "bash")
	policy := &spyCommandFilter{err: errPolicyDenied}

	err := runFilterChain(ctx, req, backgroundOperatorFilter{}, policy)
	require.Error(t, err)
	assert.NotErrorIs(t, err, errPolicyDenied)
	assert.Contains(t, err.Error(), "trailing top-level background operator")
	assert.Zero(t, policy.calls)
	assert.Empty(t, policy.seen)
	assert.Equal(t, "sleep 5 &", req.Command)
}

func TestPolicyRejectionReturnsPolicyError(t *testing.T) {
	ctx := t.Context()
	req := parsedRequestForShell(t, "echo ok", "bash")
	original := req
	policy := &spyCommandFilter{err: errPolicyDenied}

	err := runFilterChain(ctx, req, backgroundOperatorFilter{}, policy)
	require.Error(t, err)
	assert.ErrorIs(t, err, errPolicyDenied)
	assert.Equal(t, errPolicyDenied.Error(), err.Error())
	assert.Equal(t, 1, policy.calls)
	require.Len(t, policy.seen, 1)
	assert.Equal(t, original, policy.seen[0])
	assert.Equal(t, "echo ok", req.Command)
}

func TestProductionChainAllowsValidCommand(t *testing.T) {
	req := parsedRequestForShell(t, "echo ok", "bash")
	assert.NoError(t, runFilterChain(t.Context(), req, productionFilterChain...))
	assert.NoError(t, allowAll{}.Check(t.Context(), req))
}

func TestFilterLayerPerformsNoCommandSideEffects(t *testing.T) {
	ctx := t.Context()
	markerPath := filepath.Join(t.TempDir(), "created-by-command")
	command := fmt.Sprintf("touch %q", markerPath)
	input := commandArgsJSON(t, map[string]any{"command": command})

	req, err := ValidateExecuteCommand(ctx, input, CommandConfig{Shell: "bash", DefaultTimeout: time.Minute})
	require.NoError(t, err)
	assert.Equal(t, command, req.Command)
	_, statErr := os.Stat(markerPath)
	assert.True(t, errors.Is(statErr, fs.ErrNotExist), "validation and filtering must not execute the command")

	rejectedCommand := fmt.Sprintf("touch %q &", markerPath)
	rejectedInput := commandArgsJSON(t, map[string]any{"command": rejectedCommand})
	_, err = ValidateExecuteCommand(ctx, rejectedInput, CommandConfig{Shell: "bash", DefaultTimeout: time.Minute})
	require.Error(t, err)
	_, statErr = os.Stat(markerPath)
	assert.True(t, errors.Is(statErr, fs.ErrNotExist), "filter rejection must not execute the command")
}
