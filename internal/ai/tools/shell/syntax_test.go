package shell

import (
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"mvdan.cc/sh/v3/syntax"
)

func TestParseDiagnosticHidesCommandTokens(t *testing.T) {
	const secret = "SECRET_TOKEN_94f2"
	cases := []struct {
		name    string
		shell   string
		command string
		absent  []string
	}{
		{
			name:    "language feature error",
			shell:   "sh",
			command: fmt.Sprintf("[[ a %s c ]]", secret),
			absent:  []string{secret, "[["},
		},
		{
			name:    "arithmetic token syntax error",
			shell:   "bash",
			command: fmt.Sprintf("echo $((1 %s))", secret),
			absent:  []string{secret, "echo"},
		},
		{
			name:    "incomplete quote",
			shell:   "bash",
			command: fmt.Sprintf("echo \"%s", secret),
			absent:  []string{secret, "echo"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dialect, err := dialectForShell(tc.shell)
			require.NoError(t, err)
			input := commandArgsJSON(t, map[string]any{"command": tc.command})
			req, err := ValidateExecuteCommand(t.Context(), input, CommandConfig{Shell: tc.shell, DefaultTimeout: time.Minute})
			require.Error(t, err)
			assert.Equal(t, Request{}, req)
			assert.Contains(t, err.Error(), tc.shell)
			assert.Contains(t, err.Error(), dialectDisplayName(dialect))
			assert.Contains(t, err.Error(), "not executed")
			for _, absent := range tc.absent {
				assert.NotContains(t, err.Error(), absent)
			}
		})
	}
}

func TestParseCommandDiagnosticPositionCauseAndNoLeak(t *testing.T) {
	const secret = "SECRET_TOKEN_94f2"
	pos := syntax.NewPos(10, 3, 7)
	cases := []struct {
		name         string
		err          error
		wantPositive []string
		wantAbsent   []string
	}{
		{
			name:         "parse error value with incomplete input",
			err:          syntax.ParseError{Filename: "command", Pos: pos, Text: secret, Incomplete: true},
			wantPositive: []string{"line 3", "column 7", "incomplete input", "syntax error", "not executed"},
			wantAbsent:   []string{secret, "command:"},
		},
		{
			name:         "parse error pointer",
			err:          &syntax.ParseError{Filename: "command", Pos: pos, Text: secret},
			wantPositive: []string{"line 3", "column 7", "syntax error", "not executed"},
			wantAbsent:   []string{secret, "command:"},
		},
		{
			name:         "wrapped parse error",
			err:          fmt.Errorf("outer: %w", syntax.ParseError{Pos: pos, Text: secret}),
			wantPositive: []string{"line 3", "column 7", "syntax error"},
			wantAbsent:   []string{secret, "outer:"},
		},
		{
			name:         "language error value wrapped",
			err:          fmt.Errorf("outer: %w", syntax.LangError{Pos: pos, Feature: secret, LangUsed: syntax.LangPOSIX}),
			wantPositive: []string{"line 3", "column 7", "not supported", "not executed"},
			wantAbsent:   []string{secret, "outer:"},
		},
		{
			name:         "language error pointer",
			err:          &syntax.LangError{Pos: pos, Feature: secret, LangUsed: syntax.LangPOSIX},
			wantPositive: []string{"line 3", "column 7", "not supported"},
			wantAbsent:   []string{secret},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := parseCommandDiagnostic("sh", syntax.LangPOSIX, tc.err)
			require.Error(t, err)
			for _, want := range tc.wantPositive {
				assert.Contains(t, err.Error(), want)
			}
			for _, absent := range tc.wantAbsent {
				assert.NotContains(t, err.Error(), absent)
			}
		})
	}
}
