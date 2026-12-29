package shell

import (
	"errors"
	"fmt"
	"strings"

	"mvdan.cc/sh/v3/syntax"
)

const (
	shellNameSH   = "sh"
	shellNameBash = "bash"
	shellNameZsh  = "zsh"
)

func dialectForShell(shell string) (syntax.LangVariant, error) {
	switch shell {
	case shellNameSH:
		return syntax.LangPOSIX, nil
	case shellNameBash:
		return syntax.LangBash, nil
	case shellNameZsh:
		// Zsh parsing is experimental in mvdan.cc/sh and may reject or misparse
		// valid Zsh constructs; sh and bash are the authoritative dialects.
		return syntax.LangZsh, nil
	default:
		return 0, fmt.Errorf(
			"configured shell %q is not supported; supported shell values are \"sh\", \"bash\", and \"zsh\"; fix the shell configuration and retry",
			shell,
		)
	}
}

func parseCommand(command, shell string, dialect syntax.LangVariant) (*syntax.File, error) {
	parser := syntax.NewParser(syntax.Variant(dialect), syntax.KeepComments(true))
	file, err := parser.Parse(strings.NewReader(command), "command")
	if err != nil {
		return nil, parseCommandDiagnostic(shell, dialect, err)
	}
	return file, nil
}

func parseCommandDiagnostic(shell string, dialect syntax.LangVariant, err error) error {
	position := ""
	if pos, ok := syntaxErrorPosition(err); ok && pos.IsValid() {
		if line, col := pos.Line(), pos.Col(); line > 0 && col > 0 {
			position = fmt.Sprintf(" at line %d, column %d", line, col)
		}
	}
	incomplete := ""
	if syntaxErrorIncomplete(err) {
		incomplete = " (incomplete input)"
	}
	cause := "syntax error"
	if syntaxLanguageFeatureError(err) {
		cause = "the command uses a language feature not supported by the configured dialect"
	}
	return fmt.Errorf(
		"command syntax is invalid for configured shell %q (%s dialect)%s%s: %s; correct the shell syntax for that shell and retry; the command was not executed",
		shell, dialectDisplayName(dialect), position, incomplete, cause,
	)
}

func syntaxLanguageFeatureError(err error) bool {
	if _, ok := errors.AsType[syntax.LangError](err); ok {
		return true
	}
	if langErr, ok := errors.AsType[*syntax.LangError](err); ok && langErr != nil {
		return true
	}
	return false
}

func syntaxErrorPosition(err error) (syntax.Pos, bool) {
	if parseErr, ok := errors.AsType[syntax.ParseError](err); ok {
		return parseErr.Pos, true
	}
	if parseErr, ok := errors.AsType[*syntax.ParseError](err); ok && parseErr != nil {
		return parseErr.Pos, true
	}
	if langErr, ok := errors.AsType[syntax.LangError](err); ok {
		return langErr.Pos, true
	}
	if langErr, ok := errors.AsType[*syntax.LangError](err); ok && langErr != nil {
		return langErr.Pos, true
	}
	return syntax.Pos{}, false
}

func syntaxErrorIncomplete(err error) bool {
	if syntax.IsIncomplete(err) {
		return true
	}
	if parseErr, ok := errors.AsType[syntax.ParseError](err); ok {
		return parseErr.Incomplete
	}
	if parseErr, ok := errors.AsType[*syntax.ParseError](err); ok && parseErr != nil {
		return parseErr.Incomplete
	}
	return false
}

func dialectDisplayName(dialect syntax.LangVariant) string {
	switch dialect {
	case syntax.LangPOSIX:
		return "POSIX"
	case syntax.LangBash:
		return "Bash"
	case syntax.LangZsh:
		return "Zsh (experimental)"
	default:
		return dialect.String()
	}
}

func finalStatementBackground(file *syntax.File) bool {
	if file == nil || len(file.Stmts) == 0 {
		return false
	}
	return file.Stmts[len(file.Stmts)-1].Background
}
