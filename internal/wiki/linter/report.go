package linter

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// FormatReport formats lint findings into a markdown report grouped by severity.
func FormatReport(findings []LintFinding) string {
	errors := filterBySeverity(findings, SeverityError)
	warnings := filterBySeverity(findings, SeverityWarning)
	suggestions := filterBySeverity(findings, SeveritySuggestion)

	sortByCode(errors)
	sortByCode(warnings)
	sortByCode(suggestions)

	var sb strings.Builder
	sb.WriteString("# Wiki Lint Report\n\n")

	sb.WriteString(fmt.Sprintf("## Errors (%d)\n", len(errors)))
	for _, f := range errors {
		sb.WriteString(fmt.Sprintf("- **[%s]** %s: %s\n", f.Code, f.File, f.Message))
	}
	if len(errors) == 0 {
		sb.WriteString("\n")
	}

	sb.WriteString(fmt.Sprintf("\n## Warnings (%d)\n", len(warnings)))
	for _, f := range warnings {
		sb.WriteString(fmt.Sprintf("- **[%s]** %s: %s\n", f.Code, f.File, f.Message))
	}
	if len(warnings) == 0 {
		sb.WriteString("\n")
	}

	sb.WriteString(fmt.Sprintf("\n## Suggestions (%d)\n", len(suggestions)))
	for _, f := range suggestions {
		sb.WriteString(fmt.Sprintf("- **[%s]** %s: %s\n", f.Code, f.File, f.Message))
	}
	if len(suggestions) == 0 {
		sb.WriteString("\n")
	}

	sb.WriteString(fmt.Sprintf("\n---\n**Total issues: %d**\n", len(findings)))
	return sb.String()
}

// WriteReport writes the lint report to _lint-report.md in the wiki directory.
func WriteReport(wikiDir string, report string) error {
	path := filepath.Join(wikiDir, "_lint-report.md")
	return os.WriteFile(path, []byte(report), 0644)
}

// filterBySeverity returns findings matching the given severity.
func filterBySeverity(findings []LintFinding, severity Severity) []LintFinding {
	var result []LintFinding
	for _, f := range findings {
		if f.Severity == severity {
			result = append(result, f)
		}
	}
	return result
}

// sortByCode sorts findings by their Code field.
func sortByCode(findings []LintFinding) {
	slices.SortFunc(findings, func(a, b LintFinding) int {
		if a.Code < b.Code {
			return -1
		}
		if a.Code > b.Code {
			return 1
		}
		return 0
	})
}
