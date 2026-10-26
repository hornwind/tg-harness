package toolsearch

import (
	"fmt"
	"html"
	"strings"
	"unicode"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
)

// catalogLineEscaper turns the Unicode line separators into their literal
// escape text so a rendered value can never break the one-physical-line-per-
// entry invariant.
var catalogLineEscaper = strings.NewReplacer(
	"\u2028", `\u2028`,
	"\u2029", `\u2029`,
)

// RenderCatalog renders the deferred-tool catalog system message for one
// scope. An empty return value means the caller must emit no message at all;
// every emission site (ctxbuild Build and BuildMinimal, fork-parity tests)
// goes through this single render path.
func RenderCatalog(d *DeferredSet, scope requeststate.ToolScope) string {
	if d == nil {
		return ""
	}
	return d.Catalog(scope)
}

// Catalog renders the guarded catalog for the scope's eligible deferred
// tools: the fixed guard header, one "- name: summary" line per eligible
// entry sorted by exact registry name, and the closing delimiter. A nil set
// or an empty eligible set yields the empty string, so an empty catalog
// emits no message and legacy output stays byte-identical. Escaping is a
// display transformation only: registry identity and the structured search
// JSON keep exact names.
func (d *DeferredSet) Catalog(scope requeststate.ToolScope) string {
	if d == nil {
		return ""
	}
	names := d.Eligible(scope)
	if len(names) == 0 {
		return ""
	}
	lines := make([]string, 0, len(names))
	for _, name := range names {
		lines = append(lines, fmt.Sprintf("- %s: %s", escapeCatalogName(name), escapeCatalogSummary(d.Summary(name))))
	}
	return fmt.Sprintf("%s%s\n%s", catalogGuardHeader, strings.Join(lines, "\n"), catalogGuardFooter)
}

// escapeCatalogSummary escapes the resolved summary for display: the five
// HTML characters first, then the Unicode line separators as literal escape
// text. Capping happens before this function and only on the deterministic
// fallback path; generated values arrive untruncated.
func escapeCatalogSummary(summary string) string {
	return catalogLineEscaper.Replace(html.EscapeString(summary))
}

// escapeCatalogName renders a registry name as a single physical line:
// backslash as \\, the common controls \n \r \t as their two-character
// escapes, remaining control code points and the Unicode line separators as
// \uXXXX (or \UXXXXXXXX beyond the BMP), then the same five HTML characters
// escaped on the result.
func escapeCatalogName(name string) string {
	var b strings.Builder
	b.Grow(len(name))
	for _, r := range name {
		switch {
		case r == '\\':
			b.WriteString(`\\`)
		case r == '\n':
			b.WriteString(`\n`)
		case r == '\r':
			b.WriteString(`\r`)
		case r == '\t':
			b.WriteString(`\t`)
		case unicode.IsControl(r), r == 0x2028, r == 0x2029:
			if r > 0xFFFF {
				fmt.Fprintf(&b, `\U%08x`, r)
			} else {
				fmt.Fprintf(&b, `\u%04x`, r)
			}
		default:
			b.WriteRune(r)
		}
	}
	return html.EscapeString(b.String())
}
