package filesystem

import (
	"fmt"
	"regexp"
	"strings"
	"unicode/utf8"
)

// globMatcher matches candidates against a full-string anchored pattern.
type globMatcher struct {
	re *regexp.Regexp
}

func (m *globMatcher) match(candidate string) bool {
	return m.re.MatchString(candidate)
}

// compileGlob translates reference glob syntax into an anchored Go regular
// expression. Callers handle case folding and decide which candidate text to
// match.
func compileGlob(pattern string) (*globMatcher, error) {
	expr, err := globToRegexp(pattern)
	if err != nil {
		return nil, fmt.Errorf(
			"invalid glob pattern %q: %v; fix the pattern syntax (balance brackets and braces, remove trailing backslashes, and avoid invalid character ranges) and retry",
			pattern, err,
		)
	}
	re, err := regexp.Compile(expr)
	if err != nil {
		return nil, fmt.Errorf(
			"invalid glob pattern %q: %v; fix the pattern syntax (check character class ranges, brackets, and braces) and retry",
			pattern, err,
		)
	}
	return &globMatcher{re: re}, nil
}

// compileIncludeGlob builds the include matcher: a pattern containing "*" is
// lowercased and used as-is; any other pattern is wrapped to match a base name
// containing the text case-insensitively.
func compileIncludeGlob(pattern string) (*globMatcher, error) {
	glob := strings.ToLower(pattern)
	if !strings.Contains(pattern, "*") {
		glob = fmt.Sprintf("**/*%s*", glob)
	}
	matcher, err := compileGlob(glob)
	if err != nil {
		return nil, fmt.Errorf("include pattern %q: %w", pattern, err)
	}
	return matcher, nil
}

// compileExcludeGlob builds the exclude matcher: a pattern containing "*" has
// one leading "/" stripped and keeps its case; any other pattern is wrapped to
// match a relative path containing the text case-sensitively.
func compileExcludeGlob(pattern string) (*globMatcher, error) {
	var glob string
	if strings.Contains(pattern, "*") {
		glob = strings.TrimPrefix(pattern, "/")
	} else {
		glob = fmt.Sprintf("*%s*", pattern)
	}
	matcher, err := compileGlob(glob)
	if err != nil {
		return nil, fmt.Errorf("exclude pattern %q: %w", pattern, err)
	}
	return matcher, nil
}

func globToRegexp(pattern string) (string, error) {
	body, err := translateGlob(pattern)
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("^%s$", body), nil
}

func translateGlob(pattern string) (string, error) {
	var b strings.Builder
	for i := 0; i < len(pattern); {
		switch pattern[i] {
		case '\\':
			r, next, err := consumeGlobEscape(pattern, i)
			if err != nil {
				return "", err
			}
			b.WriteString(regexp.QuoteMeta(string(r)))
			i = next
		case '*':
			if i+1 < len(pattern) && pattern[i+1] == '*' {
				if i+2 < len(pattern) && pattern[i+2] == '/' {
					b.WriteString("(?:[^/]+/)*")
					i += 3
				} else {
					b.WriteString("(?s:.*)")
					i += 2
				}
				continue
			}
			b.WriteString("[^/]*")
			i++
		case '?':
			b.WriteString("[^/]")
			i++
		case '[':
			class, next, err := translateGlobClass(pattern, i)
			if err != nil {
				return "", err
			}
			b.WriteString(class)
			i = next
		case '{':
			group, next, err := translateGlobBrace(pattern, i)
			if err != nil {
				return "", err
			}
			b.WriteString(group)
			i = next
		default:
			start := i
			for i < len(pattern) && !isGlobSpecialByte(pattern[i]) {
				i++
			}
			b.WriteString(regexp.QuoteMeta(pattern[start:i]))
		}
	}
	return b.String(), nil
}

func consumeGlobEscape(pattern string, start int) (rune, int, error) {
	if start+1 >= len(pattern) {
		return 0, 0, fmt.Errorf("trailing backslash at byte %d", start)
	}
	r, size := utf8.DecodeRuneInString(pattern[start+1:])
	if r == utf8.RuneError && size == 1 {
		return 0, 0, fmt.Errorf("invalid UTF-8 byte after backslash at byte %d", start+1)
	}
	return r, start + 1 + size, nil
}

func isGlobSpecialByte(ch byte) bool {
	switch ch {
	case '\\', '*', '?', '[', '{':
		return true
	default:
		return false
	}
}

// findGlobClassEnd locates the closing "]" of a character class starting at
// start. It returns the closing index, the content start index (after an
// optional "!" negation marker), and whether the class is negated.
func findGlobClassEnd(pattern string, start int) (end, contentStart int, negated bool, err error) {
	i := start + 1
	if i < len(pattern) && pattern[i] == '!' {
		negated = true
		i++
	}
	contentStart = i
	// A leading "]" is a literal member of the class, matching shell globs.
	if i < len(pattern) && pattern[i] == ']' {
		i++
	}
	for i < len(pattern) {
		switch pattern[i] {
		case '\\':
			if i+1 >= len(pattern) {
				return 0, 0, false, fmt.Errorf("character class starting at byte %d ends with a trailing backslash", start)
			}
			_, size := utf8.DecodeRuneInString(pattern[i+1:])
			i += 1 + size
		case ']':
			return i, contentStart, negated, nil
		default:
			i++
		}
	}
	return 0, 0, false, fmt.Errorf("unclosed character class starting at byte %d", start)
}

func translateGlobClass(pattern string, start int) (string, int, error) {
	end, contentStart, negated, err := findGlobClassEnd(pattern, start)
	if err != nil {
		return "", 0, err
	}
	var b strings.Builder
	b.WriteByte('[')
	if negated {
		b.WriteByte('^')
	}
	content := pattern[contentStart:end]
	for i := 0; i < len(content); {
		r, size := utf8.DecodeRuneInString(content[i:])
		if r == utf8.RuneError && size == 1 {
			return "", 0, fmt.Errorf("invalid UTF-8 byte in character class at byte %d", contentStart+i)
		}
		if r == '\\' {
			escaped, escSize := utf8.DecodeRuneInString(content[i+size:])
			if escaped == utf8.RuneError && escSize == 1 {
				return "", 0, fmt.Errorf("trailing backslash in character class starting at byte %d", start)
			}
			writeGlobClassEscapedRune(&b, escaped)
			i += size + escSize
			continue
		}
		switch r {
		case ']', '[', '^':
			b.WriteByte('\\')
		}
		b.WriteRune(r)
		i += size
	}
	b.WriteByte(']')
	return b.String(), end + 1, nil
}

func writeGlobClassEscapedRune(b *strings.Builder, r rune) {
	switch r {
	case '\\', ']', '[', '^', '-':
		b.WriteByte('\\')
	}
	b.WriteRune(r)
}

func translateGlobBrace(pattern string, start int) (string, int, error) {
	depth := 0
	segmentStart := start + 1
	i := start + 1
	var alternatives []string
	closed := false
	for i < len(pattern) {
		switch pattern[i] {
		case '\\':
			if i+1 >= len(pattern) {
				return "", 0, fmt.Errorf("trailing backslash in brace group starting at byte %d", start)
			}
			_, size := utf8.DecodeRuneInString(pattern[i+1:])
			i += 1 + size
		case '[':
			end, _, _, err := findGlobClassEnd(pattern, i)
			if err != nil {
				return "", 0, err
			}
			i = end + 1
		case '{':
			depth++
			i++
		case '}':
			if depth == 0 {
				alternatives = append(alternatives, pattern[segmentStart:i])
				closed = true
			} else {
				depth--
				i++
			}
		case ',':
			if depth == 0 {
				alternatives = append(alternatives, pattern[segmentStart:i])
				segmentStart = i + 1
			}
			i++
		default:
			i++
		}
		if closed {
			break
		}
	}
	if !closed {
		return "", 0, fmt.Errorf("unclosed brace group starting at byte %d", start)
	}
	translated := make([]string, 0, len(alternatives))
	for _, alternative := range alternatives {
		body, err := translateGlob(alternative)
		if err != nil {
			return "", 0, err
		}
		translated = append(translated, body)
	}
	return fmt.Sprintf("(?:%s)", strings.Join(translated, "|")), i + 1, nil
}
