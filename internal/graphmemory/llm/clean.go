package llm

import (
	"strings"
	"unicode/utf8"
)

// CleanInput removes the input-shape noise the pinned client strips
// from every message before sending: undecodable UTF-8 bytes, zero-width
// and byte-order marks, and control characters other than newline,
// carriage return and tab. This function is the single runtime owner of
// the behavior; the prompts package's cleanup helper delegates here.
func CleanInput(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); {
		r, size := utf8.DecodeRuneInString(s[i:])
		if r == utf8.RuneError && size == 1 {
			i++ // undecodable byte, dropped like the utf-8 ignore codec
			continue
		}
		i += size
		if isZeroWidth(r) || (r < 32 && r != '\n' && r != '\r' && r != '\t') {
			continue
		}
		b.WriteRune(r)
	}
	return b.String()
}

func isZeroWidth(r rune) bool {
	switch r {
	case '\u200b', '\u200c', '\u200d', '\ufeff', '\u2060':
		return true
	}
	return false
}
