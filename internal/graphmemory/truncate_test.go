package graphmemory

import (
	"fmt"
	"strings"
	"testing"
	"unicode/utf8"
)

// Truncation must survive multi-byte text: the sentence-end scan yields
// byte offsets while the cap counts runes, and mixing the units used to
// panic or silently exceed the cap. Every case asserts the three pinned
// properties: no panic, valid UTF-8, at most cap runes.
func TestTruncateAtSentenceUnicode(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		text string
		cap  int
	}{
		{"cyrillic above cap", strings.Repeat("Привет. ", 126), maxSummaryChars},
		{"cyrillic far above cap", strings.Repeat("Привет. ", 300), maxSummaryChars},
		{"cjk without ascii punctuation", strings.Repeat("你好世界。", 300), maxSummaryChars},
		{"cjk with ascii punctuation", strings.Repeat("你好. 世界. ", 200), maxSummaryChars},
		{"emoji above cap", strings.Repeat("🎉🎊. ", 300), maxSummaryChars},
		{"mixed scripts above cap", strings.Repeat("данные データ 🎉 data. ", 120), maxSummaryChars},
		{"ascii above cap", strings.Repeat("Hello there. ", 200), maxSummaryChars},
		{"punctuation just past cap", fmt.Sprintf("%s. end", strings.Repeat("д", maxSummaryChars-2)), maxSummaryChars},
		{"punctuation just before cap", fmt.Sprintf("%s.", strings.Repeat("д", maxSummaryChars-1)) + strings.Repeat("д", 10), maxSummaryChars},
		{"no punctuation above cap", strings.Repeat("данные", 400), maxSummaryChars},
		{"small cap with boundary", "One. Two. Three.", 8},
		{"small cap without boundary", "без границ", 4},
		{"below cap unchanged", "Короткий. Текст.", 100},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			// A panic here fails the test directly; that is the property.
			got := truncateAtSentence(tc.text, tc.cap)
			if !utf8.ValidString(got) {
				t.Fatalf("truncated output is not valid UTF-8: %q", got)
			}
			if n := len([]rune(got)); n > tc.cap {
				t.Fatalf("truncated output holds %d runes, cap is %d", n, tc.cap)
			}
		})
	}
}
