package llm_test

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
)

func TestCleanInputRemovesPinnedNoise(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		in   string
		want string
	}{
		{"keeps newlines returns tabs", "a\nb\rc\td", "a\nb\rc\td"},
		{"keeps del", "a\x7fb", "a\x7fb"},
		{"drops zero width", "a\u200bb\u200cc\u200dd", "abcd"},
		{"drops bom and word joiner", "a\ufeffb\u2060c", "abc"},
		{"drops other control", "a\x01b\x1fc", "abc"},
		{"drops invalid utf8 bytes", "a\xffb\xcdc", "abc"},
		{"keeps an encoded replacement char", "a\ufffdb", "a\ufffdb"},
		{"empty", "", ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			if got := llm.CleanInput(c.in); got != c.want {
				t.Fatalf("CleanInput(%q) = %q, want %q", c.in, got, c.want)
			}
		})
	}
}
