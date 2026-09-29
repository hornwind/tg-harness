package utils_test

import (
	"math"
	"testing"

	"github.com/hornwind/tg-harness/pkg/utils"
)

// Telegram reports message-entity offsets and lengths in UTF-16 code units.
// Astral characters (emoji) occupy two units; BMP characters (Latin,
// Cyrillic, CJK) occupy one.
func TestGetMention(t *testing.T) {
	tests := []struct {
		name     string
		text     string
		position int
		length   int
		want     string
	}{
		// Basic cases
		{"empty string", "", 0, 0, ""},
		{"empty string with position", "", 5, 0, ""},
		{"empty string with length", "", 0, 5, ""},
		{"empty string with both", "", 5, 5, ""},

		// Normal cases
		{"simple mention", "hello world", 0, 5, "hello"},
		{"middle mention", "hello world", 6, 5, "world"},
		{"single character", "a", 0, 1, "a"},

		// Edge cases
		{"position at end", "hello", 5, 0, ""},
		{"length exceeds string", "hello", 0, 10, ""},
		{"negative position", "hello", -1, 2, ""},
		{"negative length", "hello", 1, -1, ""},

		// Unicode cases: one UTF-16 unit per BMP character
		{"unicode characters", "こんにちは", 0, 2, "こん"},
		{"unicode mixed", "hello こんにちは", 6, 2, "こん"},

		// Astral characters span two UTF-16 units
		{"emoji spans two units", "😀", 0, 2, "😀"},
		{"emoji shifts unit offsets", "😀 @bot", 3, 4, "@bot"},

		// Boundary cases
		{"position equals length", "hello", 5, 5, ""},
		{"exact match", "hello", 0, 5, "hello"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := utils.GetMention(tt.text, tt.position, tt.length); got != tt.want {
				t.Errorf("GetMention() = %q, want %q", got, tt.want)
			}
		})
	}
}

// TestGetMention_UTF16Units pins the Telegram wire contract on realistic
// mention shapes: an astral emoji or a ZWJ family emoji before the mention
// shifts the entity offset by its UTF-16 unit count, not its rune count.
func TestGetMention_UTF16Units(t *testing.T) {
	tests := []struct {
		name     string
		text     string
		position int
		length   int
		want     string
	}{
		// "😀 " = 3 UTF-16 units (2 astral + 1 space), mention at offset 3.
		{"emoji before mention", "😀 @mybot", 3, 6, "@mybot"},
		// "Привет " = 7 UTF-16 units (all BMP), mention at offset 7.
		{"cyrillic before mention", "Привет @mybot", 7, 6, "@mybot"},
		// The family emoji is 4 astral members (2 units each) joined by 3 ZWJ
		// (1 unit each) = 11 UTF-16 units but only 7 runes; with the space
		// the mention starts at offset 12.
		{"zwj family before mention", "👨‍👩‍👧‍👦 @mybot", 12, 6, "@mybot"},
		{"end past text", "@mybot", 2, 10, ""},
		{"negative position", "@mybot", -1, 6, ""},
		{"negative length", "@mybot", 0, -6, ""},
		// Extreme offsets must be rejected without integer overflow: a naive
		// position+length check wraps to a negative value and slices out of
		// bounds.
		{"huge position", "@mybot", math.MaxInt64, 6, ""},
		{"huge length", "@mybot", 0, math.MaxInt64, ""},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := utils.GetMention(tt.text, tt.position, tt.length); got != tt.want {
				t.Errorf("GetMention() = %q, want %q", got, tt.want)
			}
		})
	}
}
