package utils_test

import (
	"testing"

	"github.com/hornwind/tg-harness/pkg/utils"
)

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

		// Unicode cases
		{"unicode characters", "こんにちは", 0, 2, "こん"},
		{"unicode mixed", "hello こんにちは", 6, 2, "こん"},

		// Boundary cases
		{"position equals length", "hello", 5, 5, ""},
		{"exact match", "hello", 0, 5, "hello"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := utils.GetMention(tt.text, tt.position, tt.length); got != tt.want {
				t.Errorf("GetMention() = %v, want %v", got, tt.want)
			}
		})
	}
}
