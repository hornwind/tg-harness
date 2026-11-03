package memory

import (
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSanitizeErrorText(t *testing.T) {
	marker := "...[truncated]"
	tests := []struct {
		name       string
		input      string
		wantMaxLen int    // byte length ceiling of the output
		wantMarker bool   // output must end with the truncation marker
		wantValid  bool   // output must be valid UTF-8
		wantPrefix string // leading bytes preserved (empty to skip check)
	}{
		{name: "empty", input: "", wantMaxLen: 512, wantValid: true},
		{name: "short ascii unchanged", input: strings.Repeat("a", 100),
			wantMaxLen: 512, wantValid: true, wantPrefix: strings.Repeat("a", 100)},
		{name: "exactly 512 ascii unchanged", input: strings.Repeat("a", 512),
			wantMaxLen: 512, wantValid: true},
		{name: "513 ascii truncated with marker", input: strings.Repeat("a", 513),
			wantMaxLen: 512, wantMarker: true, wantValid: true},
		{name: "two-byte runes cut mid-rune", input: strings.Repeat("é", 300), // 600 bytes
			wantMaxLen: 512, wantMarker: true, wantValid: true},
		{name: "four-byte emoji cut mid-rune", input: strings.Repeat("\U0001F600", 200),
			wantMaxLen: 512, wantMarker: true, wantValid: true},
		{name: "invalid utf8 replaced not panicked", input: "\xff\xfe" + strings.Repeat("a", 600),
			wantMaxLen: 512, wantMarker: true, wantValid: true},
		{name: "control characters are bounded, not scrubbed", input: "line one\nline two\x07tab\there",
			wantMaxLen: 512, wantValid: true, wantPrefix: "line one\nline two\x07tab\there"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := SanitizeErrorText(tt.input)

			assert.True(t, utf8.ValidString(got), "output must stay valid UTF-8")
			assert.LessOrEqual(t, len(got), tt.wantMaxLen, "output must respect the byte cap")
			if tt.wantMarker {
				assert.True(t, strings.HasSuffix(got, marker), "clipped output must end with the truncation marker")
				// The cut index left of the marker is itself a rune boundary.
				assert.True(t, utf8.ValidString(strings.TrimSuffix(got, marker)),
					"the cut must land on a rune boundary")
				assert.LessOrEqual(t, len(strings.TrimSuffix(got, marker)), MaxLoggedErrorBytes-len(marker),
					"the content part must stay inside the marker budget")
			} else if tt.wantPrefix != "" {
				assert.Equal(t, tt.wantPrefix, got, "short valid input must pass through unchanged")
			}
		})
	}

	t.Run("ascii cut keeps a verbatim prefix", func(t *testing.T) {
		got := SanitizeErrorText(strings.Repeat("a", 513))
		require.True(t, strings.HasSuffix(got, marker))
		assert.Equal(t, strings.Repeat("a", MaxLoggedErrorBytes-len(marker)), strings.TrimSuffix(got, marker))
	})

	t.Run("two-byte cut keeps whole runes only", func(t *testing.T) {
		got := SanitizeErrorText(strings.Repeat("é", 300))
		require.True(t, strings.HasSuffix(got, marker))
		body := strings.TrimSuffix(got, marker)
		assert.Equal(t, strings.Repeat("é", (MaxLoggedErrorBytes-len(marker))/2), body)
	})

	t.Run("invalid bytes become replacement characters", func(t *testing.T) {
		got := SanitizeErrorText("\xff\xfe" + strings.Repeat("a", 600))
		require.True(t, strings.HasSuffix(got, marker))
		body := strings.TrimSuffix(got, marker)
		// Two invalid bytes each re-encode as one 3-byte replacement rune;
		// the remaining budget fills with whole ASCII bytes.
		wantBody := strings.Repeat(string(utf8.RuneError), 2) +
			strings.Repeat("a", MaxLoggedErrorBytes-len(marker)-2*3)
		assert.Equal(t, wantBody, body)
		assert.True(t, utf8.ValidString(body))
	})

	t.Run("short invalid input fully consumed stays unmarked", func(t *testing.T) {
		// 101 input bytes: both invalid bytes are replaced (growing the
		// text to 103 bytes) but nothing is dropped, so no marker.
		got := SanitizeErrorText("\xff" + strings.Repeat("a", 100))
		assert.Equal(t, string(utf8.RuneError)+strings.Repeat("a", 100), got)
		assert.NotContains(t, got, marker)
	})

	t.Run("short invalid input pushed past the marker budget is clipped and marked", func(t *testing.T) {
		// 250 input bytes, all invalid: replacements would inflate to 750
		// bytes, past the 498-byte content budget, so the walk stops early
		// and the marker must report the drop even though the input itself
		// was shorter than the cap.
		got := SanitizeErrorText(strings.Repeat("\xff", 250))
		require.True(t, strings.HasSuffix(got, marker))
		body := strings.TrimSuffix(got, marker)
		assert.Equal(t, strings.Repeat(string(utf8.RuneError), (MaxLoggedErrorBytes-len(marker))/3), body)
		assert.LessOrEqual(t, len(got), MaxLoggedErrorBytes)
	})
}
