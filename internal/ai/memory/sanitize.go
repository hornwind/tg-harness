package memory

import (
	"strings"
	"unicode/utf8"
)

// MaxLoggedErrorBytes bounds the encoded size of error text that reaches
// logs or the journal's last-error field.
const MaxLoggedErrorBytes = 512

// truncationMarker is appended when text is clipped so a reader can tell
// the message was longer; it is budgeted inside the cap, never appended
// past it.
const truncationMarker = "...[truncated]"

// SanitizeErrorText bounds error text for logging and journal persistence.
// It replaces invalid UTF-8 sequences with the replacement character and
// truncates to at most MaxLoggedErrorBytes bytes, cutting only at rune
// boundaries so the output stays valid UTF-8. Input that already fits and
// is valid passes through unchanged. Log fields, journal-persisted error
// text, and the detail portion of tool errors returned to the model pass
// through here; each call site keeps its operation name and recovery
// guidance outside the sanitized span.
func SanitizeErrorText(s string) string {
	if len(s) <= MaxLoggedErrorBytes && utf8.ValidString(s) {
		return s
	}
	budget := MaxLoggedErrorBytes - len(truncationMarker)
	var b strings.Builder
	b.Grow(min(len(s), MaxLoggedErrorBytes))
	stopped := false
	for i := 0; i < len(s); {
		r, size := utf8.DecodeRuneInString(s[i:])
		// An invalid byte decodes to RuneError with size 1; re-encoding
		// rewrites it as the valid replacement character while the walk
		// still advances over just the invalid byte.
		var enc [utf8.UTFMax]byte
		n := utf8.EncodeRune(enc[:], r)
		if b.Len()+n > budget {
			stopped = true
			break
		}
		b.Write(enc[:n])
		i += size
	}
	if stopped {
		// The marker is appended whenever the walk stopped early, which
		// includes the short-input case where replacement characters
		// inflated the text past the marker budget.
		b.WriteString(truncationMarker)
	}
	return b.String()
}
