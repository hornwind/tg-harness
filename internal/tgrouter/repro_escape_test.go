package tgrouter

import (
	"bytes"
	"testing"

	tgmd "github.com/hornwind/tg-harness/pkg/goldmark-tgmd"
	"github.com/hornwind/tg-harness/pkg/utils"
	"github.com/tmc/langchaingo/textsplitter"
)

// countUnescapedHyphen counts '-' characters that are NOT preceded by a '\'.
// In valid Telegram MarkdownV2 prose, every '-' must be escaped as '\-'.
func countUnescapedHyphen(s string) int {
	count := 0
	for i := 0; i < len(s); i++ {
		if s[i] == '-' && (i == 0 || s[i-1] != '\\') {
			count++
		}
	}
	return count
}

// TestPipeline_ThematicBreakValidMarkdownV2 reproduces the production error
// "telegram: Bad Request: can't parse entities: Character '-' is reserved and
// must be escaped with the preceding '\'" (router.go handleQueueResponse Send).
//
// It runs the same production stages the Send call depends on (CleanupMessage
// -> tgmd.Convert -> MarkdownTextSplitter) on a message containing a horizontal
// rule ('---') and asserts that no chunk reaches the Send step with an
// unescaped '-'. (teleCtx.Send just transmits these chunks verbatim with the
// bot's MarkdownV2 parse mode, so chunk validity == send success precondition.)
func TestPipeline_ThematicBreakValidMarkdownV2(t *testing.T) {
	raw := "Section one explains the background.\n\n---\n\nSection two gives the answer."

	cleaned := utils.CleanupMessage(raw)
	var buf bytes.Buffer
	if err := tgmd.TGMD().Convert([]byte(cleaned), &buf); err != nil {
		t.Fatalf("tgmd convert: %v", err)
	}

	splitter := textsplitter.NewMarkdownTextSplitter(
		textsplitter.WithChunkSize(3800),
		textsplitter.WithKeepSeparator(true),
		textsplitter.WithCodeBlocks(true),
	)
	chunks, err := splitter.SplitText(buf.String())
	if err != nil {
		t.Fatalf("split: %v", err)
	}

	for i, ch := range chunks {
		if n := countUnescapedHyphen(ch); n != 0 {
			t.Errorf("chunk %d/%d has %d unescaped '-' — Telegram MarkdownV2 will reject it (400):\nchunk=%q",
				i, len(chunks), n, ch)
		}
	}
}
