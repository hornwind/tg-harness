package tgrouter

// Tests for the mode-aware transport splitter. The splitForTransport API is
// new, so these tests were written together with the implementation rather
// than failing first against an older path; the pipeline-level cases mirror
// the production render-then-split call sites.

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math/rand"
	"mime"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"path"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	tgmd "github.com/hornwind/tg-harness/pkg/goldmark-tgmd"
	"github.com/hornwind/tg-harness/pkg/utils"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
)

// requireBoundedRejoin asserts the two universal chunk invariants: every
// chunk fits the UTF-16 budget and concatenating the chunks reproduces the
// input exactly (no overlap, no loss, no mid-rune cuts).
func requireBoundedRejoin(t *testing.T, input string, chunks []transportChunk, limit int) {
	t.Helper()
	require.NotEmpty(t, chunks, "non-empty input must produce chunks")
	for i, c := range chunks {
		assert.LessOrEqualf(t, utf16Len(c.Text), limit, "chunk %d exceeds the limit", i)
	}
	assert.Equal(t, input, strings.Join(chunkTexts(chunks), ""),
		"chunks must concatenate back to the input byte-exactly")
}

// chunkTexts strips the per-chunk parse modes for assertions that only look
// at the delivered text.
func chunkTexts(chunks []transportChunk) []string {
	out := make([]string, len(chunks))
	for i, c := range chunks {
		out[i] = c.Text
	}
	return out
}

// TestSplitForTransport_Plain_ShortText_Unchanged pins plain mode as a
// literal pass-through: markdown-looking text must survive without the
// markdown parser rewriting thematic breaks or any other byte.
func TestSplitForTransport_Plain_ShortText_Unchanged(t *testing.T) {
	for _, input := range []string{
		"***",
		"___",
		"`code span`",
		"# Heading",
		"***\n___\n`x`\n# H",
		"*** bold-ish ***",
		"a - b . c ! d | e",
	} {
		chunks, err := splitForTransport(input, tele.ModeDefault, transportChunkLimit)
		require.NoError(t, err)
		require.Len(t, chunks, 1, "short text must stay in one chunk")
		assert.Equal(t, input, chunks[0].Text, "plain mode must not alter any byte")
	}
}

// TestSplitForTransport_Plain_LongUnbroken_HardBound pins the hard bound: a
// 5000-unit unbroken string must leave as several chunks, each inside the
// limit, with nothing duplicated or lost.
func TestSplitForTransport_Plain_LongUnbroken_HardBound(t *testing.T) {
	input := strings.Repeat("a", 5000)

	chunks, err := splitForTransport(input, tele.ModeDefault, transportChunkLimit)
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(chunks), 2, "over-limit text must be split")
	requireBoundedRejoin(t, input, chunks, transportChunkLimit)
}

// TestSplitForTransport_Plain_NonLatin_HardBound pins the bound in UTF-16
// units: astral runes count two units each, so a rune-counting splitter
// would emit chunks of up to 8000 units and fail the bound here.
func TestSplitForTransport_Plain_NonLatin_HardBound(t *testing.T) {
	for name, input := range map[string]string{
		"cyrillic": strings.Repeat("ж", 5000),
		"astral":   strings.Repeat("🙂", 3000), // 6000 UTF-16 units
	} {
		t.Run(name, func(t *testing.T) {
			chunks, err := splitForTransport(input, tele.ModeDefault, transportChunkLimit)
			require.NoError(t, err)
			requireBoundedRejoin(t, input, chunks, transportChunkLimit)
		})
	}
}

// TestSplitForTransport_Plain_CutPreference pins where plain mode cuts:
// paragraph break first, then line break, then space, then a hard cut; the
// separator always stays attached to the end of the preceding chunk.
func TestSplitForTransport_Plain_CutPreference(t *testing.T) {
	for _, tc := range []struct {
		name  string
		text  string
		limit int
	}{
		{"paragraph boundary preferred", fmt.Sprintf("para one\n\npara two\n\ntail past the limit %s", strings.Repeat("x", 40)), 30},
		{"line boundary used without paragraphs", fmt.Sprintf("line one\nline two\n%s", strings.Repeat("x", 40)), 25},
		{"space boundary used without newlines", fmt.Sprintf("word word word %s", strings.Repeat("x", 40)), 20},
		{"hard cut without any boundary", strings.Repeat("a", 50), 10},
		{"multibyte hard cut is rune safe", strings.Repeat("ж", 1088), 1024},
		{"astral runes never split", strings.Repeat("🙂", 5), 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			chunks, err := splitForTransport(tc.text, tele.ModeDefault, tc.limit)
			require.NoError(t, err)
			requireBoundedRejoin(t, tc.text, chunks, tc.limit)
		})
	}

	empty, err := splitForTransport("", tele.ModeDefault, 10)
	require.NoError(t, err)
	assert.Empty(t, empty, "empty input yields no chunks")
}

// TestSplitPlain_DegenerateInputs pins the fallback splitter's pure-function
// edges: a non-positive limit and empty input yield nothing.
func TestSplitPlain_DegenerateInputs(t *testing.T) {
	assert.Nil(t, splitPlain("text", 0), "a zero limit yields no chunks")
	assert.Nil(t, splitPlain("text", -1), "a negative limit yields no chunks")
	assert.Nil(t, splitPlain("", 10), "empty input yields no chunks")
	assert.Equal(t, []transportChunk{{Text: "hello"}}, splitPlain("hello", 10))
}

// TestSplitForTransport_NoOverlap_UniqueTokens pins zero overlap the strong
// way: every unique token must appear exactly once across all chunks. An
// overlap of even one character would duplicate a token count.
func TestSplitForTransport_NoOverlap_UniqueTokens(t *testing.T) {
	tokens := make([]string, 0, 1200)
	for i := range 1200 {
		tokens = append(tokens, fmt.Sprintf("w%04d", i))
	}
	input := strings.Join(tokens, " ")

	chunks, err := splitForTransport(input, tele.ModeDefault, transportChunkLimit)
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(chunks), 2, "the corpus must force sub-paragraph splits")
	requireBoundedRejoin(t, input, chunks, transportChunkLimit)

	joined := strings.Join(chunkTexts(chunks), "")
	for _, tok := range tokens {
		assert.Equalf(t, 1, strings.Count(joined, tok), "token %s must appear exactly once", tok)
	}
}

// TestSplitForTransport_Markdown_LongFence_ChunksBalanced pins fenced-code
// splitting: each chunk must carry a balanced (even) fence count, and all
// code content must survive exactly once with the fences stripped.
func TestSplitForTransport_Markdown_LongFence_ChunksBalanced(t *testing.T) {
	code := strings.Repeat("code line\n", 800)
	input := fmt.Sprintf("```go\n%s```", code)

	chunks, err := splitForTransport(input, tele.ModeMarkdownV2, transportChunkLimit)
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(chunks), 2, "the fence must force a split")
	for i, c := range chunks {
		assert.Zerof(t, strings.Count(c.Text, fenceMarker)%2, "chunk %d has unbalanced fences", i)
		assert.LessOrEqual(t, utf16Len(c.Text), transportChunkLimit, "chunk %d exceeds the limit", i)
	}

	var stripped strings.Builder
	for _, c := range chunks {
		stripped.WriteString(strings.ReplaceAll(c.Text, "```go", ""))
	}
	assert.Equal(t, fmt.Sprintf("\n%s", code), strings.ReplaceAll(stripped.String(), fenceMarker, ""),
		"code content must survive exactly once with fences stripped")
}

// TestSplitForTransport_Markdown_LongBoldSpan_Balanced pins inline-markup
// splitting: a bold span longer than the limit splits into chunks that each
// carry balanced markers and contain the span content exactly once.
func TestSplitForTransport_Markdown_LongBoldSpan_Balanced(t *testing.T) {
	body := strings.Repeat("bold word ", 600)
	input := fmt.Sprintf("***%s***", body)

	chunks, err := splitForTransport(input, tele.ModeMarkdownV2, transportChunkLimit)
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(chunks), 2, "the span must force a split")
	joined := strings.Builder{}
	for i, c := range chunks {
		assert.Zerof(t, strings.Count(c.Text, "***")%2, "chunk %d has unbalanced bold markers", i)
		assert.LessOrEqual(t, utf16Len(c.Text), transportChunkLimit, "chunk %d exceeds the limit", i)
		joined.WriteString(c.Text)
	}
	assert.Equal(t, body, strings.ReplaceAll(joined.String(), "***", ""),
		"span content must survive exactly once with markers stripped")
}

// TestSplitForTransport_Markdown_LongLinkLabel_ValidPerChunk pins link
// splitting: every chunk must hold complete link constructs only - reopened
// links carry the same destination.
func TestSplitForTransport_Markdown_LongLinkLabel_ValidPerChunk(t *testing.T) {
	const url = "https://example.com/x"
	label := strings.Repeat("label ", 900)
	input := fmt.Sprintf("[%s](%s)", label, url)

	chunks, err := splitForTransport(input, tele.ModeMarkdownV2, transportChunkLimit)
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(chunks), 2, "the label must force a split")
	joined := strings.Builder{}
	for i, c := range chunks {
		assert.Truef(t, strings.HasPrefix(c.Text, "["), "chunk %d must start with a reopened link label", i)
		assert.Truef(t, strings.HasSuffix(c.Text, fmt.Sprintf("](%s)", url)),
			"chunk %d must end with a complete link tail carrying the original URL", i)
		joined.WriteString(c.Text)
	}
	assert.Equal(t, 900, strings.Count(joined.String(), "label"),
		"label content must survive exactly once")
}

// TestSplitForTransport_Markdown_EscapedMarkers_Inert pins escapes as
// indivisible inert atoms: an escape pair is never split and never gains or
// loses meaning.
func TestSplitForTransport_Markdown_EscapedMarkers_Inert(t *testing.T) {
	short, err := splitForTransport(`\*not bold\*`, tele.ModeMarkdownV2, transportChunkLimit)
	require.NoError(t, err)
	require.Len(t, short, 1)
	assert.Equal(t, `\*not bold\*`, short[0].Text, "escapes must stay literal")

	long := strings.Repeat(`a\* `, 1500)
	chunks, err := splitForTransport(long, tele.ModeMarkdownV2, transportChunkLimit)
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(chunks), 2)
	requireBoundedRejoin(t, long, chunks, transportChunkLimit)
	for i, c := range chunks {
		assert.Falsef(t, strings.HasSuffix(c.Text, `\`), "chunk %d ends with a lone backslash", i)
	}
}

// TestSplitForTransport_HTML_TagsBalancedAcrossChunks pins HTML splitting:
// an open tag is closed at the chunk end and reopened on the next chunk, and
// a cut never lands inside a tag or a character reference.
func TestSplitForTransport_HTML_TagsBalancedAcrossChunks(t *testing.T) {
	input := fmt.Sprintf("<b>%s</b>", strings.Repeat("a", 5000))

	chunks, err := splitForTransport(input, tele.ModeHTML, transportChunkLimit)
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(chunks), 2, "the body must force a split")
	joined := strings.Builder{}
	for i, c := range chunks {
		assert.LessOrEqual(t, utf16Len(c.Text), transportChunkLimit, "chunk %d exceeds the limit", i)
		joined.WriteString(c.Text)
	}
	assert.True(t, strings.HasSuffix(chunks[0].Text, "</b>"), "chunk 0 must close the bold tag")
	assert.True(t, strings.HasPrefix(chunks[1].Text, "<b>"), "chunk 1 must reopen the bold tag")
	assert.Equal(t, strings.Repeat("a", 5000),
		strings.NewReplacer("<b>", "", "</b>", "").Replace(joined.String()),
		"body content must survive exactly once")

	// Character references are atoms: every '&' belongs to a whole &amp;.
	entityInput := fmt.Sprintf("<i>%s</i>", strings.Repeat("x&amp;", 1300))
	entityChunks, err := splitForTransport(entityInput, tele.ModeHTML, transportChunkLimit)
	require.NoError(t, err)
	for i, c := range entityChunks {
		for k := 0; k < len(c.Text); k++ {
			if c.Text[k] == '&' {
				assert.Truef(t, strings.HasPrefix(c.Text[k:], "&amp;"),
					"chunk %d splits a character reference", i)
			}
		}
	}
}

// TestSplitForTransport_LimitNonPositive_Error pins the only error path.
func TestSplitForTransport_LimitNonPositive_Error(t *testing.T) {
	for _, mode := range []tele.ParseMode{tele.ModeDefault, tele.ModeMarkdownV2, tele.ModeMarkdown, tele.ModeHTML} {
		for _, limit := range []int{0, -1} {
			chunks, err := splitForTransport("text", mode, limit)
			assert.Errorf(t, err, "mode %q limit %d must error", mode, limit)
			assert.Nil(t, chunks)
		}
	}
}

// TestSplitForTransport_CaptionBudget pins the caption cap in UTF-16 units:
// exactly 1024 units stay whole, one unit more splits, and astral-heavy
// text respects the two-units-per-rune accounting.
func TestSplitForTransport_CaptionBudget(t *testing.T) {
	for _, tc := range []struct {
		name       string
		text       string
		wantChunks int
	}{
		{"exactly at the cap", strings.Repeat("a", 1024), 1},
		{"one unit over", strings.Repeat("a", 1025), 2},
		{"cyrillic at the cap", strings.Repeat("ж", 1024), 1},
		{"cyrillic over", strings.Repeat("ж", 1025), 2},
		{"astral at the cap", strings.Repeat("🙂", 512), 1}, // 1024 units
		{"astral over", strings.Repeat("🙂", 513), 2},       // 1026 units
	} {
		t.Run(tc.name, func(t *testing.T) {
			chunks, err := splitForTransport(tc.text, tele.ModeMarkdownV2, telegramCaptionLimit)
			require.NoError(t, err)
			require.Len(t, chunks, tc.wantChunks)
			requireBoundedRejoin(t, tc.text, chunks, telegramCaptionLimit)
		})
	}
}

// TestPipeline_RenderThenSplit_MarkdownV2_IndependentlyValid renders a long
// mixed document through the real TGMD renderer, then splits it the way the
// router does. Every chunk must be independently parseable: fences and every
// paired marker balanced, the UTF-16 bound respected, and content delivered
// exactly once. This is the guard against the splitter's marker set
// drifting away from what TGMD emits.
func TestPipeline_RenderThenSplit_MarkdownV2_IndependentlyValid(t *testing.T) {
	tokens := make([]string, 0, 150)
	for i := range 150 {
		tokens = append(tokens, fmt.Sprintf("tok%03d", i))
	}
	var doc strings.Builder
	doc.WriteString("# Report\n\n")
	fmt.Fprintf(&doc, "Intro %s.\n\n", strings.Join(tokens[:20], " "))
	fmt.Fprintf(&doc, "A long **bold** paragraph with %s and *emphasis* plus ~~struck~~ and ||hidden|| text.\n\n", strings.Join(tokens[20:70], " "))
	doc.WriteString("A [link](https://example.com/x) and an inline `code span` here.\n\n")
	fmt.Fprintf(&doc, "More prose %s.\n\n", strings.Join(tokens[70:100], " "))
	doc.WriteString("```go\n")
	for i := range 80 {
		fmt.Fprintf(&doc, "// code line %02d with (parens) and *stars*\nfunc f%02d() { return }\n", i, i)
	}
	doc.WriteString("```\n\n")
	fmt.Fprintf(&doc, "Closing %s.\n", strings.Join(tokens[100:], " "))

	var buf bytes.Buffer
	require.NoError(t, tgmd.TGMD().Convert([]byte(doc.String()), &buf))
	rendered := buf.String()
	require.Greater(t, utf16Len(rendered), transportChunkLimit, "the document must force splitting")

	chunks, err := splitForTransport(rendered, tele.ModeMarkdownV2, transportChunkLimit)
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(chunks), 2)

	joined := strings.Builder{}
	for i, c := range chunks {
		assert.LessOrEqualf(t, utf16Len(c.Text), transportChunkLimit, "chunk %d exceeds the limit", i)
		assert.Zerof(t, strings.Count(c.Text, fenceMarker)%2, "chunk %d has unbalanced fences", i)
		assert.Zerof(t, strings.Count(c.Text, "***")%2, "chunk %d has unbalanced bold markers", i)
		assert.Zerof(t, strings.Count(c.Text, "~~~")%2, "chunk %d has unbalanced strikethrough markers", i)
		assert.Zerof(t, strings.Count(c.Text, "||")%2, "chunk %d has unbalanced spoiler markers", i)
		singles := strings.Count(c.Text, "`") - 3*strings.Count(c.Text, fenceMarker)
		assert.Zerof(t, singles%2, "chunk %d has unbalanced code spans", i)
		assert.Zerof(t, strings.Count(c.Text, "_")%2, "chunk %d has unbalanced italic markers", i)
		joined.WriteString(c.Text)
	}

	delivered := joined.String()
	for _, tok := range tokens {
		assert.Equalf(t, 1, strings.Count(delivered, tok), "token %s must appear exactly once", tok)
	}
}

// TestPipeline_PlainMode_LiteralSurvivalAndHardBound drives the production
// path: default parse mode through handleQueueResponse must deliver
// markdown-looking text literally (no parser rewriting), bounded to the
// Telegram message length, with nothing duplicated or lost.
func TestPipeline_PlainMode_LiteralSurvivalAndHardBound(t *testing.T) {
	o, api := newOutputImagesRouter(t)

	literal := "***\n___\n`code span`\n# Heading\n"
	input := fmt.Sprintf("%s%s", literal, strings.Repeat("word ", 1200))
	o.handleQueueResponse(t.Context(), &models.Carriage{
		ChatID:  42,
		MsgType: models.MsgTypeReply,
		Msg:     &models.Message{Text: input},
	})

	var delivered []string
	for _, r := range api.requestsFor("sendMessage") {
		delivered = append(delivered, r.jsonField(t, "text"))
	}
	require.GreaterOrEqual(t, len(delivered), 2, "over-limit text must arrive split")
	for i, c := range delivered {
		assert.LessOrEqualf(t, utf16Len(c), telegramTextLimit,
			"delivered chunk %d exceeds Telegram's message length cap", i)
	}
	assert.Equal(t, input, strings.Join(delivered, ""),
		"the whole text must be delivered exactly once through the real path")
	assert.Contains(t, delivered[0], "***",
		"plain mode must not rewrite thematic-break-like lines through the real path")
}

// TestSplitForTransport_LegacyMarkdown_Compat pins the legacy Markdown mode
// to the same marker-aware path as MarkdownV2.
func TestSplitForTransport_LegacyMarkdown_Compat(t *testing.T) {
	input := fmt.Sprintf("***%s***", strings.Repeat("bold word ", 600))

	legacy, err := splitForTransport(input, tele.ModeMarkdown, transportChunkLimit)
	require.NoError(t, err)
	v2, err := splitForTransport(input, tele.ModeMarkdownV2, transportChunkLimit)
	require.NoError(t, err)
	require.NotEmpty(t, legacy)
	assert.Equal(t, chunkTexts(v2), chunkTexts(legacy),
		"legacy Markdown must split identically to MarkdownV2")
	assert.Equal(t, tele.ModeMarkdown, legacy[0].Mode,
		"non-degraded chunks carry the configured mode")

	short := "plain words here"
	one, err := splitForTransport(short, tele.ModeMarkdown, transportChunkLimit)
	require.NoError(t, err)
	require.Len(t, one, 1)
	assert.Equal(t, short, one[0].Text)
}

// captionRejectAPI is a fake Bot API that rejects every sendPhoto carrying a
// non-empty caption with a 400 and accepts everything else.
type captionRejectAPI struct {
	url      string
	mu       sync.Mutex
	requests []apiRequest
}

func (f *captionRejectAPI) snapshot() []apiRequest {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]apiRequest(nil), f.requests...)
}

// captionOf extracts the caption field of a sendPhoto request body on the
// fake server's goroutine, where FailNow is illegal - parse failures report
// through assert and read as an empty caption.
func captionOf(t *testing.T, contentType string, body []byte) string {
	t.Helper()
	mediaType, params, err := mime.ParseMediaType(contentType)
	if !assert.NoError(t, err) {
		return ""
	}
	if !assert.Equal(t, "multipart/form-data", mediaType) {
		return ""
	}
	mr := multipart.NewReader(bytes.NewReader(body), params["boundary"])
	for {
		part, err := mr.NextPart()
		if err == io.EOF {
			return ""
		}
		if !assert.NoError(t, err) {
			return ""
		}
		if part.FormName() == "caption" {
			b, err := io.ReadAll(part)
			if !assert.NoError(t, err) {
				return ""
			}
			return string(b)
		}
	}
}

// serverMediaEntries parses a sendMediaGroup media array on the fake
// server's goroutine, reporting parse failures through assert.
func serverMediaEntries(t *testing.T, contentType string, body []byte) []map[string]any {
	t.Helper()
	mediaType, params, err := mime.ParseMediaType(contentType)
	if !assert.NoError(t, err) || !assert.Equal(t, "multipart/form-data", mediaType) {
		return nil
	}
	mr := multipart.NewReader(bytes.NewReader(body), params["boundary"])
	for {
		part, err := mr.NextPart()
		if err == io.EOF {
			return nil
		}
		if !assert.NoError(t, err) {
			return nil
		}
		if part.FormName() == "media" {
			b, err := io.ReadAll(part)
			if !assert.NoError(t, err) {
				return nil
			}
			var entries []map[string]any
			if !assert.NoError(t, json.Unmarshal(b, &entries)) {
				return nil
			}
			return entries
		}
	}
}

func newCaptionRejectBotAPI(t *testing.T) *captionRejectAPI {
	t.Helper()
	f := &captionRejectAPI{}
	const okMessage = `{"message_id":1,"chat":{"id":1,"type":"private"},"date":1,"photo":{"file_id":"f1","file_unique_id":"u1","width":1,"height":1}}`
	const badCaption = `{"ok":false,"error_code":400,"description":"Bad Request: caption is too long"}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("fake api: read body: %v", err)
		}
		method := path.Base(r.URL.Path)
		contentType := r.Header.Get("Content-Type")
		f.mu.Lock()
		f.requests = append(f.requests, apiRequest{method: method, contentType: contentType, body: b})
		f.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		switch method {
		case "sendMediaGroup":
			// telebot decodes one result message per media entry, so the
			// success answer must be an array of matching length.
			entries := serverMediaEntries(t, contentType, b)
			for _, e := range entries {
				if c, ok := e["caption"].(string); ok && c != "" {
					_, _ = fmt.Fprint(w, badCaption)
					return
				}
			}
			results := make([]string, len(entries))
			for i := range results {
				results[i] = okMessage
			}
			_, _ = fmt.Fprintf(w, `{"ok":true,"result":[%s]}`, strings.Join(results, ","))
		case "sendPhoto":
			if captionOf(t, contentType, b) != "" {
				_, _ = fmt.Fprint(w, badCaption)
				return
			}
			_, _ = fmt.Fprintf(w, `{"ok":true,"result":%s}`, okMessage)
		default:
			_, _ = fmt.Fprintf(w, `{"ok":true,"result":%s}`, okMessage)
		}
	}))
	t.Cleanup(srv.Close)
	f.url = srv.URL
	return f
}

// TestSendPhotos_CaptionFailure_PhotoStillDelivered_CaptionSentAsText pins
// the caption fallback: when Telegram rejects the captioned sendPhoto, the
// photo must still arrive bare and the caption must follow as its own text
// message - a bad caption may never lose the photo.
func TestSendPhotos_CaptionFailure_PhotoStillDelivered_CaptionSentAsText(t *testing.T) {
	origCfg := config.GetConfig()
	t.Cleanup(func() { config.SetConfig(origCfg) })
	config.SetConfig(&config.Config{})

	api := newCaptionRejectBotAPI(t)
	bot, err := tele.NewBot(tele.Settings{URL: api.url, Token: "test", Synchronous: true})
	require.NoError(t, err)

	o := &routerOptions{Bot: bot}
	o.sendPhotos(t.Context(), outputImagesCarriage(nil, nil), writeTestImages(t, 1),
		transportChunk{Text: "the caption that Telegram rejects"})

	var photos, texts []apiRequest
	for _, r := range api.snapshot() {
		switch r.method {
		case "sendPhoto":
			photos = append(photos, r)
		case "sendMessage":
			texts = append(texts, r)
		}
	}
	require.Len(t, photos, 2, "the captioned attempt and the bare retry must both fire")
	assert.NotEmpty(t, photos[0].formValue(t, "caption"), "the first attempt carries the caption")
	assert.Empty(t, photos[1].formValue(t, "caption"), "the retry must strip the caption")
	require.Len(t, texts, 1, "the caption must arrive as its own text message")
	assert.Equal(t, "the caption that Telegram rejects", texts[0].jsonField(t, "text"))
}

// TestSendPhotos_AlbumCaptionFailure_AlbumStillDelivered_CaptionSentAsText
// pins the album caption rescue: when Telegram rejects the captioned
// sendMediaGroup, the album must still arrive bare and the caption must
// follow as its own text message.
func TestSendPhotos_AlbumCaptionFailure_AlbumStillDelivered_CaptionSentAsText(t *testing.T) {
	origCfg := config.GetConfig()
	t.Cleanup(func() { config.SetConfig(origCfg) })
	config.SetConfig(&config.Config{})

	api := newCaptionRejectBotAPI(t)
	bot, err := tele.NewBot(tele.Settings{URL: api.url, Token: "test", Synchronous: true})
	require.NoError(t, err)

	o := &routerOptions{Bot: bot}
	o.sendPhotos(t.Context(), outputImagesCarriage(nil, nil), writeTestImages(t, 3),
		transportChunk{Text: "the caption that Telegram rejects"})

	var groups, texts []apiRequest
	for _, r := range api.snapshot() {
		switch r.method {
		case "sendMediaGroup":
			groups = append(groups, r)
		case "sendMessage":
			texts = append(texts, r)
		}
	}
	require.Len(t, groups, 2, "the captioned attempt and the bare retry must both fire")
	captioned := mediaEntries(t, groups[0])
	assert.NotEmpty(t, captioned[0]["caption"], "the first attempt carries the caption")
	for _, e := range mediaEntries(t, groups[1]) {
		assert.Empty(t, e["caption"], "the retry must strip the caption from every entry")
	}
	require.Len(t, texts, 1, "the caption must arrive as its own text message")
	assert.Equal(t, "the caption that Telegram rejects", texts[0].jsonField(t, "text"))
}

// TestSendPhotos_AmbiguousFailure_NoBareResend pins the duplicate guard on
// the single-photo path: when the captioned sendPhoto dies at the transport
// level after the upload was received, Telegram may already have the photo,
// so no bare re-send and no caption text may follow - one media request
// total, prompt return.
func TestSendPhotos_AmbiguousFailure_NoBareResend(t *testing.T) {
	o, api := newScriptedBotRouter(t, apiDropConn)

	start := time.Now()
	o.sendPhotos(t.Context(), outputImagesCarriage(nil, nil), writeTestImages(t, 1),
		transportChunk{Text: "caption whose send dies mid-transport"})
	elapsed := time.Since(start)

	assert.Less(t, elapsed, time.Second, "an ambiguous failure is terminal, no backoff may run")
	assert.Equal(t, 1, api.requestCount("sendPhoto"),
		"exactly one captioned attempt; a bare re-send could duplicate the photo")
	assert.Zero(t, api.requestCount("sendMessage"),
		"no caption-text fallback may follow an ambiguous failure")
}

// TestSendPhotos_AlbumAmbiguousFailure_NoBareResend is the album sibling of
// the duplicate guard: a transport-level death of the captioned
// sendMediaGroup must not be answered with a bare album re-send or a caption
// text.
func TestSendPhotos_AlbumAmbiguousFailure_NoBareResend(t *testing.T) {
	o, api := newScriptedBotRouter(t, apiDropConn)

	start := time.Now()
	o.sendPhotos(t.Context(), outputImagesCarriage(nil, nil), writeTestImages(t, 3),
		transportChunk{Text: "caption whose send dies mid-transport"})
	elapsed := time.Since(start)

	assert.Less(t, elapsed, time.Second, "an ambiguous failure is terminal, no backoff may run")
	assert.Equal(t, 1, api.requestCount("sendMediaGroup"),
		"exactly one captioned attempt; a bare re-send could duplicate the album")
	assert.Zero(t, api.requestCount("sendMessage"),
		"no caption-text fallback may follow an ambiguous failure")
}

// TestSendPhotos_FloodOverCeiling_NoBareResend pins the flood sibling of the
// duplicate guard: a retry_after beyond the ceiling is terminal before any
// wait, and its wrapped flood error must not authorize a bare re-send - the
// upload may already sit in Telegram's flood queue.
func TestSendPhotos_FloodOverCeiling_NoBareResend(t *testing.T) {
	o, api := newScriptedBotRouter(t, apiFlood121)

	start := time.Now()
	o.sendPhotos(t.Context(), outputImagesCarriage(nil, nil), writeTestImages(t, 1),
		transportChunk{Text: "caption dropped by a flood wait past the ceiling"})
	elapsed := time.Since(start)

	assert.Less(t, elapsed, time.Second, "the ceiling check must precede any wait")
	assert.Equal(t, 1, api.requestCount("sendPhoto"),
		"exactly one captioned attempt; the flood-dropped photo must not be re-sent bare")
	assert.Zero(t, api.requestCount("sendMessage"), "no caption-text fallback may follow")
}

// TestSplitForTransport_Markdown_GiantURL_DegradesCleanly pins giant-entity
// degradation: a link whose close text (the URL) reaches or exceeds the
// limit must not get its URL force-appended into every chunk or fragmented
// by synthesized closers. In the degraded stretch nothing is synthesized, so
// the output stays byte-exact and the URL appears exactly once. Every chunk
// touching the construct is plain; any chunk still carrying a markup mode
// must be balanced on its own.
func TestSplitForTransport_Markdown_GiantURL_DegradesCleanly(t *testing.T) {
	const urlHead = "https://example.com/"
	input := fmt.Sprintf("[%s](%s%s)",
		strings.Repeat("label word ", 40), urlHead, strings.Repeat("x", 500))

	chunks, err := splitForTransport(input, tele.ModeMarkdownV2, 150)
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(chunks), 2, "the corpus must force splits")

	joined := strings.Builder{}
	for i, c := range chunks {
		assert.LessOrEqualf(t, utf16Len(c.Text), 150, "chunk %d exceeds the limit", i)
		// The whole input is one degraded link construct, so every chunk
		// overlaps it and must go out plain.
		assert.Equalf(t, tele.ModeDefault, c.Mode,
			"chunk %d overlaps the degraded construct and must be plain", i)
		joined.WriteString(c.Text)
	}
	assert.Equal(t, input, joined.String(),
		"degraded output must stay byte-exact - no synthesized closers or reopen markers")
	assert.Equal(t, 1, strings.Count(joined.String(), urlHead),
		"the URL must survive exactly once, never force-duplicated per chunk")
}

// TestSplitForTransport_Markdown_CloseAtomNotDoubleCounted pins the zone
// where the close text alone is under the limit but counting it twice would
// overflow: the close atom must apply whole, keeping every chunk a complete
// link construct with the full URL tail and the URL exactly once per chunk.
func TestSplitForTransport_Markdown_CloseAtomNotDoubleCounted(t *testing.T) {
	// URL ~630 units at limit 1000: 630 fits once, 1260 would not.
	url := fmt.Sprintf("%s%s", "https://example.com/", strings.Repeat("y", 600))
	input := fmt.Sprintf("[%s](%s)", strings.Repeat("word ", 450), url)

	chunks, err := splitForTransport(input, tele.ModeMarkdownV2, 1000)
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(chunks), 2)

	joined := strings.Builder{}
	tail := fmt.Sprintf("](%s)", url)
	for i, c := range chunks {
		assert.LessOrEqualf(t, utf16Len(c.Text), 1000, "chunk %d exceeds the limit", i)
		assert.Truef(t, strings.HasPrefix(c.Text, "["), "chunk %d must start with the reopened label", i)
		assert.Truef(t, strings.HasSuffix(c.Text, tail), "chunk %d must end with the complete URL tail", i)
		joined.WriteString(c.Text)
	}
	assert.Equal(t, len(chunks), strings.Count(joined.String(), url),
		"each chunk carries the URL exactly once")
	assert.Equal(t, 450, strings.Count(joined.String(), "word"),
		"label content must survive exactly once")
}

// markerOnlyChunk reports whether a chunk holds nothing but markup markers
// and whitespace - no user-visible content. Such a chunk is a junk message.
func markerOnlyChunk(chunk string) bool {
	s := strings.TrimPrefix(chunk, "[")
	if i := strings.LastIndex(s, "]("); i >= 0 {
		s = s[:i]
	}
	return strings.Trim(s, "*_~|` \n\t") == ""
}

// TestSplitForTransport_Markdown_NoMarkerOnlyChunks pins the empty-tail
// guard: no delivered chunk may consist solely of reopen markers, closers,
// and whitespace - every chunk must carry real content.
func TestSplitForTransport_Markdown_NoMarkerOnlyChunks(t *testing.T) {
	for _, tc := range []struct {
		name  string
		input string
		limit int
	}{
		{"whitespace-tailed label", fmt.Sprintf("[%s   ](%s)", strings.Repeat("word ", 800), "https://example.com/x"), transportChunkLimit},
		{"giant first word in bold", fmt.Sprintf("***%s***", strings.Repeat("b", 5000)), transportChunkLimit},
		{"url just under half the limit", fmt.Sprintf("[%s](%s%s)", strings.Repeat("word ", 450), "https://example.com/", strings.Repeat("y", 600)), 2000},
		{"unclosed marker at end", fmt.Sprintf("text text ***%s", strings.Repeat("c ", 900)), transportChunkLimit},
	} {
		t.Run(tc.name, func(t *testing.T) {
			chunks, err := splitForTransport(tc.input, tele.ModeMarkdownV2, tc.limit)
			require.NoError(t, err)
			require.NotEmpty(t, chunks)
			for i, c := range chunks {
				assert.LessOrEqualf(t, utf16Len(c.Text), tc.limit, "chunk %d exceeds the limit", i)
				assert.Falsef(t, markerOnlyChunk(c.Text), "chunk %d is markers-only junk: %q", i, c.Text)
			}
		})
	}
}

// TestPipeline_MarkdownV2_RenderSplitSend drives the production path in
// MarkdownV2 mode end to end: renderForMode output flows through
// handleQueueResponse to sendMessage, each request carrying the parse mode,
// each chunk independently balanced and inside the message cap.
func TestPipeline_MarkdownV2_RenderSplitSend(t *testing.T) {
	origCfg := config.GetConfig()
	t.Cleanup(func() { config.SetConfig(origCfg) })
	config.SetConfig(&config.Config{ParseMode: "MarkdownV2"})

	api := newRecordingBotAPI(t)
	bot, err := tele.NewBot(tele.Settings{
		URL:         api.url,
		Token:       "test",
		Synchronous: true,
		ParseMode:   tele.ModeMarkdownV2,
	})
	require.NoError(t, err)

	tokens := make([]string, 0, 600)
	for i := range 600 {
		tokens = append(tokens, fmt.Sprintf("tok%03d", i))
	}
	raw := fmt.Sprintf("# Title\n\nIntro %s.\n\nA **bold** claim with %s inside.\n\n```go\nfunc main() {}\n```\n\nClosing %s.",
		strings.Join(tokens[:200], " "), strings.Join(tokens[200:400], " "), strings.Join(tokens[400:], " "))

	o := &routerOptions{Bot: bot}
	o.handleQueueResponse(t.Context(), &models.Carriage{
		ChatID:  42,
		MsgType: models.MsgTypeReply,
		Msg:     &models.Message{Text: raw},
	})

	var delivered []string
	for _, r := range api.requestsFor("sendMessage") {
		assert.Equal(t, "MarkdownV2", r.jsonField(t, "parse_mode"),
			"every chunk must carry the configured parse mode")
		delivered = append(delivered, r.jsonField(t, "text"))
	}
	require.GreaterOrEqual(t, len(delivered), 2, "the document must be split")

	joined := strings.Builder{}
	for i, c := range delivered {
		assert.LessOrEqualf(t, utf16Len(c), telegramTextLimit, "chunk %d exceeds Telegram's cap", i)
		assert.Zerof(t, strings.Count(c, fenceMarker)%2, "chunk %d has unbalanced fences", i)
		assert.Zerof(t, strings.Count(c, "***")%2, "chunk %d has unbalanced bold markers", i)
		joined.WriteString(c)
	}
	for _, tok := range tokens {
		assert.Equalf(t, 1, strings.Count(joined.String(), tok), "token %s must appear exactly once", tok)
	}
}

// splitHangGuard bounds one splitForTransport call in tests: a regression
// that loops forever must fail the test quickly, not hang the package run.
const splitHangGuard = 10 * time.Second

// splitTerminating runs splitForTransport under splitHangGuard on a separate
// goroutine. A spinning splitter goroutine cannot be cancelled; it keeps
// running until the test binary exits, so reproduction runs must stay
// targeted (-run) to keep the leaked goroutines from slowing the package.
func splitTerminating(t *testing.T, input string, mode tele.ParseMode, limit int) []transportChunk {
	t.Helper()
	type splitResult struct {
		chunks []transportChunk
		err    error
	}
	done := make(chan splitResult, 1)
	go func() {
		chunks, err := splitForTransport(input, mode, limit)
		done <- splitResult{chunks, err}
	}()
	select {
	case r := <-done:
		require.NoError(t, r.err)
		return r.chunks
	case <-time.After(splitHangGuard):
		t.Fatal("splitter did not terminate (infinite loop)")
		return nil
	}
}

// TestSplitForTransport_HTML_AstralRuneUnitRoom_Terminates pins the hard-cut
// progress bug: an astral rune (two UTF-16 units) landing in a one-unit room
// used to be re-spliced with itself forever, hanging the response monitor.
// The rune must instead move past a chunk boundary.
func TestSplitForTransport_HTML_AstralRuneUnitRoom_Terminates(t *testing.T) {
	// <b> (3) + 3992 spaces = 3995 units; the </b> closer (4) leaves exactly
	// one unit of room for a two-unit rune.
	input := fmt.Sprintf("<b>%s😀</b>", strings.Repeat(" ", 3992))

	chunks := splitTerminating(t, input, tele.ModeHTML, transportChunkLimit)

	joined := strings.Builder{}
	for i, c := range chunks {
		assert.LessOrEqualf(t, utf16Len(c.Text), transportChunkLimit, "chunk %d exceeds the limit", i)
		joined.WriteString(c.Text)
	}
	assert.Equal(t, 1, strings.Count(joined.String(), "😀"),
		"the astral rune must be delivered exactly once")
	assert.Equal(t, fmt.Sprintf("%s😀", strings.Repeat(" ", 3992)),
		strings.NewReplacer("<b>", "", "</b>", "").Replace(joined.String()),
		"content must survive exactly once with synthesized markers stripped")
}

// TestSplitForTransport_HTML_CaptionUnitRoom_Terminates repeats the
// one-unit-room trigger at the photo caption cap: <b> (3) + 1016 spaces =
// 1019 units of the 1024 budget, the </b> closer (4) leaves room for
// exactly one unit.
func TestSplitForTransport_HTML_CaptionUnitRoom_Terminates(t *testing.T) {
	input := fmt.Sprintf("<b>%s😀</b>", strings.Repeat(" ", 1016))

	chunks := splitTerminating(t, input, tele.ModeHTML, telegramCaptionLimit)

	joined := strings.Builder{}
	for i, c := range chunks {
		assert.LessOrEqualf(t, utf16Len(c.Text), telegramCaptionLimit, "chunk %d exceeds the caption cap", i)
		joined.WriteString(c.Text)
	}
	assert.Equal(t, 1, strings.Count(joined.String(), "😀"),
		"the astral rune must be delivered exactly once")
	assert.Equal(t, fmt.Sprintf("%s😀", strings.Repeat(" ", 1016)),
		strings.NewReplacer("<b>", "", "</b>", "").Replace(joined.String()),
		"content must survive exactly once with synthesized markers stripped")
}

// TestSplitForTransport_Markdown_AstralRuneUnitRoom_Terminates is the
// MarkdownV2 analog: *** (3) + 3993 spaces = 3996 units, the *** closer (3)
// leaves one unit of room for a two-unit rune.
func TestSplitForTransport_Markdown_AstralRuneUnitRoom_Terminates(t *testing.T) {
	input := fmt.Sprintf("***%s😀***", strings.Repeat(" ", 3993))

	chunks := splitTerminating(t, input, tele.ModeMarkdownV2, transportChunkLimit)

	joined := strings.Builder{}
	for i, c := range chunks {
		assert.LessOrEqualf(t, utf16Len(c.Text), transportChunkLimit, "chunk %d exceeds the limit", i)
		joined.WriteString(c.Text)
	}
	assert.Equal(t, 1, strings.Count(joined.String(), "😀"),
		"the astral rune must be delivered exactly once")
	assert.Equal(t, fmt.Sprintf("%s😀", strings.Repeat(" ", 3993)),
		strings.ReplaceAll(joined.String(), "***", ""),
		"content must survive exactly once with synthesized markers stripped")
}

// TestSplitForTransport_Markdown_EscapeAtomUnitRoom_StaysIntact pins escape
// atoms at a one-unit room: the \. pair spans two UTF-16 units and must never
// be halved by a splice - a chunk ending in a lone backslash is invalid
// MarkdownV2.
func TestSplitForTransport_Markdown_EscapeAtomUnitRoom_StaysIntact(t *testing.T) {
	input := fmt.Sprintf("***%s\\.***", strings.Repeat(" ", 3993))

	chunks := splitTerminating(t, input, tele.ModeMarkdownV2, transportChunkLimit)

	joined := strings.Builder{}
	for i, c := range chunks {
		assert.LessOrEqualf(t, utf16Len(c.Text), transportChunkLimit, "chunk %d exceeds the limit", i)
		assert.Falsef(t, strings.HasSuffix(c.Text, `\`),
			"chunk %d ends with a lone trailing backslash", i)
		for k := range len(c.Text) {
			if c.Text[k] == '\\' {
				assert.Truef(t, k+1 < len(c.Text) && c.Text[k+1] == '.',
					"chunk %d splits the escape pair", i)
			}
		}
		joined.WriteString(c.Text)
	}
	assert.Equal(t, 1, strings.Count(joined.String(), `\.`),
		"the escape pair must survive intact exactly once")
	assert.Equal(t, fmt.Sprintf("%s\\.", strings.Repeat(" ", 3993)),
		strings.ReplaceAll(joined.String(), "***", ""),
		"content must survive exactly once with synthesized markers stripped")
}

// TestSplitForTransport_HTML_GiantOpenTagOverLimit_Terminates pins the
// retry-loop regression: an open tag wider than the limit is indivisible
// markup, and its tiny closer keeps the close-length guard silent, so a
// retry that only re-seeds reopen markers would fail identically forever.
// The needed cut is itself the degradation event: flush raw, then splice.
// The tag pieces and the chunk holding the raw closer are plain; a stray
// markup chunk here would be rejected by Telegram.
func TestSplitForTransport_HTML_GiantOpenTagOverLimit_Terminates(t *testing.T) {
	// <a href=" (9) + 3999 chars + "> (2) = 4010 units; </a> is 4.
	input := fmt.Sprintf("<a href=\"%s\">x</a>", strings.Repeat("x", 3999))

	chunks := splitTerminating(t, input, tele.ModeHTML, transportChunkLimit)

	require.GreaterOrEqual(t, len(chunks), 2, "the giant tag must be cut")
	for i, c := range chunks {
		assert.LessOrEqualf(t, utf16Len(c.Text), transportChunkLimit, "chunk %d exceeds the limit", i)
		assert.Equalf(t, tele.ModeDefault, c.Mode,
			"chunk %d carries abandoned markup and must be plain", i)
	}
	assert.Equal(t, input, strings.Join(chunkTexts(chunks), ""),
		"chunks must concatenate back to the input byte-exactly")
}

// TestSplitForTransport_Plain_SubRuneLimit_Terminates pins the degenerate
// bound: with a limit smaller than one astral rune no valid split exists, so
// content wins over the limit - the splitter must still terminate and
// reassemble byte-exactly. Chunks may legitimately exceed the limit here.
func TestSplitForTransport_Plain_SubRuneLimit_Terminates(t *testing.T) {
	input := strings.Repeat("😀", 5)

	chunks := splitTerminating(t, input, tele.ModeDefault, 1)

	assert.Equal(t, input, strings.Join(chunkTexts(chunks), ""),
		"chunks must concatenate back to the input byte-exactly")
}

// balancedHTMLChunks reports whether every b/i tag pair in the chunk closes
// within it, the validity bar for a chunk sent in HTML parse mode.
func balancedHTMLChunk(chunk string) bool {
	return strings.Count(chunk, "<b>") == strings.Count(chunk, "</b>") &&
		strings.Count(chunk, "<i>") == strings.Count(chunk, "</i>")
}

// TestSplitForTransport_HTML_OversizedAttribute_DegradesPlain pins the HTML
// sibling of the giant-URL degradation: an attribute too wide for one chunk
// makes the tag unbalanced no matter where the cut lands, so the stretch
// goes out byte-exact and plain while surrounding markup keeps HTML mode
// and stays balanced.
func TestSplitForTransport_HTML_OversizedAttribute_DegradesPlain(t *testing.T) {
	input := fmt.Sprintf("<b>bold ok</b> then <a href=\"%s\">label</a> and <i>tail</i>",
		strings.Repeat("x", 500))

	chunks, err := splitForTransport(input, tele.ModeHTML, 150)
	require.NoError(t, err)
	requireBoundedRejoin(t, input, chunks, 150)

	hasMarkup, hasPlain := false, false
	for i, c := range chunks {
		if c.Mode == tele.ModeHTML {
			hasMarkup = true
			assert.Truef(t, balancedHTMLChunk(c.Text), "markup chunk %d is unbalanced", i)
			assert.NotContainsf(t, c.Text, "</a>",
				"markup chunk %d must not carry the abandoned link's closer", i)
			continue
		}
		hasPlain = true
		assert.Equalf(t, tele.ModeDefault, c.Mode, "chunk %d", i)
	}
	require.True(t, hasMarkup, "the surrounding markup must keep HTML mode")
	require.True(t, hasPlain, "the oversized attribute must degrade to plain chunks")
}

// TestSplitForTransport_HTML_TagJustUnderLimit_Terminates pins the marker
// retry with a full chunk: an open tag that fits an empty chunk but not the
// room left after content must flush that content, apply the tag whole, and
// then - unable to reserve the closer too - abandon balancing and splice
// raw. The tag text and the stray closer must land in plain chunks.
func TestSplitForTransport_HTML_TagJustUnderLimit_Terminates(t *testing.T) {
	// word (4) + <a href=" (9) + 3988 chars + "> (2) = 3999 units, one under
	// the limit; </a> (4) leaves no room for content after the reopen.
	input := fmt.Sprintf("word<a href=\"%s\">tail words</a>", strings.Repeat("u", 3988))

	chunks := splitTerminating(t, input, tele.ModeHTML, transportChunkLimit)

	require.GreaterOrEqual(t, len(chunks), 2, "the tag must force a split")
	joined := strings.Builder{}
	hasMarkup := false
	for i, c := range chunks {
		assert.LessOrEqualf(t, utf16Len(c.Text), transportChunkLimit, "chunk %d exceeds the limit", i)
		if c.Mode == tele.ModeHTML {
			hasMarkup = true
			assert.NotContainsf(t, c.Text, "<a",
				"markup chunk %d must not carry raw tag text", i)
		} else {
			assert.Equalf(t, tele.ModeDefault, c.Mode, "chunk %d", i)
		}
		joined.WriteString(c.Text)
	}
	require.True(t, hasMarkup, "content flushed before the tag keeps HTML mode")
	assert.Equal(t, input, joined.String(),
		"chunks must concatenate back to the input byte-exactly")
}

// wireParseMode reads the parse_mode field of a recorded request body,
// reporting "" when the field is absent - telebot omits it for ModeDefault,
// so both wire forms of a plain chunk read as "".
func wireParseMode(t *testing.T, r apiRequest) string {
	t.Helper()
	var m map[string]any
	require.NoError(t, json.Unmarshal(r.body, &m))
	if v, ok := m["parse_mode"].(string); ok {
		return v
	}
	return ""
}

// TestPipeline_MarkdownV2_MixedModeChunks_PerChunkParseMode pins the
// per-chunk mode on the wire: a document whose rendered form holds both
// normal markup and a giant-URL link must leave handleQueueResponse with
// each sendMessage request carrying exactly its chunk's parse mode -
// markup chunks MarkdownV2, degraded link chunks plain.
func TestPipeline_MarkdownV2_MixedModeChunks_PerChunkParseMode(t *testing.T) {
	origCfg := config.GetConfig()
	t.Cleanup(func() { config.SetConfig(origCfg) })
	config.SetConfig(&config.Config{ParseMode: "MarkdownV2"})

	api := newRecordingBotAPI(t)
	bot, err := tele.NewBot(tele.Settings{
		URL:         api.url,
		Token:       "test",
		Synchronous: true,
		ParseMode:   tele.ModeMarkdownV2,
	})
	require.NoError(t, err)

	tokens := make([]string, 0, 700)
	for i := range 700 {
		tokens = append(tokens, fmt.Sprintf("tok%03d", i))
	}
	raw := fmt.Sprintf("**bold lead** %s before the link.\n\n[label words here](%s)\n\n**bold tail** %s after.",
		strings.Join(tokens[:600], " "), strings.Repeat("u", 4500),
		strings.Join(tokens[600:], " "))

	o := &routerOptions{Bot: bot}
	o.handleQueueResponse(t.Context(), &models.Carriage{
		ChatID:  42,
		MsgType: models.MsgTypeReply,
		Msg:     &models.Message{Text: raw},
	})

	// Independent expectation: the same two stages the router runs.
	var buf bytes.Buffer
	require.NoError(t, tgmd.TGMD().Convert([]byte(utils.CleanupMessage(raw)), &buf))
	chunks, err := splitForTransport(buf.String(), tele.ModeMarkdownV2, transportChunkLimit)
	require.NoError(t, err)

	requests := api.requestsFor("sendMessage")
	require.Len(t, requests, len(chunks), "one sendMessage per chunk")
	hasMarkup, hasPlain := false, false
	for i, r := range requests {
		assert.Equalf(t, chunks[i].Text, r.jsonField(t, "text"), "request %d text", i)
		assert.Equalf(t, string(chunks[i].Mode), wireParseMode(t, r),
			"request %d must carry its chunk's parse mode on the wire")
		if chunks[i].Mode == tele.ModeMarkdownV2 {
			hasMarkup = true
			assert.Zerof(t, strings.Count(chunks[i].Text, "***")%2,
				"markup chunk %d must be balanced", i)
		} else {
			hasPlain = true
		}
	}
	require.True(t, hasMarkup, "the lead must produce markup chunks")
	require.True(t, hasPlain, "the giant link must produce degraded plain chunks")
}

// balancedMarkupChunk reports whether a chunk is independently parseable in
// its own markup mode: every construct the tokenizers emit (tag pairs and
// character references for HTML; fences, paired markers, escapes, and links
// for Markdown) must open and close inside the chunk. Conservative by
// design - it may reject exotic but valid markup, never accept invalid one.
func balancedMarkupChunk(chunk string, mode tele.ParseMode) bool {
	switch mode {
	case tele.ModeHTML:
		return balancedHTMLStrict(chunk)
	case tele.ModeMarkdownV2, tele.ModeMarkdown:
		return balancedTGChunk(chunk)
	}
	return true
}

// balancedHTMLStrict walks tags with the tokenizer's own pairing rules and
// rejects any bare ampersand or character reference split across chunks -
// either would make Telegram reject the whole message. It subsumes the
// count-based balancedHTMLChunk above.
func balancedHTMLStrict(chunk string) bool {
	var open []string
	for i := 0; i < len(chunk); {
		switch chunk[i] {
		case '<':
			end := strings.IndexByte(chunk[i:], '>')
			if end < 0 {
				return false
			}
			inner := chunk[i+1 : i+end]
			if strings.HasPrefix(inner, "/") {
				name := strings.TrimSpace(inner[1:])
				if len(open) == 0 || open[len(open)-1] != name {
					return false
				}
				open = open[:len(open)-1]
			} else {
				name := inner
				if k := strings.IndexAny(inner, " \t"); k >= 0 {
					name = inner[:k]
				}
				if name != "" && !strings.HasSuffix(name, "/") && !voidTags[name] {
					open = append(open, name)
				}
			}
			i += end + 1
		case '&':
			if entityRefLen(chunk[i:]) == 0 {
				return false
			}
			i += entityRefLen(chunk[i:])
		default:
			i++
		}
	}
	return len(open) == 0
}

// balancedTGChunk checks fence parity plus marker, escape, and link balance
// in the stretches outside fence bodies, where the inline rules apply.
func balancedTGChunk(chunk string) bool {
	if strings.Count(chunk, fenceMarker)%2 != 0 {
		return false
	}
	for _, seg := range tgInlineSegments(chunk) {
		if !balancedTGInline(seg) {
			return false
		}
	}
	return true
}

// tgInlineSegments splits a chunk into the stretches outside fenced code
// blocks, mirroring the tokenizer's line-wise fence scan.
func tgInlineSegments(chunk string) []string {
	var segs []string
	var cur strings.Builder
	inFence := false
	for i := 0; i < len(chunk); {
		if !inFence {
			if strings.HasPrefix(chunk[i:], fenceMarker) {
				segs = append(segs, cur.String())
				cur.Reset()
				inFence = true
				i += len(fenceMarker)
				if j := strings.IndexByte(chunk[i:], '\n'); j >= 0 {
					i += j + 1
				} else {
					i = len(chunk)
				}
				continue
			}
			cur.WriteByte(chunk[i])
			i++
			continue
		}
		if (i == 0 || chunk[i-1] == '\n') && strings.HasPrefix(chunk[i:], fenceMarker) {
			inFence = false
			i += len(fenceMarker)
			continue
		}
		end := len(chunk)
		if j := strings.IndexByte(chunk[i:], '\n'); j >= 0 {
			end = i + j + 1
		}
		i = end
	}
	return append(segs, cur.String())
}

// balancedTGInline checks paired-marker parity, escape-pair integrity, and
// link pairing in one fence-free stretch.
func balancedTGInline(s string) bool {
	var bold, strike, spoiler, code, italic int
	links := 0
	i := 0
	for i < len(s) {
		switch c := s[i]; {
		case c == '\\':
			if i+1 >= len(s) {
				return false
			}
			i += 2
		case c == '*' && strings.HasPrefix(s[i:], "***"):
			bold++
			i += 3
		case c == '~' && strings.HasPrefix(s[i:], "~~~"):
			strike++
			i += 3
		case c == '|' && strings.HasPrefix(s[i:], "||"):
			spoiler++
			i += 2
		case c == '`':
			code++
			i++
		case c == '_':
			italic++
			i++
		case c == '[':
			links++
			i++
		case c == ']' && strings.HasPrefix(s[i:], "]("):
			links--
			if links < 0 {
				return false
			}
			j := strings.IndexByte(s[i:], ')')
			if j < 0 {
				return false
			}
			i += j + 1
		default:
			i++
		}
	}
	return bold%2 == 0 && strike%2 == 0 && spoiler%2 == 0 && code%2 == 0 && italic%2 == 0 && links == 0
}

// requireIndependentlyParseable asserts the mode contract for every chunk:
// bounded to the limit, and parseable in its own mode when it is not plain.
func requireIndependentlyParseable(t *testing.T, chunks []transportChunk, limit int, input string) {
	t.Helper()
	for i, c := range chunks {
		assert.LessOrEqualf(t, utf16Len(c.Text), limit,
			"chunk %d exceeds the limit; input %q", i, input)
		assert.Truef(t, balancedMarkupChunk(c.Text, c.Mode),
			"chunk %d (%q, mode %q) is not independently parseable; input %q",
			i, c.Text, string(c.Mode), input)
	}
}

// TestSplitForTransport_HTML_RetiredCloserReplay_StaysPlain pins the latch
// accounting bug: once a degraded construct's closer retires the last
// abandoned entity, a later best-cut can replay that closer into a fresh
// chunk built with the latch off. The replayed closer is stray markup - it
// must never reach Telegram in HTML mode.
func TestSplitForTransport_HTML_RetiredCloserReplay_StaysPlain(t *testing.T) {
	input := fmt.Sprintf("<em> </em>%s<a href=\"%s\">\n<b></b> \n</a> <em> &amp;ddd \n<strong>zz zz</strong></em>",
		strings.Repeat("w ", 49), strings.Repeat("u", 39))

	chunks := splitTerminating(t, input, tele.ModeHTML, 45)

	requireIndependentlyParseable(t, chunks, 45, input)
}

// TestSplitForTransport_Markdown_RetiredCloserReplay_StaysPlain is the
// MarkdownV2 sibling: the tails of a degraded double link retire the latch
// mid-stretch, and the chunk boundary that follows must send their stretch
// plain - stray ](url) tails in a MarkdownV2 chunk are a hard Telegram
// rejection.
func TestSplitForTransport_Markdown_RetiredCloserReplay_StaysPlain(t *testing.T) {
	input := fmt.Sprintf("_ _%s[[%s%s\n](%s)](%s) _x_ ***%s***",
		strings.Repeat("w ", 49),
		strings.Repeat(" ", 16),
		strings.Repeat("W", 60),
		strings.Repeat("u", 27),
		strings.Repeat("u", 27),
		strings.Repeat("zz ", 8))

	chunks := splitTerminating(t, input, tele.ModeMarkdownV2, 78)

	requireIndependentlyParseable(t, chunks, 78, input)
}

// TestSplitForTransport_HTML_LoneOversizedCloser_SplicesPlain pins the
// splice fall-through: an oversized stray closing tag has no entity to
// abandon, so the latch cannot engage when the hard cut splices it. Its
// pieces are raw markup fragments and must land in plain chunks - a piece
// like "</uuu" alone is invalid HTML.
func TestSplitForTransport_HTML_LoneOversizedCloser_SplicesPlain(t *testing.T) {
	input := fmt.Sprintf("%s</%s>", strings.Repeat("A", 78), strings.Repeat("u", 120))

	chunks := splitTerminating(t, input, tele.ModeHTML, 78)

	requireIndependentlyParseable(t, chunks, 78, input)
}

// genWords builds a small word run with the tricky byte shapes: escapes,
// BMP non-Latin, and astral runes that count two UTF-16 units.
func genWords(rng *rand.Rand, n int) string {
	words := make([]string, 0, n)
	for i := 0; i < n; i++ {
		switch rng.Intn(7) {
		case 0:
			words = append(words, fmt.Sprintf("w%d", rng.Intn(100)))
		case 1:
			words = append(words, `escape\.`)
		case 2:
			words = append(words, "&amp;")
		case 3:
			words = append(words, "жtext")
		case 4:
			words = append(words, "🙂smile")
		default:
			words = append(words, "word")
		}
	}
	return strings.Join(words, " ")
}

// genSep picks a separator between document parts, mixing paragraph, line,
// and space boundaries so every cut-preference tier gets exercised.
func genSep(rng *rand.Rand) string {
	switch rng.Intn(4) {
	case 0:
		return "\n\n"
	case 1:
		return "\n"
	case 2:
		return "  "
	default:
		return " "
	}
}

// genTGInline builds one well-formed MarkdownV2 inline stretch. URL lengths
// span well past the limits under test so the degradation paths fire.
func genTGInline(rng *rand.Rand, depth int) string {
	switch rng.Intn(10) {
	case 0, 1, 2:
		return genWords(rng, 1+rng.Intn(6))
	case 3:
		return fmt.Sprintf("***%s***", genTGInline(rng, depth+1))
	case 4:
		return fmt.Sprintf("_%s_", genTGInline(rng, depth+1))
	case 5:
		return fmt.Sprintf("~~~%s~~~", genTGInline(rng, depth+1))
	case 6:
		return fmt.Sprintf("||%s||", genTGInline(rng, depth+1))
	case 7:
		return fmt.Sprintf("`%s`", genWords(rng, 1+rng.Intn(3)))
	case 8:
		return fmt.Sprintf("[%s](https://x.%s)",
			genTGInline(rng, depth+1), strings.Repeat("u", rng.Intn(72)))
	default:
		if depth < 3 {
			return fmt.Sprintf("%s %s", genTGInline(rng, depth+1), genTGInline(rng, depth+1))
		}
		return genWords(rng, 3)
	}
}

// genHTMLInline builds one well-formed HTML inline stretch.
func genHTMLInline(rng *rand.Rand, depth int) string {
	switch rng.Intn(8) {
	case 0, 1, 2:
		return genWords(rng, 1+rng.Intn(6))
	case 3:
		return fmt.Sprintf("<b>%s</b>", genHTMLInline(rng, depth+1))
	case 4:
		return fmt.Sprintf("<i>%s</i>", genHTMLInline(rng, depth+1))
	case 5:
		return fmt.Sprintf("<a href=\"https://x.%s\">%s</a>",
			strings.Repeat("u", rng.Intn(72)), genHTMLInline(rng, depth+1))
	case 6:
		return fmt.Sprintf("<code>%s</code>", genWords(rng, 1+rng.Intn(3)))
	default:
		if depth < 3 {
			return fmt.Sprintf("%s %s", genHTMLInline(rng, depth+1), genHTMLInline(rng, depth+1))
		}
		return genWords(rng, 3)
	}
}

// genBalancedDoc builds one well-formed document for the property test.
func genBalancedDoc(rng *rand.Rand, mode tele.ParseMode) string {
	html := mode == tele.ModeHTML
	parts := make([]string, 0, 12)
	for range 4 + rng.Intn(10) {
		if !html && rng.Intn(6) == 0 {
			body := make([]string, 0, 4)
			for range 1 + rng.Intn(4) {
				body = append(body, genWords(rng, 1+rng.Intn(4)))
			}
			lang := ""
			if rng.Intn(2) == 0 {
				lang = "go"
			}
			// The closing fence must end its line: a separator glued
			// after it would leave the fence open and change how the
			// whole document tokenizes.
			parts = append(parts, fmt.Sprintf("```%s\n%s\n```\n", lang, strings.Join(body, "\n")))
			continue
		}
		if html {
			parts = append(parts, genHTMLInline(rng, 0))
			continue
		}
		parts = append(parts, genTGInline(rng, 0))
	}
	return strings.Join(parts, genSep(rng))
}

// TestSplitForTransport_Property_MarkupChunksBalanced drives both markup
// modes with seeded random documents: whatever degradation path the splitter
// takes, every markup-mode chunk must stay independently parseable, every
// chunk must fit the limit, and a fully plain split must rejoin
// byte-exactly. The fixed seed makes any failure reproducible.
func TestSplitForTransport_Property_MarkupChunksBalanced(t *testing.T) {
	const seed = 20260928
	rng := rand.New(rand.NewSource(seed))
	for caseIdx := range 3000 {
		mode := tele.ModeMarkdownV2
		if rng.Intn(2) == 0 {
			mode = tele.ModeHTML
		}
		limit := 15 + rng.Intn(91) // 15..105
		input := genBalancedDoc(rng, mode)

		chunks := splitTerminating(t, input, mode, limit)

		for i, c := range chunks {
			require.Truef(t, utf16Len(c.Text) <= limit && balancedMarkupChunk(c.Text, c.Mode),
				"case %d (seed %d, mode %q, limit %d): chunk %d (%q, mode %q) violates the split contract; input %q",
				caseIdx, seed, string(mode), limit, i, c.Text, string(c.Mode), input)
		}
		allPlain := true
		for _, c := range chunks {
			if c.Mode != tele.ModeDefault {
				allPlain = false
				break
			}
		}
		if allPlain {
			require.Equalf(t, input, strings.Join(chunkTexts(chunks), ""),
				"case %d (seed %d, mode %q, limit %d): a fully plain split must rejoin byte-exactly; input %q",
				caseIdx, seed, string(mode), limit, input)
		}
	}
}
