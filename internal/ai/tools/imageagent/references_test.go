package imageagent

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/h2non/bimg"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"
)

func decodeDataURL(t *testing.T, dataURL string) (string, []byte) {
	t.Helper()
	prefix, encoded, ok := strings.Cut(dataURL, ";base64,")
	require.True(t, ok, "data URL must contain ;base64,")
	require.True(t, strings.HasPrefix(prefix, "data:"))
	mime := strings.TrimPrefix(prefix, "data:")
	decoded, err := base64.StdEncoding.DecodeString(encoded)
	require.NoError(t, err)
	return mime, decoded
}

func TestPrepareReferences_LocalAndURLOrderAndDataURLs(t *testing.T) {
	dir := withImagesDir(t)
	pngBytes := makePNG(t, 12, 10)
	jpgBytes := makeJPEG(t, 11, 9)
	webpBytes := makeWebP(t, 8, 8)
	writeImageFile(t, dir, "images/a.png", pngBytes)
	writeImageFile(t, dir, "images/c.jpg", jpgBytes)

	originalFetch := fetchReferenceURL
	t.Cleanup(func() { fetchReferenceURL = originalFetch })
	var gotUA string
	var gotTimeout time.Duration
	var gotURL string
	fetchReferenceURL = func(rawURL, userAgent string, timeout time.Duration) ([]byte, string, error) {
		gotURL, gotUA, gotTimeout = rawURL, userAgent, timeout
		return webpBytes, "image/webp", nil
	}

	refs := []referenceSpec{
		{position: 0, path: "./images/a.png"},
		{position: 1, url: "https://example.com/ref.webp"},
		{position: 2, path: "images/c.jpg"},
	}
	dataURLs, err := prepareReferences(context.Background(), refs, "test-agent", 7*time.Second)
	require.NoError(t, err)
	require.Len(t, dataURLs, 3)
	assert.Equal(t, "https://example.com/ref.webp", gotURL)
	assert.Equal(t, "test-agent", gotUA)
	assert.Equal(t, 7*time.Second, gotTimeout)

	wantData := [][]byte{pngBytes, webpBytes, jpgBytes}
	wantMIME := []string{"image/png", "image/webp", "image/jpeg"}
	for i, dataURL := range dataURLs {
		mime, decoded := decodeDataURL(t, dataURL)
		assert.Equal(t, wantMIME[i], mime)
		assert.Equal(t, wantData[i], decoded)
	}

	onDiskPNG, err := os.ReadFile(filepath.Join(dir, "images", "a.png"))
	require.NoError(t, err)
	onDiskJPG, err := os.ReadFile(filepath.Join(dir, "images", "c.jpg"))
	require.NoError(t, err)
	assert.Equal(t, pngBytes, onDiskPNG)
	assert.Equal(t, jpgBytes, onDiskJPG)
}

func TestPrepareReferences_LocalPathSecurityAndScoping(t *testing.T) {
	dir := withImagesDir(t)
	inside := makePNG(t, 5, 5)
	writeImageFile(t, dir, "images/inside.png", inside)
	outsidePath := writeImageFile(t, dir, "outside.png", makePNG(t, 5, 5))
	writeImageFile(t, dir, "generated/out.png", makePNG(t, 5, 5))
	linkPath := filepath.Join(dir, "images", "link.png")
	require.NoError(t, os.Symlink(outsidePath, linkPath))

	t.Run("relative path under images accepted", func(t *testing.T) {
		dataURLs, err := prepareReferences(context.Background(), []referenceSpec{{position: 0, path: "images/inside.png"}}, "ua", time.Second)
		require.NoError(t, err)
		require.Len(t, dataURLs, 1)
		_, decoded := decodeDataURL(t, dataURLs[0])
		assert.Equal(t, inside, decoded)
	})

	rejected := []struct {
		name string
		path string
	}{
		{name: "parent traversal", path: "../outside.png"},
		{name: "traversal from images", path: "./images/../outside.png"},
		{name: "symlink escape", path: "./images/link.png"},
		{name: "configured output directory ignored", path: "generated/out.png"},
	}
	for _, tt := range rejected {
		t.Run(tt.name, func(t *testing.T) {
			dataURLs, err := prepareReferences(context.Background(), []referenceSpec{{position: 0, path: tt.path}}, "ua", time.Second)
			require.Error(t, err)
			assert.Nil(t, dataURLs)
			refErr, ok := errors.AsType[*referencePreparationError](err)
			require.True(t, ok)
			assert.Equal(t, 0, refErr.position)
			assert.Equal(t, referenceKindLocal, refErr.sourceKind)
			assert.Empty(t, refErr.host)
			assert.Contains(t, err.Error(), "reference[0]")
			assert.Contains(t, err.Error(), "local path")
		})
	}
}

func TestPrepareReferences_LocalFileErrors(t *testing.T) {
	dir := withImagesDir(t)
	require.NoError(t, os.MkdirAll(filepath.Join(dir, "images", "subdir"), 0o755))

	t.Run("missing file", func(t *testing.T) {
		_, err := prepareReferences(context.Background(), []referenceSpec{{position: 1, path: "./images/missing.png"}}, "ua", time.Second)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "reference[1]")
		assert.Contains(t, err.Error(), "local path")
		assert.Contains(t, err.Error(), "not found")
		assert.Contains(t, err.Error(), "./images/missing.png")
	})

	t.Run("directory", func(t *testing.T) {
		_, err := prepareReferences(context.Background(), []referenceSpec{{position: 0, path: "./images/subdir"}}, "ua", time.Second)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "reference[0]")
		assert.Contains(t, err.Error(), "failed to read local file")
	})

	t.Run("unreadable file", func(t *testing.T) {
		if os.Geteuid() == 0 {
			t.Skip("root can read mode-000 files")
		}
		path := writeImageFile(t, dir, "images/unreadable.png", makePNG(t, 5, 5))
		require.NoError(t, os.Chmod(path, 0))
		t.Cleanup(func() { _ = os.Chmod(path, 0o600) })

		_, err := prepareReferences(context.Background(), []referenceSpec{{position: 0, path: "./images/unreadable.png"}}, "ua", time.Second)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "reference[0]")
		assert.Contains(t, err.Error(), "failed to read local file")
	})
}

func TestPrepareReferences_URLFailureSanitized(t *testing.T) {
	const rawURL = "https://images.example.com/private/photo.png?token=secret-token&x=1"
	originalFetch := fetchReferenceURL
	t.Cleanup(func() { fetchReferenceURL = originalFetch })
	fetchReferenceURL = func(url, userAgent string, timeout time.Duration) ([]byte, string, error) {
		assert.Equal(t, rawURL, url)
		assert.Equal(t, "agent-ua", userAgent)
		assert.Equal(t, 6*time.Second, timeout)
		return nil, "", fmt.Errorf("upstream complained about %s and https://user:pass@other.example.com/path?q=credential", rawURL)
	}

	_, err := prepareReferences(context.Background(), []referenceSpec{{position: 2, url: rawURL}}, "agent-ua", 6*time.Second)
	require.Error(t, err)
	refErr, ok := errors.AsType[*referencePreparationError](err)
	require.True(t, ok)
	assert.Equal(t, 2, refErr.position)
	assert.Equal(t, referenceKindURL, refErr.sourceKind)
	assert.Equal(t, "images.example.com", refErr.host)

	text := err.Error()
	assert.Contains(t, text, "reference[2]")
	assert.Contains(t, text, `url host "images.example.com"`)
	assert.Contains(t, refErr.detail, "images.example.com")
	assert.Contains(t, refErr.detail, "other.example.com")
	assert.NotContains(t, text, "secret-token")
	assert.NotContains(t, text, "private/photo")
	assert.NotContains(t, text, "user:pass")
	assert.NotContains(t, text, "credential")
	assert.NotContains(t, text, "https://")
}

func TestPrepareReferences_DecodeValidation(t *testing.T) {
	originalFetch := fetchReferenceURL
	t.Cleanup(func() { fetchReferenceURL = originalFetch })

	t.Run("supported formats", func(t *testing.T) {
		formats := []struct {
			name string
			data []byte
			mime string
		}{
			{name: "jpeg", data: makeJPEG(t, 20, 20), mime: "image/jpeg"},
			{name: "png", data: makePNG(t, 20, 20), mime: "image/png"},
			{name: "webp", data: makeWebP(t, 20, 20), mime: "image/webp"},
		}
		for _, tt := range formats {
			t.Run(tt.name, func(t *testing.T) {
				bytes := tt.data
				fetchReferenceURL = func(string, string, time.Duration) ([]byte, string, error) {
					return bytes, "", nil
				}
				dataURLs, err := prepareReferences(context.Background(), []referenceSpec{{position: 0, url: "https://example.com/a"}}, "ua", time.Second)
				require.NoError(t, err)
				require.Len(t, dataURLs, 1)
				mime, decoded := decodeDataURL(t, dataURLs[0])
				assert.Equal(t, tt.mime, mime)
				assert.Equal(t, bytes, decoded)
			})
		}
	})

	t.Run("unsupported format", func(t *testing.T) {
		gifBytes := makeGIF(t, 20, 20)
		fetchReferenceURL = func(string, string, time.Duration) ([]byte, string, error) {
			return gifBytes, "image/gif", nil
		}
		_, err := prepareReferences(context.Background(), []referenceSpec{{position: 0, url: "https://example.com/a.gif"}}, "ua", time.Second)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "reference[0]")
		assert.Contains(t, err.Error(), `url host "example.com"`)
		assert.Contains(t, err.Error(), "not a supported image")
		assert.Contains(t, err.Error(), "JPEG, PNG, and WebP")
	})

	t.Run("corrupt bytes", func(t *testing.T) {
		fetchReferenceURL = func(string, string, time.Duration) ([]byte, string, error) {
			return []byte("not image bytes"), "text/plain", nil
		}
		_, err := prepareReferences(context.Background(), []referenceSpec{{position: 0, url: "https://example.com/a.png"}}, "ua", time.Second)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "reference[0]")
		assert.Contains(t, err.Error(), "not a supported image")
	})
}

func TestPrepareReferences_ResizeAndSourceUntouched(t *testing.T) {
	dir := withImagesDir(t)
	under := makeJPEG(t, 100, 100)
	over := makeJPEG(t, 1500, 1500)
	writeImageFile(t, dir, "images/under.jpg", under)
	writeImageFile(t, dir, "images/over.jpg", over)

	dataURLs, err := prepareReferences(context.Background(), []referenceSpec{
		{position: 0, path: "./images/under.jpg"},
		{position: 1, path: "./images/over.jpg"},
	}, "ua", time.Second)
	require.NoError(t, err)
	require.Len(t, dataURLs, 2)

	mimeUnder, decodedUnder := decodeDataURL(t, dataURLs[0])
	assert.Equal(t, "image/jpeg", mimeUnder)
	assert.Equal(t, under, decodedUnder, "under-cap image must keep original bytes")

	mimeOver, decodedOver := decodeDataURL(t, dataURLs[1])
	assert.Equal(t, "image/jpeg", mimeOver)
	assert.NotEqual(t, over, decodedOver, "oversized image must be resized")
	size, err := bimg.NewImage(decodedOver).Size()
	require.NoError(t, err)
	assert.LessOrEqual(t, size.Width*size.Height, 2_000_000)
	assert.InDelta(t, 1.0, float64(size.Width)/float64(size.Height), 0.05)

	onDiskUnder, err := os.ReadFile(filepath.Join(dir, "images", "under.jpg"))
	require.NoError(t, err)
	onDiskOver, err := os.ReadFile(filepath.Join(dir, "images", "over.jpg"))
	require.NoError(t, err)
	assert.Equal(t, under, onDiskUnder)
	assert.Equal(t, over, onDiskOver)
}

func TestPrepareReferences_NoByteCapAfterResize(t *testing.T) {
	dir := withImagesDir(t)
	writeImageFile(t, dir, "images/small.bin", []byte("source bytes"))

	largePrepared := make([]byte, 5*1024*1024)
	for i := range largePrepared {
		largePrepared[i] = byte(i % 251)
	}
	originalValidate := validateReferenceImage
	originalPrepare := prepareReferenceImage
	t.Cleanup(func() {
		validateReferenceImage = originalValidate
		prepareReferenceImage = originalPrepare
	})
	validateReferenceImage = func([]byte) (string, error) { return "image/png", nil }
	prepareReferenceImage = func(context.Context, []byte) ([]byte, string, error) {
		return largePrepared, "image/png", nil
	}

	dataURLs, err := prepareReferences(context.Background(), []referenceSpec{{position: 0, path: "./images/small.bin"}}, "ua", time.Second)
	require.NoError(t, err)
	require.Len(t, dataURLs, 1)
	mime, decoded := decodeDataURL(t, dataURLs[0])
	assert.Equal(t, "image/png", mime)
	assert.Equal(t, largePrepared, decoded, "prepared bytes must not be capped or truncated")
}

func TestPrepareReferences_DeadlineChecks(t *testing.T) {
	t.Run("expired before preparation", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		dataURLs, err := prepareReferences(ctx, []referenceSpec{{position: 0, path: "./images/none.png"}}, "ua", time.Second)
		require.ErrorIs(t, err, errRunDeadline)
		assert.Nil(t, dataURLs)
	})

	t.Run("expired during acquisition", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		originalFetch := fetchReferenceURL
		t.Cleanup(func() { fetchReferenceURL = originalFetch })
		fetchReferenceURL = func(string, string, time.Duration) ([]byte, string, error) {
			cancel()
			return makePNG(t, 5, 5), "image/png", nil
		}
		dataURLs, err := prepareReferences(ctx, []referenceSpec{{position: 0, url: "https://example.com/a.png"}}, "ua", time.Second)
		require.ErrorIs(t, err, errRunDeadline)
		assert.Nil(t, dataURLs)
	})

	t.Run("expired after preparation", func(t *testing.T) {
		dir := withImagesDir(t)
		writeImageFile(t, dir, "images/a.png", makePNG(t, 5, 5))
		ctx, cancel := context.WithCancel(context.Background())
		originalPrepare := prepareReferenceImage
		t.Cleanup(func() { prepareReferenceImage = originalPrepare })
		prepareReferenceImage = func(context.Context, []byte) ([]byte, string, error) {
			cancel()
			return makePNG(t, 5, 5), "image/png", nil
		}
		dataURLs, err := prepareReferences(ctx, []referenceSpec{{position: 0, path: "./images/a.png"}}, "ua", time.Second)
		require.ErrorIs(t, err, errRunDeadline)
		assert.Nil(t, dataURLs)
	})

	t.Run("expired during failed acquisition", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		originalFetch := fetchReferenceURL
		t.Cleanup(func() { fetchReferenceURL = originalFetch })
		fetchReferenceURL = func(string, string, time.Duration) ([]byte, string, error) {
			cancel()
			return nil, "", fmt.Errorf("fetch failed")
		}
		dataURLs, err := prepareReferences(ctx, []referenceSpec{{position: 0, url: "https://example.com/a.png"}}, "ua", time.Second)
		require.ErrorIs(t, err, errRunDeadline)
		assert.Nil(t, dataURLs)
	})
}

func TestRun_ReferencePreparationFailureNoticeAndLeaseRelease(t *testing.T) {
	withImagesDir(t)
	llm := scriptedSequence(textResponse("must not be called"))
	h := newHarness(t, withLLM(llm))
	ctx, _ := requestContext(960)

	input := mustJSON(t, map[string]any{
		"prompt":     "draw the reference",
		"references": []any{map[string]any{"image_path": "./images/missing.png"}},
	})
	result, err := h.tool.Call(ctx, input)
	require.NoError(t, err)
	assert.Contains(t, result, "accepted")

	notice := h.source.waitNotice(t, 960)
	require.NotNil(t, notice.Msg)
	assert.Equal(t, models.MsgTypeToolNotice, notice.MsgType)
	assert.Equal(t, int64(960), notice.ChatID)
	assert.Equal(t, "assistant", notice.Msg.Role)
	assert.Equal(t, "image_generator", notice.Msg.Username)
	assert.Contains(t, notice.Msg.Text, "reference-preparation-failure")
	assert.Contains(t, notice.Msg.Text, "reference[0]")
	assert.Contains(t, notice.Msg.Text, "local path")
	assert.Contains(t, notice.Msg.Text, "not found")

	require.Eventually(t, func() bool { return !h.raw.isHeld(960) }, 3*time.Second, 5*time.Millisecond)
	assert.Equal(t, 0, h.raw.callCount(), "no generation call may happen after reference failure")
	assert.Equal(t, 0, llm.callCount(), "no agent pass may start after reference failure")
	assert.Equal(t, 1, h.source.noticeOffers(960))

	entry, ok := logEntryWithMessage(h.logs, zapcore.ErrorLevel, "image agent run failed")
	require.True(t, ok)
	fields := entry.ContextMap()
	assert.EqualValues(t, 0, fields["attempts_used"])
	assert.Equal(t, failureReferencePreparation, fields["failure_category"])

	prepEntry, ok := logEntryWithMessage(h.logs, zapcore.WarnLevel, "image agent reference preparation failed")
	require.True(t, ok)
	prepFields := prepEntry.ContextMap()
	assert.EqualValues(t, 0, prepFields["reference_position"])
	assert.Equal(t, referenceKindLocal, prepFields["source_kind"])
	assert.Contains(t, fmt.Sprintf("%v", prepFields["reason"]), "not found")
}

func TestRun_URLReferenceFailureSanitizedInNoticeAndLogs(t *testing.T) {
	const rawURL = "https://images.example.com/private/photo.png?token=top-secret&sig=abc"
	originalFetch := fetchReferenceURL
	t.Cleanup(func() { fetchReferenceURL = originalFetch })
	fetchReferenceURL = func(url, userAgent string, timeout time.Duration) ([]byte, string, error) {
		return nil, "", fmt.Errorf("fetch failed for %s", rawURL)
	}

	llm := scriptedSequence(textResponse("must not be called"))
	h := newHarness(t, withLLM(llm))
	ctx, _ := requestContext(961)
	input := mustJSON(t, map[string]any{
		"prompt":     "draw the reference",
		"references": []any{map[string]any{"image_url": rawURL}},
	})
	_, err := h.tool.Call(ctx, input)
	require.NoError(t, err)

	notice := h.source.waitNotice(t, 961)
	require.NotNil(t, notice.Msg)
	assert.Contains(t, notice.Msg.Text, "reference-preparation-failure")
	assert.Contains(t, notice.Msg.Text, "reference[0]")
	assert.Contains(t, notice.Msg.Text, "images.example.com")
	assert.NotContains(t, notice.Msg.Text, "top-secret")
	assert.NotContains(t, notice.Msg.Text, "private/photo")
	assert.NotContains(t, notice.Msg.Text, "https://")

	for _, entry := range h.logs.All() {
		assert.NotContains(t, entry.Message, "top-secret")
		assert.NotContains(t, entry.Message, "private/photo")
		for _, field := range entry.ContextMap() {
			assert.NotContains(t, fmt.Sprintf("%v", field), "top-secret")
			assert.NotContains(t, fmt.Sprintf("%v", field), "private/photo")
			assert.NotContains(t, fmt.Sprintf("%v", field), "https://images.example.com")
		}
	}

	prepEntry, ok := logEntryWithMessage(h.logs, zapcore.WarnLevel, "image agent reference preparation failed")
	require.True(t, ok)
	prepFields := prepEntry.ContextMap()
	assert.EqualValues(t, 0, prepFields["reference_position"])
	assert.Equal(t, referenceKindURL, prepFields["source_kind"])
	assert.Equal(t, "images.example.com", prepFields["host"])
	assert.NotContains(t, fmt.Sprintf("%v", prepFields["reason"]), "top-secret")
	assert.Contains(t, fmt.Sprintf("%v", prepFields["reason"]), "images.example.com")
	assert.Equal(t, 0, llm.callCount())
	require.Eventually(t, func() bool { return !h.raw.isHeld(961) }, 3*time.Second, 5*time.Millisecond)
}

func TestRun_ReferencePreparationDeadlineProducesRuntimeFailure(t *testing.T) {
	originalTimeout := runTimeout
	runTimeout = 30 * time.Millisecond
	t.Cleanup(func() { runTimeout = originalTimeout })

	originalFetch := fetchReferenceURL
	t.Cleanup(func() { fetchReferenceURL = originalFetch })
	fetchReferenceURL = func(string, string, time.Duration) ([]byte, string, error) {
		time.Sleep(80 * time.Millisecond)
		return makePNG(t, 5, 5), "image/png", nil
	}

	llm := scriptedSequence(textResponse("must not be called"))
	h := newHarness(t, withLLM(llm))
	ctx, _ := requestContext(962)
	input := mustJSON(t, map[string]any{
		"prompt":     "draw the reference",
		"references": []any{map[string]any{"image_url": "https://example.com/a.png"}},
	})
	_, err := h.tool.Call(ctx, input)
	require.NoError(t, err)

	notice := h.source.waitNotice(t, 962)
	require.NotNil(t, notice.Msg)
	assert.Contains(t, notice.Msg.Text, "runtime-failure")
	assert.NotContains(t, notice.Msg.Text, "reference-preparation-failure")
	assert.Equal(t, 0, llm.callCount())
	require.Eventually(t, func() bool { return !h.raw.isHeld(962) }, 3*time.Second, 5*time.Millisecond)

	entry, ok := logEntryWithMessage(h.logs, zapcore.ErrorLevel, "image agent run failed")
	require.True(t, ok)
	fields := entry.ContextMap()
	assert.Equal(t, failureRuntime, fields["failure_category"])
	assert.Equal(t, "deadline", fields["last_error_category"])
	assert.EqualValues(t, 0, fields["attempts_used"])
}
