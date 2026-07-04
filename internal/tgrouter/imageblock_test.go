package tgrouter

import (
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/utils"
	"github.com/stretchr/testify/assert"
)

func TestBuildImageListBlock_Empty_NoBlock(t *testing.T) {
	assert.Equal(t, "", buildImageListBlock(nil))
	assert.Equal(t, "", buildImageListBlock([]string{}))
}

func TestBuildImageListBlock_SinglePath(t *testing.T) {
	out := buildImageListBlock([]string{"./images/tg_123_456.jpg"})
	assert.Contains(t, out, "<list_of_images>")
	assert.Contains(t, out, "</list_of_images>")
	assert.Contains(t, out, "./images/tg_123_456.jpg")
	assert.True(t, strings.HasPrefix(out, "<list_of_images>\n"))
	assert.True(t, strings.HasSuffix(out, "</list_of_images>"))
}

func TestBuildImageListBlock_MultiplePaths_OnePerLine(t *testing.T) {
	images := []string{"./images/a.jpg", "./images/b.png"}
	out := buildImageListBlock(images)
	for _, p := range images {
		assert.Contains(t, out, p)
	}
	// Both paths appear as distinct lines (not concatenated on one line).
	body := strings.TrimSuffix(strings.TrimPrefix(out, "<list_of_images>\n"), "\n</list_of_images>")
	lines := strings.Split(body, "\n")
	assert.Len(t, lines, len(images))
	assert.Equal(t, images, lines)
}

func TestBuildImageText_ImageOnly_JustBlock(t *testing.T) {
	images := []string{"./images/x.jpg"}
	out := buildImageText("", images)
	assert.Equal(t, buildImageListBlock(images), out)
	assert.False(t, strings.HasPrefix(out, "\n"), "no leading newline on image-only text")
}

func TestBuildImageText_CaptionThenBlock(t *testing.T) {
	out := buildImageText("what is this?", []string{"./images/x.jpg"})
	assert.True(t, strings.HasPrefix(out, "what is this?"))
	assert.Contains(t, out, "<list_of_images>")
	assert.Contains(t, out, "./images/x.jpg")
	// Caption and block are separated by exactly one newline.
	assert.Equal(t, "what is this?\n"+buildImageListBlock([]string{"./images/x.jpg"}), out)
}

func TestBuildImageText_NoImages_JustCaption(t *testing.T) {
	assert.Equal(t, "hello", buildImageText("hello", nil))
	assert.Equal(t, "hello", buildImageText("hello", []string{}))
}

// TestRenderVisibility_ImmediateAndAccumulation (FR-3): the block injected into
// Msg.Text at intake must survive both render paths without modifying the
// renderers. This proves the single injection site covers both routes.
func TestRenderVisibility_ImmediateAndAccumulation(t *testing.T) {
	// MessageToStringWithMeta reads config.GetConfig().CharacterName; set a
	// minimal config so the renderer does not dereference a nil global.
	origCfg := config.GetConfig()
	defer config.SetConfig(origCfg)
	config.SetConfig(&config.Config{CharacterName: "bot"})

	text := buildImageText("describe this", []string{"./images/tg_1_2.jpg"})
	msg := models.NewMessage(true, 2, "alice", "user", text, "", "")

	// Immediate path (MessageToStringWithMeta).
	renderedImmediate := utils.MessageToStringWithMeta(*msg)
	assert.Contains(t, renderedImmediate, "<list_of_images>")
	assert.Contains(t, renderedImmediate, "./images/tg_1_2.jpg")

	// Accumulation path (StringForSummarization).
	renderedSummary := msg.StringForSummarization()
	assert.Contains(t, renderedSummary, "<list_of_images>")
	assert.Contains(t, renderedSummary, "./images/tg_1_2.jpg")
}
