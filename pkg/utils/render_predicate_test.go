package utils_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/utils"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The <instructions> tag must obey one emptiness rule on every render path:
// a whitespace-only Instructions value is treated as absent. The replay-side
// renderer already follows the trim-based rule; the send-side renderer must
// agree so the same stored message renders byte-identically when it is sent
// and when it is replayed from history.
//
// Username stays empty in every fixture: the username branch reads global
// config on the send side, and an empty value keeps that branch out of play
// so the instructions tag is the only difference under test.
func TestMessageToStringWithMeta_InstructionsPredicate(t *testing.T) {
	origCfg := config.GetConfig()
	config.SetConfig(&config.Config{CharacterName: "TestBot"})
	defer config.SetConfig(origCfg)

	for _, v := range []string{"\n", " ", "\t\n "} {
		t.Run(fmt.Sprintf("whitespace-only value %q must not render the instructions tag", v), func(t *testing.T) {
			out := utils.MessageToStringWithMeta(models.Message{Role: "user", Text: "hi", Instructions: v})
			assert.NotContains(t, out, "<instructions>",
				"a whitespace-only Instructions value must be treated as absent (replay side already does)")
		})
	}

	t.Run("empty value must not render the tag", func(t *testing.T) {
		out := utils.MessageToStringWithMeta(models.Message{Role: "user", Text: "hi"})
		assert.NotContains(t, out, "<instructions>")
	})

	t.Run("non-blank value renders the tag with exact content", func(t *testing.T) {
		out := utils.MessageToStringWithMeta(models.Message{Role: "user", Text: "hi", Instructions: "prompt text"})
		assert.Contains(t, out, "<instructions>prompt text</instructions>\n")
	})
}

// TestInstructionsTag_IdenticalOnBothRenderers compares ONLY the
// <instructions> tag between the send-side and replay-side renderers. The
// two renderers legitimately differ elsewhere; tag presence and tag bytes
// must agree so the replay of a stored turn reproduces what was sent.
func TestInstructionsTag_IdenticalOnBothRenderers(t *testing.T) {
	origCfg := config.GetConfig()
	config.SetConfig(&config.Config{CharacterName: "TestBot"})
	defer config.SetConfig(origCfg)

	for _, v := range []string{"prompt text", "\n", " "} {
		t.Run(fmt.Sprintf("both renderers agree on %q", v), func(t *testing.T) {
			msg := models.Message{Role: "user", Text: "hi", Instructions: v}

			sendOut := utils.MessageToStringWithMeta(msg)

			cm := ctxbuild.ModelToChatMessage(&msg, "TestBot")
			require.NotNil(t, cm)
			replayOut := cm.GetContent()

			assert.Equal(t, strings.Contains(sendOut, "<instructions>"), strings.Contains(replayOut, "<instructions>"),
				"tag presence must agree between send and replay renderers")
			if strings.Contains(sendOut, "<instructions>") {
				assert.Contains(t, replayOut, fmt.Sprintf("<instructions>%s</instructions>\n", v))
			}
		})
	}
}
