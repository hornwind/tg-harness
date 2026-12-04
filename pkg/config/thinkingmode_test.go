package config

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// thinkingModeYAML builds a config whose single model carries the given
// thinkingMode, quoted so values with spaces survive YAML parsing verbatim.
func thinkingModeYAML(mode string) string {
	return fmt.Sprintf(`
tg_token: "t"
models:
  - name: m1
    thinking_mode: %q
`, mode)
}

// TestValidate_ThinkingMode_AcceptedValues passes each of the 8 enum values
// plus the empty string through the production viper decode path and model
// validation; all must be accepted with the field carrying exactly the
// decoded value (empty stays empty; defaulting happens at registration).
func TestValidate_ThinkingMode_AcceptedValues(t *testing.T) {
	for _, mode := range []string{
		"none", "minimal", "low", "medium", "high", "xhigh", "max", "auto", "",
	} {
		t.Run(mode, func(t *testing.T) {
			c := loadConfigFromYAML(t, thinkingModeYAML(mode))
			require.Len(t, c.Models, 1)
			assert.Equal(t, mode, c.Models[0].ThinkingMode)
			// ChatWiki defaults are set so validate() reaches the models loop
			// instead of failing on unrelated zero-value checks.
			c.ChatWiki = DefaultChatWikiConfig()
			assert.NoError(t, c.validate(), "expected %q to be accepted", mode)
		})
	}
}

// TestValidate_ThinkingMode_InvalidValue_FailsNamingModelAndValues rejects
// several invalid strings (case, hyphens, trailing whitespace, typos) and
// asserts the error names the model, echoes the offending value, and lists
// all 8 permitted values.
func TestValidate_ThinkingMode_InvalidValue_FailsNamingModelAndValues(t *testing.T) {
	for _, mode := range []string{"ultra", "HIGH", "x-high", "none ", "thinking"} {
		t.Run(mode, func(t *testing.T) {
			c := minimalValidConfig()
			c.Models = []ModelConfig{{Name: "m1", ThinkingMode: mode}}
			err := c.validate()
			require.Error(t, err)
			msg := err.Error()
			assert.Contains(t, msg, "m1")
			assert.Contains(t, msg, mode)
			for _, permitted := range []string{"none", "minimal", "low", "medium", "high", "xhigh", "max", "auto"} {
				assert.Contains(t, msg, permitted, "error must list permitted value %q", permitted)
			}
		})
	}
}
