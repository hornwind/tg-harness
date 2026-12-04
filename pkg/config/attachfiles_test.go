package config

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

// TestAttachFilesAllowedDirs_DefaultEmpty verifies that omitting the key
// leaves the field empty; the default is applied at the read site, not here.
func TestAttachFilesAllowedDirs_DefaultEmpty(t *testing.T) {
	yamlContent := `
tg_token: "test-token"
`
	cfg := &Config{}
	err := yaml.Unmarshal([]byte(yamlContent), cfg)
	require.NoError(t, err)

	assert.Empty(t, cfg.AttachFilesAllowedDirs)
}

// TestAttachFilesAllowedDirs_FromYAML verifies that the key populates the
// list with all entries in order.
func TestAttachFilesAllowedDirs_FromYAML(t *testing.T) {
	yamlContent := `
attach_files_allowed_dirs:
  - "./images"
  - "/srv/reports"
`
	cfg := &Config{}
	err := yaml.Unmarshal([]byte(yamlContent), cfg)
	require.NoError(t, err)

	require.Len(t, cfg.AttachFilesAllowedDirs, 2)
	assert.Equal(t, "./images", cfg.AttachFilesAllowedDirs[0])
	assert.Equal(t, "/srv/reports", cfg.AttachFilesAllowedDirs[1])
}
