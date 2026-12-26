package config

// FilesystemConfig holds the nested filesystem section: the global switch
// and the allowed-directory list for the native filesystem tools.
//
// Env: two explicit bindings expose the underscore names
// TG_BOT_FILESYSTEM_ENABLED and TG_BOT_FILESYSTEM_ALLOWED_DIRECTORIES (a
// comma-separated list). A non-empty environment value overrides the file
// value. Because viper's AllowEmptyEnv stays disabled, an explicitly empty
// environment value is treated as unset and falls back to the file value or
// default. There are no default allowed directories: an empty list denies
// every path.
type FilesystemConfig struct {
	// Enabled turns the native filesystem tools on. Disabled by default:
	// no filesystem tools are registered.
	Enabled bool `yaml:"enabled" mapstructure:"enabled"`

	// AllowedDirectories lists the directories the filesystem tools may
	// access. Entries are raw strings resolved at tool construction; blank
	// or invalid entries are dropped with warnings there. Empty by default,
	// which denies every path. Widening this list widens what the model can
	// read, write, move, and edit.
	AllowedDirectories []string `yaml:"allowed_directories" mapstructure:"allowed_directories"`
}

// DefaultFilesystemConfig returns the default filesystem configuration:
// disabled with no allowed directories.
func DefaultFilesystemConfig() FilesystemConfig {
	return FilesystemConfig{
		Enabled:            false,
		AllowedDirectories: []string{},
	}
}

// GetFilesystemConfig returns the filesystem configuration from the main
// config. Read it at use time, never at package initialization.
func (c *Config) GetFilesystemConfig() *FilesystemConfig {
	return &c.Filesystem
}

// validate is a no-op for both disabled and enabled configurations. Invalid
// allowed-directory entries are dropped with warnings when the filesystem
// tools are constructed, not at configuration load.
func (f *FilesystemConfig) validate() error {
	return nil
}
