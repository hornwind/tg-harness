package pipeline

import (
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDiscoverChatIDs(t *testing.T) {
	tests := []struct {
		name  string
		setup func(t *testing.T)
		want  []int64
	}{
		{
			name:  "no archive dir",
			setup: func(t *testing.T) {},
			want:  nil,
		},
		{
			name: "empty archive dir",
			setup: func(t *testing.T) {
				if err := os.MkdirAll("./archive", 0o755); err != nil {
					t.Fatal(err)
				}
			},
			want: nil,
		},
		{
			name: "single valid chat",
			setup: func(t *testing.T) {
				if err := os.MkdirAll("./archive/context_123456789", 0o755); err != nil {
					t.Fatal(err)
				}
			},
			want: []int64{123456789},
		},
		{
			name: "multiple valid chats",
			setup: func(t *testing.T) {
				if err := os.MkdirAll("./archive/context_111", 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.MkdirAll("./archive/context_222", 0o755); err != nil {
					t.Fatal(err)
				}
			},
			want: []int64{111, 222},
		},
		{
			name: "mixed valid and invalid",
			setup: func(t *testing.T) {
				if err := os.MkdirAll("./archive/context_123", 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.MkdirAll("./archive/context_abc", 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.MkdirAll("./archive/other_dir", 0o755); err != nil {
					t.Fatal(err)
				}
			},
			want: []int64{123},
		},
		{
			name: "non-directory entry",
			setup: func(t *testing.T) {
				if err := os.MkdirAll("./archive", 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile("./archive/context_123", []byte("file"), 0o644); err != nil {
					t.Fatal(err)
				}
			},
			want: nil,
		},
		{
			name: "zero chat ID",
			setup: func(t *testing.T) {
				if err := os.MkdirAll("./archive/context_0", 0o755); err != nil {
					t.Fatal(err)
				}
			},
			want: nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			origDir, err := os.Getwd()
			if err != nil {
				t.Fatal(err)
			}
			if err := os.Chdir(dir); err != nil {
				t.Fatal(err)
			}
			defer func() {
				if err := os.Chdir(origDir); err != nil {
					t.Errorf("failed to restore working directory: %v", err)
				}
			}()

			tt.setup(t)

			got := discoverChatIDs()
			if len(got) != len(tt.want) {
				t.Fatalf("discoverChatIDs() = %v (len %d), want %v (len %d)",
					got, len(got), tt.want, len(tt.want))
			}
			for i := range got {
				if got[i] != tt.want[i] {
					t.Errorf("discoverChatIDs()[%d] = %d, want %d", i, got[i], tt.want[i])
				}
			}
		})
	}
}

func TestDiscoverChatIDs_PathIsArchive(t *testing.T) {
	// Verify the function reads from ./archive, not an arbitrary path.
	dir := t.TempDir()
	origDir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chdir(dir); err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := os.Chdir(origDir); err != nil {
			t.Errorf("failed to restore working directory: %v", err)
		}
	}()

	// Create archive with a valid entry.
	if err := os.MkdirAll(filepath.Join(".", "archive", "context_999"), 0o755); err != nil {
		t.Fatal(err)
	}

	got := discoverChatIDs()
	if len(got) != 1 || got[0] != 999 {
		t.Fatalf("discoverChatIDs() = %v, want [999]", got)
	}
}

func TestPostCompileFunc_NilDoesNotPanic(t *testing.T) {
	p := &Pipeline{
		sem:  nil,
		done: make(chan struct{}),
	}
	// PostCompileFunc is nil -- calling nil-check must not panic
	assert.Nil(t, p.PostCompileFunc)
	// The nil-check pattern used in TriggerWikiPipeline
	if p.PostCompileFunc != nil {
		p.PostCompileFunc(123)
	}
}

func TestPostCompileFunc_CalledWithCorrectChatID(t *testing.T) {
	var called atomic.Int64
	p := &Pipeline{
		sem:  nil,
		done: make(chan struct{}),
		PostCompileFunc: func(chatID int64) {
			called.Store(chatID)
		},
	}

	p.PostCompileFunc(42)
	assert.Equal(t, int64(42), called.Load())
}

func TestPostCompileFunc_FieldIsSettable(t *testing.T) {
	var count atomic.Int32
	p := &Pipeline{
		sem:  nil,
		done: make(chan struct{}),
	}

	// Initially nil
	assert.Nil(t, p.PostCompileFunc)

	// Set after construction
	p.PostCompileFunc = func(chatID int64) {
		count.Add(1)
	}

	p.PostCompileFunc(1)
	p.PostCompileFunc(2)
	assert.Equal(t, int32(2), count.Load())
}

// TestTriggerWikiPipeline_PostCompileCallback tests the PostCompileFunc
// callback through the full TriggerWikiPipeline flow.
func TestTriggerWikiPipeline_PostCompileCallback(t *testing.T) {
	t.Run("callback called after successful compile", func(t *testing.T) {
		tmpDir := t.TempDir()
		origDir, err := os.Getwd()
		require.NoError(t, err)
		require.NoError(t, os.Chdir(tmpDir))
		defer func() { _ = os.Chdir(origDir) }()

		wikiDir := filepath.Join(tmpDir, "wiki")
		require.NoError(t, os.MkdirAll(wikiDir, 0o755))

		config.SetConfig(&config.Config{
			ChatWiki: config.ChatWikiConfig{
				Enabled:     true,
				AutoCompile: true,
				WikiDir:     wikiDir,
				Timeout:     "60s",
			},
		})
		defer config.SetConfig(nil)

		var callbackChatID atomic.Int64
		var callbackCalled atomic.Bool
		p := &Pipeline{
			done: make(chan struct{}),
			PostCompileFunc: func(chatID int64) {
				callbackChatID.Store(chatID)
				callbackCalled.Store(true)
			},
		}

		p.TriggerWikiPipeline(998877)

		assert.True(t, callbackCalled.Load(), "PostCompileFunc should be called after successful compile")
		assert.Equal(t, int64(998877), callbackChatID.Load(), "callback should receive correct chatID")
	})

	t.Run("callback not called when compile fails", func(t *testing.T) {
		tmpDir := t.TempDir()
		origDir, err := os.Getwd()
		require.NoError(t, err)
		require.NoError(t, os.Chdir(tmpDir))
		defer func() { _ = os.Chdir(origDir) }()

		// Use an impossible path as wiki dir -- ensureWikiDir will fail
		// because it cannot create subdirs under /proc.
		config.SetConfig(&config.Config{
			ChatWiki: config.ChatWikiConfig{
				Enabled:     true,
				AutoCompile: true,
				WikiDir:     "/proc/nonexistent/impossible/wiki",
				Timeout:     "60s",
			},
		})
		defer config.SetConfig(nil)

		var callbackCalled atomic.Bool
		p := &Pipeline{
			done: make(chan struct{}),
			PostCompileFunc: func(chatID int64) {
				callbackCalled.Store(true)
			},
		}

		p.TriggerWikiPipeline(554433)

		assert.False(t, callbackCalled.Load(), "PostCompileFunc should NOT be called when compile fails")
	})

	t.Run("nil callback does not panic", func(t *testing.T) {
		tmpDir := t.TempDir()
		origDir, err := os.Getwd()
		require.NoError(t, err)
		require.NoError(t, os.Chdir(tmpDir))
		defer func() { _ = os.Chdir(origDir) }()

		wikiDir := filepath.Join(tmpDir, "wiki")
		require.NoError(t, os.MkdirAll(wikiDir, 0o755))

		config.SetConfig(&config.Config{
			ChatWiki: config.ChatWikiConfig{
				Enabled:     true,
				AutoCompile: true,
				WikiDir:     wikiDir,
				Timeout:     "60s",
			},
		})
		defer config.SetConfig(nil)

		p := &Pipeline{
			done:            make(chan struct{}),
			PostCompileFunc: nil, // explicitly nil
		}

		// Must not panic
		assert.NotPanics(t, func() {
			p.TriggerWikiPipeline(112233)
		})
	})
}

// TestTriggerWikiPipeline_AutoCompileDisabledSkips verifies that with the
// wiki enabled but auto-compile off, a trigger performs no work at all:
// no compilation, no PostCompileFunc call, and no cooldown entry recorded.
func TestTriggerWikiPipeline_AutoCompileDisabledSkips(t *testing.T) {
	tmpDir := t.TempDir()
	origDir, err := os.Getwd()
	require.NoError(t, err)
	require.NoError(t, os.Chdir(tmpDir))
	defer func() { _ = os.Chdir(origDir) }()

	wikiDir := filepath.Join(tmpDir, "wiki")
	require.NoError(t, os.MkdirAll(wikiDir, 0o755))

	config.SetConfig(&config.Config{
		ChatWiki: config.ChatWikiConfig{
			Enabled:     true,
			AutoCompile: false,
			WikiDir:     wikiDir,
			Timeout:     "60s",
		},
	})
	defer config.SetConfig(nil)

	var callbackCalled atomic.Bool
	p := &Pipeline{
		done: make(chan struct{}),
		PostCompileFunc: func(chatID int64) {
			callbackCalled.Store(true)
		},
	}

	p.TriggerWikiPipeline(445566)

	assert.False(t, callbackCalled.Load(), "PostCompileFunc should NOT be called when AutoCompile is false")
	_, recorded := p.lastRun.Load(int64(445566))
	assert.False(t, recorded, "cooldown must not be recorded when AutoCompile is false")
}

// resetPipelineSingleton resets the package-level singleton so tests
// don't interfere with each other. Not used currently but available
// if singleton tests are added later.
func resetPipelineSingleton() {
	once = sync.Once{}
	instance = nil
}
