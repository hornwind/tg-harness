package pipeline

import (
	"os"
	"path/filepath"
	"testing"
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
			defer os.Chdir(origDir)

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
	defer os.Chdir(origDir)

	// Create archive with a valid entry.
	if err := os.MkdirAll(filepath.Join(".", "archive", "context_999"), 0o755); err != nil {
		t.Fatal(err)
	}

	got := discoverChatIDs()
	if len(got) != 1 || got[0] != 999 {
		t.Fatalf("discoverChatIDs() = %v, want [999]", got)
	}
}
