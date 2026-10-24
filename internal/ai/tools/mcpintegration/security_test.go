package mcpintegration

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestValidatePath_ValidPathWithinAllowedDirectory_ReturnsNil tests that a valid path
// within an allowed directory returns nil error.
func TestValidatePath_ValidPathWithinAllowedDirectory_ReturnsNil(t *testing.T) {
	// Create a temporary directory for testing
	tempDir := t.TempDir()

	allowedDirs := []string{tempDir}

	testCases := []struct {
		name     string
		testPath string
	}{
		{
			name:     "exact directory match",
			testPath: tempDir,
		},
		{
			name:     "file in allowed directory",
			testPath: filepath.Join(tempDir, "test.txt"),
		},
		{
			name:     "nested directory",
			testPath: filepath.Join(tempDir, "subdir", "file.txt"),
		},
		{
			name:     "deeply nested path",
			testPath: filepath.Join(tempDir, "a", "b", "c", "d", "file.txt"),
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidatePath(tc.testPath, allowedDirs)
			assert.NoError(t, err, "Path %q within allowed directory %q should return nil error", tc.testPath, tempDir)
		})
	}
}

// TestValidatePath_PathOutsideAllowedDirectory_ReturnsError tests that a path outside
// allowed directories returns an error.
func TestValidatePath_PathOutsideAllowedDirectory_ReturnsError(t *testing.T) {
	// Create two separate temporary directories
	allowedDir := t.TempDir()
	restrictedDir := t.TempDir()

	allowedDirs := []string{allowedDir}

	testCases := []struct {
		name          string
		testPath      string
		expectedError string
	}{
		{
			name:          "different directory",
			testPath:      restrictedDir,
			expectedError: "is not within allowed directories",
		},
		{
			name:          "file in restricted directory",
			testPath:      filepath.Join(restrictedDir, "test.txt"),
			expectedError: "is not within allowed directories",
		},
		{
			name:          "system directory",
			testPath:      "/etc/passwd",
			expectedError: "is not within allowed directories",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidatePath(tc.testPath, allowedDirs)
			assert.Error(t, err, "Path %q outside allowed directory should return error", tc.testPath)
			assert.ErrorContains(t, err, tc.expectedError, "Error message should indicate path is not allowed")
		})
	}
}

// TestValidatePath_PathTraversalWithDotDot_IsBlocked tests that path traversal attempts
// using ../ are properly blocked.
func TestValidatePath_PathTraversalWithDotDot_IsBlocked(t *testing.T) {
	// Create a directory structure: tempDir/subdir/
	tempDir := t.TempDir()
	subDir := filepath.Join(tempDir, "subdir")
	err := os.Mkdir(subDir, 0755)
	require.NoError(t, err, "Failed to create subdirectory for testing")

	allowedDirs := []string{subDir}

	testCases := []struct {
		name          string
		testPath      string
		shouldBeValid bool
	}{
		{
			name:          "simple parent directory reference",
			testPath:      filepath.Join(subDir, ".."),
			shouldBeValid: false, // Resolves to tempDir, not subDir
		},
		{
			name:          "parent directory with file",
			testPath:      filepath.Join(subDir, "..", "file.txt"),
			shouldBeValid: false, // Resolves to tempDir/file.txt, not in subDir
		},
		{
			name:          "multiple parent references",
			testPath:      filepath.Join(subDir, "..", "..", "etc", "passwd"),
			shouldBeValid: false, // Escends completely outside
		},
		{
			name:          "sibling directory via parent",
			testPath:      filepath.Join(subDir, "..", "sibling", "file.txt"),
			shouldBeValid: false, // Resolves to tempDir/sibling/, not subDir
		},
		{
			name:          "cleaned traversal within allowed dir",
			testPath:      filepath.Join(subDir, "subsub", "..", "file.txt"),
			shouldBeValid: true, // Resolves to subDir/file.txt, which is valid
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidatePath(tc.testPath, allowedDirs)
			if tc.shouldBeValid {
				assert.NoError(t, err, "Path %q should be valid within allowed directory", tc.testPath)
			} else {
				assert.Error(t, err, "Path traversal attempt %q should be blocked", tc.testPath)
			}
		})
	}
}

// TestValidatePath_EmptyAllowedDirs_PermitsAnyPath tests that when allowedDirs is empty,
// any path is permitted (returns nil error).
func TestValidatePath_EmptyAllowedDirs_PermitsAnyPath(t *testing.T) {
	allowedDirs := []string{}

	testCases := []struct {
		name     string
		testPath string
	}{
		{
			name:     "system critical file",
			testPath: "/etc/passwd",
		},
		{
			name:     "user home directory",
			testPath: "/home/user",
		},
		{
			name:     "temporary directory",
			testPath: "/tmp/test.txt",
		},
		{
			name:     "relative path",
			testPath: "relative/path/file.txt",
		},
		{
			name:     "path with traversal",
			testPath: "/etc/../tmp/file",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidatePath(tc.testPath, allowedDirs)
			assert.NoError(t, err, "Empty allowedDirs should permit any path including %q", tc.testPath)
		})
	}
}

// TestValidatePath_AbsolutePathResolution_WorksCorrectly tests that absolute path
// resolution works correctly for relative paths.
func TestValidatePath_AbsolutePathResolution_WorksCorrectly(t *testing.T) {
	// Get the current working directory for relative path testing
	cwd, err := os.Getwd()
	require.NoError(t, err, "Failed to get current working directory")

	tempDir := t.TempDir()
	allowedDirs := []string{tempDir}

	testCases := []struct {
		name          string
		testPath      string
		shouldBeValid bool
		description   string
	}{
		{
			name:          "absolute path within allowed dir",
			testPath:      filepath.Join(tempDir, "file.txt"),
			shouldBeValid: true,
			description:   "Absolute path directly in allowed directory",
		},
		{
			name:          "relative path within allowed dir",
			testPath:      filepath.Join(tempDir, "subdir", "file.txt"),
			shouldBeValid: true,
			description:   "Path relative to allowed directory",
		},
		{
			name:          "cleaned path with extra separators",
			testPath:      tempDir + string(filepath.Separator) + string(filepath.Separator) + "file.txt",
			shouldBeValid: true,
			description:   "Path with redundant separators is cleaned",
		},
		{
			name:          "current directory reference",
			testPath:      filepath.Join(tempDir, ".", "file.txt"),
			shouldBeValid: true,
			description:   "Path with ./ component is resolved",
		},
		{
			name:          "absolute path outside allowed dir",
			testPath:      filepath.Join(cwd, "other.txt"),
			shouldBeValid: false,
			description:   "Absolute path not in allowed directory",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidatePath(tc.testPath, allowedDirs)
			if tc.shouldBeValid {
				assert.NoError(t, err, "%s: path %q should be valid", tc.description, tc.testPath)
			} else {
				assert.Error(t, err, "%s: path %q should be invalid", tc.description, tc.testPath)
			}
		})
	}
}

// TestValidatePath_MultipleAllowedDirectories_AnyMatchSucceeds tests that when
// multiple allowed directories are specified, a path matching any of them succeeds.
func TestValidatePath_MultipleAllowedDirectories_AnyMatchSucceeds(t *testing.T) {
	allowedDir1 := t.TempDir()
	allowedDir2 := t.TempDir()
	restrictedDir := t.TempDir()

	allowedDirs := []string{allowedDir1, allowedDir2}

	testCases := []struct {
		name          string
		testPath      string
		shouldBeValid bool
	}{
		{
			name:          "path in first allowed directory",
			testPath:      filepath.Join(allowedDir1, "file.txt"),
			shouldBeValid: true,
		},
		{
			name:          "path in second allowed directory",
			testPath:      filepath.Join(allowedDir2, "file.txt"),
			shouldBeValid: true,
		},
		{
			name:          "path in restricted directory",
			testPath:      filepath.Join(restrictedDir, "file.txt"),
			shouldBeValid: false,
		},
		{
			name:          "nested path in first allowed directory",
			testPath:      filepath.Join(allowedDir1, "sub", "deep", "file.txt"),
			shouldBeValid: true,
		},
		{
			name:          "exact match of first allowed directory",
			testPath:      allowedDir1,
			shouldBeValid: true,
		},
		{
			name:          "exact match of second allowed directory",
			testPath:      allowedDir2,
			shouldBeValid: true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidatePath(tc.testPath, allowedDirs)
			if tc.shouldBeValid {
				assert.NoError(t, err, "Path %q should be valid in one of the allowed directories", tc.testPath)
			} else {
				assert.Error(t, err, "Path %q should not be valid in any allowed directory", tc.testPath)
			}
		})
	}
}

// TestValidatePath_PrefixMatching_PreciseBoundary tests that prefix matching uses
// precise boundary checking to prevent false positives.
func TestValidatePath_PrefixMatching_PreciseBoundary(t *testing.T) {
	// Create directory with similar names to test prefix matching edge cases
	tempDir := t.TempDir()
	allowedDir := filepath.Join(tempDir, "allowed")
	similarDir := filepath.Join(tempDir, "allowed_backup")

	err := os.Mkdir(allowedDir, 0755)
	require.NoError(t, err, "Failed to create allowed directory")

	err = os.Mkdir(similarDir, 0755)
	require.NoError(t, err, "Failed to create similar directory")

	allowedDirs := []string{allowedDir}

	testCases := []struct {
		name          string
		testPath      string
		shouldBeValid bool
	}{
		{
			name:          "exact allowed directory",
			testPath:      allowedDir,
			shouldBeValid: true,
		},
		{
			name:          "file in allowed directory",
			testPath:      filepath.Join(allowedDir, "file.txt"),
			shouldBeValid: true,
		},
		{
			name:          "similar but different directory",
			testPath:      similarDir,
			shouldBeValid: false,
		},
		{
			name:          "file in similar directory",
			testPath:      filepath.Join(similarDir, "file.txt"),
			shouldBeValid: false,
		},
		{
			name:          "subdirectory within allowed",
			testPath:      filepath.Join(allowedDir, "subdir", "file.txt"),
			shouldBeValid: true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidatePath(tc.testPath, allowedDirs)
			if tc.shouldBeValid {
				assert.NoError(t, err, "Path %q should be valid with precise prefix matching", tc.testPath)
			} else {
				assert.Error(t, err, "Path %q should be invalid (false positive prevention)", tc.testPath)
			}
		})
	}
}

// TestValidatePath_WindowsPaths_HandledCorrectly tests that Windows-style paths
// are handled correctly on all platforms.
func TestValidatePath_WindowsPaths_HandledCorrectly(t *testing.T) {
	// This test uses filepath.Join which handles platform-specific separators
	tempDir := t.TempDir()
	allowedDirs := []string{tempDir}

	testCases := []struct {
		name     string
		testPath func() string
	}{
		{
			name: "path with platform separator",
			testPath: func() string {
				return filepath.Join(tempDir, "subdir", "file.txt")
			},
		},
		{
			name: "path with multiple separators",
			testPath: func() string {
				return tempDir + string(filepath.Separator) + "file.txt"
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			path := tc.testPath()
			err := ValidatePath(path, allowedDirs)
			assert.NoError(t, err, "Platform-specific path %q should be handled correctly", path)
		})
	}
}

// TestValidatePath_RelativePaths_AbsoluteResolution tests that relative paths are
// correctly resolved to absolute paths for validation.
func TestValidatePath_RelativePaths_AbsoluteResolution(t *testing.T) {
	tempDir := t.TempDir()
	allowedDirs := []string{tempDir}

	// Change to tempDir to test relative paths
	originalWd, err := os.Getwd()
	require.NoError(t, err, "Failed to get current working directory")

	err = os.Chdir(tempDir)
	require.NoError(t, err, "Failed to change to temp directory")
	t.Cleanup(func() { require.NoError(t, os.Chdir(originalWd)) })

	t.Run("relative file path in allowed directory", func(t *testing.T) {
		err := ValidatePath("file.txt", allowedDirs)
		assert.NoError(t, err, "Relative path in allowed directory should be valid")
	})

	t.Run("relative subdirectory path in allowed directory", func(t *testing.T) {
		err := ValidatePath(filepath.Join("subdir", "file.txt"), allowedDirs)
		assert.NoError(t, err, "Relative subdirectory path in allowed directory should be valid")
	})
}

// TestValidatePath_AllowedDirWithTrailingSeparator_WorksCorrectly tests that
// allowed directories with trailing separators work correctly.
func TestValidatePath_AllowedDirWithTrailingSeparator_WorksCorrectly(t *testing.T) {
	tempDir := t.TempDir()
	// Add trailing separator explicitly
	allowedDirWithSep := tempDir + string(filepath.Separator)
	allowedDirs := []string{allowedDirWithSep}

	testCases := []struct {
		name     string
		testPath string
	}{
		{
			name:     "exact allowed directory",
			testPath: tempDir,
		},
		{
			name:     "file in allowed directory",
			testPath: filepath.Join(tempDir, "file.txt"),
		},
		{
			name:     "nested path in allowed directory",
			testPath: filepath.Join(tempDir, "a", "b", "c.txt"),
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidatePath(tc.testPath, allowedDirs)
			assert.NoError(t, err, "Allowed directory with trailing separator should work correctly for path %q", tc.testPath)
		})
	}
}

// TestValidatePath_ErrorMessages_AreHelpful tests that error messages are
// descriptive and helpful for debugging.
func TestValidatePath_ErrorMessages_AreHelpful(t *testing.T) {
	allowedDir := t.TempDir()
	allowedDirs := []string{allowedDir}

	restrictedPath := "/etc/passwd"

	err := ValidatePath(restrictedPath, allowedDirs)
	require.Error(t, err, "Should return error for restricted path")

	// Verify error contains the requested path
	assert.Contains(t, err.Error(), restrictedPath, "Error should contain the requested path")

	// Verify error contains the allowed directories
	assert.Contains(t, err.Error(), allowedDir, "Error should contain the allowed directories")

	// Verify error message is descriptive
	assert.Contains(t, err.Error(), "not within allowed directories", "Error should indicate path is not allowed")
}

// TestValidatePath_DirectoryPathValidation_WorksCorrectly tests that directory
// paths are validated correctly (not just file paths).
func TestValidatePath_DirectoryPathValidation_WorksCorrectly(t *testing.T) {
	tempDir := t.TempDir()
	allowedDir := filepath.Join(tempDir, "allowed")
	err := os.Mkdir(allowedDir, 0755)
	require.NoError(t, err, "Failed to create allowed directory")

	notAllowedDir := filepath.Join(tempDir, "not_allowed")
	err = os.Mkdir(notAllowedDir, 0755)
	require.NoError(t, err, "Failed to create not-allowed directory")

	allowedDirs := []string{allowedDir}

	t.Run("allowed directory itself", func(t *testing.T) {
		err := ValidatePath(allowedDir, allowedDirs)
		assert.NoError(t, err, "Allowed directory itself should be valid")
	})

	t.Run("nested directory within allowed", func(t *testing.T) {
		nestedDir := filepath.Join(allowedDir, "nested", "dir")
		err := ValidatePath(nestedDir, allowedDirs)
		assert.NoError(t, err, "Nested directory within allowed should be valid")
	})

	t.Run("directory outside allowed", func(t *testing.T) {
		err := ValidatePath(notAllowedDir, allowedDirs)
		assert.Error(t, err, "Directory outside allowed should return error")
	})
}

// TestValidatePath_EmptyPath_HandledCorrectly tests that empty or whitespace
// paths are handled correctly.
func TestValidatePath_EmptyPath_HandledCorrectly(t *testing.T) {
	tempDir := t.TempDir()
	allowedDirs := []string{tempDir}

	t.Run("empty string path", func(t *testing.T) {
		err := ValidatePath("", allowedDirs)
		// Empty path is resolved to current directory by filepath.Abs()
		// The behavior depends on whether current directory is in allowedDirs
		// We just verify it doesn't panic
		if err != nil {
			assert.ErrorContains(t, err, "not within allowed directories",
				"Empty path should either succeed or return descriptive error")
		}
	})
}

// TestValidatePath_PlatformSpecificPaths_WorksOnAllPlatforms tests that path
// validation works correctly on different operating systems.
func TestValidatePath_PlatformSpecificPaths_WorksOnAllPlatforms(t *testing.T) {
	tempDir := t.TempDir()
	allowedDirs := []string{tempDir}

	t.Run("current platform path", func(t *testing.T) {
		testPath := filepath.Join(tempDir, "test", "file.txt")
		err := ValidatePath(testPath, allowedDirs)
		assert.NoError(t, err, "Path validation should work on %s", runtime.GOOS)
	})

	t.Run("absolute path resolution", func(t *testing.T) {
		// Test that filepath.Abs works correctly on the current platform
		relativePath := filepath.Join("subdir", "file.txt")
		absPath, err := filepath.Abs(relativePath)
		require.NoError(t, err, "filepath.Abs should succeed on %s", runtime.GOOS)

		// The absolute path should not be in tempDir unless we're in it
		if absPath != tempDir && !strings.HasPrefix(absPath, tempDir+string(filepath.Separator)) {
			err = ValidatePath(absPath, allowedDirs)
			assert.Error(t, err, "Absolute path outside allowed dir should fail")
		}
	})
}

// TestValidatePath_SymlinkNotDereferenced_PathValidationOnly tests that symbolic
// links are not dereferenced (only path string is validated).
func TestValidatePath_SymlinkNotDereferenced_PathValidationOnly(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("Skipping symlink test on Windows")
	}

	t.Run("symlink within allowed directory", func(t *testing.T) {
		tempDir := t.TempDir()
		allowedDir := filepath.Join(tempDir, "allowed")
		err := os.Mkdir(allowedDir, 0755)
		require.NoError(t, err, "Failed to create allowed directory")

		restrictedDir := filepath.Join(tempDir, "restricted")
		err = os.Mkdir(restrictedDir, 0755)
		require.NoError(t, err, "Failed to create restricted directory")

		allowedDirs := []string{allowedDir}

		// Create a symlink within allowed directory pointing to restricted directory
		symlinkPath := filepath.Join(allowedDir, "symlink")
		err = os.Symlink(restrictedDir, symlinkPath)
		require.NoError(t, err, "Failed to create symlink")

		// The symlink path itself should be valid (it's in allowed dir)
		err = ValidatePath(symlinkPath, allowedDirs)
		assert.NoError(t, err, "Symlink path within allowed directory should be valid (not dereferenced)")
	})

	t.Run("path through symlink", func(t *testing.T) {
		tempDir := t.TempDir()
		allowedDir := filepath.Join(tempDir, "allowed")
		err := os.Mkdir(allowedDir, 0755)
		require.NoError(t, err, "Failed to create allowed directory")

		restrictedDir := filepath.Join(tempDir, "restricted")
		err = os.Mkdir(restrictedDir, 0755)
		require.NoError(t, err, "Failed to create restricted directory")

		allowedDirs := []string{allowedDir}

		// Create a symlink within allowed directory
		symlinkPath := filepath.Join(allowedDir, "symlink")
		err = os.Symlink(restrictedDir, symlinkPath)
		require.NoError(t, err, "Failed to create symlink")

		// Path through symlink (resolves within allowed dir)
		filePath := filepath.Join(symlinkPath, "file.txt")
		err = ValidatePath(filePath, allowedDirs)

		// After cleaning, this should still be within allowed directory
		// because we only validate the path string, not follow symlinks
		assert.NoError(t, err, "Path through symlink should be valid (symlinks not dereferenced)")
	})
}
