package mcpintegration

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// ValidateToolCall performs client-side validation of tool call parameters.
//
// This is a UX enhancement, NOT a security boundary. The actual security
// enforcement happens on the MCP server side. This validation provides
// immediate feedback to users for common mistakes like:
// - Empty tool names
// - Nil parameters
// - Invalid parameter types
//
// # Security Note
//
// This function does NOT provide actual security. The MCP server is
// responsible for all security validation including:
// - Path traversal prevention
// - Command injection prevention
// - Resource access control
// - Input sanitization
//
// Client-side validation only improves user experience by catching
// obvious errors before making network requests.
func ValidateToolCall(toolName string, arguments map[string]any) error {
	// Validate tool name
	if toolName == "" {
		return fmt.Errorf("tool name cannot be empty")
	}

	// Check for suspicious characters in tool name
	// This is a UX check, not a security measure
	if strings.ContainsAny(toolName, "\n\r\t") {
		return fmt.Errorf("tool name contains invalid characters")
	}

	// Validate arguments
	if arguments == nil {
		// Nil arguments might be valid for some tools
		// Let the MCP server decide
		return nil
	}

	// Check for obviously invalid parameter types
	// This is a UX check, not a security measure
	for key, value := range arguments {
		if key == "" {
			return fmt.Errorf("parameter key cannot be empty")
		}

		// Check for suspicious characters in keys
		if strings.ContainsAny(key, "\n\r\t") {
			return fmt.Errorf("parameter key contains invalid characters")
		}

		// Warn about potentially unsafe values
		// This is informational only, not a security check
		if strVal, ok := value.(string); ok {
			if looksLikeCommandInjection(strVal) {
				log.WithString("parameter", key).
					Warn("parameter value looks like it might contain command injection patterns")
			}
		}
	}

	return nil
}

// looksLikeCommandInjection performs heuristic detection of potential
// command injection patterns in string values.
//
// This is purely informational and does NOT provide actual security.
// It only logs warnings to help users identify potential mistakes.
func looksLikeCommandInjection(value string) bool {
	// Check for common shell metacharacters that might indicate command injection
	// This is NOT a security check, just a heuristic for UX improvement
	suspiciousPatterns := []string{
		"; rm ",
		"; cat ",
		"; curl ",
		"| rm ",
		"| cat ",
		"| curl ",
		"&& rm ",
		"&& cat ",
		"&& curl ",
		"`",
		"$(",
		"${",
	}

	lowerValue := strings.ToLower(value)
	for _, pattern := range suspiciousPatterns {
		if strings.Contains(lowerValue, strings.ToLower(pattern)) {
			return true
		}
	}

	return false
}

// SanitizeToolName removes or replaces characters that might cause issues
// in tool names. This is a UX helper for creating safe tool identifiers.
//
// This is NOT a security function - it only ensures tool names are
// valid identifiers for function calling.
func SanitizeToolName(name string) string {
	// Replace spaces and special characters with underscores
	result := strings.Map(func(r rune) rune {
		switch {
		case r >= 'a' && r <= 'z':
			return r
		case r >= 'A' && r <= 'Z':
			return r
		case r >= '0' && r <= '9':
			return r
		case r == '_' || r == '-':
			return r
		default:
			return '_'
		}
	}, name)

	// Ensure name doesn't start with a number
	if len(result) > 0 && result[0] >= '0' && result[0] <= '9' {
		result = "_" + result
	}

	return result
}

// ValidatePath performs client-side validation of file system paths.
//
// This is a UX enhancement, NOT a security boundary. The actual security
// enforcement happens on the MCP server side (rust-mcp-filesystem). This
// validation provides immediate feedback to users for common mistakes like:
// - Paths outside allowed directories
// - Path traversal attempts (../components)
// - Invalid path formats
//
// # Security Note
//
// This function does NOT provide actual security. A malicious user could
// bypass client-side validation entirely by:
// - Modifying the client code
// - Making direct HTTP requests to the MCP server
// - Using a different client implementation
//
// The rust-mcp-filesystem server is responsible for all security validation
// including:
// - Path traversal prevention
// - Symbolic link handling
// - Resource access control
// - File system permissions
//
// Client-side validation only improves user experience by catching
// obvious errors before making network requests.
//
// # Behavior
//
//   - If allowedDirs is empty, no restrictions are applied (returns nil)
//   - Path traversal components (../) are resolved using filepath.Clean()
//   - Relative paths are converted to absolute paths using filepath.Abs()
//   - Symbolic links are NOT dereferenced (followed) - only the path
//     string is validated, not the actual file system state
//   - Windows paths are handled correctly (backslash separators)
//
// The prefix matching uses filepath.Separator to ensure "/etc/passwd"
// does NOT match "/etc/passwords/file.txt" (the trailing separator matters).

// normalizeAbsolutePath normalizes an absolute path to handle platform-specific
// symlink behavior. On macOS, /var is a symlink to /private/var, and paths can
// be represented using either prefix. This function ensures consistent comparison
// by normalizing both paths to use the same prefix.
//
// Importantly, this function does NOT dereference symlinks within the path itself -
// it only handles the macOS /var -> /private/var symlink at the root level to ensure
// path comparisons work correctly.
func normalizeAbsolutePath(path string) string {
	// On macOS, filepath.Abs() and os.Getwd() return paths with /private prefix,
	// but os.MkdirTemp() returns paths with /var prefix. We need to normalize.
	// However, we should NOT use filepath.EvalSymlinks() as it would dereference
	// all symlinks in the path, which breaks the test expectation that symlinks
	// are NOT dereferenced during path validation.

	// Simple approach: if path starts with /var, and the corresponding /private/var
	// path exists, use the /private version. This handles the macOS case without
	// affecting other symlinks.
	if strings.HasPrefix(path, "/var/") {
		privatePath := "/private" + path
		// Check if the private version exists (it always does on macOS)
		if _, err := os.Stat("/private/var"); err == nil {
			return privatePath
		}
	}
	// Handle the exact "/var" case
	if path == "/var" {
		if _, err := os.Stat("/private/var"); err == nil {
			return "/private/var"
		}
	}
	return path
}

func ValidatePath(requestedPath string, allowedDirs []string) error {
	// Empty allowedDirs means no restrictions
	// This is a configuration decision, not a security issue
	if len(allowedDirs) == 0 {
		return nil
	}

	// Clean the path to resolve any path traversal components (../)
	// This is a UX check to prevent user mistakes
	cleanPath := filepath.Clean(requestedPath)

	// Convert to absolute path for proper comparison
	// This ensures relative paths are handled correctly
	absPath, err := filepath.Abs(cleanPath)
	if err != nil {
		return fmt.Errorf("failed to resolve absolute path: %w", err)
	}

	// Check if the absolute path is within any of the allowed directories
	// Use filepath.Separator to ensure proper prefix matching
	// e.g., "/etc/passwd" does NOT match "/etc/passwords/"
	for _, allowedDir := range allowedDirs {
		// Clean the allowed directory path as well
		cleanAllowedDir := filepath.Clean(allowedDir)

		// Convert to absolute path
		absAllowedDir, err := filepath.Abs(cleanAllowedDir)
		if err != nil {
			log.WithError(err).WithString("allowed_dir", allowedDir).
				Warn("failed to resolve absolute path for allowed directory")
			continue
		}

		// Normalize both paths to handle macOS /var -> /private/var symlink
		// We use a helper that resolves only the root-level symlink to maintain
		// consistency without dereferencing user-created symlinks.
		normalizedPath := normalizeAbsolutePath(absPath)
		normalizedAllowed := normalizeAbsolutePath(absAllowedDir)

		// Ensure the allowed directory ends with a separator for proper prefix matching
		// This prevents false positives like "/home/user" matching "/home/user2"
		prefix := normalizedAllowed
		if !strings.HasSuffix(prefix, string(filepath.Separator)) {
			prefix += string(filepath.Separator)
		}

		// Check if the path is exactly the allowed directory or within it
		if normalizedPath == normalizedAllowed || strings.HasPrefix(normalizedPath, prefix) {
			return nil
		}
	}

	// Path is not within any allowed directory
	// Provide a helpful error message
	return fmt.Errorf("path %q is not within allowed directories: %v",
		requestedPath, allowedDirs)
}
