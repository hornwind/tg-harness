// Package filesystem provides the confined filesystem service foundation
// shared by filesystem tools: allowed-root ownership, path resolution and
// error translation, metadata-only traversal with cycle detection, formatting,
// platform metadata timestamps, and regular-file content handles.
package filesystem

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/tools/pathscope"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Tool mirrors internal/ai/tools.LangChainTool locally to avoid an import
// cycle (the parent tools package imports this package for registration).
type Tool interface {
	Name() string
	Description() string
	Call(ctx context.Context, input string) (string, error)
	GetOpenAISchema() llms.Tool
	ValidateParameters(params map[string]any) error
	HasRequestScopedState() bool
}

// Shared metric result value for successful calls; errors use metrics.ToolResultError.
const resultSuccess metrics.ToolResult = "success"

// Service owns the immutable allowed-root set and its long-lived confined
// handles. It is safe for concurrent use and has no Close for the process
// lifetime.
type Service struct {
	roots pathscope.RootSet
}

// NewService builds the shared service from raw configured entries:
// blank/whitespace-only entries are rejected with a warning before path
// processing, a leading "~" component is expanded, and validation,
// canonicalization, deduplication, and root-handle opening are delegated to
// pathscope.BuildRoots. Each dropped entry logs its original text and reason,
// followed by one summary count when anything was dropped. When at least one
// root is accepted, one structured Info log records the canonical accepted
// root paths in order and their count; an empty accepted set logs nothing.
func NewService(allowedDirectories []string) *Service {
	log := logging.GetLogger()
	expanded := make([]string, 0, len(allowedDirectories))
	originals := make(map[string][]string, len(allowedDirectories))
	dropped := 0

	for _, entry := range allowedDirectories {
		if strings.TrimSpace(entry) == "" {
			log.WithString("entry", entry).
				WithString("reason", "entry is blank or whitespace-only").
				Warn("filesystem allowed directory entry dropped")
			dropped++
			continue
		}
		expandedPath := expandTilde(entry)
		expanded = append(expanded, expandedPath)
		originals[expandedPath] = append(originals[expandedPath], entry)
	}

	roots, invalid := pathscope.BuildRoots(expanded)
	for _, bad := range invalid {
		entry := bad.Entry
		if queue := originals[bad.Entry]; len(queue) > 0 {
			entry = queue[0]
			originals[bad.Entry] = queue[1:]
		}
		log.WithString("entry", entry).
			WithString("reason", bad.Reason).
			Warn("filesystem allowed directory entry dropped")
		dropped++
	}
	if dropped > 0 {
		log.WithInt("count", dropped).Warn("filesystem allowed directory entries dropped")
	}
	if accepted := roots.DisplayPaths(); len(accepted) > 0 {
		log.WithInt("count", len(accepted)).
			WithAny("paths", accepted).
			Info("filesystem allowed directories accepted")
	}

	return &Service{roots: roots}
}

// AllowedDirectories returns canonical display paths in configuration order.
func (s *Service) AllowedDirectories() []string {
	return s.roots.DisplayPaths()
}

// ResolvePath expands a leading "~" component on rawPath, then maps it through
// pathscope. parameter names the tool argument ("path", "root_path", "source",
// etc.) for actionable error wording. Diagnostics report the original rawPath,
// never the expanded home-directory path.
func (s *Service) ResolvePath(rawPath, parameter string) (pathscope.Resolved, error) {
	if parameter == "" {
		parameter = "path"
	}
	resolved, err := s.roots.ResolveExpanded(rawPath, expandTilde(rawPath))
	if err != nil {
		return pathscope.Resolved{}, fmt.Errorf(
			"cannot resolve %s %q: %w; Allowed directories: %s",
			parameter, rawPath, err, s.allowedDirsLabel(),
		)
	}
	return resolved, nil
}

// StatResolved stats resolved through its confined root handle, following
// in-root symlinks and never opening file content.
func (s *Service) StatResolved(resolved pathscope.Resolved) (fs.FileInfo, error) {
	info, err := resolved.Root.Handle.Stat(resolved.Relative)
	if err != nil {
		return nil, fmt.Errorf(
			"cannot inspect %q through its confined root: %w; check that the path exists and is accessible inside the allowed directories, then retry",
			resolved.DisplayPath, err,
		)
	}
	return info, nil
}

// PathError translates a confined-operation failure into an actionable
// model-facing error naming operation, parameter, rejected path, and recovery
// guidance; escape/access denials list the allowed directories.
func (s *Service) PathError(operation, parameter, rawPath string, err error) error {
	if err == nil {
		return nil
	}
	if isConfinementEscape(err) {
		return fmt.Errorf(
			"%s failed for %s %q: access denied: the path escapes the confined allowed directory or is not reachable through its root; use a path inside one of the allowed directories. Allowed directories: %s",
			operation, parameter, rawPath, s.allowedDirsLabel(),
		)
	}
	return fmt.Errorf(
		"%s failed for %s %q: %w; check that the path exists and is accessible inside the allowed directories, then retry. Allowed directories: %s",
		operation, parameter, rawPath, err, s.allowedDirsLabel(),
	)
}

func (s *Service) allowedDirsLabel() string {
	paths := s.roots.DisplayPaths()
	if len(paths) == 0 {
		return "(none configured)"
	}
	return strings.Join(paths, ", ")
}

func isConfinementEscape(err error) bool {
	if err == nil {
		return false
	}
	switch e := err.(type) {
	case *os.PathError:
		return isConfinementEscape(e.Err)
	case *os.LinkError:
		return isConfinementEscape(e.Err)
	case *os.SyscallError:
		return isConfinementEscape(e.Err)
	}
	if joined, ok := err.(interface{ Unwrap() []error }); ok {
		for _, inner := range joined.Unwrap() {
			if isConfinementEscape(inner) {
				return true
			}
		}
		return false
	}
	if inner := errors.Unwrap(err); inner != nil {
		return isConfinementEscape(inner)
	}
	return err.Error() == "path escapes from parent"
}

// expandTilde expands only a leading path component of exactly "~" ("~" and
// "~/" or "~<separator>"); "~x" remains a relative literal.
func expandTilde(path string) string {
	if path != "~" {
		if len(path) < 2 || path[0] != '~' || (path[1] != '/' && path[1] != byte(os.PathSeparator)) {
			return path
		}
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return path
	}
	if path == "~" {
		return home
	}
	cutset := fmt.Sprintf("/%c", os.PathSeparator)
	remainder := strings.TrimLeft(path[1:], cutset)
	if remainder == "" {
		return home
	}
	return joinRootPath(home, remainder)
}

// joinRootPath joins while preserving remainder components verbatim so ".."
// and symlink-aware resolution stay intact.
func joinRootPath(base, remainder string) string {
	if strings.HasSuffix(base, string(os.PathSeparator)) {
		return fmt.Sprintf("%s%s", base, remainder)
	}
	return fmt.Sprintf("%s%c%s", base, os.PathSeparator, remainder)
}

// Entry is one directory entry with lossy display name and raw operation name.
type Entry struct {
	Name        string // lossy UTF-8 display name
	RawName     string // raw entry name used for filesystem operations
	RelPath     string // path relative to the matched allowed root (OS form)
	DisplayPath string // canonical absolute display path assembled from root display + RelPath
	IsDir       bool
	Size        int64
	Children    []Entry // populated only by tree construction; nil for files
}

// TreeEntry is one node of a rendered directory tree.
type TreeEntry struct {
	Name     string
	IsDir    bool
	Children []TreeEntry // non-nil empty slice for directories at/beyond depth limit; nil for files
}
