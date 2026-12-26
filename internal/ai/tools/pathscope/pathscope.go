// Package pathscope provides allowed-directory confinement primitives shared
// by filesystem tools: canonical root construction with confined os.Root
// handles, component-wise containment, and component-preserving path
// resolution.
package pathscope

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
)

// Root is one accepted allowed directory: canonical absolute display path
// and an open confined directory handle.
type Root struct {
	DisplayPath string // canonical absolute path, trailing separators trimmed except filesystem root
	Handle      *os.Root
}

// RootSet is an ordered immutable set of accepted roots.
type RootSet struct {
	roots []Root
}

// Resolved identifies a path confined to a matched root.
type Resolved struct {
	Root        Root   // matched root entry (DisplayPath + Handle)
	Relative    string // root-relative path; "." when the root itself is matched
	DisplayPath string // canonical absolute display path for outputs and errors
}

// InvalidEntry records one configured entry that was dropped.
type InvalidEntry struct {
	Entry  string // original entry text as supplied
	Reason string // plain-language reason suitable for structured warnings
}

// validatedRoot is one configured entry that passed canonical validation and
// directory inspection, before any confined handle is opened.
type validatedRoot struct {
	entry       string
	displayPath string
	info        os.FileInfo
}

var errRootChanged = errors.New("directory changed while opening the confined root")

// BuildRoots validates, canonicalizes, deduplicates, and opens confined
// handles for entries. Entries must already have caller-owned policies
// (blank rejection, tilde expansion) applied. Path components are preserved
// until symlink resolution so "link/.." follows the symlink target.
func BuildRoots(entries []string) (RootSet, []InvalidEntry) {
	valid, invalid := validateRootEntries(entries, absoluteRootPath)
	roots := make([]Root, 0, len(valid))
	for _, candidate := range valid {
		handle, err := openConfinedRoot(candidate.displayPath, candidate.info)
		if err != nil {
			invalid = append(invalid, InvalidEntry{
				Entry:  candidate.entry,
				Reason: fmt.Sprintf("cannot be opened as a confined directory root (%v)", err),
			})
			continue
		}
		roots = append(roots, Root{DisplayPath: candidate.displayPath, Handle: handle})
	}
	return RootSet{roots: roots}, invalid
}

// CanonicalRootPaths validates, canonicalizes, deduplicates, and returns
// configured entries without opening confined handles. It shares validation
// and reason wording with BuildRoots for callers that only need the canonical
// paths, but preprocesses entries with filepath.Abs so relative entries join
// the working directory and parent components collapse lexically before
// symlink evaluation, matching the legacy attach_files allowlist semantics.
func CanonicalRootPaths(entries []string) ([]string, []InvalidEntry) {
	valid, invalid := validateRootEntries(entries, filepath.Abs)
	paths := make([]string, len(valid))
	for i, candidate := range valid {
		paths[i] = candidate.displayPath
	}
	return paths, invalid
}

func validateRootEntries(entries []string, absolutize func(string) (string, error)) ([]validatedRoot, []InvalidEntry) {
	valid := make([]validatedRoot, 0, len(entries))
	var invalid []InvalidEntry
	seen := make(map[string]struct{}, len(entries))
	for _, entry := range entries {
		candidate, reason := validateRootEntry(entry, absolutize)
		if reason != "" {
			invalid = append(invalid, InvalidEntry{Entry: entry, Reason: reason})
			continue
		}
		if _, duplicate := seen[candidate.displayPath]; duplicate {
			continue
		}
		seen[candidate.displayPath] = struct{}{}
		valid = append(valid, candidate)
	}
	return valid, invalid
}

func validateRootEntry(entry string, absolutize func(string) (string, error)) (validatedRoot, string) {
	abs, err := absolutize(entry)
	if err != nil {
		return validatedRoot{}, fmt.Sprintf("cannot be resolved to an absolute path (%v)", err)
	}
	eval, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return validatedRoot{}, "does not exist or is inaccessible"
	}
	info, err := os.Stat(eval)
	if err != nil {
		return validatedRoot{}, fmt.Sprintf("cannot be inspected (%v)", err)
	}
	if !info.IsDir() {
		return validatedRoot{}, "is not a directory"
	}
	return validatedRoot{
		entry:       entry,
		displayPath: trimTrailingSeparators(eval),
		info:        info,
	}, ""
}

func absoluteRootPath(entry string) (string, error) {
	if filepath.IsAbs(entry) {
		return entry, nil
	}
	wd, err := os.Getwd()
	if err != nil {
		return "", err
	}
	return joinRawPath(wd, entry), nil
}

func openConfinedRoot(displayPath string, expected os.FileInfo) (*os.Root, error) {
	handle, err := os.OpenRoot(displayPath)
	if err != nil {
		return nil, err
	}
	openedInfo, err := handle.Stat(".")
	if err != nil {
		_ = handle.Close()
		return nil, fmt.Errorf("cannot inspect the opened confined root (%v)", err)
	}
	if !os.SameFile(expected, openedInfo) {
		_ = handle.Close()
		return nil, errRootChanged
	}
	return handle, nil
}

func trimTrailingSeparators(path string) string {
	sep := string(os.PathSeparator)
	trimmed := strings.TrimRight(path, sep)
	if trimmed == "" {
		return sep
	}
	if volume := filepath.VolumeName(path); volume != "" && trimmed == volume {
		return fmt.Sprintf("%s%s", volume, sep)
	}
	return trimmed
}

// Roots returns the accepted roots in configuration order.
func (s RootSet) Roots() []Root {
	return slices.Clone(s.roots)
}

// DisplayPaths returns the canonical display paths of accepted roots in
// configuration order.
func (s RootSet) DisplayPaths() []string {
	paths := make([]string, len(s.roots))
	for i, root := range s.roots {
		paths[i] = root.DisplayPath
	}
	return paths
}

// Resolve maps rawPath to a matched root, root-relative path, and canonical
// display path. Raw components are preserved until after symlink-aware
// canonicalization; a nonexistent leaf or dangling symlink resolves by
// canonicalizing its deepest existing ancestor and re-joining the raw suffix.
func (s RootSet) Resolve(rawPath string) (Resolved, error) {
	return s.resolve(rawPath, rawPath)
}

// ResolveExpanded resolves expandedPath while reporting rawPath in errors.
// Callers that preprocess a path, such as tilde expansion, use this to keep
// the caller-supplied argument in diagnostics without disclosing the
// expanded host path.
func (s RootSet) ResolveExpanded(rawPath, expandedPath string) (Resolved, error) {
	return s.resolve(rawPath, expandedPath)
}

func (s RootSet) resolve(rawPath, resolvePath string) (Resolved, error) {
	if len(s.roots) == 0 {
		return Resolved{}, fmt.Errorf(
			"cannot resolve path %q: the allowed directories list is empty and no valid roots are configured; configure at least one existing directory in allowed_directories and retry",
			rawPath,
		)
	}
	if strings.TrimSpace(resolvePath) == "" {
		return Resolved{}, fmt.Errorf(
			"cannot resolve path %q: path is empty or contains only whitespace; provide a non-empty path inside the allowed directories",
			rawPath,
		)
	}
	if strings.IndexByte(resolvePath, 0) >= 0 {
		return Resolved{}, fmt.Errorf(
			"cannot resolve path %q: path must not contain NUL bytes; provide a valid filesystem path inside the allowed directories",
			rawPath,
		)
	}

	joined := resolvePath
	if !filepath.IsAbs(joined) {
		wd, err := os.Getwd()
		if err != nil {
			return Resolved{}, fmt.Errorf(
				"cannot resolve relative path %q: the working directory could not be determined; provide an absolute path inside the allowed directories",
				rawPath,
			)
		}
		joined = joinRawPath(wd, resolvePath)
	}

	canonicalPath, err := canonicalizePreservingComponents(joined)
	if err != nil {
		return Resolved{}, fmt.Errorf(
			"invalid path %q: %v; use a path whose parent components exist and remove any unresolved parent-directory components",
			rawPath, err,
		)
	}

	for _, root := range s.roots {
		if !Contains(root.DisplayPath, canonicalPath) {
			continue
		}
		relative, err := filepath.Rel(root.DisplayPath, canonicalPath)
		if err != nil {
			return Resolved{}, fmt.Errorf(
				"cannot resolve path %q relative to allowed directory %q (%v); provide a path inside the allowed directories",
				rawPath, root.DisplayPath, err,
			)
		}
		if hasParentComponent(relative) {
			return Resolved{}, fmt.Errorf(
				"invalid path %q: resolved path %q contains unresolved parent-directory (..) components; use a path whose parent components exist",
				rawPath, canonicalPath,
			)
		}
		return Resolved{
			Root:        root,
			Relative:    relative,
			DisplayPath: canonicalPath,
		}, nil
	}

	return Resolved{}, fmt.Errorf(
		"access denied: path %q is outside the allowed directories (%s); use a path inside one of the allowed directories",
		rawPath, strings.Join(s.DisplayPaths(), ", "),
	)
}

// Contains reports whether canonicalPath is rootDisplay itself or lies
// beneath it on component boundaries (never string prefix).
func Contains(rootDisplay, canonicalPath string) bool {
	rel, err := filepath.Rel(rootDisplay, canonicalPath)
	if err != nil {
		return false
	}
	if rel == "." {
		return true
	}
	parentPrefix := fmt.Sprintf("..%s", string(os.PathSeparator))
	return rel != ".." && !strings.HasPrefix(rel, parentPrefix)
}

func canonicalizePreservingComponents(joined string) (string, error) {
	resolved, err := filepath.EvalSymlinks(joined)
	if err == nil {
		return trimTrailingSeparators(resolved), nil
	}
	if !errors.Is(err, fs.ErrNotExist) {
		return "", canonicalizeFailure(err)
	}

	components := splitPathComponents(joined)
	var removed []string
	for {
		if len(components) == 0 {
			return "", errors.New(
				"no existing ancestor could be resolved; check that the path's parent directories exist and retry",
			)
		}
		last := components[len(components)-1]
		if last == "." || last == ".." {
			return "", fmt.Errorf(
				"failing ancestor ends in %q with no file-name component left to resolve; use a path whose parent components exist and retry",
				last,
			)
		}
		removed = append(removed, last)
		components = components[:len(components)-1]
		candidate := joinComponents(components)
		resolved, err = filepath.EvalSymlinks(candidate)
		if err != nil {
			if !errors.Is(err, fs.ErrNotExist) {
				return "", canonicalizeFailure(err)
			}
			continue
		}
		canonical := trimTrailingSeparators(resolved)
		slices.Reverse(removed)
		return joinParts(canonical, removed), nil
	}
}

// canonicalizeFailure reports a safe failure category and recovery guidance
// without the underlying path-bearing error, because canonicalization can
// follow symlinks to paths outside the allowed directories.
func canonicalizeFailure(err error) error {
	switch {
	case errors.Is(err, syscall.ENOTDIR):
		return errors.New(
			"a path component is not a directory (a trailing separator requires an existing directory); remove trailing separators or use an existing directory path and retry",
		)
	case errors.Is(err, fs.ErrPermission):
		return errors.New(
			"permission denied while resolving a path component; check directory permissions or choose a path inside an accessible allowed directory",
		)
	case errors.Is(err, syscall.ELOOP) || strings.Contains(strings.ToLower(err.Error()), "too many links"):
		return errors.New(
			"symbolic link loop detected; remove the looping symbolic link and retry",
		)
	default:
		return errors.New(
			"the path could not be resolved because of a filesystem error; check the path and its parent components and retry",
		)
	}
}

func splitPathComponents(path string) []string {
	sep := string(os.PathSeparator)
	raw := strings.Split(path, sep)
	components := make([]string, 0, len(raw))
	for _, component := range raw {
		if component == "" {
			continue
		}
		components = append(components, component)
	}
	return components
}

func joinComponents(components []string) string {
	return joinParts(string(os.PathSeparator), components)
}

func joinRawPath(base, raw string) string {
	return joinParts(base, []string{raw})
}

func joinParts(base string, parts []string) string {
	if len(parts) == 0 {
		return base
	}
	sep := string(os.PathSeparator)
	tail := strings.Join(parts, sep)
	if strings.HasSuffix(base, sep) {
		return fmt.Sprintf("%s%s", base, tail)
	}
	return fmt.Sprintf("%s%s%s", base, sep, tail)
}

func hasParentComponent(path string) bool {
	for _, component := range strings.Split(path, string(os.PathSeparator)) {
		if component == ".." {
			return true
		}
	}
	return false
}
