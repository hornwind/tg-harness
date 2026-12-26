package filesystem

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/tools/pathscope"
)

type scannedEntry struct {
	Entry
	info fs.FileInfo
}

// ReadDirEntries lists one directory in raw OS order with metadata-only
// classification. Metadata failure degrades an entry to a non-directory with
// size zero.
func (s *Service) ReadDirEntries(resolved pathscope.Resolved) ([]Entry, error) {
	return s.readDirEntriesContext(context.Background(), resolved)
}

func (s *Service) readDirEntriesContext(ctx context.Context, resolved pathscope.Resolved) ([]Entry, error) {
	scanned, err := scanDirEntries(ctx, resolved.Root, resolved.Relative)
	if err != nil {
		return nil, err
	}
	entries := make([]Entry, len(scanned))
	for i, item := range scanned {
		entries[i] = item.Entry
	}
	return entries, nil
}

// WalkEntries performs a pre-order DFS in raw OS order, seeded with the
// traversal root's identity so directory cycles are emitted without descent.
func (s *Service) WalkEntries(resolved pathscope.Resolved, visit func(Entry) error) error {
	return s.walkEntriesContext(context.Background(), resolved, visit)
}

func (s *Service) walkEntriesContext(ctx context.Context, resolved pathscope.Resolved, visit func(Entry) error) error {
	if err := checkTraversalContext(ctx); err != nil {
		return err
	}
	rootInfo, err := traversalRootInfo(resolved)
	if err != nil {
		return err
	}
	return walkEntriesDirContext(ctx, resolved.Root, resolved.Relative, []fs.FileInfo{rootInfo}, visit)
}

// BuildTree builds a directory tree in raw OS order. maxDepth nil is
// unlimited; depth 0 lists nothing; directories at the limit keep an empty
// non-nil Children slice.
func (s *Service) BuildTree(resolved pathscope.Resolved, maxDepth *int) ([]TreeEntry, int, error) {
	return s.buildTreeContext(context.Background(), resolved, maxDepth)
}

func (s *Service) buildTreeContext(ctx context.Context, resolved pathscope.Resolved, maxDepth *int) ([]TreeEntry, int, error) {
	if err := checkTraversalContext(ctx); err != nil {
		return nil, 0, err
	}
	rootInfo, err := traversalRootInfo(resolved)
	if err != nil {
		return nil, 0, err
	}
	if maxDepth != nil && *maxDepth <= 0 {
		return []TreeEntry{}, 0, nil
	}
	return buildTreeDirContext(ctx, resolved.Root, resolved.Relative, maxDepth, []fs.FileInfo{rootInfo})
}

// DirectorySize sums non-directory entry sizes using the shared cycle-guarded
// walk. Escaping and dangling symlinks classify as non-directories with size
// zero; directory cycles are not descended.
func (s *Service) DirectorySize(resolved pathscope.Resolved) (int64, error) {
	return s.directorySizeContext(context.Background(), resolved)
}

func (s *Service) directorySizeContext(ctx context.Context, resolved pathscope.Resolved) (int64, error) {
	var total int64
	err := s.walkEntriesContext(ctx, resolved, func(entry Entry) error {
		if !entry.IsDir {
			total += entry.Size
		}
		return nil
	})
	if err != nil {
		return 0, err
	}
	return total, nil
}

func checkTraversalContext(ctx context.Context) error {
	switch err := ctx.Err(); {
	case err == nil:
		return nil
	case errors.Is(err, context.Canceled):
		return fmt.Errorf("filesystem traversal canceled: %w; retry the operation if traversal is still needed", err)
	default:
		return fmt.Errorf("filesystem traversal deadline exceeded: %w; retry the operation with more time or a smaller directory if needed", err)
	}
}

func traversalRootInfo(resolved pathscope.Resolved) (fs.FileInfo, error) {
	info, err := resolved.Root.Handle.Stat(resolved.Relative)
	if err != nil {
		return nil, fmt.Errorf(
			"cannot inspect traversal root %q: %w; check that the path exists and is accessible inside the allowed directories, then retry",
			resolved.DisplayPath, err,
		)
	}
	if !info.IsDir() {
		return nil, fmt.Errorf(
			"cannot traverse %q: the path is not a directory; provide a directory path inside the allowed directories",
			resolved.DisplayPath,
		)
	}
	return info, nil
}

func scanDirEntries(ctx context.Context, root pathscope.Root, relDir string) ([]scannedEntry, error) {
	if err := checkTraversalContext(ctx); err != nil {
		return nil, err
	}
	displayDir := rootDisplayPath(root.DisplayPath, relDir)
	dir, err := openDirectory(root.Handle, relDir)
	if err != nil {
		return nil, fmt.Errorf(
			"cannot open directory %q for listing: %w; check that the directory exists and is readable inside the allowed directories, then retry",
			displayDir, err,
		)
	}
	dirEntries, readErr := dir.ReadDir(-1)
	closeErr := dir.Close()
	if readErr != nil {
		return nil, fmt.Errorf(
			"cannot read directory %q: %w; check that the directory is readable inside the allowed directories, then retry",
			displayDir, readErr,
		)
	}
	if closeErr != nil {
		return nil, fmt.Errorf(
			"cannot finish reading directory %q: %w; check that the directory is accessible inside the allowed directories, then retry",
			displayDir, closeErr,
		)
	}

	entries := make([]scannedEntry, 0, len(dirEntries))
	for _, dirEntry := range dirEntries {
		if err := checkTraversalContext(ctx); err != nil {
			return nil, err
		}
		rawName := dirEntry.Name()
		childRel := rawJoinPath(relDir, rawName)
		entry := Entry{
			Name:        strings.ToValidUTF8(rawName, "\uFFFD"),
			RawName:     rawName,
			RelPath:     childRel,
			DisplayPath: filepath.Join(root.DisplayPath, childRel),
		}
		var info fs.FileInfo
		if meta, statErr := root.Handle.Stat(childRel); statErr == nil {
			info = meta
			entry.IsDir = meta.IsDir()
			entry.Size = meta.Size()
		}
		entries = append(entries, scannedEntry{Entry: entry, info: info})
	}
	return entries, nil
}

func walkEntriesDirContext(
	ctx context.Context,
	root pathscope.Root,
	relDir string,
	ancestors []fs.FileInfo,
	visit func(Entry) error,
) error {
	if err := checkTraversalContext(ctx); err != nil {
		return err
	}
	scanned, err := scanDirEntries(ctx, root, relDir)
	if err != nil {
		return err
	}
	for _, item := range scanned {
		if err := checkTraversalContext(ctx); err != nil {
			return err
		}
		if err := visit(item.Entry); err != nil {
			return err
		}
		if !item.IsDir || item.info == nil || matchesAncestor(item.info, ancestors) {
			continue
		}
		if err := walkEntriesDirContext(ctx, root, item.RelPath, append(ancestors, item.info), visit); err != nil {
			return err
		}
	}
	return checkTraversalContext(ctx)
}

func buildTreeDirContext(
	ctx context.Context,
	root pathscope.Root,
	relDir string,
	maxDepth *int,
	ancestors []fs.FileInfo,
) ([]TreeEntry, int, error) {
	if err := checkTraversalContext(ctx); err != nil {
		return nil, 0, err
	}
	scanned, err := scanDirEntries(ctx, root, relDir)
	if err != nil {
		return nil, 0, err
	}
	nodes := make([]TreeEntry, 0, len(scanned))
	count := 0
	for _, item := range scanned {
		if err := checkTraversalContext(ctx); err != nil {
			return nil, 0, err
		}
		count++
		node := TreeEntry{Name: item.Name, IsDir: item.IsDir}
		if item.IsDir {
			node.Children = []TreeEntry{}
			descend := item.info != nil && !matchesAncestor(item.info, ancestors)
			if descend && maxDepth != nil && *maxDepth <= 1 {
				descend = false
			}
			if descend {
				var childMax *int
				if maxDepth != nil {
					next := *maxDepth - 1
					childMax = &next
				}
				children, childCount, err := buildTreeDirContext(ctx, root, item.RelPath, childMax, append(ancestors, item.info))
				if err != nil {
					return nil, 0, err
				}
				node.Children = children
				count += childCount
			}
		}
		nodes = append(nodes, node)
	}
	if err := checkTraversalContext(ctx); err != nil {
		return nil, 0, err
	}
	return nodes, count, nil
}

func matchesAncestor(info fs.FileInfo, ancestors []fs.FileInfo) bool {
	for _, ancestor := range ancestors {
		if os.SameFile(ancestor, info) {
			return true
		}
	}
	return false
}

func rootDisplayPath(rootDisplay, rel string) string {
	if rel == "." || rel == "" {
		return rootDisplay
	}
	return filepath.Join(rootDisplay, rel)
}

func rawJoinPath(base, name string) string {
	if base == "." || base == "" {
		return name
	}
	return filepath.Join(base, name)
}
