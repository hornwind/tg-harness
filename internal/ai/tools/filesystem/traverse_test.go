//go:build unix

package filesystem

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/tools/pathscope"
)

func fsTestTraversalRoot(t *testing.T) (string, *Service, pathscope.Resolved) {
	t.Helper()
	base := t.TempDir()
	rootDir := filepath.Join(base, "root")
	require.NoError(t, os.MkdirAll(rootDir, 0o755))
	root := fsTestCanonical(t, rootDir)
	service := NewService([]string{root})
	resolved, err := service.ResolvePath(root, "path")
	require.NoError(t, err)
	return root, service, resolved
}

func fsTestRawDirNames(t *testing.T, dir string) []string {
	t.Helper()
	file, err := os.Open(dir)
	require.NoError(t, err)
	defer func() { _ = file.Close() }()
	entries, err := file.ReadDir(-1)
	require.NoError(t, err)
	names := make([]string, 0, len(entries))
	for _, entry := range entries {
		names = append(names, entry.Name())
	}
	return names
}

func fsTestFindTree(nodes []TreeEntry, name string) (TreeEntry, bool) {
	for _, node := range nodes {
		if node.Name == name {
			return node, true
		}
	}
	return TreeEntry{}, false
}

func TestFoundationReadDirEntriesRawOrderAndClassification(t *testing.T) {
	root, service, resolved := fsTestTraversalRoot(t)
	base := filepath.Dir(root)
	outsideDir := filepath.Join(base, "outside")
	outsideFile := filepath.Join(outsideDir, "secret.txt")
	fsTestWrite(t, outsideFile, "secret")
	outsideFile = fsTestCanonical(t, outsideFile)

	fsTestWrite(t, filepath.Join(root, "sub", "inner.txt"), "inner")
	fsTestWrite(t, filepath.Join(root, "regular.txt"), "12345")
	fsTestWrite(t, filepath.Join(root, ".hidden"), "hi")
	fsTestSymlink(t, "regular.txt", filepath.Join(root, "link-file"))
	fsTestSymlink(t, "sub", filepath.Join(root, "link-dir"))
	fsTestSymlink(t, "missing-target", filepath.Join(root, "dangling"))
	fsTestSymlink(t, outsideFile, filepath.Join(root, "escaping"))
	fsTestSymlink(t, filepath.Join("..", "outside"), filepath.Join(root, "escaping-dir"))
	fsTestFIFO(t, filepath.Join(root, "pipe"))

	rawNames := fsTestRawDirNames(t, root)
	var entries []Entry
	err := fsTestRunWithTimeout(t, 5*time.Second, func() error {
		var callErr error
		entries, callErr = service.ReadDirEntries(resolved)
		return callErr
	})
	require.NoError(t, err)
	require.Len(t, entries, len(rawNames))

	byName := make(map[string]Entry, len(entries))
	for i, entry := range entries {
		assert.Equal(t, rawNames[i], entry.RawName)
		assert.Equal(t, rawNames[i], entry.Name)
		assert.Equal(t, rawNames[i], entry.RelPath)
		assert.Equal(t, filepath.Join(root, rawNames[i]), entry.DisplayPath)
		assert.Nil(t, entry.Children)
		byName[entry.RawName] = entry
	}

	for _, name := range []string{
		"sub", "regular.txt", ".hidden", "link-file", "link-dir",
		"dangling", "escaping", "escaping-dir", "pipe",
	} {
		require.Contains(t, byName, name)
	}
	assert.True(t, byName["sub"].IsDir)
	assert.False(t, byName["regular.txt"].IsDir)
	assert.Equal(t, int64(len("12345")), byName["regular.txt"].Size)
	assert.False(t, byName[".hidden"].IsDir)
	assert.Equal(t, int64(len("hi")), byName[".hidden"].Size)
	assert.False(t, byName["link-file"].IsDir)
	assert.Equal(t, int64(len("12345")), byName["link-file"].Size)
	assert.True(t, byName["link-dir"].IsDir)
	assert.False(t, byName["dangling"].IsDir)
	assert.Equal(t, int64(0), byName["dangling"].Size)
	assert.False(t, byName["escaping"].IsDir)
	assert.Equal(t, int64(0), byName["escaping"].Size)
	assert.False(t, byName["escaping-dir"].IsDir)
	assert.Equal(t, int64(0), byName["escaping-dir"].Size)
	assert.False(t, byName["pipe"].IsDir)
	assert.Equal(t, int64(0), byName["pipe"].Size)

	subResolved, err := service.ResolvePath(filepath.Join(root, "sub"), "path")
	require.NoError(t, err)
	subEntries, err := service.ReadDirEntries(subResolved)
	require.NoError(t, err)
	require.Len(t, subEntries, 1)
	assert.Equal(t, "inner.txt", subEntries[0].RawName)
	assert.Equal(t, filepath.Join("sub", "inner.txt"), subEntries[0].RelPath)
	assert.Equal(t, filepath.Join(root, "sub", "inner.txt"), subEntries[0].DisplayPath)
	assert.False(t, subEntries[0].IsDir)
	assert.Equal(t, int64(len("inner")), subEntries[0].Size)
}

func TestFoundationReadDirEntriesLossyNames(t *testing.T) {
	root, service, resolved := fsTestTraversalRoot(t)
	rawName := string([]byte{'b', 'a', 'd', 0xff, 'n', 'a', 'm', 'e'})
	rawPath := filepath.Join(root, rawName)
	if err := os.WriteFile(rawPath, []byte("x"), 0o644); err != nil {
		t.Skipf("filesystem rejects non-UTF-8 names: %v", err)
	}

	entries, err := service.ReadDirEntries(resolved)
	require.NoError(t, err)
	require.Len(t, entries, 1)
	entry := entries[0]
	assert.Equal(t, rawName, entry.RawName)
	assert.Equal(t, "bad\uFFFDname", entry.Name)
	assert.True(t, utf8.ValidString(entry.Name))
	assert.Equal(t, rawName, entry.RelPath)
	assert.Equal(t, rawPath, entry.DisplayPath)
	assert.False(t, entry.IsDir)
	assert.Equal(t, int64(1), entry.Size)
}

func TestFoundationWalkEntriesPreOrderAndVisitError(t *testing.T) {
	root, service, resolved := fsTestTraversalRoot(t)
	fsTestWrite(t, filepath.Join(root, "f1"), "1")
	fsTestWrite(t, filepath.Join(root, "f2"), "22")
	fsTestWrite(t, filepath.Join(root, "d1", "c1"), "3")
	fsTestWrite(t, filepath.Join(root, "d1", "c2"), "4")
	fsTestWrite(t, filepath.Join(root, "d1", "nested", "c4"), "6")
	fsTestWrite(t, filepath.Join(root, "d2", "c3"), "5")

	expected := make([]string, 0)
	for _, name := range fsTestRawDirNames(t, root) {
		expected = append(expected, name)
		switch name {
		case "d1":
			d1 := filepath.Join(root, "d1")
			for _, child := range fsTestRawDirNames(t, d1) {
				expected = append(expected, filepath.Join("d1", child))
				if child == "nested" {
					for _, nested := range fsTestRawDirNames(t, filepath.Join(d1, "nested")) {
						expected = append(expected, filepath.Join("d1", "nested", nested))
					}
				}
			}
		case "d2":
			for _, child := range fsTestRawDirNames(t, filepath.Join(root, "d2")) {
				expected = append(expected, filepath.Join("d2", child))
			}
		}
	}
	require.GreaterOrEqual(t, len(expected), 3)

	var got []string
	var gotEntries []Entry
	err := service.WalkEntries(resolved, func(entry Entry) error {
		got = append(got, entry.RelPath)
		gotEntries = append(gotEntries, entry)
		return nil
	})
	require.NoError(t, err)
	assert.Equal(t, expected, got)

	dirs := map[string]bool{
		"d1":                          true,
		"d2":                          true,
		filepath.Join("d1", "nested"): true,
	}
	for i, entry := range gotEntries {
		assert.Equal(t, expected[i], entry.RelPath)
		assert.Equal(t, filepath.Join(root, entry.RelPath), entry.DisplayPath)
		assert.Equal(t, dirs[entry.RelPath], entry.IsDir)
		assert.Nil(t, entry.Children)
	}

	sentinel := errors.New("stop walk")
	target := expected[2]
	var visited []string
	err = service.WalkEntries(resolved, func(entry Entry) error {
		visited = append(visited, entry.RelPath)
		if entry.RelPath == target {
			return sentinel
		}
		return nil
	})
	require.ErrorIs(t, err, sentinel)
	assert.Equal(t, expected[:3], visited)

	fileResolved, err := service.ResolvePath(filepath.Join(root, "f1"), "path")
	require.NoError(t, err)
	err = service.WalkEntries(fileResolved, func(Entry) error { return nil })
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not a directory")
}

func TestFoundationWalkEntriesUnreadableDirectoryPropagates(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("running as root can read mode-000 directories")
	}
	root, service, resolved := fsTestTraversalRoot(t)
	locked := filepath.Join(root, "locked")
	require.NoError(t, os.MkdirAll(locked, 0o755))
	fsTestWrite(t, filepath.Join(locked, "secret.txt"), "secret")
	require.NoError(t, os.Chmod(locked, 0o000))
	t.Cleanup(func() { _ = os.Chmod(locked, 0o755) })

	err := service.WalkEntries(resolved, func(Entry) error { return nil })
	require.Error(t, err)
	assert.Contains(t, err.Error(), locked)
	assert.Contains(t, err.Error(), "cannot open directory")

	_, err = service.DirectorySize(resolved)
	require.Error(t, err)
	_, _, err = service.BuildTree(resolved, nil)
	require.Error(t, err)
}

func TestFoundationWalkAndTreeCycleGuard(t *testing.T) {
	root, service, resolved := fsTestTraversalRoot(t)
	fsTestWrite(t, filepath.Join(root, "top.txt"), "zz")
	fsTestWrite(t, filepath.Join(root, "sub", "file"), "data")
	fsTestSymlink(t, ".", filepath.Join(root, "root-link"))
	fsTestSymlink(t, "..", filepath.Join(root, "sub", "back"))

	var rels []string
	byRel := make(map[string]Entry)
	err := fsTestRunWithTimeout(t, 5*time.Second, func() error {
		return service.WalkEntries(resolved, func(entry Entry) error {
			rels = append(rels, entry.RelPath)
			byRel[entry.RelPath] = entry
			return nil
		})
	})
	require.NoError(t, err)
	assert.Len(t, rels, 5)
	require.Contains(t, byRel, "sub")
	require.Contains(t, byRel, "root-link")
	require.Contains(t, byRel, "top.txt")
	require.Contains(t, byRel, filepath.Join("sub", "file"))
	require.Contains(t, byRel, filepath.Join("sub", "back"))
	assert.True(t, byRel["sub"].IsDir)
	assert.True(t, byRel["root-link"].IsDir)
	assert.False(t, byRel["top.txt"].IsDir)
	assert.False(t, byRel[filepath.Join("sub", "file")].IsDir)
	assert.True(t, byRel[filepath.Join("sub", "back")].IsDir)
	assert.NotContains(t, rels, filepath.Join("root-link", "top.txt"))
	assert.NotContains(t, rels, filepath.Join("sub", "back", "top.txt"))

	subResolved, err := service.ResolvePath(filepath.Join(root, "sub"), "path")
	require.NoError(t, err)
	var searchRootRels []string
	err = fsTestRunWithTimeout(t, 5*time.Second, func() error {
		return service.WalkEntries(subResolved, func(entry Entry) error {
			searchRootRels = append(searchRootRels, entry.RelPath)
			return nil
		})
	})
	require.NoError(t, err)
	assert.Len(t, searchRootRels, 5)
	for _, want := range []string{
		filepath.Join("sub", "file"),
		filepath.Join("sub", "back"),
		filepath.Join("sub", "back", "sub"),
		filepath.Join("sub", "back", "root-link"),
		filepath.Join("sub", "back", "top.txt"),
	} {
		assert.Contains(t, searchRootRels, want)
	}
	assert.NotContains(t, searchRootRels, filepath.Join("sub", "back", "sub", "file"))
	assert.NotContains(t, searchRootRels, filepath.Join("sub", "back", "root-link", "top.txt"))

	var nodes []TreeEntry
	var count int
	err = fsTestRunWithTimeout(t, 5*time.Second, func() error {
		var buildErr error
		nodes, count, buildErr = service.BuildTree(resolved, nil)
		return buildErr
	})
	require.NoError(t, err)
	assert.Equal(t, 5, count)
	topNames := make([]string, 0, len(nodes))
	for _, node := range nodes {
		topNames = append(topNames, node.Name)
	}
	assert.Equal(t, fsTestRawDirNames(t, root), topNames)

	rootLink, ok := fsTestFindTree(nodes, "root-link")
	require.True(t, ok)
	assert.True(t, rootLink.IsDir)
	assert.NotNil(t, rootLink.Children)
	assert.Empty(t, rootLink.Children)

	topTxt, ok := fsTestFindTree(nodes, "top.txt")
	require.True(t, ok)
	assert.False(t, topTxt.IsDir)
	assert.Nil(t, topTxt.Children)

	subNode, ok := fsTestFindTree(nodes, "sub")
	require.True(t, ok)
	assert.True(t, subNode.IsDir)
	require.NotNil(t, subNode.Children)
	backNode, ok := fsTestFindTree(subNode.Children, "back")
	require.True(t, ok)
	assert.True(t, backNode.IsDir)
	assert.NotNil(t, backNode.Children)
	assert.Empty(t, backNode.Children)
	fileNode, ok := fsTestFindTree(subNode.Children, "file")
	require.True(t, ok)
	assert.False(t, fileNode.IsDir)
	assert.Nil(t, fileNode.Children)
}

func TestFoundationBuildTreeDepthAndCount(t *testing.T) {
	root, service, resolved := fsTestTraversalRoot(t)
	fsTestWrite(t, filepath.Join(root, "top.txt"), "a")
	fsTestWrite(t, filepath.Join(root, "dir1", "child.txt"), "bb")
	fsTestWrite(t, filepath.Join(root, "dir1", "dir2", "leaf.txt"), "ccc")

	rawTop := fsTestRawDirNames(t, root)
	rawDir1 := fsTestRawDirNames(t, filepath.Join(root, "dir1"))
	rawDir2 := fsTestRawDirNames(t, filepath.Join(root, "dir1", "dir2"))

	zero := 0
	nodes, count, err := service.BuildTree(resolved, &zero)
	require.NoError(t, err)
	assert.Equal(t, 0, count)
	assert.NotNil(t, nodes)
	assert.Empty(t, nodes)

	one := 1
	nodes, count, err = service.BuildTree(resolved, &one)
	require.NoError(t, err)
	assert.Equal(t, 2, count)
	topNames := make([]string, 0, len(nodes))
	for _, node := range nodes {
		topNames = append(topNames, node.Name)
	}
	assert.Equal(t, rawTop, topNames)
	dir1, ok := fsTestFindTree(nodes, "dir1")
	require.True(t, ok)
	assert.True(t, dir1.IsDir)
	assert.NotNil(t, dir1.Children)
	assert.Empty(t, dir1.Children)
	topFile, ok := fsTestFindTree(nodes, "top.txt")
	require.True(t, ok)
	assert.False(t, topFile.IsDir)
	assert.Nil(t, topFile.Children)

	two := 2
	nodes, count, err = service.BuildTree(resolved, &two)
	require.NoError(t, err)
	assert.Equal(t, 4, count)
	dir1, ok = fsTestFindTree(nodes, "dir1")
	require.True(t, ok)
	require.NotNil(t, dir1.Children)
	childNames := make([]string, 0, len(dir1.Children))
	for _, child := range dir1.Children {
		childNames = append(childNames, child.Name)
	}
	assert.Equal(t, rawDir1, childNames)
	dir2, ok := fsTestFindTree(dir1.Children, "dir2")
	require.True(t, ok)
	assert.True(t, dir2.IsDir)
	assert.NotNil(t, dir2.Children)
	assert.Empty(t, dir2.Children)
	childFile, ok := fsTestFindTree(dir1.Children, "child.txt")
	require.True(t, ok)
	assert.False(t, childFile.IsDir)
	assert.Nil(t, childFile.Children)

	nodes, count, err = service.BuildTree(resolved, nil)
	require.NoError(t, err)
	assert.Equal(t, 5, count)
	dir1, ok = fsTestFindTree(nodes, "dir1")
	require.True(t, ok)
	dir2, ok = fsTestFindTree(dir1.Children, "dir2")
	require.True(t, ok)
	require.NotNil(t, dir2.Children)
	leafNames := make([]string, 0, len(dir2.Children))
	for _, child := range dir2.Children {
		leafNames = append(leafNames, child.Name)
	}
	assert.Equal(t, rawDir2, leafNames)
	leaf, ok := fsTestFindTree(dir2.Children, "leaf.txt")
	require.True(t, ok)
	assert.False(t, leaf.IsDir)
	assert.Nil(t, leaf.Children)

	emptyRoot := t.TempDir()
	emptyService := NewService([]string{emptyRoot})
	emptyResolved, err := emptyService.ResolvePath(emptyRoot, "path")
	require.NoError(t, err)
	emptyNodes, emptyCount, err := emptyService.BuildTree(emptyResolved, nil)
	require.NoError(t, err)
	assert.Equal(t, 0, emptyCount)
	assert.NotNil(t, emptyNodes)
	assert.Empty(t, emptyNodes)

	fileResolved, err := service.ResolvePath(filepath.Join(root, "top.txt"), "path")
	require.NoError(t, err)
	fileNodes, fileCount, err := service.BuildTree(fileResolved, nil)
	require.Error(t, err)
	assert.Nil(t, fileNodes)
	assert.Equal(t, 0, fileCount)
	assert.Contains(t, err.Error(), "not a directory")
}

func TestFoundationDirectorySize(t *testing.T) {
	root, service, resolved := fsTestTraversalRoot(t)
	base := filepath.Dir(root)
	outsideFile := filepath.Join(base, "outside", "secret.txt")
	fsTestWrite(t, outsideFile, "secret!")
	outsideFile = fsTestCanonical(t, outsideFile)

	fsTestWrite(t, filepath.Join(root, "alpha.txt"), "aaaa")
	fsTestWrite(t, filepath.Join(root, "sub", "gamma.txt"), "ggggg")
	fsTestSymlink(t, "alpha.txt", filepath.Join(root, "link-file"))
	fsTestSymlink(t, outsideFile, filepath.Join(root, "escape"))
	fsTestSymlink(t, "missing-target", filepath.Join(root, "dangling"))
	fsTestSymlink(t, ".", filepath.Join(root, "cycle-root"))
	fsTestSymlink(t, "..", filepath.Join(root, "sub", "back"))

	var total int64
	err := fsTestRunWithTimeout(t, 5*time.Second, func() error {
		var sizeErr error
		total, sizeErr = service.DirectorySize(resolved)
		return sizeErr
	})
	require.NoError(t, err)
	assert.Equal(t, int64(len("aaaa")+len("ggggg")+len("aaaa")), total)

	fileResolved, err := service.ResolvePath(filepath.Join(root, "alpha.txt"), "path")
	require.NoError(t, err)
	fileTotal, err := service.DirectorySize(fileResolved)
	require.Error(t, err)
	assert.Equal(t, int64(0), fileTotal)
}

func TestFoundationDirectorySizeSymlinkInsideAllowedRoot(t *testing.T) {
	root, service, _ := fsTestTraversalRoot(t)
	searchDir := filepath.Join(root, "search")
	require.NoError(t, os.MkdirAll(searchDir, 0o755))
	fsTestWrite(t, filepath.Join(root, "sibling.txt"), "123456")
	fsTestSymlink(t, filepath.Join("..", "sibling.txt"), filepath.Join(searchDir, "link.txt"))

	searchResolved, err := service.ResolvePath(searchDir, "path")
	require.NoError(t, err)
	total, err := service.DirectorySize(searchResolved)
	require.NoError(t, err)
	assert.Equal(t, int64(len("123456")), total)
}

func TestFoundationTraversalContextCancellation(t *testing.T) {
	root, service, resolved := fsTestTraversalRoot(t)
	fsTestWrite(t, filepath.Join(root, "a.txt"), "a")
	fsTestWrite(t, filepath.Join(root, "b.txt"), "b")

	t.Run("canceled before traversal", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()

		err := service.walkEntriesContext(ctx, resolved, func(Entry) error {
			t.Fatal("visit must not run on a canceled context")
			return nil
		})
		require.ErrorIs(t, err, context.Canceled)
		assert.Contains(t, err.Error(), "canceled")
		assert.Contains(t, err.Error(), "retry")

		total, err := service.directorySizeContext(ctx, resolved)
		require.ErrorIs(t, err, context.Canceled)
		assert.Zero(t, total)

		nodes, count, err := service.buildTreeContext(ctx, resolved, nil)
		require.ErrorIs(t, err, context.Canceled)
		assert.Nil(t, nodes)
		assert.Zero(t, count)
	})

	t.Run("canceled between entries", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		visited := 0
		err := service.walkEntriesContext(ctx, resolved, func(Entry) error {
			visited++
			cancel()
			return nil
		})
		require.ErrorIs(t, err, context.Canceled)
		assert.Equal(t, 1, visited)
	})
}

func TestTraversalScanCancellationStopsMetadataInspection(t *testing.T) {
	root, service, resolved := fsTestTraversalRoot(t)
	const entryCount = 80
	for i := 0; i < entryCount; i++ {
		fsTestWrite(t, filepath.Join(root, fmt.Sprintf("entry-%02d.txt", i)), "x")
	}

	listCases := []struct {
		name string
		run  func(context.Context) (string, error)
	}{
		{
			name: "list_directory",
			run: func(ctx context.Context) (string, error) {
				return service.listDirectory(ctx, root)
			},
		},
		{
			name: "list_directory_with_sizes",
			run: func(ctx context.Context) (string, error) {
				return service.listDirectoryWithSizes(ctx, root)
			},
		},
	}
	for _, tc := range listCases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := newSearchTestBudgetContext(9)
			output, err := tc.run(ctx)
			require.Error(t, err)
			assert.Empty(t, output)
			assert.ErrorIs(t, err, context.Canceled)
			assert.Contains(t, err.Error(), tc.name)
			assert.Contains(t, err.Error(), "canceled")
			assert.Contains(t, err.Error(), "retry")
			assert.Less(t, ctx.callCount(), 20)
			assert.Less(t, ctx.callCount(), entryCount)
		})
	}

	t.Run("scan entries stops before inspecting every entry", func(t *testing.T) {
		ctx := newSearchTestBudgetContext(4)
		scanned, err := scanDirEntries(ctx, resolved.Root, resolved.Relative)
		require.Error(t, err)
		assert.Nil(t, scanned)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Contains(t, err.Error(), "filesystem traversal canceled")
		assert.Contains(t, err.Error(), "retry")
		assert.Less(t, ctx.callCount(), 20)
		assert.Less(t, ctx.callCount(), entryCount)
	})

	t.Run("pre-canceled scan rejects an empty directory", func(t *testing.T) {
		emptyDir := filepath.Join(root, "empty")
		require.NoError(t, os.MkdirAll(emptyDir, 0o755))
		emptyResolved, err := service.ResolvePath(emptyDir, "path")
		require.NoError(t, err)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		entries, err := service.readDirEntriesContext(ctx, emptyResolved)
		require.Error(t, err)
		assert.Nil(t, entries)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Contains(t, err.Error(), "filesystem traversal canceled")
	})

	t.Run("walk entries scan stops promptly", func(t *testing.T) {
		ctx := newSearchTestBudgetContext(6)
		visited := 0
		err := service.walkEntriesContext(ctx, resolved, func(Entry) error {
			visited++
			return nil
		})
		require.Error(t, err)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Contains(t, err.Error(), "filesystem traversal canceled")
		assert.Contains(t, err.Error(), "retry")
		assert.Less(t, ctx.callCount(), 20)
		assert.Less(t, ctx.callCount(), entryCount)
		assert.Less(t, visited, entryCount/2)
	})
}
