package filesystem

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/iotest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func writeTestService(t *testing.T) (*Service, string) {
	t.Helper()
	root := fsTestCanonical(t, t.TempDir())
	return NewService([]string{root}), root
}

func TestCreateDirectoryCreatesParentsSucceedsAndRejectsFile(t *testing.T) {
	service, root := writeTestService(t)

	nested := filepath.Join(root, "a", "b", "c")
	output, err := service.createDirectory(context.Background(), nested)
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully created directory %s", nested), output)
	info, err := os.Stat(nested)
	require.NoError(t, err)
	assert.True(t, info.IsDir())

	output, err = service.createDirectory(context.Background(), nested)
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully created directory %s", nested), output)

	output, err = service.createDirectory(context.Background(), root)
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully created directory %s", root), output)

	existingFile := filepath.Join(root, "existing.txt")
	fsTestWrite(t, existingFile, "keep")
	_, err = service.createDirectory(context.Background(), existingFile)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "create_directory")
	assert.Contains(t, err.Error(), "Allowed directories")
	data, readErr := os.ReadFile(existingFile)
	require.NoError(t, readErr)
	assert.Equal(t, "keep", string(data))

	outside := filepath.Join(t.TempDir(), "outside-dir")
	_, err = service.createDirectory(context.Background(), outside)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "Allowed directories")
	_, statErr := os.Stat(outside)
	assert.True(t, os.IsNotExist(statErr))

	invalidPath := fmt.Sprintf("%s%cmissing%c..%cdir", root, os.PathSeparator, os.PathSeparator, os.PathSeparator)
	_, err = service.createDirectory(context.Background(), invalidPath)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "invalid path")
	_, statErr = os.Stat(filepath.Join(root, "missing"))
	assert.True(t, os.IsNotExist(statErr))
}

func TestCreateDirectoryTerminalDanglingSymlinkCreatesInRootTarget(t *testing.T) {
	cases := []struct {
		name       string
		linkRel    string
		target     string
		wantTarget string
	}{
		{
			name:       "root-level target",
			linkRel:    "dangle-root",
			target:     "created-root",
			wantTarget: "created-root",
		},
		{
			name:       "parent-relative target",
			linkRel:    filepath.Join("nested", "dangle-nested"),
			target:     filepath.Join("..", "created-sibling"),
			wantTarget: "created-sibling",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			service, root := writeTestService(t)
			if parent := filepath.Dir(tc.linkRel); parent != "." {
				require.NoError(t, os.MkdirAll(filepath.Join(root, parent), 0o755))
			}
			link := filepath.Join(root, tc.linkRel)
			fsTestSymlink(t, tc.target, link)

			output, err := service.createDirectory(context.Background(), link)
			require.NoError(t, err)
			assert.Equal(t, fmt.Sprintf("Successfully created directory %s", link), output)

			targetPath := filepath.Join(root, tc.wantTarget)
			info, statErr := os.Stat(targetPath)
			require.NoError(t, statErr)
			assert.True(t, info.IsDir())
			linkInfo, lstatErr := os.Lstat(link)
			require.NoError(t, lstatErr)
			assert.NotZero(t, linkInfo.Mode()&os.ModeSymlink)
		})
	}
}

func TestCreateDirectoryDanglingSymlinkIntoNestedAllowedRoot(t *testing.T) {
	base := fsTestCanonical(t, t.TempDir())
	outer := filepath.Join(base, "data")
	nested := filepath.Join(outer, "sub")
	require.NoError(t, os.MkdirAll(nested, 0o755))
	service := NewService([]string{nested, outer})
	link := filepath.Join(outer, "dangle")
	fsTestSymlink(t, filepath.Join("sub", "x"), link)

	output, err := service.createDirectory(context.Background(), link)
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully created directory %s", link), output)

	targetPath := filepath.Join(nested, "x")
	info, statErr := os.Stat(targetPath)
	require.NoError(t, statErr)
	assert.True(t, info.IsDir())
	linkInfo, lstatErr := os.Lstat(link)
	require.NoError(t, lstatErr)
	assert.NotZero(t, linkInfo.Mode()&os.ModeSymlink)
}

func TestCreateDirectoryDanglingSymlinkIntoOtherAllowedRootRejected(t *testing.T) {
	base := fsTestCanonical(t, t.TempDir())
	first := filepath.Join(base, "first")
	second := filepath.Join(base, "second")
	require.NoError(t, os.MkdirAll(first, 0o755))
	require.NoError(t, os.MkdirAll(second, 0o755))
	service := NewService([]string{first, second})

	cases := []struct {
		name       string
		target     string
		targetPath string
	}{
		{
			name:       "sibling allowed root",
			target:     filepath.Join("..", "second", "x"),
			targetPath: filepath.Join(second, "x"),
		},
		{
			name:       "outside all allowed roots",
			target:     filepath.Join("..", "outside", "x"),
			targetPath: filepath.Join(base, "outside", "x"),
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			link := filepath.Join(first, "dangle")
			t.Cleanup(func() { _ = os.Remove(link) })
			fsTestSymlink(t, tc.target, link)

			output, err := service.createDirectory(context.Background(), link)
			require.Error(t, err)
			assert.Empty(t, output)
			assert.Contains(t, err.Error(), "create_directory")
			assert.Contains(t, err.Error(), link)
			assert.Contains(t, err.Error(), "access denied")
			assert.Contains(t, err.Error(), "Allowed directories:")
			assert.Contains(t, err.Error(), first)
			assert.Contains(t, err.Error(), second)
			assert.Contains(t, err.Error(), "use a path inside one of the allowed directories")

			_, statErr := os.Stat(tc.targetPath)
			assert.True(t, os.IsNotExist(statErr))
			linkInfo, lstatErr := os.Lstat(link)
			require.NoError(t, lstatErr)
			assert.NotZero(t, linkInfo.Mode()&os.ModeSymlink)
		})
	}
}

func TestCreateDirectoryRejectsIntermediateDanglingSymlinkParent(t *testing.T) {
	service, root := writeTestService(t)
	link := filepath.Join(root, "dangle-parent")
	const linkedTarget = "created-through-parent"
	fsTestSymlink(t, linkedTarget, link)
	child := filepath.Join(link, "child")

	output, err := service.createDirectory(context.Background(), child)
	require.Error(t, err)
	assert.Empty(t, output)
	assert.Contains(t, err.Error(), "create_directory")
	assert.Contains(t, err.Error(), child)
	assert.Contains(t, err.Error(), "dangle-parent")
	assert.Contains(t, err.Error(), "symbolic link")
	assert.Contains(t, err.Error(), "Allowed directories:")
	assert.Contains(t, err.Error(), root)
	assert.Contains(t, err.Error(), "retry")

	targetPath := filepath.Join(root, linkedTarget)
	_, statErr := os.Stat(targetPath)
	assert.True(t, os.IsNotExist(statErr))
	linkInfo, lstatErr := os.Lstat(link)
	require.NoError(t, lstatErr)
	assert.NotZero(t, linkInfo.Mode()&os.ModeSymlink)

	writePath := filepath.Join(link, "child.txt")
	_, writeErr := service.writeFile(context.Background(), writePath, "data")
	require.Error(t, writeErr)
	assert.Contains(t, writeErr.Error(), "write_file")
	_, statErr = os.Stat(targetPath)
	assert.True(t, os.IsNotExist(statErr))
}

func TestWriteFileCreatesOverwritesVerbatimAndRejectsInvalidTargets(t *testing.T) {
	service, root := writeTestService(t)

	newFile := filepath.Join(root, "new.txt")
	content := "\uFEFFhéllo\r\nworld"
	output, err := service.writeFile(context.Background(), newFile, content)
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully wrote to %s", newFile), output)
	data, err := os.ReadFile(newFile)
	require.NoError(t, err)
	assert.Equal(t, content, string(data))

	overwrite := filepath.Join(root, "overwrite.txt")
	fsTestWrite(t, overwrite, "longer original content")
	output, err = service.writeFile(context.Background(), overwrite, "short")
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully wrote to %s", overwrite), output)
	data, err = os.ReadFile(overwrite)
	require.NoError(t, err)
	assert.Equal(t, "short", string(data))

	empty := filepath.Join(root, "empty.txt")
	output, err = service.writeFile(context.Background(), empty, "")
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully wrote to %s", empty), output)
	data, err = os.ReadFile(empty)
	require.NoError(t, err)
	assert.Empty(t, data)

	output, err = service.writeFile(context.Background(), overwrite, "")
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully wrote to %s", overwrite), output)
	data, err = os.ReadFile(overwrite)
	require.NoError(t, err)
	assert.Empty(t, data)

	missingParent := filepath.Join(root, "missing-parent", "child.txt")
	_, err = service.writeFile(context.Background(), missingParent, "data")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "write_file")
	assert.Contains(t, err.Error(), "parent directory")
	_, statErr := os.Stat(filepath.Join(root, "missing-parent"))
	assert.True(t, os.IsNotExist(statErr))

	dir := filepath.Join(root, "directory")
	require.NoError(t, os.Mkdir(dir, 0o755))
	_, err = service.writeFile(context.Background(), dir, "data")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not a regular file")

	target := filepath.Join(root, "real.txt")
	fsTestWrite(t, target, "old")
	link := filepath.Join(root, "alias.txt")
	fsTestSymlink(t, "real.txt", link)
	output, err = service.writeFile(context.Background(), link, "through link")
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully wrote to %s", link), output)
	data, err = os.ReadFile(target)
	require.NoError(t, err)
	assert.Equal(t, "through link", string(data))
	linkInfo, err := os.Lstat(link)
	require.NoError(t, err)
	assert.NotZero(t, linkInfo.Mode()&os.ModeSymlink)

	outsideDir := t.TempDir()
	outsideFile := filepath.Join(outsideDir, "secret.txt")
	fsTestWrite(t, outsideFile, "secret")
	escape := filepath.Join(root, "escape.txt")
	fsTestSymlink(t, outsideFile, escape)
	_, err = service.writeFile(context.Background(), escape, "attacker")
	require.Error(t, err)
	assert.Contains(t, strings.ToLower(err.Error()), "access denied")
	data, err = os.ReadFile(outsideFile)
	require.NoError(t, err)
	assert.Equal(t, "secret", string(data))

	outsideNew := filepath.Join(outsideDir, "new-file.txt")
	escapeDangling := filepath.Join(root, "escape-dangling.txt")
	fsTestSymlink(t, outsideNew, escapeDangling)
	_, err = service.writeFile(context.Background(), escapeDangling, "attacker")
	require.Error(t, err)
	_, statErr = os.Stat(outsideNew)
	assert.True(t, os.IsNotExist(statErr))

	danglingLink := filepath.Join(root, "dangling-link.txt")
	fsTestSymlink(t, "created-target.txt", danglingLink)
	output, err = service.writeFile(context.Background(), danglingLink, "created via dangling link")
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully wrote to %s", danglingLink), output)
	data, err = os.ReadFile(filepath.Join(root, "created-target.txt"))
	require.NoError(t, err)
	assert.Equal(t, "created via dangling link", string(data))
}

func TestWriteAndEditRejectTrailingDirectorySeparator(t *testing.T) {
	service, root := writeTestService(t)
	ctx := context.Background()

	missingDir := filepath.Join(root, "newdir")
	rawMissing := fmt.Sprintf("%s%c", missingDir, os.PathSeparator)
	_, err := service.writeFile(ctx, rawMissing, "data")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "directory separator")
	_, statErr := os.Stat(missingDir)
	assert.True(t, os.IsNotExist(statErr))

	normal := filepath.Join(root, "normal.txt")
	output, err := service.writeFile(ctx, normal, "ok")
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully wrote to %s", normal), output)
	data, err := os.ReadFile(normal)
	require.NoError(t, err)
	assert.Equal(t, "ok", string(data))

	createdDir := filepath.Join(root, "created-dir")
	rawCreated := fmt.Sprintf("%s%c", createdDir, os.PathSeparator)
	output, err = service.createDirectory(ctx, rawCreated)
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully created directory %s", rawCreated), output)
	info, err := os.Stat(createdDir)
	require.NoError(t, err)
	assert.True(t, info.IsDir())

	editTarget := filepath.Join(root, "edit.txt")
	fsTestWrite(t, editTarget, "hello")
	rawEdit := fmt.Sprintf("%s%c", editTarget, os.PathSeparator)
	_, err = service.editFile(ctx, rawEdit, []editOperation{{oldText: "hello", newText: "bye"}}, false, false)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "directory separator")
	data, err = os.ReadFile(editTarget)
	require.NoError(t, err)
	assert.Equal(t, "hello", string(data))
}

func TestMoveFileRejectsDestinationTrailingDirectorySeparator(t *testing.T) {
	service, root := writeTestService(t)
	ctx := context.Background()

	src := filepath.Join(root, "src.txt")
	fsTestWrite(t, src, "keep source")
	rawDest := fmt.Sprintf("%s%c", filepath.Join(root, "newdir"), os.PathSeparator)
	_, err := service.moveFile(ctx, src, rawDest)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "move_file")
	assert.Contains(t, err.Error(), "destination")
	assert.Contains(t, err.Error(), "directory separator")
	assert.Contains(t, err.Error(), "retry")

	data, readErr := os.ReadFile(src)
	require.NoError(t, readErr)
	assert.Equal(t, "keep source", string(data))
	_, statErr := os.Stat(filepath.Join(root, "newdir"))
	assert.True(t, os.IsNotExist(statErr))

	dirSrc := filepath.Join(root, "dir-src")
	fsTestWrite(t, filepath.Join(dirSrc, "child.txt"), "keep child")
	_, err = service.moveFile(ctx, dirSrc, rawDest)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "directory separator")
	data, readErr = os.ReadFile(filepath.Join(dirSrc, "child.txt"))
	require.NoError(t, readErr)
	assert.Equal(t, "keep child", string(data))
	_, statErr = os.Stat(filepath.Join(root, "newdir"))
	assert.True(t, os.IsNotExist(statErr))

	outsideSrc := filepath.Join(t.TempDir(), "outside.txt")
	fsTestWrite(t, outsideSrc, "outside")
	_, err = service.moveFile(ctx, outsideSrc, rawDest)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "source")
	assert.Contains(t, err.Error(), "access denied")
}

func TestMoveFileRejectsExistingDestinationDirectory(t *testing.T) {
	cases := []struct {
		name         string
		sourceIsDir  bool
		destNonEmpty bool
	}{
		{name: "empty directory with file source"},
		{name: "empty directory with directory source", sourceIsDir: true},
		{name: "non-empty directory with file source", destNonEmpty: true},
		{name: "non-empty directory with directory source", sourceIsDir: true, destNonEmpty: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			service, root := writeTestService(t)
			src := filepath.Join(root, "src")
			if tc.sourceIsDir {
				fsTestWrite(t, filepath.Join(src, "child.txt"), "source child")
			} else {
				fsTestWrite(t, src, "source file")
			}
			dst := filepath.Join(root, "dst")
			require.NoError(t, os.MkdirAll(dst, 0o755))
			if tc.destNonEmpty {
				fsTestWrite(t, filepath.Join(dst, "existing.txt"), "destination keep")
			}

			_, err := service.moveFile(context.Background(), src, dst)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "move_file")
			assert.Contains(t, err.Error(), "destination")
			assert.Contains(t, err.Error(), dst)
			assert.Contains(t, err.Error(), "existing directory")
			assert.Contains(t, err.Error(), "Allowed directories")
			assert.Contains(t, err.Error(), "retry")

			if tc.sourceIsDir {
				data, readErr := os.ReadFile(filepath.Join(src, "child.txt"))
				require.NoError(t, readErr)
				assert.Equal(t, "source child", string(data))
			} else {
				data, readErr := os.ReadFile(src)
				require.NoError(t, readErr)
				assert.Equal(t, "source file", string(data))
			}
			if tc.destNonEmpty {
				data, readErr := os.ReadFile(filepath.Join(dst, "existing.txt"))
				require.NoError(t, readErr)
				assert.Equal(t, "destination keep", string(data))
			} else {
				entries, readErr := os.ReadDir(dst)
				require.NoError(t, readErr)
				assert.Empty(t, entries)
			}
			info, statErr := os.Stat(dst)
			require.NoError(t, statErr)
			assert.True(t, info.IsDir())
		})
	}
}

func TestMoveFileSameRootOverwritesMovesDirectoriesAndRejectsRoots(t *testing.T) {
	service, root := writeTestService(t)

	src := filepath.Join(root, "src.txt")
	dst := filepath.Join(root, "dst.txt")
	fsTestWrite(t, src, "source content")
	fsTestWrite(t, dst, "old destination")
	output, err := service.moveFile(context.Background(), src, dst)
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully moved %s to %s", src, dst), output)
	_, statErr := os.Stat(src)
	assert.True(t, os.IsNotExist(statErr))
	data, err := os.ReadFile(dst)
	require.NoError(t, err)
	assert.Equal(t, "source content", string(data))

	dirSrc := filepath.Join(root, "dir-src")
	require.NoError(t, os.MkdirAll(filepath.Join(dirSrc, "nested"), 0o755))
	fsTestWrite(t, filepath.Join(dirSrc, "nested", "file.txt"), "nested content")
	dirDst := filepath.Join(root, "dir-dst")
	output, err = service.moveFile(context.Background(), dirSrc, dirDst)
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully moved %s to %s", dirSrc, dirDst), output)
	_, statErr = os.Stat(dirSrc)
	assert.True(t, os.IsNotExist(statErr))
	data, err = os.ReadFile(filepath.Join(dirDst, "nested", "file.txt"))
	require.NoError(t, err)
	assert.Equal(t, "nested content", string(data))

	missingSrc := filepath.Join(root, "missing.txt")
	_, err = service.moveFile(context.Background(), missingSrc, filepath.Join(root, "where.txt"))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "move_file")
	assert.Contains(t, err.Error(), "Allowed directories")

	missingDestParent := filepath.Join(root, "no-parent", "dst.txt")
	_, err = service.moveFile(context.Background(), dst, missingDestParent)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "destination parent directory")
	_, statErr = os.Stat(filepath.Join(root, "no-parent"))
	assert.True(t, os.IsNotExist(statErr))

	conflictDir := filepath.Join(root, "conflict")
	fsTestWrite(t, filepath.Join(conflictDir, "inside.txt"), "keep")
	conflictFile := filepath.Join(root, "conflict-file.txt")
	fsTestWrite(t, conflictFile, "move me")
	_, err = service.moveFile(context.Background(), conflictFile, conflictDir)
	require.Error(t, err)
	data, err = os.ReadFile(conflictFile)
	require.NoError(t, err)
	assert.Equal(t, "move me", string(data))

	conflictSrcDir := filepath.Join(root, "conflict-src-dir")
	fsTestWrite(t, filepath.Join(conflictSrcDir, "nested.txt"), "new content")
	_, err = service.moveFile(context.Background(), conflictSrcDir, conflictDir)
	require.Error(t, err)
	data, err = os.ReadFile(filepath.Join(conflictSrcDir, "nested.txt"))
	require.NoError(t, err)
	assert.Equal(t, "new content", string(data))

	_, err = service.moveFile(context.Background(), root, conflictFile)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "allowed root")
	_, err = service.moveFile(context.Background(), conflictFile, root)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "allowed root")
	data, err = os.ReadFile(conflictFile)
	require.NoError(t, err)
	assert.Equal(t, "move me", string(data))
}

func TestEditFileExactDiffDryRunAndWriteBack(t *testing.T) {
	service, root := writeTestService(t)
	file := filepath.Join(root, "hello.txt")
	fsTestWrite(t, file, "hello world\n")

	edits := []editOperation{{oldText: "hello world", newText: "hello universe"}}
	want := fmt.Sprintf(
		"```diff\nIndex: %s\n%s\n--- %s\toriginal\n+++ %s\tmodified\n@@ -1 +1 @@\n-hello world\n+hello universe\n```\n\n",
		file, strings.Repeat("=", 68), file, file,
	)

	dryOutput, err := service.editFile(context.Background(), file, edits, true, false)
	require.NoError(t, err)
	assert.Equal(t, want, dryOutput)
	data, err := os.ReadFile(file)
	require.NoError(t, err)
	assert.Equal(t, "hello world\n", string(data))

	realOutput, err := service.editFile(context.Background(), file, edits, false, false)
	require.NoError(t, err)
	assert.Equal(t, want, realOutput)
	data, err = os.ReadFile(file)
	require.NoError(t, err)
	assert.Equal(t, "hello universe\n", string(data))
}

func TestEditFileBacktickFenceGrows(t *testing.T) {
	service, root := writeTestService(t)
	file := filepath.Join(root, "fence.md")
	fsTestWrite(t, file, "```\nhello\n```\n")

	output, err := service.editFile(context.Background(),
		file,
		[]editOperation{{oldText: "hello", newText: "world"}},
		true,
		false,
	)
	require.NoError(t, err)
	assert.True(t, strings.HasPrefix(output, "````diff\n"))
	assert.True(t, strings.HasSuffix(output, "````\n\n"))
	assert.Contains(t, output, "-hello\n+world\n")
}

func TestEditFileSequentialReplaceAllAndMultiMatch(t *testing.T) {
	service, root := writeTestService(t)

	multi := filepath.Join(root, "multi.txt")
	fsTestWrite(t, multi, "foo foo foo\n")
	_, err := service.editFile(context.Background(), multi, []editOperation{{oldText: "foo", newText: "bar"}}, false, false)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "Multiple occurrences of oldText found (3)")
	assert.Contains(t, err.Error(), "replaceAll")
	data, err := os.ReadFile(multi)
	require.NoError(t, err)
	assert.Equal(t, "foo foo foo\n", string(data))

	output, err := service.editFile(context.Background(), multi, []editOperation{{oldText: "foo", newText: "bar"}}, false, true)
	require.NoError(t, err)
	assert.Contains(t, output, "-foo foo foo\n+bar bar bar\n")
	data, err = os.ReadFile(multi)
	require.NoError(t, err)
	assert.Equal(t, "bar bar bar\n", string(data))

	overlap := filepath.Join(root, "overlap.txt")
	fsTestWrite(t, overlap, "aaaa\n")
	_, err = service.editFile(context.Background(), overlap, []editOperation{{oldText: "aa", newText: "X"}}, false, false)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "Multiple occurrences of oldText found (2)")
	data, err = os.ReadFile(overlap)
	require.NoError(t, err)
	assert.Equal(t, "aaaa\n", string(data))

	sequential := filepath.Join(root, "sequential.txt")
	fsTestWrite(t, sequential, "one\ntwo\nthree\n")
	output, err = service.editFile(context.Background(), sequential, []editOperation{
		{oldText: "one", newText: "1"},
		{oldText: "1", newText: "uno"},
	}, false, false)
	require.NoError(t, err)
	assert.Contains(t, output, "-one\n+uno\n")
	data, err = os.ReadFile(sequential)
	require.NoError(t, err)
	assert.Equal(t, "uno\ntwo\nthree\n", string(data))
}

func TestEditFileNoEditsAndNoOpPreserveBytes(t *testing.T) {
	service, root := writeTestService(t)
	file := filepath.Join(root, "mixed.txt")
	mixed := "a\r\nb\nc\rd\n"
	require.NoError(t, os.WriteFile(file, []byte(mixed), 0o644))

	want := fmt.Sprintf(
		"```diff\nIndex: %s\n%s\n```\n\n",
		file, strings.Repeat("=", 68),
	)

	output, err := service.editFile(context.Background(), file, nil, false, false)
	require.NoError(t, err)
	assert.Equal(t, want, output)
	assert.NotContains(t, output, "--- ")
	assert.NotContains(t, output, "@@")

	output, err = service.editFile(context.Background(), file, []editOperation{{oldText: "a", newText: "a"}}, false, false)
	require.NoError(t, err)
	assert.Equal(t, want, output)

	data, err := os.ReadFile(file)
	require.NoError(t, err)
	assert.Equal(t, mixed, string(data))
}

func TestEditFileLineWiseFallback(t *testing.T) {
	tests := []struct {
		name        string
		content     string
		oldText     string
		newText     string
		replaceAll  bool
		wantContent string
	}{
		{
			name:        "indentation example",
			content:     "  alpha\n    beta\n",
			oldText:     "alpha\n  beta",
			newText:     "ALPHA\n    BETA",
			wantContent: "  ALPHA\n    BETA\n",
		},
		{
			name:        "leading-only trim keeps trailing whitespace",
			content:     "  alpha  \n  beta\n",
			oldText:     "alpha\nbeta",
			newText:     " ALPHA   \n  BETA ",
			wantContent: "  ALPHA   \n    BETA \n",
		},
		{
			name:        "new text has more lines than old",
			content:     "  a\n  b\n",
			oldText:     "a\n b",
			newText:     "X\nY\nZ",
			wantContent: "  X\n  Y\n  Z\n",
		},
		{
			name:        "new text ending in newline adds empty replacement line",
			content:     "a\nb\n",
			oldText:     "b  ",
			newText:     "c\n",
			wantContent: "a\nc\n\n",
		},
		{
			name:        "empty new text adds one empty replacement line",
			content:     "a\nb\n",
			oldText:     "b  ",
			newText:     "",
			wantContent: "a\n\n",
		},
		{
			name:        "no trailing newline preserved",
			content:     "  alpha\n  beta",
			oldText:     "alpha\n beta",
			newText:     "ALPHA\nBETA",
			wantContent: "  ALPHA\n  BETA",
		},
		{
			name:        "untouched interior blank line preserved",
			content:     "  alpha\n\n  gamma\n",
			oldText:     "alpha ",
			newText:     "ALPHA",
			wantContent: "  ALPHA\n\n  gamma\n",
		},
		{
			name:        "tab block indent uses tabs",
			content:     "\talpha\n\t\tbeta\n",
			oldText:     "alpha\n  beta",
			newText:     "ALPHA\n    BETA",
			wantContent: "\tALPHA\n\t\t\tBETA\n",
		},
		{
			name:        "non-ascii whitespace uses byte count delta",
			content:     "  alpha\n\u00a0\u00a0beta\n",
			oldText:     "alpha\n \u00a0beta",
			newText:     "ALPHA\n\u00a0\u00a0\u00a0BETA",
			wantContent: "  ALPHA\n     BETA\n",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			service, root := writeTestService(t)
			file := filepath.Join(root, "fallback.txt")
			fsTestWrite(t, file, tc.content)

			_, err := service.editFile(context.Background(),
				file,
				[]editOperation{{oldText: tc.oldText, newText: tc.newText}},
				false,
				tc.replaceAll,
			)
			require.NoError(t, err)
			data, err := os.ReadFile(file)
			require.NoError(t, err)
			assert.Equal(t, tc.wantContent, string(data))
		})
	}
}

func TestEditFileLineWiseReplaceAllAdvancesAndMultiMatch(t *testing.T) {
	service, root := writeTestService(t)
	file := filepath.Join(root, "replace-all.txt")
	fsTestWrite(t, file, "  x\n  y\n  x\n")

	_, err := service.editFile(context.Background(), file, []editOperation{{oldText: "x ", newText: "z"}}, false, false)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "Multiple occurrences of oldText found (2)")
	assert.Contains(t, err.Error(), "replaceAll")

	_, err = service.editFile(context.Background(),
		file,
		[]editOperation{{oldText: "x ", newText: "inserted\nx"}},
		false,
		true,
	)
	require.NoError(t, err)
	data, err := os.ReadFile(file)
	require.NoError(t, err)
	assert.Equal(t, "  inserted\n  x\n  y\n  inserted\n  x\n", string(data))
}

func TestEditFileErrorsAreActionableAndPrivate(t *testing.T) {
	service, root := writeTestService(t)

	spanFile := filepath.Join(root, "span.txt")
	fsTestWrite(t, spanFile, "a\n")
	secretSpan := "SECRET_SPAN_SENTINEL\nsecond\nthird"
	_, err := service.editFile(context.Background(),
		spanFile,
		[]editOperation{{oldText: secretSpan, newText: "x"}},
		false,
		false,
	)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "Cannot apply edit: the original text spans more lines (3) than the file content (1)")
	assert.NotContains(t, err.Error(), "SECRET_SPAN_SENTINEL")

	privacyFile := filepath.Join(root, "privacy.txt")
	fsTestWrite(t, privacyFile, "line\n")
	secretOld := "SECRET_OLD_TEXT_SENTINEL"
	_, err = service.editFile(context.Background(),
		privacyFile,
		[]editOperation{
			{oldText: "line", newText: "LINE"},
			{oldText: secretOld, newText: "x"},
		},
		false,
		false,
	)
	require.Error(t, err)
	message := err.Error()
	assert.Contains(t, message, "Could not find exact match for edit:")
	assert.Contains(t, message, "edit 2")
	assert.Contains(t, message, privacyFile)
	assert.Contains(t, message, "read_file with line numbers")
	assert.Contains(t, message, "re-read the file")
	assert.NotContains(t, message, secretOld)
	data, readErr := os.ReadFile(privacyFile)
	require.NoError(t, readErr)
	assert.Equal(t, "line\n", string(data))

	emptyOld := filepath.Join(root, "empty-old.txt")
	fsTestWrite(t, emptyOld, "x\n")
	_, err = service.editFile(context.Background(), emptyOld, []editOperation{{oldText: "", newText: "y"}}, false, false)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "empty oldText")
	assert.Contains(t, err.Error(), "oldText")
}

func TestEditFileInvalidUTF8MissingAndDirectory(t *testing.T) {
	service, root := writeTestService(t)

	invalid := filepath.Join(root, "invalid.bin")
	invalidBytes := []byte{0xff, 0xfe, 0xfd}
	require.NoError(t, os.WriteFile(invalid, invalidBytes, 0o644))
	_, err := service.editFile(context.Background(), invalid, nil, false, false)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "UTF-8")
	data, readErr := os.ReadFile(invalid)
	require.NoError(t, readErr)
	assert.Equal(t, invalidBytes, data)

	missing := filepath.Join(root, "missing.txt")
	_, err = service.editFile(context.Background(), missing, nil, false, false)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "edit_file")
	assert.Contains(t, err.Error(), missing)
	assert.Contains(t, err.Error(), "Allowed directories")

	dir := filepath.Join(root, "dir")
	require.NoError(t, os.Mkdir(dir, 0o755))
	_, err = service.editFile(context.Background(), dir, nil, false, false)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not a regular file")
}

func TestEditFileLineEndings(t *testing.T) {
	t.Run("crlf preserved and diff normalized", func(t *testing.T) {
		service, root := writeTestService(t)
		file := filepath.Join(root, "crlf.txt")
		require.NoError(t, os.WriteFile(file, []byte("line1\r\nline2\r\n"), 0o644))

		output, err := service.editFile(context.Background(),
			file,
			[]editOperation{{oldText: "line1\nline2", newText: "updated1\nupdated2"}},
			false,
			false,
		)
		require.NoError(t, err)
		assert.NotContains(t, output, "\r")
		assert.Contains(t, output, "-line1\n-line2\n+updated1\n+updated2\n")
		data, err := os.ReadFile(file)
		require.NoError(t, err)
		assert.Equal(t, "updated1\r\nupdated2\r\n", string(data))
	})

	t.Run("lone cr preserved", func(t *testing.T) {
		service, root := writeTestService(t)
		file := filepath.Join(root, "cr.txt")
		require.NoError(t, os.WriteFile(file, []byte("line1\rline2\r"), 0o644))

		_, err := service.editFile(context.Background(),
			file,
			[]editOperation{{oldText: "line1\nline2", newText: "updated1\nupdated2"}},
			false,
			false,
		)
		require.NoError(t, err)
		data, err := os.ReadFile(file)
		require.NoError(t, err)
		assert.Equal(t, "updated1\rupdated2\r", string(data))
	})

	t.Run("missing final newline preserved", func(t *testing.T) {
		service, root := writeTestService(t)
		file := filepath.Join(root, "no-newline.txt")
		fsTestWrite(t, file, "line1\nline2")

		output, err := service.editFile(context.Background(),
			file,
			[]editOperation{{oldText: "line2", newText: "three"}},
			false,
			false,
		)
		require.NoError(t, err)
		assert.Contains(t, output, "\\ No newline at end of file")
		data, err := os.ReadFile(file)
		require.NoError(t, err)
		assert.Equal(t, "line1\nthree", string(data))
	})

	t.Run("actual modification normalizes mixed endings", func(t *testing.T) {
		service, root := writeTestService(t)
		file := filepath.Join(root, "mixed-modify.txt")
		require.NoError(t, os.WriteFile(file, []byte("a\r\nb\nc\r\n"), 0o644))

		_, err := service.editFile(context.Background(),
			file,
			[]editOperation{{oldText: "b", newText: "X"}},
			false,
			false,
		)
		require.NoError(t, err)
		data, err := os.ReadFile(file)
		require.NoError(t, err)
		assert.Equal(t, "a\r\nX\r\nc\r\n", string(data))
	})
}

func TestMoveFileRejectsNestedRootsAndAncestorsInBothOrders(t *testing.T) {
	base := fsTestCanonical(t, t.TempDir())
	work := filepath.Join(base, "work")
	nested := filepath.Join(work, "project")
	deepMiddle := filepath.Join(work, "middle")
	deepNested := filepath.Join(deepMiddle, "deep")
	require.NoError(t, os.MkdirAll(nested, 0o755))
	require.NoError(t, os.MkdirAll(deepNested, 0o755))

	orders := []struct {
		name  string
		roots []string
	}{
		{name: "parent root first", roots: []string{work, nested, deepNested}},
		{name: "nested root first", roots: []string{deepNested, nested, work}},
	}

	for _, order := range orders {
		t.Run(order.name, func(t *testing.T) {
			service := NewService(order.roots)

			t.Run("nested root as source rejected", func(t *testing.T) {
				_, err := service.moveFile(context.Background(), nested, filepath.Join(work, "moved-project"))
				require.Error(t, err)
				assert.Contains(t, err.Error(), "allowed root")
				assert.Contains(t, err.Error(), "Allowed directories")
				_, statErr := os.Stat(nested)
				require.NoError(t, statErr)
				_, statErr = os.Stat(filepath.Join(work, "moved-project"))
				assert.True(t, os.IsNotExist(statErr))
			})

			t.Run("nested root as destination rejected", func(t *testing.T) {
				src := filepath.Join(work, "project-destination-src.txt")
				fsTestWrite(t, src, "keep me")
				_, err := service.moveFile(context.Background(), src, nested)
				require.Error(t, err)
				assert.Contains(t, err.Error(), "allowed root")
				data, readErr := os.ReadFile(src)
				require.NoError(t, readErr)
				assert.Equal(t, "keep me", string(data))
			})

			t.Run("ancestor of nested root rejected", func(t *testing.T) {
				src := filepath.Join(work, "ancestor-source.txt")
				fsTestWrite(t, src, "stay")
				_, err := service.moveFile(context.Background(), deepMiddle, filepath.Join(work, "moved-middle"))
				require.Error(t, err)
				assert.Contains(t, err.Error(), "allowed root")
				assert.Contains(t, err.Error(), "ancestor")
				assert.Contains(t, err.Error(), "Allowed directories")
				_, statErr := os.Stat(deepNested)
				require.NoError(t, statErr)
				_, err = service.moveFile(context.Background(), src, deepMiddle)
				require.Error(t, err)
				assert.Contains(t, err.Error(), "allowed root")
				data, readErr := os.ReadFile(src)
				require.NoError(t, readErr)
				assert.Equal(t, "stay", string(data))
			})

			t.Run("normal moves inside roots still work", func(t *testing.T) {
				src := filepath.Join(work, "normal-src.txt")
				dst := filepath.Join(work, "normal-dst.txt")
				fsTestWrite(t, src, "normal")
				_, err := service.moveFile(context.Background(), src, dst)
				require.NoError(t, err)
				data, readErr := os.ReadFile(dst)
				require.NoError(t, readErr)
				assert.Equal(t, "normal", string(data))

				nestedSrc := filepath.Join(nested, "inside-src.txt")
				nestedDst := filepath.Join(nested, "inside-dst.txt")
				fsTestWrite(t, nestedSrc, "nested")
				_, err = service.moveFile(context.Background(), nestedSrc, nestedDst)
				require.NoError(t, err)
				data, readErr = os.ReadFile(nestedDst)
				require.NoError(t, readErr)
				assert.Equal(t, "nested", string(data))
			})
		})
	}
}

func TestEditFileSequentialFinalNewlineStateTracksCurrentContent(t *testing.T) {
	t.Run("removing final newline then fallback keeps it removed", func(t *testing.T) {
		service, root := writeTestService(t)
		file := filepath.Join(root, "remove-newline.txt")
		fsTestWrite(t, file, "a\nb\n")

		_, err := service.editFile(context.Background(), file, []editOperation{
			{oldText: "b\n", newText: "b"},
			{oldText: "a ", newText: "A"},
		}, false, false)
		require.NoError(t, err)
		data, readErr := os.ReadFile(file)
		require.NoError(t, readErr)
		assert.Equal(t, "A\nb", string(data))
	})

	t.Run("adding final newline then fallback keeps it added", func(t *testing.T) {
		service, root := writeTestService(t)
		file := filepath.Join(root, "add-newline.txt")
		fsTestWrite(t, file, "a\nb")

		_, err := service.editFile(context.Background(), file, []editOperation{
			{oldText: "b", newText: "b\n"},
			{oldText: "a ", newText: "A"},
		}, false, false)
		require.NoError(t, err)
		data, readErr := os.ReadFile(file)
		require.NoError(t, readErr)
		assert.Equal(t, "A\nb\n", string(data))
	})
}

func TestEditWriteBackVerifiesFileIdentityAndDoesNotTruncateOnMismatch(t *testing.T) {
	service, root := writeTestService(t)
	target := filepath.Join(root, "target.txt")
	other := filepath.Join(root, "other.txt")
	fsTestWrite(t, target, "keep existing")
	fsTestWrite(t, other, "other content")

	resolved, err := service.ResolvePath(target, "path")
	require.NoError(t, err)

	otherFile, err := os.Open(other)
	require.NoError(t, err)
	otherInfo, err := otherFile.Stat()
	require.NoError(t, err)
	require.NoError(t, otherFile.Close())

	err = service.writeEditedFile(context.Background(), resolved, target, otherInfo, "should not write")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "changed or was replaced")
	assert.Contains(t, err.Error(), "Re-read the file")
	assert.Contains(t, err.Error(), "Allowed directories")
	data, readErr := os.ReadFile(target)
	require.NoError(t, readErr)
	assert.Equal(t, "keep existing", string(data))

	targetFile, err := openRegularRead(resolved.Root.Handle, resolved.Relative)
	require.NoError(t, err)
	targetInfo, err := targetFile.Stat()
	require.NoError(t, err)
	require.NoError(t, targetFile.Close())

	err = service.writeEditedFile(context.Background(), resolved, target, targetInfo, "updated")
	require.NoError(t, err)
	data, readErr = os.ReadFile(target)
	require.NoError(t, readErr)
	assert.Equal(t, "updated", string(data))
}

func TestEditCheckSameFileRejectsMismatchedInfos(t *testing.T) {
	root := fsTestCanonical(t, t.TempDir())
	first := filepath.Join(root, "first.txt")
	second := filepath.Join(root, "second.txt")
	fsTestWrite(t, first, "first")
	fsTestWrite(t, second, "second")

	firstInfo, err := os.Stat(first)
	require.NoError(t, err)
	secondInfo, err := os.Stat(second)
	require.NoError(t, err)

	require.NoError(t, editCheckSameFile(firstInfo, firstInfo, first))
	err = editCheckSameFile(firstInfo, secondInfo, first)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "changed or was replaced")
	assert.Contains(t, err.Error(), "Re-read the file")
	assert.Error(t, editCheckSameFile(nil, firstInfo, first))
	assert.Error(t, editCheckSameFile(firstInfo, nil, first))
}

func TestEditWriteBackCanceledContextLeavesFileUnchanged(t *testing.T) {
	service, root := writeTestService(t)
	file := filepath.Join(root, "target.txt")
	fsTestWrite(t, file, "keep")

	resolved, err := service.ResolvePath(file, "path")
	require.NoError(t, err)
	fileHandle, err := openRegularRead(resolved.Root.Handle, resolved.Relative)
	require.NoError(t, err)
	info, err := fileHandle.Stat()
	require.NoError(t, err)
	require.NoError(t, fileHandle.Close())

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	err = service.writeEditedFile(ctx, resolved, file, info, "new content")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "canceled")
	data, readErr := os.ReadFile(file)
	require.NoError(t, readErr)
	assert.Equal(t, "keep", string(data))
}

func TestWriteOperationsCanceledAndDeadlineContextLeaveFilesystemUnchanged(t *testing.T) {
	variants := []struct {
		name     string
		makeCtx  func() (context.Context, context.CancelFunc)
		wantWord string
		banWord  string
	}{
		{
			name: "canceled",
			makeCtx: func() (context.Context, context.CancelFunc) {
				ctx, cancel := context.WithCancel(context.Background())
				cancel()
				return ctx, cancel
			},
			wantWord: "canceled",
			banWord:  "deadline",
		},
		{
			name: "deadline exceeded",
			makeCtx: func() (context.Context, context.CancelFunc) {
				return context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
			},
			wantWord: "deadline was exceeded",
			banWord:  "was canceled",
		},
	}

	ops := []struct {
		name      string
		operation string
		setup     func(t *testing.T, root string)
		run       func(service *Service, root string, ctx context.Context) error
		verify    func(t *testing.T, root string)
	}{
		{
			name:      "create_directory",
			operation: "create_directory",
			setup:     func(*testing.T, string) {},
			run: func(service *Service, root string, ctx context.Context) error {
				_, err := service.createDirectory(ctx, filepath.Join(root, "not-created", "nested"))
				return err
			},
			verify: func(t *testing.T, root string) {
				_, statErr := os.Stat(filepath.Join(root, "not-created"))
				assert.True(t, os.IsNotExist(statErr))
			},
		},
		{
			name:      "write_file new target",
			operation: "write_file",
			setup:     func(*testing.T, string) {},
			run: func(service *Service, root string, ctx context.Context) error {
				_, err := service.writeFile(ctx, filepath.Join(root, "not-created.txt"), "payload")
				return err
			},
			verify: func(t *testing.T, root string) {
				_, statErr := os.Stat(filepath.Join(root, "not-created.txt"))
				assert.True(t, os.IsNotExist(statErr))
			},
		},
		{
			name:      "write_file existing target",
			operation: "write_file",
			setup: func(t *testing.T, root string) {
				fsTestWrite(t, filepath.Join(root, "existing.txt"), "original")
			},
			run: func(service *Service, root string, ctx context.Context) error {
				_, err := service.writeFile(ctx, filepath.Join(root, "existing.txt"), "replacement")
				return err
			},
			verify: func(t *testing.T, root string) {
				data, readErr := os.ReadFile(filepath.Join(root, "existing.txt"))
				require.NoError(t, readErr)
				assert.Equal(t, "original", string(data))
			},
		},
		{
			name:      "move_file",
			operation: "move_file",
			setup: func(t *testing.T, root string) {
				fsTestWrite(t, filepath.Join(root, "move-src.txt"), "source")
			},
			run: func(service *Service, root string, ctx context.Context) error {
				_, err := service.moveFile(ctx, filepath.Join(root, "move-src.txt"), filepath.Join(root, "move-dst.txt"))
				return err
			},
			verify: func(t *testing.T, root string) {
				data, readErr := os.ReadFile(filepath.Join(root, "move-src.txt"))
				require.NoError(t, readErr)
				assert.Equal(t, "source", string(data))
				_, statErr := os.Stat(filepath.Join(root, "move-dst.txt"))
				assert.True(t, os.IsNotExist(statErr))
			},
		},
		{
			name:      "edit_file",
			operation: "edit_file",
			setup: func(t *testing.T, root string) {
				fsTestWrite(t, filepath.Join(root, "edit-target.txt"), "original\n")
			},
			run: func(service *Service, root string, ctx context.Context) error {
				_, err := service.editFile(
					ctx,
					filepath.Join(root, "edit-target.txt"),
					[]editOperation{{oldText: "original", newText: "updated"}},
					false,
					false,
				)
				return err
			},
			verify: func(t *testing.T, root string) {
				data, readErr := os.ReadFile(filepath.Join(root, "edit-target.txt"))
				require.NoError(t, readErr)
				assert.Equal(t, "original\n", string(data))
			},
		},
	}

	for _, variant := range variants {
		for _, op := range ops {
			t.Run(fmt.Sprintf("%s/%s", variant.name, op.name), func(t *testing.T) {
				service, root := writeTestService(t)
				op.setup(t, root)
				ctx, cancel := variant.makeCtx()
				defer cancel()
				err := op.run(service, root, ctx)
				require.Error(t, err)
				assert.Contains(t, err.Error(), variant.wantWord)
				assert.NotContains(t, err.Error(), variant.banWord)
				assert.Contains(t, err.Error(), op.operation)
				op.verify(t, root)
			})
		}
	}
}

func TestWriteRegularFileWarnsAfterTruncationFailure(t *testing.T) {
	root := t.TempDir()
	filePath := filepath.Join(root, "target.txt")
	fsTestWrite(t, filePath, "old contents")
	file, err := os.OpenFile(filePath, os.O_WRONLY, 0)
	require.NoError(t, err)
	content := io.MultiReader(
		strings.NewReader("partial"),
		iotest.ErrReader(errors.New("simulated read failure")),
	)
	err = writeRegularFile(file, content)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "after truncating")
	assert.Contains(t, err.Error(), "previous file contents may already have been lost")
	assert.Contains(t, err.Error(), "verify or restore")
	require.NoError(t, file.Close())
	data, readErr := os.ReadFile(filePath)
	require.NoError(t, readErr)
	assert.Equal(t, "partial", string(data))
}

func TestEditWriteBackRemovedTargetIsNotRecreated(t *testing.T) {
	service, root := writeTestService(t)
	target := filepath.Join(root, "removed.txt")
	fsTestWrite(t, target, "original")

	resolved, err := service.ResolvePath(target, "path")
	require.NoError(t, err)
	readHandle, err := openRegularRead(resolved.Root.Handle, resolved.Relative)
	require.NoError(t, err)
	readInfo, err := readHandle.Stat()
	require.NoError(t, err)
	require.NoError(t, readHandle.Close())
	require.NoError(t, os.Remove(target))

	err = service.writeEditedFile(context.Background(), resolved, target, readInfo, "new content")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "no longer exists")
	assert.Contains(t, err.Error(), "Re-read the file")
	_, statErr := os.Stat(target)
	assert.True(t, os.IsNotExist(statErr))
}
