//go:build unix

package filesystem

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func fsReadTestRootService(t *testing.T) (string, *Service) {
	t.Helper()
	root := fsTestCanonical(t, t.TempDir())
	return root, NewService([]string{root})
}

func fsReadTestIntPtr(value int) *int {
	return &value
}

func fsReadTestPadRight(value string, width int) string {
	if len(value) >= width {
		return value
	}
	return fmt.Sprintf("%s%s", value, strings.Repeat(" ", width-len(value)))
}

func fsReadTestPadLeft(value string, width int) string {
	if len(value) >= width {
		return value
	}
	return fmt.Sprintf("%s%s", strings.Repeat(" ", width-len(value)), value)
}

var fsReadTestTimestampPattern = regexp.MustCompile(`^[A-Z][a-z]{2} [A-Z][a-z]{2} [0-9]{2} [0-9]{4} [0-9]{2}:[0-9]{2}:[0-9]{2} [+-][0-9]{2}:[0-9]{2}$`)

func TestReadOperationsListAllowedDirectories(t *testing.T) {
	emptyService := NewService(nil)
	output, err := emptyService.listAllowedDirectories(context.Background())
	require.NoError(t, err)
	assert.Equal(t, "Allowed directories list is empty!", output)

	base := t.TempDir()
	firstDir := filepath.Join(base, "first")
	secondDir := filepath.Join(base, "second")
	require.NoError(t, os.MkdirAll(firstDir, 0o755))
	require.NoError(t, os.MkdirAll(secondDir, 0o755))

	service := NewService([]string{firstDir, secondDir})
	output, err = service.listAllowedDirectories(context.Background())
	require.NoError(t, err)
	expected := fmt.Sprintf(
		"Allowed directories:\n%s\n%s",
		fsTestCanonical(t, firstDir),
		fsTestCanonical(t, secondDir),
	)
	assert.Equal(t, expected, output)
	assert.False(t, strings.HasSuffix(output, "\n"))
}

func TestReadOperationsListDirectory(t *testing.T) {
	root, service := fsReadTestRootService(t)
	base := filepath.Dir(root)
	outsideFile := filepath.Join(base, "outside.txt")
	fsTestWrite(t, outsideFile, "secret")
	outsideFile = fsTestCanonical(t, outsideFile)

	require.NoError(t, os.MkdirAll(filepath.Join(root, "sub"), 0o755))
	fsTestWrite(t, filepath.Join(root, "note.txt"), "hello")
	fsTestWrite(t, filepath.Join(root, ".hidden"), "hidden")
	invalidName := "bad-\xff"
	fsTestWrite(t, filepath.Join(root, invalidName), "x")
	fsTestSymlink(t, "note.txt", filepath.Join(root, "link-file"))
	fsTestSymlink(t, "sub", filepath.Join(root, "link-dir"))
	fsTestSymlink(t, "missing-target", filepath.Join(root, "dangling"))
	fsTestSymlink(t, outsideFile, filepath.Join(root, "escaping"))
	fsTestFIFO(t, filepath.Join(root, "pipe"))

	rawNames := fsTestRawDirNames(t, root)
	expectedLines := make([]string, 0, len(rawNames))
	for _, rawName := range rawNames {
		displayName := rawName
		if rawName == invalidName {
			displayName = strings.ToValidUTF8(rawName, "\uFFFD")
		}
		if rawName == "sub" || rawName == "link-dir" {
			expectedLines = append(expectedLines, fmt.Sprintf("[DIR] %s", displayName))
		} else {
			expectedLines = append(expectedLines, fmt.Sprintf("[FILE] %s", displayName))
		}
	}

	var output string
	err := fsTestRunWithTimeout(t, 5*time.Second, func() error {
		var callErr error
		output, callErr = service.listDirectory(context.Background(), root)
		return callErr
	})
	require.NoError(t, err)
	assert.Equal(t, strings.Join(expectedLines, "\n"), output)

	emptyOutput, err := service.listDirectory(context.Background(), filepath.Join(root, "sub"))
	require.NoError(t, err)
	assert.Equal(t, "", emptyOutput)

	_, err = service.listDirectory(context.Background(), filepath.Join(root, "note.txt"))
	require.Error(t, err)
	assert.Contains(t, err.Error(), toolListDirectory)
	assert.Contains(t, err.Error(), "for path ")
	assert.Contains(t, err.Error(), "not a directory")

	_, err = service.listDirectory(context.Background(), outsideFile)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "Allowed directories:")
	assert.Contains(t, err.Error(), root)

	_, err = service.listDirectory(context.Background(), filepath.Join(root, "missing-dir"))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "path")
}

func TestReadOperationsListDirectoryWithSizes(t *testing.T) {
	root, service := fsReadTestRootService(t)
	base := filepath.Dir(root)
	outsideFile := filepath.Join(base, "outside.txt")
	fsTestWrite(t, outsideFile, "secret")
	outsideFile = fsTestCanonical(t, outsideFile)

	longName := strings.Repeat("x", 35)
	require.NoError(t, os.MkdirAll(filepath.Join(root, "alpha"), 0o755))
	fsTestWrite(t, filepath.Join(root, "b.txt"), "hello")
	fsTestWrite(t, filepath.Join(root, longName), strings.Repeat("z", 500))
	fsTestSymlink(t, "missing-target", filepath.Join(root, "dangling"))
	fsTestSymlink(t, outsideFile, filepath.Join(root, "escaping"))
	fsTestSymlink(t, "b.txt", filepath.Join(root, "inroot-link"))

	var expected strings.Builder
	_, _ = fmt.Fprintf(&expected, "[DIR]  %s\n", fsReadTestPadRight("alpha", 30))
	fileLines := []struct {
		name string
		size string
	}{
		{name: "b.txt", size: "5 bytes"},
		{name: "dangling", size: "0 bytes"},
		{name: "escaping", size: "0 bytes"},
		{name: "inroot-link", size: "5 bytes"},
		{name: longName, size: "500 bytes"},
	}
	for _, fileLine := range fileLines {
		_, _ = fmt.Fprintf(
			&expected,
			"[FILE] %s %s\n",
			fsReadTestPadRight(fileLine.name, 30),
			fsReadTestPadLeft(fileLine.size, 10),
		)
	}
	expected.WriteString("\nTotal: 5 files, 1 directories\nTotal size: 510 bytes\n")

	output, err := service.listDirectoryWithSizes(context.Background(), root)
	require.NoError(t, err)
	assert.Equal(t, expected.String(), output)
	assert.Contains(t, output, fmt.Sprintf("[FILE] %s %s\n", longName, fsReadTestPadLeft("500 bytes", 10)))

	emptyDir := filepath.Join(root, "empty")
	require.NoError(t, os.MkdirAll(emptyDir, 0o755))
	emptyOutput, err := service.listDirectoryWithSizes(context.Background(), emptyDir)
	require.NoError(t, err)
	assert.Equal(t, "\nTotal: 0 files, 0 directories\nTotal size: 0 bytes\n", emptyOutput)

	_, err = service.listDirectoryWithSizes(context.Background(), filepath.Join(root, "b.txt"))
	require.Error(t, err)
	assert.Contains(t, err.Error(), toolListDirectoryWithSizes)
	assert.Contains(t, err.Error(), "not a directory")
}

func TestReadOperationsDirectoryTree(t *testing.T) {
	root, service := fsReadTestRootService(t)
	require.NoError(t, os.MkdirAll(filepath.Join(root, "empty"), 0o755))
	require.NoError(t, os.MkdirAll(filepath.Join(root, "sub"), 0o755))
	fsTestWrite(t, filepath.Join(root, "sub", "inner.txt"), "inner")
	fsTestWrite(t, filepath.Join(root, "top.txt"), "top")
	fsTestSymlink(t, ".", filepath.Join(root, "cycle"))

	rawNames := fsTestRawDirNames(t, root)
	buildExpected := func(depthOne bool) string {
		parts := make([]string, 0, len(rawNames))
		for _, rawName := range rawNames {
			name := fmt.Sprintf("%q", rawName)
			switch rawName {
			case "empty", "cycle":
				parts = append(parts, fmt.Sprintf(
					"  {\n    \"children\": [],\n    \"name\": %s,\n    \"type\": \"directory\"\n  }",
					name,
				))
			case "sub":
				if depthOne {
					parts = append(parts, fmt.Sprintf(
						"  {\n    \"children\": [],\n    \"name\": %s,\n    \"type\": \"directory\"\n  }",
						name,
					))
					continue
				}
				parts = append(parts, fmt.Sprintf(
					"  {\n    \"children\": [\n      {\n        \"name\": \"inner.txt\",\n        \"type\": \"file\"\n      }\n    ],\n    \"name\": %s,\n    \"type\": \"directory\"\n  }",
					name,
				))
			case "top.txt":
				parts = append(parts, fmt.Sprintf(
					"  {\n    \"name\": %s,\n    \"type\": \"file\"\n  }",
					name,
				))
			default:
				t.Fatalf("unexpected entry %q", rawName)
			}
		}
		return fmt.Sprintf("[\n%s\n]", strings.Join(parts, ",\n"))
	}

	var output string
	err := fsTestRunWithTimeout(t, 5*time.Second, func() error {
		var callErr error
		output, callErr = service.directoryTree(context.Background(), root, nil)
		return callErr
	})
	require.NoError(t, err)
	assert.Equal(t, buildExpected(false), output)
	assert.False(t, strings.HasSuffix(output, "\n"))

	depthOneOutput, err := service.directoryTree(context.Background(), root, fsReadTestIntPtr(1))
	require.NoError(t, err)
	assert.Equal(t, buildExpected(true), depthOneOutput)
	assert.NotContains(t, depthOneOutput, "inner.txt")

	zeroDepthOutput, err := service.directoryTree(context.Background(), root, fsReadTestIntPtr(0))
	require.Error(t, err)
	assert.Empty(t, zeroDepthOutput)
	assert.Contains(t, err.Error(), "Could not find any entries")

	_, err = service.directoryTree(context.Background(), filepath.Join(root, "empty"), nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "Could not find any entries")

	_, err = service.directoryTree(context.Background(), filepath.Join(root, "top.txt"), nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "Root path must be a directory")

	_, err = service.directoryTree(context.Background(), filepath.Join(root, "missing"), nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "path")
}

func TestReadOperationsDirectoryTreeLossyName(t *testing.T) {
	root, service := fsReadTestRootService(t)
	fsTestWrite(t, filepath.Join(root, "bad-\xff"), "x")

	output, err := service.directoryTree(context.Background(), root, nil)
	require.NoError(t, err)
	expected := "[\n  {\n    \"name\": \"bad-\uFFFD\",\n    \"type\": \"file\"\n  }\n]"
	assert.Equal(t, expected, output)
}

func TestReadOperationsDirectorySize(t *testing.T) {
	root, service := fsReadTestRootService(t)
	fsTestWrite(t, filepath.Join(root, "five-hundred.bin"), strings.Repeat("a", 500))

	humanOutput, err := service.directorySize(context.Background(), root, readOutputFormatHumanReadable)
	require.NoError(t, err)
	assert.Equal(t, "500 bytes", humanOutput)

	bytesOutput, err := service.directorySize(context.Background(), root, readOutputFormatBytes)
	require.NoError(t, err)
	assert.Equal(t, "500", bytesOutput)

	defaultOutput, err := service.directorySize(context.Background(), root, "")
	require.NoError(t, err)
	assert.Equal(t, "500 bytes", defaultOutput)

	emptyDir := filepath.Join(root, "empty")
	require.NoError(t, os.MkdirAll(emptyDir, 0o755))
	emptyHuman, err := service.directorySize(context.Background(), emptyDir, readOutputFormatHumanReadable)
	require.NoError(t, err)
	assert.Equal(t, "0 bytes", emptyHuman)
	emptyBytes, err := service.directorySize(context.Background(), emptyDir, readOutputFormatBytes)
	require.NoError(t, err)
	assert.Equal(t, "0", emptyBytes)

	base := filepath.Dir(root)
	outsideFile := filepath.Join(base, "outside.bin")
	fsTestWrite(t, outsideFile, strings.Repeat("b", 200))
	outsideFile = fsTestCanonical(t, outsideFile)

	symlinkRoot := filepath.Join(base, "symlink-root")
	require.NoError(t, os.MkdirAll(symlinkRoot, 0o755))
	fsTestWrite(t, filepath.Join(symlinkRoot, "a.bin"), strings.Repeat("c", 100))
	fsTestSymlink(t, "a.bin", filepath.Join(symlinkRoot, "link-file"))
	fsTestSymlink(t, "missing", filepath.Join(symlinkRoot, "dangling"))
	fsTestSymlink(t, outsideFile, filepath.Join(symlinkRoot, "escaping"))
	fsTestSymlink(t, ".", filepath.Join(symlinkRoot, "cycle"))
	symlinkService := NewService([]string{symlinkRoot})
	symlinkCanonical := fsTestCanonical(t, symlinkRoot)

	var symlinkOutput string
	err = fsTestRunWithTimeout(t, 5*time.Second, func() error {
		var callErr error
		symlinkOutput, callErr = symlinkService.directorySize(context.Background(), symlinkCanonical, readOutputFormatHumanReadable)
		return callErr
	})
	require.NoError(t, err)
	assert.Equal(t, "200 bytes", symlinkOutput)

	_, err = service.directorySize(context.Background(), filepath.Join(root, "five-hundred.bin"), readOutputFormatHumanReadable)
	require.Error(t, err)
	assert.Contains(t, err.Error(), toolDirectorySize)
	assert.Contains(t, err.Error(), "not a directory")

	_, err = service.directorySize(context.Background(), filepath.Join(root, "missing"), readOutputFormatHumanReadable)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "root_path")

	_, err = service.directorySize(context.Background(), outsideFile, readOutputFormatHumanReadable)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "Allowed directories:")

	_, err = service.directorySize(context.Background(), root, "binary")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "output_format")
}

func TestReadOperationsGetFileInfo(t *testing.T) {
	root, service := fsReadTestRootService(t)
	filePath := filepath.Join(root, "note.txt")
	fsTestWrite(t, filePath, "hello")
	osInfo, err := os.Stat(filePath)
	require.NoError(t, err)

	output, err := service.getFileInfo(context.Background(), filePath)
	require.NoError(t, err)
	assert.True(t, strings.HasSuffix(output, "\n"))
	lines := strings.Split(output, "\n")
	require.Len(t, lines, 8)
	assert.Equal(t, "", lines[7])
	assert.Equal(t, "size: 5", lines[0])
	assert.True(t, strings.HasPrefix(lines[1], "created: "))
	assert.Equal(t, fmt.Sprintf("modified: %s", formatTimestamp(osInfo.ModTime())), lines[2])
	assert.True(t, strings.HasPrefix(lines[3], "accessed: "))
	assert.Equal(t, "isDirectory: false", lines[4])
	assert.Equal(t, "isFile: true", lines[5])
	assert.Equal(t, fmt.Sprintf("permissions: 0%o", osInfo.Mode().Perm()), lines[6])
	if created := strings.TrimPrefix(lines[1], "created: "); created != "" {
		assert.Regexp(t, fsReadTestTimestampPattern, created)
	}
	if modified := strings.TrimPrefix(lines[2], "modified: "); modified != "" {
		assert.Regexp(t, fsReadTestTimestampPattern, modified)
	}
	if accessed := strings.TrimPrefix(lines[3], "accessed: "); accessed != "" {
		assert.Regexp(t, fsReadTestTimestampPattern, accessed)
	}

	rootOutput, err := service.getFileInfo(context.Background(), root)
	require.NoError(t, err)
	rootLines := strings.Split(rootOutput, "\n")
	require.Len(t, rootLines, 8)
	assert.Equal(t, "isDirectory: true", rootLines[4])
	assert.Equal(t, "isFile: false", rootLines[5])

	alias := filepath.Join(root, "alias")
	fsTestSymlink(t, "note.txt", alias)
	aliasOutput, err := service.getFileInfo(context.Background(), alias)
	require.NoError(t, err)
	aliasLines := strings.Split(aliasOutput, "\n")
	require.Len(t, aliasLines, 8)
	assert.Equal(t, "size: 5", aliasLines[0])
	assert.Equal(t, "isFile: true", aliasLines[5])

	pipe := filepath.Join(root, "pipe")
	fsTestFIFO(t, pipe)
	var pipeOutput string
	err = fsTestRunWithTimeout(t, 5*time.Second, func() error {
		var callErr error
		pipeOutput, callErr = service.getFileInfo(context.Background(), pipe)
		return callErr
	})
	require.NoError(t, err)
	pipeLines := strings.Split(pipeOutput, "\n")
	require.Len(t, pipeLines, 8)
	assert.Equal(t, "created: ", pipeLines[1])
	assert.Equal(t, "isDirectory: false", pipeLines[4])
	assert.Equal(t, "isFile: false", pipeLines[5])
	assert.True(t, strings.HasPrefix(pipeLines[6], "permissions: 0"))

	_, err = service.getFileInfo(context.Background(), filepath.Join(root, "missing"))
	require.Error(t, err)
	assert.Contains(t, err.Error(), toolGetFileInfo)
	assert.Contains(t, err.Error(), "Allowed directories:")

	base := filepath.Dir(root)
	outsideFile := filepath.Join(base, "outside.txt")
	fsTestWrite(t, outsideFile, "secret")
	_, err = service.getFileInfo(context.Background(), outsideFile)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "Allowed directories:")
}

func TestReadOperationsReadFileRawAndGolden(t *testing.T) {
	root, service := fsReadTestRootService(t)
	rawContent := "\xEF\xBB\xBFhello\r\nworld\x00!"
	rawPath := filepath.Join(root, "raw.txt")
	fsTestWrite(t, rawPath, rawContent)

	output, err := service.readTextFile(context.Background(), rawPath, false)
	require.NoError(t, err)
	assert.Equal(t, rawContent, output)

	var thousandLines strings.Builder
	for i := 1; i <= 1000; i++ {
		_, _ = fmt.Fprintf(&thousandLines, "line%d\n", i)
	}
	thousandPath := filepath.Join(root, "thousand.txt")
	fsTestWrite(t, thousandPath, thousandLines.String())

	numbered, err := service.readTextFile(context.Background(), thousandPath, true)
	require.NoError(t, err)
	assert.Contains(t, numbered, "     1 | line1")
	assert.Contains(t, numbered, "   999 | line999")
	assert.Contains(t, numbered, "  1000 | line1000")
	assert.Equal(t, 1000, len(strings.Split(numbered, "\n")))
	assert.False(t, strings.HasSuffix(numbered, "\n"))
}

func TestReadOperationsReadFileNumberedLineEndings(t *testing.T) {
	root, service := fsReadTestRootService(t)
	cases := []struct {
		name    string
		content string
		want    string
	}{
		{name: "empty", content: "", want: ""},
		{name: "single line", content: "single", want: "     1 | single"},
		{name: "trailing newline suppressed", content: "line1\nline2\n", want: "     1 | line1\n     2 | line2"},
		{name: "two blank lines", content: "\n\n", want: "     1 | \n     2 | "},
		{name: "single blank line", content: "\n", want: "     1 | "},
		{name: "crlf strips one cr", content: "a\r\nb\r\n", want: "     1 | a\n     2 | b"},
		{name: "double cr before lf strips one", content: "a\r\r\nb", want: "     1 | a\r\n     2 | b"},
		{name: "final lone cr remains", content: "a\r\nb\r", want: "     1 | a\n     2 | b\r"},
		{name: "lone cr in middle remains", content: "a\rb\nc", want: "     1 | a\rb\n     2 | c"},
		{name: "empty line between lines", content: "a\n\nb\n", want: "     1 | a\n     2 | \n     3 | b"},
	}
	for i, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(root, fmt.Sprintf("numbered-%d.txt", i))
			fsTestWrite(t, path, tc.content)
			output, err := service.readTextFile(context.Background(), path, true)
			require.NoError(t, err)
			assert.Equal(t, tc.want, output)
		})
	}
}

func TestReadOperationsReadFileErrorsAndSymlinks(t *testing.T) {
	root, service := fsReadTestRootService(t)
	require.NoError(t, os.MkdirAll(filepath.Join(root, "sub"), 0o755))
	filePath := filepath.Join(root, "data.txt")
	fsTestWrite(t, filePath, "data\n")
	badPath := filepath.Join(root, "bad.bin")
	fsTestWrite(t, badPath, "\xff\xfe")
	alias := filepath.Join(root, "alias.txt")
	fsTestSymlink(t, "data.txt", alias)
	dangling := filepath.Join(root, "dangling.txt")
	fsTestSymlink(t, "missing", dangling)

	output, err := service.readTextFile(context.Background(), alias, false)
	require.NoError(t, err)
	assert.Equal(t, "data\n", output)

	numbered, err := service.readTextFile(context.Background(), alias, true)
	require.NoError(t, err)
	assert.Equal(t, "     1 | data", numbered)

	base := filepath.Dir(root)
	outsideFile := filepath.Join(base, "outside.txt")
	fsTestWrite(t, outsideFile, "secret")
	escape := filepath.Join(root, "escape.txt")
	fsTestSymlink(t, outsideFile, escape)

	for _, numberedMode := range []bool{false, true} {
		_, err = service.readTextFile(context.Background(), badPath, numberedMode)
		require.Error(t, err)
		assert.Contains(t, err.Error(), toolReadFile)
		assert.Contains(t, err.Error(), "for path ")
		assert.Contains(t, err.Error(), "UTF-8")
		assert.NotContains(t, err.Error(), "\xff\xfe")
	}

	_, err = service.readTextFile(context.Background(), filepath.Join(root, "sub"), false)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "regular file")

	_, err = service.readTextFile(context.Background(), escape, false)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "Allowed directories:")

	_, err = service.readTextFile(context.Background(), dangling, false)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "Allowed directories:")

	_, err = service.readTextFile(context.Background(), filepath.Join(root, "missing.txt"), false)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "Allowed directories:")

	_, err = service.readTextFile(context.Background(), outsideFile, false)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "Allowed directories:")
}

func TestReadOperationsContentToolsRejectDirectories(t *testing.T) {
	root, service := fsReadTestRootService(t)
	subDir := filepath.Join(root, "sub")
	require.NoError(t, os.MkdirAll(subDir, 0o755))

	operations := []struct {
		name string
		run  func() error
	}{
		{name: toolReadFile, run: func() error {
			_, err := service.readTextFile(context.Background(), subDir, false)
			return err
		}},
		{name: toolHeadFile, run: func() error {
			_, err := service.headFile(context.Background(), subDir, 1)
			return err
		}},
		{name: toolTailFile, run: func() error {
			_, err := service.tailFile(context.Background(), subDir, 1)
			return err
		}},
		{name: toolReadFileLines, run: func() error {
			_, err := service.readFileLines(context.Background(), subDir, 0, nil)
			return err
		}},
	}
	for _, operation := range operations {
		t.Run(operation.name, func(t *testing.T) {
			err := operation.run()
			require.Error(t, err)
			assert.Contains(t, err.Error(), operation.name)
			assert.Contains(t, err.Error(), "regular file")
			assert.Contains(t, err.Error(), "Allowed directories:")
		})
	}
}

func TestReadOperationsReadMultipleFiles(t *testing.T) {
	root, service := fsReadTestRootService(t)
	require.NoError(t, os.MkdirAll(filepath.Join(root, "sub"), 0o755))
	fileA := filepath.Join(root, "a.txt")
	fileB := filepath.Join(root, "b.txt")
	emptyFile := filepath.Join(root, "empty.txt")
	badFile := filepath.Join(root, "bad.bin")
	fsTestWrite(t, fileA, "alpha\n")
	fsTestWrite(t, fileB, "beta")
	fsTestWrite(t, emptyFile, "")
	fsTestWrite(t, badFile, "\xff\xfe")
	rawA := fsTestRawPath(root, "sub", "..", "a.txt")

	emptyOutput, err := service.readMultipleFiles(context.Background(), nil)
	require.NoError(t, err)
	assert.Equal(t, "", emptyOutput)
	emptyOutput, err = service.readMultipleFiles(context.Background(), []string{})
	require.NoError(t, err)
	assert.Equal(t, "", emptyOutput)

	missingPath := filepath.Join(root, "missing.txt")
	paths := []string{
		rawA,
		missingPath,
		fileB,
		badFile,
		filepath.Join(root, "sub"),
		emptyFile,
	}
	output, err := service.readMultipleFiles(context.Background(), paths)
	require.NoError(t, err)
	sections := strings.Split(output, "\n---\n")
	require.Len(t, sections, len(paths))

	assert.Equal(t, fmt.Sprintf("%s:\nalpha\n\n", rawA), sections[0])
	assert.NotEqual(t, fileA, rawA)
	assert.Contains(t, sections[0], rawA)

	assert.True(t, strings.HasPrefix(sections[1], fmt.Sprintf("%s: Error - ", missingPath)))
	assert.Contains(t, sections[1], toolReadMultipleFiles)
	assert.Contains(t, sections[1], "paths[1]")
	assert.Contains(t, sections[1], "Allowed directories:")

	assert.Equal(t, fmt.Sprintf("%s:\nbeta\n", fileB), sections[2])

	assert.True(t, strings.HasPrefix(sections[3], fmt.Sprintf("%s: Error - ", badFile)))
	assert.Contains(t, sections[3], "UTF-8")
	assert.Contains(t, sections[3], "paths[3]")

	assert.True(t, strings.HasPrefix(sections[4], fmt.Sprintf("%s: Error - ", filepath.Join(root, "sub"))))
	assert.Contains(t, sections[4], "regular file")
	assert.Contains(t, sections[4], "paths[4]")

	assert.Equal(t, fmt.Sprintf("%s:\n\n", emptyFile), sections[5])

	emptyPathOutput, err := service.readMultipleFiles(context.Background(), []string{""})
	require.NoError(t, err)
	assert.True(t, strings.HasPrefix(emptyPathOutput, ": Error - "))
	assert.Contains(t, emptyPathOutput, "paths[0]")
}

func TestReadOperationsSymlinkTargets(t *testing.T) {
	root, service := fsReadTestRootService(t)
	filePath := filepath.Join(root, "data.txt")
	fsTestWrite(t, filePath, "line1\nline2\n")
	alias := filepath.Join(root, "alias.txt")
	fsTestSymlink(t, "data.txt", alias)

	headOutput, err := service.headFile(context.Background(), alias, 1)
	require.NoError(t, err)
	assert.Equal(t, "line1\n", headOutput)

	tailOutput, err := service.tailFile(context.Background(), alias, 1)
	require.NoError(t, err)
	assert.Equal(t, "line2\n", tailOutput)

	linesOutput, err := service.readFileLines(context.Background(), alias, 1, nil)
	require.NoError(t, err)
	assert.Equal(t, "line2\n", linesOutput)

	multipleOutput, err := service.readMultipleFiles(context.Background(), []string{alias})
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("%s:\nline1\nline2\n\n", alias), multipleOutput)
}

func TestReadOperationsHeadFile(t *testing.T) {
	root, service := fsReadTestRootService(t)
	cases := []struct {
		name    string
		content string
		lines   int
		want    string
	}{
		{name: "empty file", content: "", lines: 5, want: ""},
		{name: "zero lines", content: "a\nb\n", lines: 0, want: ""},
		{name: "all lines", content: "line1\nline2\nline3\n", lines: 10, want: "line1\nline2\nline3\n"},
		{name: "exact lines", content: "line1\nline2\n", lines: 2, want: "line1\nline2\n"},
		{name: "first line", content: "line1\nline2\n", lines: 1, want: "line1\n"},
		{name: "partial final line", content: "line1\nline2", lines: 2, want: "line1\nline2"},
		{name: "partial final line fewer", content: "line1\nline2", lines: 1, want: "line1\n"},
		{name: "crlf preserved", content: "a\r\nb\r\nc\r\n", lines: 2, want: "a\r\nb\r\n"},
		{name: "lone cr preserved", content: "a\rb\nc", lines: 1, want: "a\rb\n"},
		{name: "lossy utf8", content: "bad\xff\nok\n", lines: 1, want: "bad\uFFFD\n"},
	}
	for i, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(root, fmt.Sprintf("head-%d.txt", i))
			fsTestWrite(t, path, tc.content)
			output, err := service.headFile(context.Background(), path, tc.lines)
			require.NoError(t, err)
			assert.Equal(t, tc.want, output)
		})
	}
}

func TestReadOperationsTailFile(t *testing.T) {
	root, service := fsReadTestRootService(t)
	cases := []struct {
		name    string
		content string
		lines   int
		want    string
	}{
		{name: "empty file", content: "", lines: 3, want: ""},
		{name: "zero lines", content: "a\nb\n", lines: 0, want: ""},
		{name: "newline terminated one", content: "a\nb\n", lines: 1, want: "b\n"},
		{name: "newline terminated two", content: "a\nb\n", lines: 2, want: "a\nb\n"},
		{name: "above count newline", content: "a\nb\n", lines: 5, want: "a\nb\n"},
		{name: "no trailing newline two", content: "line1\nline2\nline3", lines: 2, want: "line2\nline3"},
		{name: "no trailing newline one", content: "line1\nline2\nline3", lines: 1, want: "line3"},
		{name: "partial final counts", content: "a\nb", lines: 1, want: "b"},
		{name: "partial final with rest", content: "a\nb\nc", lines: 2, want: "b\nc"},
		{name: "single newline file", content: "\n", lines: 1, want: "\n"},
		{name: "two newline file", content: "\n\n", lines: 1, want: "\n"},
		{name: "crlf with trailing newline", content: "line1\r\nline2\r\nline3\r\n", lines: 2, want: "line2\r\nline3\r\n"},
		{name: "crlf no trailing newline", content: "line1\r\nline2\r\nline3", lines: 2, want: "line2\r\nline3"},
		{name: "lone cr preserved", content: "a\rb\nc\r", lines: 1, want: "c\r"},
		{name: "lossy utf8", content: "ok\nbad\xff\n", lines: 1, want: "bad\uFFFD\n"},
	}
	for i, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(root, fmt.Sprintf("tail-%d.txt", i))
			fsTestWrite(t, path, tc.content)
			output, err := service.tailFile(context.Background(), path, tc.lines)
			require.NoError(t, err)
			assert.Equal(t, tc.want, output)
		})
	}
}

func TestReadOperationsReadFileLines(t *testing.T) {
	root, service := fsReadTestRootService(t)
	cases := []struct {
		name    string
		content string
		offset  int
		limit   *int
		want    string
	}{
		{name: "empty file", content: "", offset: 0, limit: nil, want: ""},
		{name: "limit zero", content: "a\nb\n", offset: 0, limit: fsReadTestIntPtr(0), want: ""},
		{name: "offset at eof", content: "line1\nline2\nline3\n", offset: 3, limit: nil, want: ""},
		{name: "offset past eof", content: "line1\nline2\nline3\n", offset: 10, limit: nil, want: ""},
		{name: "offset and limit", content: "line1\nline2\nline3\nline4\nline5\n", offset: 1, limit: fsReadTestIntPtr(2), want: "line2\nline3\n"},
		{name: "offset no limit", content: "line1\nline2\nline3\nline4\nline5\n", offset: 1, limit: nil, want: "line2\nline3\nline4\nline5\n"},
		{name: "stopping at eof no newline", content: "line1\nline2\nline3\nline4", offset: 2, limit: fsReadTestIntPtr(2), want: "line3\nline4"},
		{name: "stopping at eof with newline", content: "line1\nline2\nline3\nline4\n", offset: 2, limit: fsReadTestIntPtr(2), want: "line3\nline4\n"},
		{name: "single first line", content: "line1\nline2\n", offset: 0, limit: fsReadTestIntPtr(1), want: "line1\n"},
		{name: "crlf preserved", content: "line1\r\nline2\r\nline3\r\n", offset: 1, limit: fsReadTestIntPtr(1), want: "line2\r\n"},
		{name: "partial final line", content: "a\nb\nc", offset: 1, limit: fsReadTestIntPtr(5), want: "b\nc"},
		{name: "lossy utf8", content: "ok\nbad\xff\n", offset: 1, limit: nil, want: "bad\uFFFD\n"},
		{name: "lone cr preserved", content: "a\r\nb\rc\n", offset: 1, limit: fsReadTestIntPtr(1), want: "b\rc\n"},
		{name: "one line file with newline", content: "a\n", offset: 0, limit: fsReadTestIntPtr(1), want: "a\n"},
		{name: "one line file offset one", content: "a\n", offset: 1, limit: nil, want: ""},
	}
	for i, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(root, fmt.Sprintf("lines-%d.txt", i))
			fsTestWrite(t, path, tc.content)
			output, err := service.readFileLines(context.Background(), path, tc.offset, tc.limit)
			require.NoError(t, err)
			assert.Equal(t, tc.want, output)
		})
	}
}

func TestReadOperationsSpecialFilesDoNotBlock(t *testing.T) {
	root, service := fsReadTestRootService(t)
	regularPath := filepath.Join(root, "regular.txt")
	fsTestWrite(t, regularPath, "ok")
	pipe := filepath.Join(root, "pipe")
	fsTestFIFO(t, pipe)

	const timeout = 5 * time.Second

	var listOutput string
	err := fsTestRunWithTimeout(t, timeout, func() error {
		var callErr error
		listOutput, callErr = service.listDirectory(context.Background(), root)
		return callErr
	})
	require.NoError(t, err)
	assert.Contains(t, listOutput, "[FILE] pipe")

	var sizedOutput string
	err = fsTestRunWithTimeout(t, timeout, func() error {
		var callErr error
		sizedOutput, callErr = service.listDirectoryWithSizes(context.Background(), root)
		return callErr
	})
	require.NoError(t, err)
	assert.Contains(t, sizedOutput, "[FILE] pipe")

	var treeOutput string
	err = fsTestRunWithTimeout(t, timeout, func() error {
		var callErr error
		treeOutput, callErr = service.directoryTree(context.Background(), root, nil)
		return callErr
	})
	require.NoError(t, err)
	assert.Contains(t, treeOutput, `"name": "pipe"`)
	assert.Contains(t, treeOutput, `"type": "file"`)

	var sizeOutput string
	err = fsTestRunWithTimeout(t, timeout, func() error {
		var callErr error
		sizeOutput, callErr = service.directorySize(context.Background(), root, readOutputFormatHumanReadable)
		return callErr
	})
	require.NoError(t, err)
	assert.Equal(t, "2 bytes", sizeOutput)

	var infoOutput string
	err = fsTestRunWithTimeout(t, timeout, func() error {
		var callErr error
		infoOutput, callErr = service.getFileInfo(context.Background(), pipe)
		return callErr
	})
	require.NoError(t, err)
	assert.Contains(t, infoOutput, "created: \n")
	assert.Contains(t, infoOutput, "isDirectory: false")
	assert.Contains(t, infoOutput, "isFile: false")

	contentOperations := []struct {
		name string
		run  func() error
	}{
		{name: toolReadFile, run: func() error {
			_, err := service.readTextFile(context.Background(), pipe, false)
			return err
		}},
		{name: toolHeadFile, run: func() error {
			_, err := service.headFile(context.Background(), pipe, 1)
			return err
		}},
		{name: toolTailFile, run: func() error {
			_, err := service.tailFile(context.Background(), pipe, 1)
			return err
		}},
		{name: toolReadFileLines, run: func() error {
			_, err := service.readFileLines(context.Background(), pipe, 0, nil)
			return err
		}},
	}
	for _, operation := range contentOperations {
		t.Run(operation.name, func(t *testing.T) {
			err := fsTestRunWithTimeout(t, timeout, operation.run)
			require.Error(t, err)
			assert.Contains(t, err.Error(), operation.name)
			assert.Contains(t, err.Error(), "regular file")
		})
	}

	t.Run(toolReadMultipleFiles, func(t *testing.T) {
		var output string
		err := fsTestRunWithTimeout(t, timeout, func() error {
			var callErr error
			output, callErr = service.readMultipleFiles(context.Background(), []string{pipe, regularPath})
			return callErr
		})
		require.NoError(t, err)
		assert.Contains(t, output, "Error - ")
		assert.Contains(t, output, "regular file")
		assert.Contains(t, output, "ok")
	})
}

func TestReadOperationsStreamingLargeFileRangeAndHead(t *testing.T) {
	root, service := fsReadTestRootService(t)
	var builder strings.Builder
	for i := 0; i < 3000; i++ {
		_, _ = fmt.Fprintf(&builder, "line-%05d\n", i)
	}
	builder.WriteString("crlf-line\r\n")
	builder.WriteString("bad\xff-line\n")
	for i := 3000; i < 6000; i++ {
		_, _ = fmt.Fprintf(&builder, "line-%05d\n", i)
	}
	builder.WriteString("partial-final")
	content := builder.String()
	require.Greater(t, len(content), readStreamBufferSize)
	path := filepath.Join(root, "large.txt")
	fsTestWrite(t, path, content)

	head, err := service.headFile(context.Background(), path, 2)
	require.NoError(t, err)
	assert.Equal(t, "line-00000\nline-00001\n", head)

	emptyHead, err := service.headFile(context.Background(), path, 0)
	require.NoError(t, err)
	assert.Equal(t, "", emptyHead)

	selected, err := service.readFileLines(context.Background(), path, 3000, fsReadTestIntPtr(2))
	require.NoError(t, err)
	assert.Equal(t, "crlf-line\r\nbad\uFFFD-line\n", selected)

	truncated, err := service.readFileLines(context.Background(), path, 2999, fsReadTestIntPtr(1))
	require.NoError(t, err)
	assert.Equal(t, "line-02999\n", truncated)

	afterBoundary, err := service.readFileLines(context.Background(), path, 3002, fsReadTestIntPtr(2))
	require.NoError(t, err)
	assert.Equal(t, "line-03000\nline-03001\n", afterBoundary)

	finalLine, err := service.readFileLines(context.Background(), path, 6002, nil)
	require.NoError(t, err)
	assert.Equal(t, "partial-final", finalLine)

	pastEOF, err := service.readFileLines(context.Background(), path, 6003, nil)
	require.NoError(t, err)
	assert.Equal(t, "", pastEOF)

	limitZero, err := service.readFileLines(context.Background(), path, 3000, fsReadTestIntPtr(0))
	require.NoError(t, err)
	assert.Equal(t, "", limitZero)

	firstLine, err := service.readFileLines(context.Background(), path, 0, fsReadTestIntPtr(1))
	require.NoError(t, err)
	assert.Equal(t, "line-00000\n", firstLine)
}

func TestReadOperationsStreamingLongLines(t *testing.T) {
	root, service := fsReadTestRootService(t)
	longLine := fmt.Sprintf("%sé%s", strings.Repeat("x", readStreamBufferSize-1), strings.Repeat("y", 64))
	path := filepath.Join(root, "long.txt")
	fsTestWrite(t, path, strings.Join([]string{longLine, "second", ""}, "\n"))

	head, err := service.headFile(context.Background(), path, 1)
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("%s\n", longLine), head)

	selected, err := service.readFileLines(context.Background(), path, 0, fsReadTestIntPtr(1))
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("%s\n", longLine), selected)

	tailOne, err := service.tailFile(context.Background(), path, 1)
	require.NoError(t, err)
	assert.Equal(t, "second\n", tailOne)

	tailTwo, err := service.tailFile(context.Background(), path, 2)
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("%s\nsecond\n", longLine), tailTwo)

	noNewlinePath := filepath.Join(root, "long-final.txt")
	fsTestWrite(t, noNewlinePath, fmt.Sprintf("first\n%s", longLine))
	tailFinal, err := service.tailFile(context.Background(), noNewlinePath, 1)
	require.NoError(t, err)
	assert.Equal(t, longLine, tailFinal)

	lossyPath := filepath.Join(root, "long-lossy.txt")
	lossyBody := strings.Repeat("z", readStreamBufferSize+17)
	fsTestWrite(t, lossyPath, fmt.Sprintf("ok\n%s\xff\n", lossyBody))
	tailLossy, err := service.tailFile(context.Background(), lossyPath, 1)
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("%s\uFFFD\n", lossyBody), tailLossy)
}

func TestReadOperationsTailAcrossChunks(t *testing.T) {
	root, service := fsReadTestRootService(t)
	var builder strings.Builder
	for i := 0; i < 6000; i++ {
		_, _ = fmt.Fprintf(&builder, "entry-%05d\n", i)
	}
	require.Greater(t, builder.Len(), readStreamBufferSize*2)
	largePath := filepath.Join(root, "large-tail.txt")
	fsTestWrite(t, largePath, builder.String())

	tailThree, err := service.tailFile(context.Background(), largePath, 3)
	require.NoError(t, err)
	assert.Equal(t, "entry-05997\nentry-05998\nentry-05999\n", tailThree)

	zeroTail, err := service.tailFile(context.Background(), largePath, 0)
	require.NoError(t, err)
	assert.Equal(t, "", zeroTail)

	partialPath := filepath.Join(root, "partial-tail.txt")
	fsTestWrite(t, partialPath, strings.TrimSuffix(builder.String(), "\n"))
	tailPartial, err := service.tailFile(context.Background(), partialPath, 2)
	require.NoError(t, err)
	assert.Equal(t, "entry-05998\nentry-05999", tailPartial)

	boundaryLine := fmt.Sprintf("%sé%s", strings.Repeat("m", readStreamBufferSize-1), strings.Repeat("n", 32))
	boundaryPath := filepath.Join(root, "boundary-tail.txt")
	fsTestWrite(t, boundaryPath, fmt.Sprintf("%s\nlast\n", boundaryLine))
	tailBoundary, err := service.tailFile(context.Background(), boundaryPath, 2)
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("%s\nlast\n", boundaryLine), tailBoundary)
	tailLast, err := service.tailFile(context.Background(), boundaryPath, 1)
	require.NoError(t, err)
	assert.Equal(t, "last\n", tailLast)
}

type fsReadTestCancelOnCheckContext struct {
	checks   int
	cancelAt int
	cause    error
}

func (c *fsReadTestCancelOnCheckContext) Deadline() (time.Time, bool) {
	return time.Time{}, false
}

func (c *fsReadTestCancelOnCheckContext) Done() <-chan struct{} {
	return nil
}

func (c *fsReadTestCancelOnCheckContext) Err() error {
	c.checks++
	if c.checks >= c.cancelAt {
		return c.cause
	}
	return nil
}

func (c *fsReadTestCancelOnCheckContext) Value(any) any {
	return nil
}

func TestReadOperationsPreCanceledContext(t *testing.T) {
	root, service := fsReadTestRootService(t)
	filePath := filepath.Join(root, "data.txt")
	fsTestWrite(t, filePath, "line1\nline2\n")
	require.NoError(t, os.MkdirAll(filepath.Join(root, "subdir"), 0o755))

	operations := []struct {
		name string
		run  func(context.Context) (string, error)
	}{
		{name: toolListAllowedDirectories, run: func(ctx context.Context) (string, error) {
			return service.listAllowedDirectories(ctx)
		}},
		{name: toolListDirectory, run: func(ctx context.Context) (string, error) {
			return service.listDirectory(ctx, root)
		}},
		{name: toolListDirectoryWithSizes, run: func(ctx context.Context) (string, error) {
			return service.listDirectoryWithSizes(ctx, root)
		}},
		{name: toolDirectoryTree, run: func(ctx context.Context) (string, error) {
			return service.directoryTree(ctx, root, nil)
		}},
		{name: toolDirectorySize, run: func(ctx context.Context) (string, error) {
			return service.directorySize(ctx, root, readOutputFormatHumanReadable)
		}},
		{name: toolGetFileInfo, run: func(ctx context.Context) (string, error) {
			return service.getFileInfo(ctx, filePath)
		}},
		{name: toolReadFile, run: func(ctx context.Context) (string, error) {
			return service.readTextFile(ctx, filePath, false)
		}},
		{name: toolReadMultipleFiles, run: func(ctx context.Context) (string, error) {
			return service.readMultipleFiles(ctx, []string{filePath})
		}},
		{name: toolHeadFile, run: func(ctx context.Context) (string, error) {
			return service.headFile(ctx, filePath, 1)
		}},
		{name: toolTailFile, run: func(ctx context.Context) (string, error) {
			return service.tailFile(ctx, filePath, 1)
		}},
		{name: toolReadFileLines, run: func(ctx context.Context) (string, error) {
			return service.readFileLines(ctx, filePath, 0, fsReadTestIntPtr(1))
		}},
	}

	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	deadline, cancelDeadline := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer cancelDeadline()

	for _, operation := range operations {
		t.Run(fmt.Sprintf("canceled %s", operation.name), func(t *testing.T) {
			output, err := operation.run(canceled)
			require.Error(t, err)
			assert.Equal(t, "", output)
			assert.ErrorIs(t, err, context.Canceled)
			assert.Contains(t, err.Error(), operation.name)
			assert.Contains(t, err.Error(), "canceled")
			assert.Contains(t, err.Error(), "retry")
		})
		t.Run(fmt.Sprintf("deadline %s", operation.name), func(t *testing.T) {
			output, err := operation.run(deadline)
			require.Error(t, err)
			assert.Equal(t, "", output)
			assert.ErrorIs(t, err, context.DeadlineExceeded)
			assert.Contains(t, err.Error(), operation.name)
			assert.Contains(t, err.Error(), "deadline exceeded")
			assert.Contains(t, err.Error(), "retry")
		})
	}
}

func TestReadOperationsContextCancellationDuringWork(t *testing.T) {
	root, service := fsReadTestRootService(t)
	require.NoError(t, os.MkdirAll(filepath.Join(root, "nested"), 0o755))
	for i := 0; i < 5; i++ {
		fsTestWrite(t, filepath.Join(root, fmt.Sprintf("file-%d.txt", i)), "payload\n")
	}

	t.Run("read file chunked loop", func(t *testing.T) {
		largePath := filepath.Join(root, "large-read.txt")
		fsTestWrite(t, largePath, strings.Repeat("a", readStreamBufferSize*3))
		ctx := &fsReadTestCancelOnCheckContext{cancelAt: 5, cause: context.Canceled}
		output, err := service.readTextFile(ctx, largePath, false)
		require.Error(t, err)
		assert.Equal(t, "", output)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Contains(t, err.Error(), toolReadFile)
		assert.Contains(t, err.Error(), "canceled")
		assert.Contains(t, err.Error(), "retry")
		assert.GreaterOrEqual(t, ctx.checks, 5)
	})

	t.Run("read multiple files between files", func(t *testing.T) {
		firstPath := filepath.Join(root, "first.txt")
		secondPath := filepath.Join(root, "second.txt")
		fsTestWrite(t, firstPath, "first\n")
		fsTestWrite(t, secondPath, "second\n")
		ctx := &fsReadTestCancelOnCheckContext{cancelAt: 7, cause: context.Canceled}
		output, err := service.readMultipleFiles(ctx, []string{firstPath, secondPath})
		require.Error(t, err)
		assert.Equal(t, "", output)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Contains(t, err.Error(), toolReadMultipleFiles)
		assert.Contains(t, err.Error(), "canceled")
		assert.Contains(t, err.Error(), "retry")
		assert.GreaterOrEqual(t, ctx.checks, 7)
	})

	t.Run("list directory during formatting", func(t *testing.T) {
		ctx := &fsReadTestCancelOnCheckContext{cancelAt: 5, cause: context.Canceled}
		output, err := service.listDirectory(ctx, root)
		require.Error(t, err)
		assert.Equal(t, "", output)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Contains(t, err.Error(), toolListDirectory)
		assert.Contains(t, err.Error(), "canceled")
		assert.Contains(t, err.Error(), "retry")
	})

	t.Run("directory size traversal", func(t *testing.T) {
		ctx := &fsReadTestCancelOnCheckContext{cancelAt: 7, cause: context.Canceled}
		output, err := service.directorySize(ctx, root, readOutputFormatBytes)
		require.Error(t, err)
		assert.Equal(t, "", output)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Contains(t, err.Error(), toolDirectorySize)
		assert.Contains(t, err.Error(), "canceled")
		assert.Contains(t, err.Error(), "retry")
	})

	t.Run("directory tree traversal", func(t *testing.T) {
		ctx := &fsReadTestCancelOnCheckContext{cancelAt: 6, cause: context.Canceled}
		output, err := service.directoryTree(ctx, root, nil)
		require.Error(t, err)
		assert.Equal(t, "", output)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Contains(t, err.Error(), toolDirectoryTree)
		assert.Contains(t, err.Error(), "canceled")
		assert.Contains(t, err.Error(), "retry")
	})

	t.Run("directory tree traversal deadline", func(t *testing.T) {
		ctx := &fsReadTestCancelOnCheckContext{cancelAt: 6, cause: context.DeadlineExceeded}
		output, err := service.directoryTree(ctx, root, nil)
		require.Error(t, err)
		assert.Equal(t, "", output)
		assert.ErrorIs(t, err, context.DeadlineExceeded)
		assert.Contains(t, err.Error(), toolDirectoryTree)
		assert.Contains(t, err.Error(), "deadline exceeded")
		assert.Contains(t, err.Error(), "retry")
	})
}
