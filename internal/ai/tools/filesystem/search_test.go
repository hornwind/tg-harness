//go:build unix

package filesystem

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"testing/iotest"
	"time"
	"unicode/utf16"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func newSearchTestService(t *testing.T) (string, *Service) {
	t.Helper()
	root := t.TempDir()
	canonical := fsTestCanonical(t, root)
	service := NewService([]string{canonical})
	return canonical, service
}

func searchTestWriteBytes(t *testing.T, path string, content []byte) {
	t.Helper()
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0o755))
	require.NoError(t, os.WriteFile(path, content, 0o644))
}

func searchTestInt64Ptr(value int64) *int64 {
	return &value
}

func searchTestRawPreOrder(t *testing.T, root string) []string {
	t.Helper()
	var ordered []string
	var walk func(dir, prefix string)
	walk = func(dir, prefix string) {
		for _, name := range fsTestRawDirNames(t, dir) {
			rel := filepath.Join(prefix, name)
			ordered = append(ordered, rel)
			full := filepath.Join(dir, name)
			info, err := os.Stat(full)
			if err != nil || !info.IsDir() {
				continue
			}
			walk(full, rel)
		}
	}
	walk(root, "")
	return ordered
}

func searchTestReferenceLines() []string {
	return []string{
		"For the Doctor Watsons of this world, as opposed to the Sherlock",
		"        Holmeses, success in the province of detective work must always",
		"        be, to a very large extent, the result of luck. Sherlock Holmes",
		"        can extract a clew from a wisp of straw or a flake of cigar ash;",
		"        but Doctor Watso2n has to have it taken out for him and dusted,",
		`        and exhibited clearly, with Watso\d*n a label attached.`,
	}
}

func searchTestEncodeUTF16(t *testing.T, text string, littleEndian bool) []byte {
	t.Helper()
	units := utf16.Encode([]rune(text))
	out := make([]byte, 2+len(units)*2)
	if littleEndian {
		out[0] = 0xFF
		out[1] = 0xFE
		for i, unit := range units {
			out[2+i*2] = byte(unit)
			out[3+i*2] = byte(unit >> 8)
		}
	} else {
		out[0] = 0xFE
		out[1] = 0xFF
		for i, unit := range units {
			out[2+i*2] = byte(unit >> 8)
			out[3+i*2] = byte(unit)
		}
	}
	return out
}

func TestSearchFilesBasicAndExclude(t *testing.T) {
	root, service := newSearchTestService(t)
	test1 := filepath.Join(root, "test1.txt")
	test2Doc := filepath.Join(root, "test2.doc")
	fsTestWrite(t, test1, "content")
	fsTestWrite(t, test2Doc, "content")

	out, err := service.searchFiles(context.Background(), root, searchOptions{pattern: "*.txt"})
	require.NoError(t, err)
	assert.Equal(t, test1, out)

	out, err = service.searchFiles(context.Background(), root, searchOptions{pattern: "*.doc"})
	require.NoError(t, err)
	assert.Equal(t, test2Doc, out)

	test2 := filepath.Join(root, "test2.txt")
	fsTestWrite(t, test2, "content")
	out, err = service.searchFiles(context.Background(), root, searchOptions{
		pattern:         "*.txt",
		excludePatterns: []string{"test2.txt"},
	})
	require.NoError(t, err)
	assert.Equal(t, test1, out)

	out, err = service.searchFiles(context.Background(), root, searchOptions{
		pattern:         "*.txt",
		excludePatterns: []string{"test1.txt", "test2.txt"},
	})
	require.NoError(t, err)
	assert.Equal(t, "No matches found", out)
}

func TestSearchFilesIssue50Fixture(t *testing.T) {
	base := t.TempDir()
	publicDir := filepath.Join(base, "public")
	require.NoError(t, os.MkdirAll(publicDir, 0o755))
	root := fsTestCanonical(t, publicDir)
	service := NewService([]string{root})

	files := map[string]string{
		filepath.Join("file1.ts"):                   "console.log('hello');",
		filepath.Join("file2.java"):                 "public class Hello {}",
		filepath.Join("file3.js"):                   "console.log('not included');",
		filepath.Join("sub1", "file4.ts"):           "console.log('sub ts');",
		filepath.Join("sub1", "file5.java"):         "class Sub {}",
		filepath.Join("sub1", "file6.js"):           "console.log('sub js');",
		filepath.Join("sub2", "nested", "file7.ts"): "const deep = true;",
		filepath.Join("sub2", "nested", "file8.rs"): "fn main() {}",
		filepath.Join("target", "dont_find.ts"):     "export {};",
		filepath.Join("node_modules", "file1.js"):   "const x = 1;",
		filepath.Join("node_modules", "file2.json"): `{"success":true}`,
	}
	for rel, content := range files {
		fsTestWrite(t, filepath.Join(root, rel), content)
	}

	rawOrder := searchTestRawPreOrder(t, root)
	assert.Contains(t, rawOrder, filepath.Join("target", "dont_find.ts"))

	expectedNames := map[string]bool{
		"file1.ts":   true,
		"file2.java": true,
		"file4.ts":   true,
		"file5.java": true,
		"file7.ts":   true,
	}
	var expected []string
	for _, rel := range rawOrder {
		if expectedNames[filepath.Base(rel)] {
			expected = append(expected, filepath.Join(root, rel))
		}
	}
	require.Len(t, expected, 5)

	out, err := service.searchFiles(context.Background(), root, searchOptions{
		pattern:         "**/*.{java,ts}",
		excludePatterns: []string{"/node_modules/", "/.git/", "/target/**"},
	})
	require.NoError(t, err)
	assert.Equal(t, strings.Join(expected, "\n"), out)
	assert.NotContains(t, out, "dont_find.ts")
	assert.NotContains(t, out, "file3.js")
	assert.NotContains(t, out, "file6.js")
	assert.NotContains(t, out, "file8.rs")
}

func TestSearchFilesFilterOrderAndSizeBounds(t *testing.T) {
	root, service := newSearchTestService(t)
	empty := filepath.Join(root, "empty.txt")
	small := filepath.Join(root, "small.txt")
	large := filepath.Join(root, "large.txt")
	fsTestWrite(t, empty, "")
	fsTestWrite(t, small, "1234")
	fsTestWrite(t, large, "1234567890")

	out, err := service.searchFiles(context.Background(), root, searchOptions{
		pattern:  "*.txt",
		minBytes: searchTestInt64Ptr(4),
		maxBytes: searchTestInt64Ptr(10),
	})
	require.NoError(t, err)
	assert.ElementsMatch(t, []string{small, large}, strings.Split(out, "\n"))

	out, err = service.searchFiles(context.Background(), root, searchOptions{
		pattern:  "*.txt",
		minBytes: searchTestInt64Ptr(0),
		maxBytes: searchTestInt64Ptr(0),
	})
	require.NoError(t, err)
	assert.Equal(t, empty, out)

	out, err = service.searchFiles(context.Background(), root, searchOptions{
		pattern:  "*.txt",
		minBytes: searchTestInt64Ptr(4),
	})
	require.NoError(t, err)
	assert.ElementsMatch(t, []string{small, large}, strings.Split(out, "\n"))

	out, err = service.searchFiles(context.Background(), root, searchOptions{
		pattern:  "*.txt",
		maxBytes: searchTestInt64Ptr(4),
	})
	require.NoError(t, err)
	assert.ElementsMatch(t, []string{empty, small}, strings.Split(out, "\n"))

	out, err = service.searchFiles(context.Background(), root, searchOptions{
		pattern:  "*.txt",
		minBytes: searchTestInt64Ptr(10),
		maxBytes: searchTestInt64Ptr(4),
	})
	require.NoError(t, err)
	assert.Equal(t, "No matches found", out)

	t.Run("directories pass size filters", func(t *testing.T) {
		subRoot, subService := newSearchTestService(t)
		dir := filepath.Join(subRoot, "folder.txt")
		require.NoError(t, os.MkdirAll(dir, 0o755))
		fsTestWrite(t, filepath.Join(subRoot, "small.txt"), "1234")
		out, err := subService.searchFiles(context.Background(), subRoot, searchOptions{
			pattern:  "*.txt",
			minBytes: searchTestInt64Ptr(100000),
			maxBytes: searchTestInt64Ptr(100000),
		})
		require.NoError(t, err)
		assert.Equal(t, dir, out)
	})

	t.Run("exclude runs before size and include", func(t *testing.T) {
		subRoot, subService := newSearchTestService(t)
		keep := filepath.Join(subRoot, "keep.txt")
		skip := filepath.Join(subRoot, "skip.txt")
		fsTestWrite(t, keep, "1234")
		fsTestWrite(t, skip, "1234")
		out, err := subService.searchFiles(context.Background(), subRoot, searchOptions{
			pattern:         "*.txt",
			excludePatterns: []string{"skip.txt"},
			minBytes:        searchTestInt64Ptr(4),
			maxBytes:        searchTestInt64Ptr(4),
		})
		require.NoError(t, err)
		assert.Equal(t, keep, out)
	})
}

func TestSearchFilesIncludeSemantics(t *testing.T) {
	root, service := newSearchTestService(t)
	fsTestWrite(t, filepath.Join(root, "README.md"), "readme")
	fsTestWrite(t, filepath.Join(root, "sub", "readme.txt"), "readme")
	fsTestWrite(t, filepath.Join(root, "notes.txt"), "notes")
	fsTestWrite(t, filepath.Join(root, "upper.TXT"), "upper")
	fsTestWrite(t, filepath.Join(root, ".hidden.txt"), "hidden")
	fsTestWrite(t, filepath.Join(root, ".gitignore"), "ignored.txt\n")
	fsTestWrite(t, filepath.Join(root, "ignored.txt"), "ignored")

	out, err := service.searchFiles(context.Background(), root, searchOptions{pattern: "readme"})
	require.NoError(t, err)
	assert.ElementsMatch(t, []string{
		filepath.Join(root, "README.md"),
		filepath.Join(root, "sub", "readme.txt"),
	}, strings.Split(out, "\n"))

	out, err = service.searchFiles(context.Background(), root, searchOptions{pattern: "*.TXT"})
	require.NoError(t, err)
	assert.ElementsMatch(t, []string{
		filepath.Join(root, ".hidden.txt"),
		filepath.Join(root, "ignored.txt"),
		filepath.Join(root, "notes.txt"),
		filepath.Join(root, "sub", "readme.txt"),
		filepath.Join(root, "upper.TXT"),
	}, strings.Split(out, "\n"))

	out, err = service.searchFiles(context.Background(), root, searchOptions{pattern: "sub/*.txt"})
	require.NoError(t, err)
	assert.Equal(t, "No matches found", out)

	out, err = service.searchFiles(context.Background(), root, searchOptions{pattern: "sub"})
	require.NoError(t, err)
	assert.Equal(t, filepath.Join(root, "sub"), out)
}

func TestSearchFilesMultilineFilenameGlobs(t *testing.T) {
	root, service := newSearchTestService(t)
	const multilineName = "multi\nline.txt"
	topPath := filepath.Join(root, multilineName)
	nestedPath := filepath.Join(root, "nested", multilineName)
	fsTestWrite(t, topPath, "content")
	fsTestWrite(t, nestedPath, "content")

	var expected []string
	for _, rel := range searchTestRawPreOrder(t, root) {
		if filepath.Base(rel) == multilineName {
			expected = append(expected, filepath.Join(root, rel))
		}
	}
	require.Len(t, expected, 2)
	expectedOutput := strings.Join(expected, "\n")

	t.Run("include globstar matches multiline filename", func(t *testing.T) {
		out, err := service.searchFiles(context.Background(), root, searchOptions{pattern: "multi**line.txt"})
		require.NoError(t, err)
		assert.Equal(t, expectedOutput, out)
	})

	t.Run("exclude globstar crosses slash into multiline filename", func(t *testing.T) {
		out, err := service.searchFiles(context.Background(), root, searchOptions{
			pattern:         "*.txt",
			excludePatterns: []string{"nested**line.txt"},
		})
		require.NoError(t, err)
		assert.Equal(t, topPath, out)
	})

	t.Run("exclude star does not cross slash into multiline filename", func(t *testing.T) {
		out, err := service.searchFiles(context.Background(), root, searchOptions{
			pattern:         "*.txt",
			excludePatterns: []string{"nested*line.txt"},
		})
		require.NoError(t, err)
		assert.Equal(t, expectedOutput, out)
	})
}

func TestSearchFilesSymlinksAndSpecialFiles(t *testing.T) {
	root, service := newSearchTestService(t)
	outsideDir := t.TempDir()
	outsideFile := filepath.Join(outsideDir, "secret.txt")
	fsTestWrite(t, outsideFile, "secret!")
	regular := filepath.Join(root, "regular.txt")
	fsTestWrite(t, regular, "12345")
	linkFile := filepath.Join(root, "link-file.txt")
	escape := filepath.Join(root, "escape.txt")
	dangling := filepath.Join(root, "dangling.txt")
	pipe := filepath.Join(root, "pipe.txt")
	fsTestSymlink(t, "regular.txt", linkFile)
	fsTestSymlink(t, outsideFile, escape)
	fsTestSymlink(t, "missing-target", dangling)
	fsTestFIFO(t, pipe)

	var out string
	err := fsTestRunWithTimeout(t, 5*time.Second, func() error {
		var callErr error
		out, callErr = service.searchFiles(context.Background(), root, searchOptions{pattern: "*.txt"})
		return callErr
	})
	require.NoError(t, err)
	assert.ElementsMatch(t, []string{regular, linkFile, escape, dangling, pipe}, strings.Split(out, "\n"))

	out, err = service.searchFiles(context.Background(), root, searchOptions{
		pattern:  "*.txt",
		maxBytes: searchTestInt64Ptr(0),
	})
	require.NoError(t, err)
	assert.ElementsMatch(t, []string{escape, dangling, pipe}, strings.Split(out, "\n"))

	out, err = service.searchFiles(context.Background(), root, searchOptions{
		pattern:  "*.txt",
		minBytes: searchTestInt64Ptr(5),
		maxBytes: searchTestInt64Ptr(5),
	})
	require.NoError(t, err)
	assert.ElementsMatch(t, []string{regular, linkFile}, strings.Split(out, "\n"))
}

func TestSearchFilesErrors(t *testing.T) {
	root, service := newSearchTestService(t)
	filePath := filepath.Join(root, "file.txt")
	fsTestWrite(t, filePath, "content")

	t.Run("non-directory path", func(t *testing.T) {
		out, err := service.searchFiles(context.Background(), filePath, searchOptions{pattern: "*"})
		require.Error(t, err)
		assert.Equal(t, "", out)
		message := err.Error()
		assert.Contains(t, message, filePath)
		assert.Contains(t, message, "directory is required")
		assert.Contains(t, message, "search_files")
	})

	t.Run("missing path", func(t *testing.T) {
		missing := filepath.Join(root, "missing")
		out, err := service.searchFiles(context.Background(), missing, searchOptions{pattern: "*"})
		require.Error(t, err)
		assert.Equal(t, "", out)
		assert.Contains(t, err.Error(), missing)
		assert.Contains(t, err.Error(), "search_files")
	})

	t.Run("invalid include glob", func(t *testing.T) {
		out, err := service.searchFiles(context.Background(), root, searchOptions{pattern: "[bad"})
		require.Error(t, err)
		assert.Equal(t, "", out)
		message := err.Error()
		assert.Contains(t, message, `"pattern"`)
		assert.Contains(t, message, "[bad")
		assert.Contains(t, message, "fix")
	})

	t.Run("invalid exclude glob", func(t *testing.T) {
		out, err := service.searchFiles(context.Background(), root, searchOptions{
			pattern:         "*.txt",
			excludePatterns: []string{"{bad"},
		})
		require.Error(t, err)
		assert.Equal(t, "", out)
		message := err.Error()
		assert.Contains(t, message, "excludePatterns[0]")
		assert.Contains(t, message, "{bad")
		assert.Contains(t, message, "fix")
	})

	t.Run("empty allowlist", func(t *testing.T) {
		emptyService := NewService(nil)
		out, err := emptyService.searchFiles(context.Background(), root, searchOptions{pattern: "*"})
		require.Error(t, err)
		assert.Equal(t, "", out)
		assert.Contains(t, err.Error(), "allowed directories list is empty")
		assert.Contains(t, err.Error(), "search_files")
	})
}

func TestSearchRootRelativeExcludeMatching(t *testing.T) {
	root, service := newSearchTestService(t)
	sub := filepath.Join(root, "sub")
	aPath := filepath.Join(sub, "a.txt")
	bPath := filepath.Join(sub, "deep", "b.txt")
	fsTestWrite(t, aPath, "needle\n")
	fsTestWrite(t, bPath, "needle\n")

	t.Run("exclude relative to search root", func(t *testing.T) {
		opts := searchOptions{pattern: "*.txt", excludePatterns: []string{"deep/**"}}
		out, err := service.searchFiles(context.Background(), sub, opts)
		require.NoError(t, err)
		assert.Equal(t, aPath, out)

		contentOut, err := service.searchFilesContent(context.Background(), sub, contentSearchOptions{
			searchOptions: opts,
			query:         "needle",
		})
		require.NoError(t, err)
		assert.Equal(t, fmt.Sprintf("%s\n  1:0: needle\n\n", aPath), contentOut)
	})

	t.Run("search root prefix is stripped before exclude matching", func(t *testing.T) {
		opts := searchOptions{pattern: "*.txt", excludePatterns: []string{"/sub/**"}}
		out, err := service.searchFiles(context.Background(), sub, opts)
		require.NoError(t, err)
		assert.ElementsMatch(t, []string{aPath, bPath}, strings.Split(out, "\n"))
	})

	t.Run("leading slash pattern excludes nested relative path", func(t *testing.T) {
		opts := searchOptions{pattern: "*.txt", excludePatterns: []string{"/deep/**"}}
		out, err := service.searchFiles(context.Background(), sub, opts)
		require.NoError(t, err)
		assert.Equal(t, aPath, out)
	})
}

func TestSearchFilesContentReferenceQueries(t *testing.T) {
	root, service := newSearchTestService(t)
	lines := searchTestReferenceLines()
	display := filepath.Join(root, "file_to_search.txt")
	fsTestWrite(t, display, strings.Join(lines, "\n"))

	require.Equal(t, 15, strings.Index(lines[0], "Watson"))
	require.Equal(t, 19, strings.Index(lines[4], "Watso2n"))
	require.Equal(t, 36, strings.Index(lines[5], `Watso\d*n`))
	require.Equal(t, 8, strings.Index(lines[0], "Doctor Watsons"))

	t.Run("regex mode", func(t *testing.T) {
		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         `Watso\d*n`,
			isRegex:       true,
		})
		require.NoError(t, err)
		expected := fmt.Sprintf(
			"%s\n  1:15: %s\n  5:19: %s\n\n",
			display,
			strings.TrimSpace(lines[0]),
			strings.TrimSpace(lines[4]),
		)
		assert.Equal(t, expected, out)
	})

	t.Run("regex mode is case insensitive", func(t *testing.T) {
		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         `watso\d*n`,
			isRegex:       true,
		})
		require.NoError(t, err)
		assert.Contains(t, out, "  1:15: ")
		assert.Contains(t, out, "  5:19: ")
	})

	t.Run("literal mode", func(t *testing.T) {
		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         `Watso\d*n`,
		})
		require.NoError(t, err)
		expected := fmt.Sprintf("%s\n  6:36: %s\n\n", display, strings.TrimSpace(lines[5]))
		assert.Equal(t, expected, out)
	})

	t.Run("literal mode is case insensitive", func(t *testing.T) {
		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "doctor watsons",
		})
		require.NoError(t, err)
		expected := fmt.Sprintf("%s\n  1:8: %s\n\n", display, strings.TrimSpace(lines[0]))
		assert.Equal(t, expected, out)
	})

	t.Run("no matches returns plain success string", func(t *testing.T) {
		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "does-not-exist",
		})
		require.NoError(t, err)
		assert.Equal(t, "No matches found in the files content.", out)
	})
}

func TestSearchFilesContentMultipleFilesRawOrder(t *testing.T) {
	root, service := newSearchTestService(t)
	fsTestWrite(t, filepath.Join(root, "file1.txt"), "needle\n")
	fsTestWrite(t, filepath.Join(root, "file2.txt"), "needle\n")

	out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
		searchOptions: searchOptions{pattern: "*.txt"},
		query:         "needle",
	})
	require.NoError(t, err)

	var expected strings.Builder
	for _, rel := range searchTestRawPreOrder(t, root) {
		if filepath.Ext(rel) != ".txt" {
			continue
		}
		fmt.Fprintf(&expected, "%s\n  1:0: needle\n\n", filepath.Join(root, rel))
	}
	assert.Equal(t, 2, strings.Count(out, "  1:0: needle\n"))
	assert.Equal(t, expected.String(), out)
}

func TestSearchFilesContentFilterPipeline(t *testing.T) {
	t.Run("inclusive size bounds", func(t *testing.T) {
		root, service := newSearchTestService(t)
		aPath := filepath.Join(root, "a.txt")
		bPath := filepath.Join(root, "b.txt")
		cPath := filepath.Join(root, "c.txt")
		fsTestWrite(t, aPath, "needle")
		fsTestWrite(t, bPath, "xxxxxxxxxxneedle")
		fsTestWrite(t, cPath, "needle")

		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{
				pattern:  "*.txt",
				minBytes: searchTestInt64Ptr(6),
				maxBytes: searchTestInt64Ptr(6),
			},
			query: "needle",
		})
		require.NoError(t, err)

		var expected strings.Builder
		for _, rel := range searchTestRawPreOrder(t, root) {
			switch filepath.Base(rel) {
			case "a.txt", "c.txt":
				fmt.Fprintf(&expected, "%s\n  1:0: needle\n\n", filepath.Join(root, rel))
			}
		}
		assert.Equal(t, expected.String(), out)

		out, err = service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{
				pattern:  "*.txt",
				minBytes: searchTestInt64Ptr(7),
				maxBytes: searchTestInt64Ptr(16),
			},
			query: "needle",
		})
		require.NoError(t, err)
		assert.Equal(t, fmt.Sprintf("%s\n  1:10: xxxxxxxxxxneedle\n\n", bPath), out)

		out, err = service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{
				pattern:  "*.txt",
				maxBytes: searchTestInt64Ptr(5),
			},
			query: "needle",
		})
		require.NoError(t, err)
		assert.Equal(t, "No matches found in the files content.", out)
	})

	t.Run("exclude before size and include", func(t *testing.T) {
		root, service := newSearchTestService(t)
		aPath := filepath.Join(root, "a.txt")
		fsTestWrite(t, aPath, "needle")
		fsTestWrite(t, filepath.Join(root, "skip.txt"), "needle")

		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{
				pattern:         "*.txt",
				excludePatterns: []string{"skip.txt"},
				minBytes:        searchTestInt64Ptr(6),
				maxBytes:        searchTestInt64Ptr(6),
			},
			query: "needle",
		})
		require.NoError(t, err)
		assert.Equal(t, fmt.Sprintf("%s\n  1:0: needle\n\n", aPath), out)
	})

	t.Run("directories are listed by search_files but skipped as content candidates", func(t *testing.T) {
		root, service := newSearchTestService(t)
		dirPath := filepath.Join(root, "dir.txt")
		require.NoError(t, os.MkdirAll(dirPath, 0o755))

		out, err := service.searchFiles(context.Background(), root, searchOptions{pattern: "*.txt"})
		require.NoError(t, err)
		assert.Equal(t, dirPath, out)

		contentOut, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.NoError(t, err)
		assert.Equal(t, "No matches found in the files content.", contentOut)
	})
}

func TestSearchFilesContentSnippetIntegration(t *testing.T) {
	root, service := newSearchTestService(t)
	path := filepath.Join(root, "snippets.txt")
	longLine := fmt.Sprintf("%sneedle%s", strings.Repeat("p", 40), strings.Repeat("q", 250))
	fsTestWrite(t, path, fmt.Sprintf("  needle  \n%s\n", longLine))

	out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
		searchOptions: searchOptions{pattern: "*.txt"},
		query:         "needle",
	})
	require.NoError(t, err)
	expectedSnippet := fmt.Sprintf("...%sneedle%s...", strings.Repeat("p", 30), strings.Repeat("q", 164))
	expected := fmt.Sprintf("%s\n  1:2: needle\n  2:40: %s\n\n", path, expectedSnippet)
	assert.Equal(t, expected, out)
}

func TestSearchFilesContentReportsFirstMatchPerLine(t *testing.T) {
	root, service := newSearchTestService(t)
	path := filepath.Join(root, "multi.txt")
	fsTestWrite(t, path, "needle needle needle\nsecond line needle\n")

	out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
		searchOptions: searchOptions{pattern: "*.txt"},
		query:         "needle",
	})
	require.NoError(t, err)
	expected := fmt.Sprintf("%s\n  1:0: needle needle needle\n  2:12: second line needle\n\n", path)
	assert.Equal(t, expected, out)
	assert.Equal(t, 1, strings.Count(out, "  1:"))
}

func TestSearchFilesContentNULStopsButKeepsEarlierMatches(t *testing.T) {
	t.Run("matches before NUL are kept", func(t *testing.T) {
		root, service := newSearchTestService(t)
		path := filepath.Join(root, "nul.txt")
		searchTestWriteBytes(t, path, []byte("needle before\n\x00needle after\n"))

		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.NoError(t, err)
		expected := fmt.Sprintf("%s\n  1:0: needle before\n\n", path)
		assert.Equal(t, expected, out)
		assert.NotContains(t, out, "after")
	})

	t.Run("NUL before any match yields no matches", func(t *testing.T) {
		root, service := newSearchTestService(t)
		path := filepath.Join(root, "nul-first.txt")
		searchTestWriteBytes(t, path, []byte("\x00needle\n"))

		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.NoError(t, err)
		assert.Equal(t, "No matches found in the files content.", out)
	})

	t.Run("NUL terminates an unterminated matching line once", func(t *testing.T) {
		root, service := newSearchTestService(t)
		path := filepath.Join(root, "nul-line.txt")
		searchTestWriteBytes(t, path, []byte("needle\x00ignored"))

		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.NoError(t, err)
		expected := fmt.Sprintf("%s\n  1:0: needle\n\n", path)
		assert.Equal(t, expected, out)
	})

	t.Run("invalid UTF-8 matching line before NUL drops file", func(t *testing.T) {
		root, service := newSearchTestService(t)
		path := filepath.Join(root, "nul-invalid.txt")
		searchTestWriteBytes(t, path, []byte("needle first\nneedle \xff\x00needle after\n"))

		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.NoError(t, err)
		assert.Equal(t, "No matches found in the files content.", out)
	})
}

func TestSearchContentScannerFeedChunkBoundaries(t *testing.T) {
	cases := []struct {
		name      string
		chunks    []string
		query     string
		isRegex   bool
		wantStop  bool
		wantDrop  bool
		wantLines []int
	}{
		{
			name:      "multiple short lines and NUL in one chunk",
			chunks:    []string{"needle one\nneedle two\n\x00needle after\n"},
			query:     "needle",
			wantStop:  true,
			wantLines: []int{1, 2},
		},
		{
			name:      "partial line before NUL split across chunks",
			chunks:    []string{"needle one\nneedle ", "two\n\x00needle after\n"},
			query:     "needle",
			wantStop:  true,
			wantLines: []int{1, 2},
		},
		{
			name:      "unterminated matching line split before NUL",
			chunks:    []string{"needle", "\x00ignored"},
			query:     "needle",
			wantStop:  true,
			wantLines: []int{1},
		},
		{
			name:     "empty final line before NUL not processed",
			chunks:   []string{"abc\n", "\x00"},
			query:    "^$",
			isRegex:  true,
			wantStop: true,
		},
		{
			name:      "invalid UTF-8 matching line before NUL drops file",
			chunks:    []string{"needle first\nneedle \xff", "\x00ignored"},
			query:     "needle",
			wantStop:  true,
			wantDrop:  true,
			wantLines: []int{1},
		},
		{
			name:      "no NUL keeps partial line for finish",
			chunks:    []string{"needle one\nneedle two"},
			query:     "needle",
			wantLines: []int{1, 2},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			query, err := compileContentQuery(tc.query, tc.isRegex)
			require.NoError(t, err)
			scanner := &searchContentScanner{ctx: t.Context(), query: query, lineNumber: 1}
			stopped := false
			for _, chunk := range tc.chunks {
				var feedErr error
				stopped, feedErr = scanner.feed([]byte(chunk))
				require.NoError(t, feedErr)
			}
			assert.Equal(t, tc.wantStop, stopped)
			if !stopped {
				require.NoError(t, scanner.finish())
			}
			assert.Equal(t, tc.wantDrop, scanner.drop)
			var lines []int
			for _, match := range scanner.matches {
				lines = append(lines, match.lineNumber)
			}
			assert.Equal(t, tc.wantLines, lines)
		})
	}
}

func TestSearchFilesContentNULMultiLineShortLinesAndChunkBoundaries(t *testing.T) {
	t.Run("many short lines before NUL keep earlier matches and stop", func(t *testing.T) {
		root, service := newSearchTestService(t)
		var builder strings.Builder
		for i := 0; i < 250; i++ {
			if i == 0 || i == 199 {
				fmt.Fprintf(&builder, "needle line %d\n", i+1)
				continue
			}
			fmt.Fprintf(&builder, "line %d\n", i+1)
		}
		builder.WriteString("\x00needle after\n")
		path := filepath.Join(root, "short-lines.txt")
		searchTestWriteBytes(t, path, []byte(builder.String()))

		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.NoError(t, err)
		expected := fmt.Sprintf("%s\n  1:0: needle line 1\n  200:0: needle line 200\n\n", path)
		assert.Equal(t, expected, out)
	})

	t.Run("short lines fill one chunk before NUL at next chunk", func(t *testing.T) {
		root, service := newSearchTestService(t)
		prefix := "needle first\n"
		line := "line\n"
		require.Zero(t, (searchReadChunkSize-len(prefix))%len(line))
		fillerCount := (searchReadChunkSize - len(prefix)) / len(line)
		content := fmt.Sprintf("%s%s\x00needle after\n", prefix, strings.Repeat(line, fillerCount))
		path := filepath.Join(root, "chunk-fill.txt")
		searchTestWriteBytes(t, path, []byte(content))

		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.NoError(t, err)
		expected := fmt.Sprintf("%s\n  1:0: needle first\n\n", path)
		assert.Equal(t, expected, out)
		assert.NotContains(t, out, "after")
	})

	t.Run("matching partial line split across chunk boundary ends at NUL", func(t *testing.T) {
		root, service := newSearchTestService(t)
		prefix := "needle first\n"
		partialStart := strings.Repeat("x", searchReadChunkSize-len(prefix)-4)
		line := fmt.Sprintf("%sneedle", partialStart)
		content := fmt.Sprintf("%s%s\x00needle after\n", prefix, line)
		path := filepath.Join(root, "boundary-nul.txt")
		searchTestWriteBytes(t, path, []byte(content))

		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.NoError(t, err)
		start := len(partialStart)
		expected := fmt.Sprintf(
			"%s\n  1:0: needle first\n  2:%d: %s\n\n",
			path, start, extractSnippet(line, start),
		)
		assert.Equal(t, expected, out)
		assert.NotContains(t, out, "after")
	})
}

func TestSearchFilesContentBOMAndUTF16(t *testing.T) {
	t.Run("utf8 bom stripped", func(t *testing.T) {
		root, service := newSearchTestService(t)
		path := filepath.Join(root, "bom.txt")
		searchTestWriteBytes(t, path, []byte("\xef\xbb\xbfneedle\n"))

		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.NoError(t, err)
		assert.Equal(t, fmt.Sprintf("%s\n  1:0: needle\n\n", path), out)
	})

	t.Run("utf16 le bom transcoded", func(t *testing.T) {
		root, service := newSearchTestService(t)
		path := filepath.Join(root, "le.txt")
		searchTestWriteBytes(t, path, searchTestEncodeUTF16(t, "alpha\n  needle here\n", true))

		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.NoError(t, err)
		assert.Equal(t, fmt.Sprintf("%s\n  2:2: needle here\n\n", path), out)
	})

	t.Run("utf16 be bom transcoded", func(t *testing.T) {
		root, service := newSearchTestService(t)
		path := filepath.Join(root, "be.txt")
		searchTestWriteBytes(t, path, searchTestEncodeUTF16(t, "alpha\n  needle here\n", false))

		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.NoError(t, err)
		assert.Equal(t, fmt.Sprintf("%s\n  2:2: needle here\n\n", path), out)
	})
}

func TestDecodeSearchContent(t *testing.T) {
	cases := []struct {
		name string
		data []byte
		want string
	}{
		{name: "plain bytes", data: []byte("a\x00b"), want: "a\x00b"},
		{name: "utf8 bom stripped", data: []byte("\xef\xbb\xbfhello"), want: "hello"},
		{name: "short prefix not bom", data: []byte{0xEF, 0xBB}, want: string([]byte{0xEF, 0xBB})},
		{name: "invalid utf8 preserved", data: []byte{0xFF, 'a'}, want: string([]byte{0xFF, 'a'})},
		{name: "utf16 le ascii", data: []byte{0xFF, 0xFE, 'A', 0x00, 'B', 0x00}, want: "AB"},
		{name: "utf16 be ascii", data: []byte{0xFE, 0xFF, 0x00, 'A', 0x00, 'B'}, want: "AB"},
		{name: "utf16 le surrogate pair", data: []byte{0xFF, 0xFE, 0x3D, 0xD8, 0x00, 0xDE}, want: "\U0001F600"},
		{name: "utf16 be surrogate pair", data: []byte{0xFE, 0xFF, 0xD8, 0x3D, 0xDE, 0x00}, want: "\U0001F600"},
		{name: "utf16 le unpaired surrogate", data: []byte{0xFF, 0xFE, 'A', 0x00, 0x00, 0xD8, 'B', 0x00}, want: "A\uFFFDB"},
		{name: "utf16 be unpaired surrogate", data: []byte{0xFE, 0xFF, 0x00, 'A', 0xD8, 0x00, 0x00, 'B'}, want: "A\uFFFDB"},
		{name: "utf16 le odd trailing byte", data: []byte{0xFF, 0xFE, 'A', 0x00, 'B'}, want: "A\uFFFD"},
		{name: "utf16 bom only", data: []byte{0xFF, 0xFE}, want: ""},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, decodeSearchContent(tc.data))
		})
	}
}

func TestSearchFilesContentInvalidUTF8MatchingLineDropsFile(t *testing.T) {
	t.Run("matching invalid line drops earlier matches", func(t *testing.T) {
		root, service := newSearchTestService(t)
		path := filepath.Join(root, "drop.txt")
		searchTestWriteBytes(t, path, []byte("needle first\n\xffneedle bad\n"))

		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.NoError(t, err)
		assert.Equal(t, "No matches found in the files content.", out)
	})

	t.Run("invalid non-matching line keeps earlier matches", func(t *testing.T) {
		root, service := newSearchTestService(t)
		path := filepath.Join(root, "keep.txt")
		searchTestWriteBytes(t, path, []byte("needle first\n\xffbad only\n"))

		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.NoError(t, err)
		assert.Equal(t, fmt.Sprintf("%s\n  1:0: needle first\n\n", path), out)
	})
}

func TestSearchFilesContentSpecialCandidates(t *testing.T) {
	t.Run("special and escaping candidates are skipped without hanging", func(t *testing.T) {
		root, service := newSearchTestService(t)
		outsideDir := t.TempDir()
		outsideFile := filepath.Join(outsideDir, "secret.txt")
		fsTestWrite(t, outsideFile, "needle outside\n")
		okPath := filepath.Join(root, "ok.txt")
		fsTestWrite(t, okPath, "needle inside\n")
		fsTestFIFO(t, filepath.Join(root, "pipe.txt"))
		require.NoError(t, os.MkdirAll(filepath.Join(root, "dir.txt"), 0o755))
		fsTestSymlink(t, outsideFile, filepath.Join(root, "escape.txt"))
		fsTestSymlink(t, filepath.Join(root, "missing-target"), filepath.Join(root, "dangling.txt"))

		var out string
		err := fsTestRunWithTimeout(t, 5*time.Second, func() error {
			var callErr error
			out, callErr = service.searchFilesContent(context.Background(), root, contentSearchOptions{
				searchOptions: searchOptions{pattern: "*.txt"},
				query:         "needle",
			})
			return callErr
		})
		require.NoError(t, err)
		assert.Equal(t, fmt.Sprintf("%s\n  1:0: needle inside\n\n", okPath), out)
		assert.NotContains(t, out, "outside")
		assert.NotContains(t, out, "escape")
		assert.NotContains(t, out, "dangling")
		assert.NotContains(t, out, "pipe")
	})

	t.Run("fifo-only search returns no matches promptly", func(t *testing.T) {
		root, service := newSearchTestService(t)
		fsTestFIFO(t, filepath.Join(root, "pipe.txt"))

		var out string
		err := fsTestRunWithTimeout(t, 5*time.Second, func() error {
			var callErr error
			out, callErr = service.searchFilesContent(context.Background(), root, contentSearchOptions{
				searchOptions: searchOptions{pattern: "*.txt"},
				query:         "needle",
			})
			return callErr
		})
		require.NoError(t, err)
		assert.Equal(t, "No matches found in the files content.", out)
	})

	t.Run("in-root symlink is followed", func(t *testing.T) {
		root, service := newSearchTestService(t)
		fsTestWrite(t, filepath.Join(root, "target.txt"), "needle\n")
		linkPath := filepath.Join(root, "alias.txt")
		fsTestSymlink(t, "target.txt", linkPath)

		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "alias.txt"},
			query:         "needle",
		})
		require.NoError(t, err)
		assert.Equal(t, fmt.Sprintf("%s\n  1:0: needle\n\n", linkPath), out)
	})
}

func TestSearchFilesContentUnreadableCandidateSkipped(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("running as root can read mode-000 files")
	}
	root, service := newSearchTestService(t)
	unreadable := filepath.Join(root, "unreadable.txt")
	readable := filepath.Join(root, "readable.txt")
	fsTestWrite(t, unreadable, "needle\n")
	fsTestWrite(t, readable, "needle\n")
	require.NoError(t, os.Chmod(unreadable, 0o000))
	t.Cleanup(func() { _ = os.Chmod(unreadable, 0o644) })

	out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
		searchOptions: searchOptions{pattern: "*.txt"},
		query:         "needle",
	})
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("%s\n  1:0: needle\n\n", readable), out)

	listed, err := service.searchFiles(context.Background(), root, searchOptions{pattern: "*.txt"})
	require.NoError(t, err)
	assert.Contains(t, listed, unreadable)
	assert.Contains(t, listed, readable)
}

func TestSearchDirectoryEnumerationErrorPropagates(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("running as root can read mode-000 directories")
	}
	root, service := newSearchTestService(t)
	locked := filepath.Join(root, "locked")
	require.NoError(t, os.MkdirAll(locked, 0o755))
	fsTestWrite(t, filepath.Join(locked, "secret.txt"), "needle\n")
	require.NoError(t, os.Chmod(locked, 0o000))
	t.Cleanup(func() { _ = os.Chmod(locked, 0o755) })

	out, err := service.searchFiles(context.Background(), root, searchOptions{pattern: "*.txt"})
	require.Error(t, err)
	assert.Equal(t, "", out)
	assert.Contains(t, err.Error(), locked)
	assert.Contains(t, err.Error(), "cannot open directory")

	contentOut, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
		searchOptions: searchOptions{pattern: "*.txt"},
		query:         "needle",
	})
	require.Error(t, err)
	assert.Equal(t, "", contentOut)
	assert.Contains(t, err.Error(), locked)
	assert.Contains(t, err.Error(), "cannot open directory")
}

func TestSearchFilesContentErrors(t *testing.T) {
	root, service := newSearchTestService(t)
	filePath := filepath.Join(root, "file.txt")
	fsTestWrite(t, filePath, "needle\n")

	t.Run("file path requires directory", func(t *testing.T) {
		out, err := service.searchFilesContent(context.Background(), filePath, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*"},
			query:         "needle",
		})
		require.Error(t, err)
		assert.Equal(t, "", out)
		message := err.Error()
		assert.Contains(t, message, filePath)
		assert.Contains(t, message, "directory is required")
		assert.Contains(t, message, "search_files_content")
	})

	t.Run("missing path", func(t *testing.T) {
		missing := filepath.Join(root, "missing")
		out, err := service.searchFilesContent(context.Background(), missing, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*"},
			query:         "needle",
		})
		require.Error(t, err)
		assert.Equal(t, "", out)
		assert.Contains(t, err.Error(), missing)
		assert.Contains(t, err.Error(), "search_files_content")
	})

	t.Run("invalid regex rejected before scanning", func(t *testing.T) {
		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "[",
			isRegex:       true,
		})
		require.Error(t, err)
		assert.Equal(t, "", out)
		message := err.Error()
		assert.Contains(t, message, "query")
		assert.Contains(t, message, "is_regex=true")
		assert.Contains(t, message, "valid regular expression")
		assert.Contains(t, message, "set is_regex to false")
		assert.Contains(t, message, "search_files_content")
	})

	t.Run("literal mode escapes regex metacharacters", func(t *testing.T) {
		bracketFile := filepath.Join(root, "brackets.txt")
		fsTestWrite(t, bracketFile, "value [1]\n")
		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "brackets.txt"},
			query:         "[1]",
		})
		require.NoError(t, err)
		assert.Equal(t, fmt.Sprintf("%s\n  1:6: value [1]\n\n", bracketFile), out)
	})
}

func TestSearchFilesConcurrentReads(t *testing.T) {
	root, service := newSearchTestService(t)
	for i := 0; i < 8; i++ {
		fsTestWrite(t, filepath.Join(root, fmt.Sprintf("file%d.txt", i)), "needle\n")
	}

	const workers = 8
	var wg sync.WaitGroup
	errs := make(chan error, workers*2)
	for i := 0; i < workers; i++ {
		wg.Add(2)
		go func() {
			defer wg.Done()
			out, err := service.searchFiles(context.Background(), root, searchOptions{pattern: "*.txt"})
			if err != nil {
				errs <- err
				return
			}
			if out == searchFilesNoMatches {
				errs <- fmt.Errorf("searchFiles returned no matches")
			}
		}()
		go func() {
			defer wg.Done()
			out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
				searchOptions: searchOptions{pattern: "*.txt"},
				query:         "needle",
			})
			if err != nil {
				errs <- err
				return
			}
			if !strings.Contains(out, "needle") {
				errs <- fmt.Errorf("searchFilesContent returned no match for needle")
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}
}

func TestExtractSnippetReferenceCases(t *testing.T) {
	cases := []struct {
		name       string
		line       string
		matchStart int
		maxChars   int
		backward   int
		want       string
	}{
		{name: "short line full", line: "match this text", matchStart: 0, maxChars: 20, backward: 5, want: "match this text"},
		{name: "middle match start ellipsis only", line: "this is a long enough line for testing match in middle", matchStart: 40, maxChars: 20, backward: 5, want: "...ing match in middle"},
		{name: "middle match both ellipses", line: "this is a long enough line for testing match in middles .", matchStart: 40, maxChars: 20, backward: 5, want: "...ing match in middles..."},
		{name: "start match end ellipsis only", line: "match is at start but line is long", matchStart: 0, maxChars: 10, backward: 5, want: "match is a..."},
		{name: "near end match start ellipsis only", line: "line is long and match is near end", matchStart: 31, maxChars: 10, backward: 5, want: "...near end"},
		{name: "leading and trailing space trim", line: "     match here with spaces    ", matchStart: 5, maxChars: 10, backward: 5, want: "match here..."},
		{name: "exact end full line no ellipses", line: "some content with match inside", matchStart: 18, maxChars: 30, backward: 18, want: "some content with match inside"},
		{name: "multibyte boundary snapped forward", line: "ab€cdMATCH", matchStart: 7, maxChars: 100, backward: 4, want: "...cdMATCH"},
		{name: "multibyte cap snapped to boundary", line: "ab€cdMATCH", matchStart: 0, maxChars: 3, backward: 0, want: "ab€..."},
		{name: "match inside leading whitespace clamps to start", line: "   needle", matchStart: 1, maxChars: 200, backward: 30, want: "needle"},
		{name: "match after leading whitespace", line: "   needle here", matchStart: 3, maxChars: 200, backward: 30, want: "needle here"},
		{name: "trailing whitespace trimmed", line: "  needle  ", matchStart: 2, maxChars: 200, backward: 30, want: "needle"},
		{name: "zero character cap", line: "abc", matchStart: 0, maxChars: 0, backward: 0, want: "..."},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, extractSnippetWith(tc.line, tc.matchStart, tc.maxChars, tc.backward))
		})
	}
}

func TestExtractSnippetDefaultWindowAndCap(t *testing.T) {
	t.Run("middle match uses 30 byte window and 200 character cap", func(t *testing.T) {
		line := fmt.Sprintf("%sneedle%s", strings.Repeat("a", 100), strings.Repeat("b", 300))
		snippet := extractSnippet(line, 100)
		expected := fmt.Sprintf("...%sneedle%s...", strings.Repeat("a", 30), strings.Repeat("b", 164))
		assert.Equal(t, expected, snippet)
		assert.Equal(t, 206, utf8.RuneCountInString(snippet))
	})

	t.Run("start-only ellipsis", func(t *testing.T) {
		line := fmt.Sprintf("needle%s", strings.Repeat("c", 250))
		assert.Equal(t, fmt.Sprintf("needle%s...", strings.Repeat("c", 194)), extractSnippet(line, 0))
	})

	t.Run("end-only ellipsis", func(t *testing.T) {
		line := fmt.Sprintf("%sneedle", strings.Repeat("d", 250))
		assert.Equal(t, fmt.Sprintf("...%sneedle", strings.Repeat("d", 30)), extractSnippet(line, 250))
	})

	t.Run("200 character cap counts runes on multibyte lines", func(t *testing.T) {
		line := fmt.Sprintf("%sneedle%s", strings.Repeat("é", 300), strings.Repeat("é", 300))
		snippet := extractSnippet(line, 600)
		expected := fmt.Sprintf("...%sneedle%s...", strings.Repeat("é", 15), strings.Repeat("é", 179))
		assert.Equal(t, expected, snippet)
		assert.Equal(t, 206, utf8.RuneCountInString(snippet))
		assert.True(t, utf8.ValidString(snippet))
	})
}

func searchTestDecodeStream(t *testing.T, data []byte, chunkSize int) string {
	t.Helper()
	var decoded bytes.Buffer
	err := decodeSearchStream(context.Background(), bytes.NewReader(data), chunkSize, func(chunk []byte) (bool, error) {
		if _, writeErr := decoded.Write(chunk); writeErr != nil {
			return false, writeErr
		}
		return false, nil
	})
	require.NoError(t, err)
	return decoded.String()
}

func TestDecodeSearchStreamChunkSizes(t *testing.T) {
	cases := []struct {
		name string
		data []byte
		want string
	}{
		{name: "plain bytes", data: []byte("a\x00b"), want: "a\x00b"},
		{name: "utf8 bom stripped", data: []byte("\xef\xbb\xbfhello"), want: "hello"},
		{name: "utf8 bom only", data: []byte("\xef\xbb\xbf"), want: ""},
		{name: "short prefix not bom", data: []byte{0xEF, 0xBB}, want: string([]byte{0xEF, 0xBB})},
		{name: "invalid utf8 preserved", data: []byte{0xFF, 'a'}, want: string([]byte{0xFF, 'a'})},
		{name: "utf16 le ascii", data: []byte{0xFF, 0xFE, 'A', 0x00, 'B', 0x00}, want: "AB"},
		{name: "utf16 be ascii", data: []byte{0xFE, 0xFF, 0x00, 'A', 0x00, 'B'}, want: "AB"},
		{name: "utf16 le surrogate pair", data: []byte{0xFF, 0xFE, 0x3D, 0xD8, 0x00, 0xDE}, want: "\U0001F600"},
		{name: "utf16 be surrogate pair", data: []byte{0xFE, 0xFF, 0xD8, 0x3D, 0xDE, 0x00}, want: "\U0001F600"},
		{name: "utf16 le unpaired surrogate", data: []byte{0xFF, 0xFE, 'A', 0x00, 0x00, 0xD8, 'B', 0x00}, want: "A\uFFFDB"},
		{name: "utf16 be unpaired surrogate", data: []byte{0xFE, 0xFF, 0x00, 'A', 0xD8, 0x00, 0x00, 'B'}, want: "A\uFFFDB"},
		{name: "utf16 le high at end", data: []byte{0xFF, 0xFE, 0x00, 0xD8}, want: "\uFFFD"},
		{name: "utf16 le high then odd", data: []byte{0xFF, 0xFE, 0x00, 0xD8, 'A'}, want: "\uFFFD\uFFFD"},
		{name: "utf16 le odd trailing byte", data: []byte{0xFF, 0xFE, 'A', 0x00, 'B'}, want: "A\uFFFD"},
		{name: "utf16 be odd trailing byte", data: []byte{0xFE, 0xFF, 0x00, 'A', 0x00, 'B', 'C'}, want: "AB\uFFFD"},
		{name: "utf16 bom only", data: []byte{0xFF, 0xFE}, want: ""},
	}
	for _, tc := range cases {
		for _, chunkSize := range []int{1, 2, 3, 5} {
			t.Run(fmt.Sprintf("%s/chunk_%d", tc.name, chunkSize), func(t *testing.T) {
				assert.Equal(t, tc.want, searchTestDecodeStream(t, tc.data, chunkSize))
				assert.Equal(t, tc.want, decodeSearchContent(tc.data))
			})
		}
	}
}

func TestDecodeSearchStreamShortReads(t *testing.T) {
	cases := []struct {
		name string
		data []byte
		want string
	}{
		{name: "utf8 bom", data: []byte("\xef\xbb\xbfhello"), want: "hello"},
		{name: "short prefix", data: []byte{0xEF, 0xBB}, want: string([]byte{0xEF, 0xBB})},
		{name: "utf16 le", data: []byte{0xFF, 0xFE, 'A', 0x00, 'B', 0x00}, want: "AB"},
		{name: "utf16 be", data: []byte{0xFE, 0xFF, 0x00, 'A', 0x00, 'B'}, want: "AB"},
		{name: "utf16 surrogate and odd byte", data: []byte{0xFF, 0xFE, 0x3D, 0xD8, 0x00, 0xDE, 'Z'}, want: "\U0001F600\uFFFD"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var decoded bytes.Buffer
			reader := iotest.OneByteReader(bytes.NewReader(tc.data))
			err := decodeSearchStream(context.Background(), reader, 4, func(chunk []byte) (bool, error) {
				if _, writeErr := decoded.Write(chunk); writeErr != nil {
					return false, writeErr
				}
				return false, nil
			})
			require.NoError(t, err)
			assert.Equal(t, tc.want, decoded.String())
		})
	}
}

func TestSearchFilesContentStreamingChunkBoundaries(t *testing.T) {
	t.Run("line and match span chunk boundary", func(t *testing.T) {
		root, service := newSearchTestService(t)
		path := filepath.Join(root, "span.txt")
		line1 := fmt.Sprintf("%sneedle%s", strings.Repeat("a", searchReadChunkSize-3), strings.Repeat("b", 20))
		content := fmt.Sprintf("%s\nsecond needle\n", line1)
		fsTestWrite(t, path, content)

		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.NoError(t, err)
		start := searchReadChunkSize - 3
		expected := fmt.Sprintf(
			"%s\n  1:%d: %s\n  2:7: second needle\n\n",
			path, start, extractSnippet(line1, start),
		)
		assert.Equal(t, expected, out)
	})

	t.Run("NUL at and near chunk boundary stops scanning", func(t *testing.T) {
		offsets := []int{searchReadChunkSize - 1, searchReadChunkSize, searchReadChunkSize + 1}
		for _, offset := range offsets {
			t.Run(fmt.Sprintf("offset_%d", offset), func(t *testing.T) {
				root, service := newSearchTestService(t)
				path := filepath.Join(root, "nul-boundary.txt")
				prefix := "needle first\n"
				content := make([]byte, 0, offset+len("needle after\n"))
				content = append(content, prefix...)
				content = append(content, bytes.Repeat([]byte("x"), offset-len(prefix))...)
				content = append(content, 0)
				content = append(content, "needle after\n"...)
				require.Greater(t, len(content), offset)
				searchTestWriteBytes(t, path, content)

				out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
					searchOptions: searchOptions{pattern: "*.txt"},
					query:         "needle",
				})
				require.NoError(t, err)
				assert.Equal(t, fmt.Sprintf("%s\n  1:0: needle first\n\n", path), out)

				afterOut, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
					searchOptions: searchOptions{pattern: "*.txt"},
					query:         "needle after",
				})
				require.NoError(t, err)
				assert.Equal(t, "No matches found in the files content.", afterOut)
			})
		}
	})

	t.Run("invalid utf8 in later matching line drops earlier matches", func(t *testing.T) {
		root, service := newSearchTestService(t)
		path := filepath.Join(root, "invalid-late.txt")
		firstLine := "needle first\n"
		fillerLen := searchReadChunkSize - 1 - len(firstLine)
		fillerLine := fmt.Sprintf("%s\n", strings.Repeat("p", fillerLen-1))
		content := make([]byte, 0, searchReadChunkSize+len("needle bad\n"))
		content = append(content, firstLine...)
		content = append(content, fillerLine...)
		content = append(content, 0xFF)
		content = append(content, "needle bad\n"...)
		require.Equal(t, searchReadChunkSize-1, len(firstLine)+len(fillerLine))
		searchTestWriteBytes(t, path, content)

		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.NoError(t, err)
		assert.Equal(t, "No matches found in the files content.", out)
	})

	t.Run("large multi chunk file with single match near end", func(t *testing.T) {
		root, service := newSearchTestService(t)
		path := filepath.Join(root, "large.txt")
		fillerLine := fmt.Sprintf("%s\n", strings.Repeat("x", 1023))
		lines := 8 * searchReadChunkSize / len(fillerLine)
		var builder strings.Builder
		for i := 0; i < lines; i++ {
			builder.WriteString(fillerLine)
		}
		builder.WriteString("prefix needle suffix\n")
		fsTestWrite(t, path, builder.String())
		require.Greater(t, len(builder.String()), 4*searchReadChunkSize)

		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.NoError(t, err)
		expected := fmt.Sprintf("%s\n  %d:7: prefix needle suffix\n\n", path, lines+1)
		assert.Equal(t, expected, out)
	})

	t.Run("utf16 surrogate pair split across chunk boundary", func(t *testing.T) {
		for _, littleEndian := range []bool{true, false} {
			name := "be"
			if littleEndian {
				name = "le"
			}
			t.Run(name, func(t *testing.T) {
				root, service := newSearchTestService(t)
				path := filepath.Join(root, fmt.Sprintf("split-%s.txt", name))
				units := searchReadChunkSize / 2
				line := fmt.Sprintf("%s😀 needle", strings.Repeat("a", units-1))
				data := searchTestEncodeUTF16(t, fmt.Sprintf("%s\n", line), littleEndian)
				searchTestWriteBytes(t, path, data)

				out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
					searchOptions: searchOptions{pattern: "*.txt"},
					query:         "needle",
				})
				require.NoError(t, err)
				start := units + 4
				expected := fmt.Sprintf("%s\n  1:%d: %s\n\n", path, start, extractSnippet(line, start))
				assert.Equal(t, expected, out)
				assert.Contains(t, out, "😀")
			})
		}
	})

	t.Run("utf16 odd trailing byte at end of stream", func(t *testing.T) {
		root, service := newSearchTestService(t)
		path := filepath.Join(root, "odd.txt")
		data := append(searchTestEncodeUTF16(t, "needle\n", true), 0x7F)
		searchTestWriteBytes(t, path, data)

		out, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "\uFFFD",
		})
		require.NoError(t, err)
		assert.Equal(t, fmt.Sprintf("%s\n  2:0: \uFFFD\n\n", path), out)

		needleOut, err := service.searchFilesContent(context.Background(), root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.NoError(t, err)
		assert.Equal(t, fmt.Sprintf("%s\n  1:0: needle\n\n", path), needleOut)
	})
}

type searchTestBudgetContext struct {
	context.Context
	mu        sync.Mutex
	remaining int
	cancelErr error
	calls     int
}

func newSearchTestBudgetContext(remaining int) *searchTestBudgetContext {
	return &searchTestBudgetContext{Context: context.Background(), remaining: remaining}
}

func (c *searchTestBudgetContext) Err() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.calls++
	if c.cancelErr != nil {
		return c.cancelErr
	}
	if c.remaining <= 0 {
		c.cancelErr = context.Canceled
		return c.cancelErr
	}
	c.remaining--
	return nil
}

func (c *searchTestBudgetContext) callCount() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.calls
}

func TestSearchContextCancellation(t *testing.T) {
	t.Run("pre-canceled search_files and search_files_content", func(t *testing.T) {
		root, service := newSearchTestService(t)
		fsTestWrite(t, filepath.Join(root, "file.txt"), "needle\n")
		ctx, cancel := context.WithCancel(context.Background())
		cancel()

		out, err := service.searchFiles(ctx, root, searchOptions{pattern: "*.txt"})
		require.Error(t, err)
		assert.Empty(t, out)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Contains(t, err.Error(), "search_files canceled")
		assert.Contains(t, err.Error(), "retry")

		contentOut, err := service.searchFilesContent(ctx, root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.Error(t, err)
		assert.Empty(t, contentOut)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Contains(t, err.Error(), "search_files_content canceled")
		assert.Contains(t, err.Error(), "retry")
	})

	t.Run("expired deadline is distinguished from cancellation", func(t *testing.T) {
		root, service := newSearchTestService(t)
		fsTestWrite(t, filepath.Join(root, "file.txt"), "needle\n")
		ctx, cancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
		defer cancel()

		out, err := service.searchFiles(ctx, root, searchOptions{pattern: "*.txt"})
		require.Error(t, err)
		assert.Empty(t, out)
		assert.ErrorIs(t, err, context.DeadlineExceeded)
		assert.Contains(t, err.Error(), "search_files deadline exceeded")
		assert.Contains(t, err.Error(), "retry")

		contentOut, err := service.searchFilesContent(ctx, root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.Error(t, err)
		assert.Empty(t, contentOut)
		assert.ErrorIs(t, err, context.DeadlineExceeded)
		assert.Contains(t, err.Error(), "search_files_content deadline exceeded")
		assert.Contains(t, err.Error(), "retry")
	})

	t.Run("cancellation during traversal stops promptly", func(t *testing.T) {
		root, service := newSearchTestService(t)
		const fileCount = 60
		for i := 0; i < fileCount; i++ {
			fsTestWrite(t, filepath.Join(root, fmt.Sprintf("file%02d.txt", i)), "needle\n")
		}
		ctx := newSearchTestBudgetContext(5)
		out, err := service.searchFiles(ctx, root, searchOptions{pattern: "*.txt"})
		require.Error(t, err)
		assert.Empty(t, out)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Contains(t, err.Error(), "search_files canceled")
		assert.Contains(t, err.Error(), "retry")
		assert.Less(t, ctx.callCount(), 20)
		assert.Less(t, ctx.callCount(), fileCount)
	})

	t.Run("cancellation during content streaming stops promptly", func(t *testing.T) {
		root, service := newSearchTestService(t)
		const lineCount = 10
		var builder strings.Builder
		for i := 0; i < lineCount; i++ {
			builder.WriteString(strings.Repeat("x", searchReadChunkSize-1))
			builder.WriteString("\n")
		}
		path := filepath.Join(root, "large.txt")
		fsTestWrite(t, path, builder.String())
		require.Greater(t, len(builder.String()), 5*searchReadChunkSize)
		ctx := newSearchTestBudgetContext(12)
		out, err := service.searchFilesContent(ctx, root, contentSearchOptions{
			searchOptions: searchOptions{pattern: "*.txt"},
			query:         "needle",
		})
		require.Error(t, err)
		assert.Empty(t, out)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Contains(t, err.Error(), "search_files_content canceled")
		assert.Contains(t, err.Error(), "retry")
		assert.Less(t, ctx.callCount(), 30)
		assert.Less(t, ctx.callCount(), lineCount*2)
	})
}
