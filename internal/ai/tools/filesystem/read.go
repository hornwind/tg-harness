package filesystem

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/internal/ai/tools/pathscope"
)

const readStreamBufferSize = 32 * 1024

func (s *Service) listAllowedDirectories(ctx context.Context) (string, error) {
	if err := readCheckContext(ctx, toolListAllowedDirectories); err != nil {
		return "", err
	}
	paths := s.AllowedDirectories()
	if len(paths) == 0 {
		return "Allowed directories list is empty!", nil
	}
	return fmt.Sprintf("Allowed directories:\n%s", strings.Join(paths, "\n")), nil
}

func (s *Service) listDirectory(ctx context.Context, rawPath string) (string, error) {
	if err := readCheckContext(ctx, toolListDirectory); err != nil {
		return "", err
	}
	resolved, err := s.readRequireDirectory(ctx, toolListDirectory, "path", rawPath)
	if err != nil {
		return "", err
	}
	entries, err := s.readDirEntriesContext(ctx, resolved)
	if err != nil {
		return "", s.readIOError(toolListDirectory, "path", rawPath, err)
	}
	lines := make([]string, 0, len(entries))
	for _, entry := range entries {
		if err := readCheckContext(ctx, toolListDirectory); err != nil {
			return "", err
		}
		entryType := "[FILE]"
		if entry.IsDir {
			entryType = "[DIR]"
		}
		lines = append(lines, fmt.Sprintf("%s %s", entryType, entry.Name))
	}
	if err := readCheckContext(ctx, toolListDirectory); err != nil {
		return "", err
	}
	return strings.Join(lines, "\n"), nil
}

func (s *Service) listDirectoryWithSizes(ctx context.Context, rawPath string) (string, error) {
	if err := readCheckContext(ctx, toolListDirectoryWithSizes); err != nil {
		return "", err
	}
	resolved, err := s.readRequireDirectory(ctx, toolListDirectoryWithSizes, "path", rawPath)
	if err != nil {
		return "", err
	}
	entries, err := s.readDirEntriesContext(ctx, resolved)
	if err != nil {
		return "", s.readIOError(toolListDirectoryWithSizes, "path", rawPath, err)
	}
	if err := readCheckContext(ctx, toolListDirectoryWithSizes); err != nil {
		return "", err
	}
	slices.SortStableFunc(entries, func(a, b Entry) int {
		return strings.Compare(a.Name, b.Name)
	})

	var builder strings.Builder
	fileCount := 0
	dirCount := 0
	var totalSize int64
	for _, entry := range entries {
		if err := readCheckContext(ctx, toolListDirectoryWithSizes); err != nil {
			return "", err
		}
		if entry.IsDir {
			_, _ = fmt.Fprintf(&builder, "[DIR]  %-30s\n", entry.Name)
			dirCount++
			continue
		}
		_, _ = fmt.Fprintf(&builder, "[FILE] %-30s %10s\n", entry.Name, formatBytes(entry.Size))
		fileCount++
		totalSize += entry.Size
	}
	if err := readCheckContext(ctx, toolListDirectoryWithSizes); err != nil {
		return "", err
	}
	_, _ = fmt.Fprintf(&builder, "\nTotal: %d files, %d directories\n", fileCount, dirCount)
	_, _ = fmt.Fprintf(&builder, "Total size: %s\n", formatBytes(totalSize))
	return builder.String(), nil
}

func (s *Service) directoryTree(ctx context.Context, rawPath string, maxDepth *int) (string, error) {
	if err := readCheckContext(ctx, toolDirectoryTree); err != nil {
		return "", err
	}
	resolved, err := s.ResolvePath(rawPath, "path")
	if err != nil {
		return "", err
	}
	if err := readCheckContext(ctx, toolDirectoryTree); err != nil {
		return "", err
	}
	info, err := s.StatResolved(resolved)
	if err != nil {
		return "", s.readIOError(toolDirectoryTree, "path", rawPath, err)
	}
	if !info.IsDir() {
		return "", fmt.Errorf(
			"%s failed for path %q: Root path must be a directory; provide a path to a directory inside the allowed directories and retry",
			toolDirectoryTree, rawPath,
		)
	}
	if err := readCheckContext(ctx, toolDirectoryTree); err != nil {
		return "", err
	}
	entries, count, err := s.buildTreeContext(ctx, resolved, maxDepth)
	if err != nil {
		return "", s.readIOError(toolDirectoryTree, "path", rawPath, err)
	}
	if count == 0 {
		return "", fmt.Errorf(
			"%s failed for path %q: Could not find any entries; the directory is empty or max_depth excludes every entry; provide a non-empty directory or increase max_depth and retry",
			toolDirectoryTree, rawPath,
		)
	}
	nodes, err := readTreeJSONNodes(ctx, entries)
	if err != nil {
		return "", s.readIOError(toolDirectoryTree, "path", rawPath, err)
	}
	if err := readCheckContext(ctx, toolDirectoryTree); err != nil {
		return "", err
	}

	var buffer bytes.Buffer
	encoder := json.NewEncoder(&buffer)
	encoder.SetEscapeHTML(false)
	encoder.SetIndent("", "  ")
	if err := encoder.Encode(nodes); err != nil {
		return "", fmt.Errorf(
			"%s failed for path %q: could not encode the directory tree as JSON: %w; retry the call",
			toolDirectoryTree, rawPath, err,
		)
	}
	if err := readCheckContext(ctx, toolDirectoryTree); err != nil {
		return "", err
	}
	return strings.TrimSuffix(buffer.String(), "\n"), nil
}

func (s *Service) directorySize(ctx context.Context, rawPath, outputFormat string) (string, error) {
	if err := readCheckContext(ctx, toolDirectorySize); err != nil {
		return "", err
	}
	resolved, err := s.readRequireDirectory(ctx, toolDirectorySize, "root_path", rawPath)
	if err != nil {
		return "", err
	}
	total, err := s.directorySizeContext(ctx, resolved)
	if err != nil {
		return "", s.readIOError(toolDirectorySize, "root_path", rawPath, err)
	}
	if err := readCheckContext(ctx, toolDirectorySize); err != nil {
		return "", err
	}
	switch outputFormat {
	case readOutputFormatBytes:
		return strconv.FormatInt(total, 10), nil
	case "", readOutputFormatHumanReadable:
		return formatBytes(total), nil
	default:
		return "", fmt.Errorf(
			"%s failed for root_path %q: unsupported output_format %q; pass %q or %q and retry",
			toolDirectorySize, rawPath, outputFormat, readOutputFormatHumanReadable, readOutputFormatBytes,
		)
	}
}

func (s *Service) getFileInfo(ctx context.Context, rawPath string) (string, error) {
	if err := readCheckContext(ctx, toolGetFileInfo); err != nil {
		return "", err
	}
	resolved, err := s.ResolvePath(rawPath, "path")
	if err != nil {
		return "", err
	}
	if err := readCheckContext(ctx, toolGetFileInfo); err != nil {
		return "", err
	}
	info, err := s.StatResolved(resolved)
	if err != nil {
		return "", s.readIOError(toolGetFileInfo, "path", rawPath, err)
	}
	if err := readCheckContext(ctx, toolGetFileInfo); err != nil {
		return "", err
	}
	created, modified, accessed := fileTimes(resolved.Root.Handle, resolved.Relative, info)
	if err := readCheckContext(ctx, toolGetFileInfo); err != nil {
		return "", err
	}
	return fmt.Sprintf(
		"size: %d\ncreated: %s\nmodified: %s\naccessed: %s\nisDirectory: %t\nisFile: %t\npermissions: %s\n",
		info.Size(),
		formatTimestamp(created),
		formatTimestamp(modified),
		formatTimestamp(accessed),
		info.IsDir(),
		info.Mode().IsRegular(),
		formatPermissions(info.Mode()),
	), nil
}

func (s *Service) readTextFile(ctx context.Context, rawPath string, withLineNumbers bool) (string, error) {
	if err := readCheckContext(ctx, toolReadFile); err != nil {
		return "", err
	}
	content, err := s.readStrictUTF8Content(ctx, rawPath, "path", toolReadFile)
	if err != nil {
		return "", err
	}
	if !withLineNumbers {
		if err := readCheckContext(ctx, toolReadFile); err != nil {
			return "", err
		}
		return content, nil
	}
	return readFormatNumberedLines(ctx, content)
}

func (s *Service) readMultipleFiles(ctx context.Context, paths []string) (string, error) {
	if err := readCheckContext(ctx, toolReadMultipleFiles); err != nil {
		return "", err
	}
	if len(paths) == 0 {
		return "", nil
	}
	sections := make([]string, 0, len(paths))
	for i, rawPath := range paths {
		if err := readCheckContext(ctx, toolReadMultipleFiles); err != nil {
			return "", err
		}
		parameter := fmt.Sprintf("paths[%d]", i)
		content, err := s.readStrictUTF8Content(ctx, rawPath, parameter, toolReadMultipleFiles)
		if err != nil {
			if readIsContextError(err) {
				return "", err
			}
			sections = append(sections, fmt.Sprintf("%s: Error - %s", rawPath, err.Error()))
			continue
		}
		sections = append(sections, fmt.Sprintf("%s:\n%s\n", rawPath, content))
	}
	if err := readCheckContext(ctx, toolReadMultipleFiles); err != nil {
		return "", err
	}
	return strings.Join(sections, "\n---\n"), nil
}

func (s *Service) headFile(ctx context.Context, rawPath string, lines int) (string, error) {
	return s.withRegularReadFile(ctx, rawPath, "path", toolHeadFile, func(_ pathscope.Resolved, file *os.File) (string, error) {
		if lines <= 0 {
			return "", nil
		}
		reader := bufio.NewReaderSize(file, readStreamBufferSize)
		var builder strings.Builder
		for read := 0; read < lines; read++ {
			if err := readCheckContext(ctx, toolHeadFile); err != nil {
				return "", err
			}
			line, hasLine, err := readLineWithContext(ctx, reader, toolHeadFile)
			if err != nil {
				return "", s.readIOError(toolHeadFile, "path", rawPath, err)
			}
			if !hasLine {
				break
			}
			readAppendLossy(&builder, line)
		}
		return builder.String(), nil
	})
}

func (s *Service) tailFile(ctx context.Context, rawPath string, lines int) (string, error) {
	return s.withRegularReadFile(ctx, rawPath, "path", toolTailFile, func(_ pathscope.Resolved, file *os.File) (string, error) {
		if lines <= 0 {
			return "", nil
		}
		if err := readCheckContext(ctx, toolTailFile); err != nil {
			return "", err
		}
		info, err := file.Stat()
		if err != nil {
			return "", s.readIOError(toolTailFile, "path", rawPath, err)
		}
		size := info.Size()
		if size == 0 {
			return "", nil
		}
		lastByte := make([]byte, 1)
		if _, err := file.ReadAt(lastByte, size-1); err != nil {
			return "", s.readIOError(toolTailFile, "path", rawPath, err)
		}
		scanEnd := size
		if lastByte[0] == '\n' {
			scanEnd = size - 1
		}
		start, err := readFindTailStart(ctx, file, scanEnd, lines, toolTailFile)
		if err != nil {
			return "", s.readIOError(toolTailFile, "path", rawPath, err)
		}
		if start > 0 {
			if _, err := file.Seek(start, io.SeekStart); err != nil {
				return "", s.readIOError(toolTailFile, "path", rawPath, err)
			}
		}
		reader := bufio.NewReaderSize(file, readStreamBufferSize)
		var builder strings.Builder
		for {
			if err := readCheckContext(ctx, toolTailFile); err != nil {
				return "", err
			}
			line, hasLine, err := readLineWithContext(ctx, reader, toolTailFile)
			if err != nil {
				return "", s.readIOError(toolTailFile, "path", rawPath, err)
			}
			if !hasLine {
				break
			}
			readAppendLossy(&builder, line)
		}
		return builder.String(), nil
	})
}

func (s *Service) readFileLines(ctx context.Context, rawPath string, offset int, limit *int) (string, error) {
	return s.withRegularReadFile(ctx, rawPath, "path", toolReadFileLines, func(_ pathscope.Resolved, file *os.File) (string, error) {
		if limit != nil && *limit <= 0 {
			return "", nil
		}
		reader := bufio.NewReaderSize(file, readStreamBufferSize)
		for skipped := 0; skipped < offset; skipped++ {
			if err := readCheckContext(ctx, toolReadFileLines); err != nil {
				return "", err
			}
			_, hasLine, err := readLineWithContext(ctx, reader, toolReadFileLines)
			if err != nil {
				return "", s.readIOError(toolReadFileLines, "path", rawPath, err)
			}
			if !hasLine {
				return "", nil
			}
		}
		var builder strings.Builder
		remaining := -1
		if limit != nil {
			remaining = *limit
		}
		for remaining != 0 {
			if err := readCheckContext(ctx, toolReadFileLines); err != nil {
				return "", err
			}
			line, hasLine, err := readLineWithContext(ctx, reader, toolReadFileLines)
			if err != nil {
				return "", s.readIOError(toolReadFileLines, "path", rawPath, err)
			}
			if !hasLine {
				break
			}
			readAppendLossy(&builder, line)
			if remaining > 0 {
				remaining--
			}
		}
		return builder.String(), nil
	})
}

func (s *Service) readRequireDirectory(ctx context.Context, operation, parameter, rawPath string) (pathscope.Resolved, error) {
	if err := readCheckContext(ctx, operation); err != nil {
		return pathscope.Resolved{}, err
	}
	resolved, err := s.ResolvePath(rawPath, parameter)
	if err != nil {
		return pathscope.Resolved{}, err
	}
	if err := readCheckContext(ctx, operation); err != nil {
		return pathscope.Resolved{}, err
	}
	info, err := s.StatResolved(resolved)
	if err != nil {
		return pathscope.Resolved{}, s.readIOError(operation, parameter, rawPath, err)
	}
	if err := readCheckContext(ctx, operation); err != nil {
		return pathscope.Resolved{}, err
	}
	if !info.IsDir() {
		return pathscope.Resolved{}, fmt.Errorf(
			"%s failed for %s %q: %q is not a directory; provide a path to a directory inside the allowed directories and retry",
			operation, parameter, rawPath, resolved.DisplayPath,
		)
	}
	return resolved, nil
}

func (s *Service) withRegularReadFile(
	ctx context.Context,
	rawPath, parameter, operation string,
	fn func(pathscope.Resolved, *os.File) (string, error),
) (string, error) {
	if err := readCheckContext(ctx, operation); err != nil {
		return "", err
	}
	resolved, err := s.ResolvePath(rawPath, parameter)
	if err != nil {
		return "", err
	}
	if err := readCheckContext(ctx, operation); err != nil {
		return "", err
	}
	file, err := openRegularRead(resolved.Root.Handle, resolved.Relative)
	if err != nil {
		return "", s.readIOError(operation, parameter, rawPath, err)
	}
	output, runErr := fn(resolved, file)
	closeErr := file.Close()
	if runErr != nil {
		return "", runErr
	}
	if closeErr != nil {
		return "", s.readIOError(operation, parameter, rawPath, closeErr)
	}
	return output, nil
}

func (s *Service) readStrictUTF8Content(ctx context.Context, rawPath, parameter, operation string) (string, error) {
	return s.withRegularReadFile(ctx, rawPath, parameter, operation, func(resolved pathscope.Resolved, file *os.File) (string, error) {
		data, err := readAllContext(ctx, file, operation)
		if err != nil {
			return "", s.readIOError(operation, parameter, rawPath, err)
		}
		if !utf8.Valid(data) {
			return "", fmt.Errorf(
				"%s failed for %s %q: %q is not valid UTF-8 text; use a UTF-8 encoded text file inside the allowed directories and retry",
				operation, parameter, rawPath, resolved.DisplayPath,
			)
		}
		return string(data), nil
	})
}

func readAllContext(ctx context.Context, file *os.File, operation string) ([]byte, error) {
	var builder bytes.Buffer
	buffer := make([]byte, readStreamBufferSize)
	for {
		if err := readCheckContext(ctx, operation); err != nil {
			return nil, err
		}
		n, readErr := file.Read(buffer)
		if n > 0 {
			_, _ = builder.Write(buffer[:n])
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				return builder.Bytes(), nil
			}
			return nil, readErr
		}
	}
}

func readLineWithContext(ctx context.Context, reader *bufio.Reader, operation string) (string, bool, error) {
	var builder strings.Builder
	for {
		if err := readCheckContext(ctx, operation); err != nil {
			return "", false, err
		}
		fragment, readErr := reader.ReadSlice('\n')
		if len(fragment) > 0 {
			_, _ = builder.Write(fragment)
		}
		switch {
		case readErr == nil:
			return builder.String(), true, nil
		case errors.Is(readErr, bufio.ErrBufferFull):
			continue
		case errors.Is(readErr, io.EOF):
			if builder.Len() == 0 {
				return "", false, nil
			}
			return builder.String(), true, nil
		default:
			return "", false, readErr
		}
	}
}

func readFindTailStart(ctx context.Context, file *os.File, scanEnd int64, wanted int, operation string) (int64, error) {
	if scanEnd <= 0 || wanted <= 0 {
		return 0, nil
	}
	buffer := make([]byte, readStreamBufferSize)
	remaining := wanted
	pos := scanEnd
	for pos > 0 {
		if err := readCheckContext(ctx, operation); err != nil {
			return 0, err
		}
		readSize := int64(len(buffer))
		if pos < readSize {
			readSize = pos
		}
		pos -= readSize
		n, err := file.ReadAt(buffer[:int(readSize)], pos)
		if err != nil && !errors.Is(err, io.EOF) {
			return 0, err
		}
		for i := n - 1; i >= 0; i-- {
			if buffer[i] != '\n' {
				continue
			}
			remaining--
			if remaining == 0 {
				return pos + int64(i) + 1, nil
			}
		}
		if int64(n) < readSize {
			return 0, nil
		}
	}
	return 0, nil
}

func readAppendLossy(builder *strings.Builder, line string) {
	_, _ = builder.WriteString(strings.ToValidUTF8(line, "\uFFFD"))
}

func readFormatNumberedLines(ctx context.Context, content string) (string, error) {
	if err := readCheckContext(ctx, toolReadFile); err != nil {
		return "", err
	}
	if content == "" {
		return "", nil
	}
	hasTrailingNewline := strings.HasSuffix(content, "\n")
	lines := strings.Split(content, "\n")
	if hasTrailingNewline {
		lines = lines[:len(lines)-1]
	}
	var builder strings.Builder
	for i, line := range lines {
		if err := readCheckContext(ctx, toolReadFile); err != nil {
			return "", err
		}
		if i > 0 {
			builder.WriteByte('\n')
		}
		if hasTrailingNewline || i < len(lines)-1 {
			line = strings.TrimSuffix(line, "\r")
		}
		_, _ = fmt.Fprintf(&builder, "%6d | %s", i+1, line)
	}
	return builder.String(), nil
}

func readCheckContext(ctx context.Context, operation string) error {
	if ctx == nil {
		return fmt.Errorf("%s canceled: no context was provided; pass a non-nil context and retry", operation)
	}
	return readContextCause(operation, ctx.Err())
}

func readContextCause(operation string, err error) error {
	if errors.Is(err, context.Canceled) {
		return fmt.Errorf("%s canceled: %w; retry the operation if it is still needed", operation, context.Canceled)
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return fmt.Errorf("%s deadline exceeded: %w; retry the operation with more time or a smaller file or directory", operation, context.DeadlineExceeded)
	}
	return err
}

func readIsContextError(err error) bool {
	return errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded)
}

func (s *Service) readIOError(operation, parameter, rawPath string, err error) error {
	if err == nil {
		return nil
	}
	if readIsContextError(err) {
		return readContextCause(operation, err)
	}
	return s.PathError(operation, parameter, rawPath, err)
}

type readTreeDirectoryJSON struct {
	Children []any  `json:"children"`
	Name     string `json:"name"`
	Type     string `json:"type"`
}

type readTreeFileJSON struct {
	Name string `json:"name"`
	Type string `json:"type"`
}

func readTreeJSONNodes(ctx context.Context, entries []TreeEntry) ([]any, error) {
	nodes := make([]any, 0, len(entries))
	for _, entry := range entries {
		if err := readCheckContext(ctx, toolDirectoryTree); err != nil {
			return nil, err
		}
		if entry.IsDir {
			children, err := readTreeJSONNodes(ctx, entry.Children)
			if err != nil {
				return nil, err
			}
			nodes = append(nodes, readTreeDirectoryJSON{
				Children: children,
				Name:     entry.Name,
				Type:     "directory",
			})
			continue
		}
		nodes = append(nodes, readTreeFileJSON{
			Name: entry.Name,
			Type: "file",
		})
	}
	return nodes, nil
}
