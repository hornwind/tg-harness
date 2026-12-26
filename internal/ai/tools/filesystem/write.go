package filesystem

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/internal/ai/tools/pathscope"
)

type editOperation struct {
	oldText string
	newText string
}

func rejectFileTrailingSeparator(operation, rawPath string) error {
	if rawPath == "" || !os.IsPathSeparator(rawPath[len(rawPath)-1]) {
		return nil
	}
	return fmt.Errorf(
		"%s failed for path %q: the path ends with a directory separator; provide a file path without a trailing directory separator, then retry",
		operation, rawPath,
	)
}

func rejectMoveDestinationTrailingSeparator(rawDestination string) error {
	if rawDestination == "" || !os.IsPathSeparator(rawDestination[len(rawDestination)-1]) {
		return nil
	}
	return fmt.Errorf(
		"move_file failed for destination %q: the destination path ends with a directory separator; provide a destination path without a trailing directory separator (for a directory destination, omit the trailing separator), then retry",
		rawDestination,
	)
}

const createDirectoryMaxSymlinkDepth = 40

func (s *Service) createDirectory(ctx context.Context, rawPath string) (string, error) {
	if err := writeContextError(ctx, "create_directory"); err != nil {
		return "", err
	}
	resolved, err := s.ResolvePath(rawPath, "path")
	if err != nil {
		return "", err
	}
	if err := writeContextError(ctx, "create_directory"); err != nil {
		return "", err
	}
	if err := s.ensureDirectory(ctx, resolved, rawPath, 0); err != nil {
		return "", err
	}
	return fmt.Sprintf("Successfully created directory %s", rawPath), nil
}

func (s *Service) ensureDirectory(
	ctx context.Context,
	resolved pathscope.Resolved,
	rawPath string,
	depth int,
) error {
	if resolved.Relative == "." {
		return nil
	}
	if depth > createDirectoryMaxSymlinkDepth {
		return fmt.Errorf(
			"create_directory failed for path %q: the symbolic link chain used to reach the directory is too deep; replace the chain with a direct path inside the allowed directories, then retry. Allowed directories: %s",
			rawPath, s.allowedDirsLabel(),
		)
	}

	root := resolved.Root.Handle
	missingParent, err := checkCreateDirectoryParents(root, resolved.Relative)
	if err != nil {
		return fmt.Errorf(
			"create_directory failed for path %q: %v; use a path whose parent components are regular directories inside the allowed directories, then retry. Allowed directories: %s",
			rawPath, err, s.allowedDirsLabel(),
		)
	}
	if missingParent {
		return s.mkdirAllDirectory(ctx, resolved, rawPath)
	}

	info, statErr := root.Lstat(resolved.Relative)
	if statErr != nil {
		if errors.Is(statErr, fs.ErrNotExist) {
			return s.mkdirAllDirectory(ctx, resolved, rawPath)
		}
		return s.PathError("create_directory", "path", rawPath, statErr)
	}
	if info.Mode()&fs.ModeSymlink == 0 {
		return s.mkdirAllDirectory(ctx, resolved, rawPath)
	}

	targetInfo, targetErr := root.Stat(resolved.Relative)
	if targetErr == nil {
		if targetInfo.IsDir() {
			return nil
		}
		return s.mkdirAllDirectory(ctx, resolved, rawPath)
	}
	if !errors.Is(targetErr, fs.ErrNotExist) {
		return s.PathError("create_directory", "path", rawPath, targetErr)
	}
	return s.createThroughDanglingSymlink(ctx, resolved, rawPath, depth)
}

func checkCreateDirectoryParents(root *os.Root, rel string) (bool, error) {
	components := strings.Split(rel, string(os.PathSeparator))
	for i := range len(components) - 1 {
		prefix := strings.Join(components[:i+1], string(os.PathSeparator))
		info, err := root.Lstat(prefix)
		if errors.Is(err, fs.ErrNotExist) {
			return true, nil
		}
		if err != nil {
			return false, fmt.Errorf("cannot inspect the parent path component %q: %w", prefix, err)
		}
		switch {
		case info.Mode()&fs.ModeSymlink != 0:
			return false, fmt.Errorf(
				"the parent path component %q is a symbolic link and cannot be traversed for directory creation",
				prefix,
			)
		case !info.IsDir():
			return false, fmt.Errorf("the parent path component %q is not a directory", prefix)
		}
	}
	return false, nil
}

func (s *Service) createThroughDanglingSymlink(
	ctx context.Context,
	resolved pathscope.Resolved,
	rawPath string,
	depth int,
) error {
	target, err := resolved.Root.Handle.Readlink(resolved.Relative)
	if err != nil {
		return s.PathError(
			"create_directory", "path", rawPath,
			fmt.Errorf(
				"cannot read the target of the dangling symbolic link %q: %w; replace the link with a path inside the allowed directories or fix its target, then retry",
				resolved.DisplayPath, err,
			),
		)
	}
	if filepath.IsAbs(target) {
		return fmt.Errorf(
			"create_directory failed for path %q: the dangling symbolic link %q has an absolute target, which is not allowed; use a relative link target inside the allowed directories, then retry. Allowed directories: %s",
			rawPath, resolved.DisplayPath, s.allowedDirsLabel(),
		)
	}
	rawTarget := fmt.Sprintf(
		"%s%c%s",
		filepath.Dir(resolved.DisplayPath),
		os.PathSeparator,
		target,
	)
	targetResolved, resolveErr := s.roots.Resolve(rawTarget)
	if resolveErr != nil {
		return fmt.Errorf(
			"create_directory failed for path %q: the dangling symbolic link %q has a target that cannot be created inside the same allowed directory; use a relative link target inside the allowed directories, then retry. Allowed directories: %s",
			rawPath, resolved.DisplayPath, s.allowedDirsLabel(),
		)
	}
	if !pathscope.Contains(resolved.Root.DisplayPath, targetResolved.DisplayPath) {
		return fmt.Errorf(
			"create_directory failed for path %q: the dangling symbolic link %q points into a different allowed directory; keep the link target inside the same allowed directory, then retry. Allowed directories: %s",
			rawPath, resolved.DisplayPath, s.allowedDirsLabel(),
		)
	}
	relativeTarget, relErr := filepath.Rel(resolved.Root.DisplayPath, targetResolved.DisplayPath)
	if relErr != nil {
		return fmt.Errorf(
			"create_directory failed for path %q: the dangling symbolic link %q has a target that cannot be resolved inside the same allowed directory; use a relative link target inside the allowed directories, then retry. Allowed directories: %s",
			rawPath, resolved.DisplayPath, s.allowedDirsLabel(),
		)
	}
	targetResolved = pathscope.Resolved{
		Root:        resolved.Root,
		Relative:    relativeTarget,
		DisplayPath: targetResolved.DisplayPath,
	}
	return s.ensureDirectory(ctx, targetResolved, rawPath, depth+1)
}

func (s *Service) mkdirAllDirectory(ctx context.Context, resolved pathscope.Resolved, rawPath string) error {
	if err := writeContextError(ctx, "create_directory"); err != nil {
		return err
	}
	if err := resolved.Root.Handle.MkdirAll(resolved.Relative, 0o755); err != nil {
		return s.PathError("create_directory", "path", rawPath, err)
	}
	return nil
}

func (s *Service) writeFile(ctx context.Context, rawPath, content string) (string, error) {
	if err := writeContextError(ctx, "write_file"); err != nil {
		return "", err
	}
	if err := rejectFileTrailingSeparator("write_file", rawPath); err != nil {
		return "", err
	}
	resolved, err := s.ResolvePath(rawPath, "path")
	if err != nil {
		return "", err
	}
	if err := writeContextError(ctx, "write_file"); err != nil {
		return "", err
	}
	file, err := openRegularWrite(resolved.Root.Handle, resolved.Relative)
	if err != nil {
		return "", s.PathError("write_file", "path", rawPath, err)
	}
	if err := writeRegularFile(file, strings.NewReader(content)); err != nil {
		_ = file.Close()
		return "", s.PathError("write_file", "path", rawPath, err)
	}
	if err := file.Close(); err != nil {
		return "", s.PathError(
			"write_file", "path", rawPath,
			fmt.Errorf("cannot close the file after writing: %w; verify the content was saved, then retry if needed", err),
		)
	}
	return fmt.Sprintf("Successfully wrote to %s", rawPath), nil
}

func (s *Service) moveFile(ctx context.Context, rawSource, rawDestination string) (string, error) {
	if err := writeContextError(ctx, "move_file"); err != nil {
		return "", err
	}
	src, err := s.ResolvePath(rawSource, "source")
	if err != nil {
		return "", err
	}
	dst, err := s.ResolvePath(rawDestination, "destination")
	if err != nil {
		return "", err
	}
	if err := s.checkMoveEndpoint("source", rawSource, src.DisplayPath); err != nil {
		return "", err
	}
	if err := s.checkMoveEndpoint("destination", rawDestination, dst.DisplayPath); err != nil {
		return "", err
	}
	if err := writeContextError(ctx, "move_file"); err != nil {
		return "", err
	}
	if err := rejectMoveDestinationTrailingSeparator(rawDestination); err != nil {
		return "", err
	}
	if err := s.rejectMoveDestinationDirectory(rawDestination, dst); err != nil {
		return "", err
	}

	if src.Root.DisplayPath == dst.Root.DisplayPath {
		err = src.Root.Handle.Rename(src.Relative, dst.Relative)
	} else {
		err = renameat(src.Root.Handle, dst.Root.Handle, src.Relative, dst.Relative)
	}
	if err != nil {
		return "", s.moveFileError(rawSource, rawDestination, err)
	}
	return fmt.Sprintf("Successfully moved %s to %s", rawSource, rawDestination), nil
}

func (s *Service) editFile(ctx context.Context, rawPath string, edits []editOperation, dryRun, replaceAll bool) (string, error) {
	if err := writeContextError(ctx, "edit_file"); err != nil {
		return "", err
	}
	if err := rejectFileTrailingSeparator("edit_file", rawPath); err != nil {
		return "", err
	}
	resolved, err := s.ResolvePath(rawPath, "path")
	if err != nil {
		return "", err
	}
	if err := writeContextError(ctx, "edit_file"); err != nil {
		return "", err
	}

	file, err := openRegularRead(resolved.Root.Handle, resolved.Relative)
	if err != nil {
		return "", s.PathError("edit_file", "path", rawPath, err)
	}
	readInfo, statErr := file.Stat()
	if statErr != nil {
		_ = file.Close()
		return "", s.PathError(
			"edit_file", "path", rawPath,
			fmt.Errorf("cannot inspect the file before editing: %w; check that the file is accessible and retry", statErr),
		)
	}
	data, readErr := io.ReadAll(file)
	closeErr := file.Close()
	if readErr != nil {
		return "", s.PathError(
			"edit_file", "path", rawPath,
			fmt.Errorf("cannot read the file content: %w; check that the file is readable and retry", readErr),
		)
	}
	if closeErr != nil {
		return "", s.PathError(
			"edit_file", "path", rawPath,
			fmt.Errorf("cannot close the file after reading: %w; retry the edit", closeErr),
		)
	}
	if err := writeContextError(ctx, "edit_file"); err != nil {
		return "", err
	}
	if !utf8.Valid(data) {
		return "", fmt.Errorf(
			"edit_file failed for path %q: %q is not valid UTF-8 text; convert the file to valid UTF-8 inside the allowed directories and retry. Allowed directories: %s",
			rawPath, resolved.DisplayPath, s.allowedDirsLabel(),
		)
	}

	original := string(data)
	lineEnding := editDetectLineEnding(original)
	normalizedOriginal := editNormalizeLineEndings(original)
	modified := normalizedOriginal

	for index, edit := range edits {
		if err := writeContextError(ctx, "edit_file"); err != nil {
			return "", err
		}
		editIndex := index + 1
		oldText := editNormalizeLineEndings(edit.oldText)
		newText := editNormalizeLineEndings(edit.newText)
		if oldText == "" {
			return "", fmt.Errorf(
				"edit_file: edit %d for %q has an empty oldText; oldText must not be empty: provide the text to find and replace (use newText for the replacement, including an empty string to delete) and retry",
				editIndex, resolved.DisplayPath,
			)
		}

		if strings.Contains(modified, oldText) {
			count := strings.Count(modified, oldText)
			if count > 1 && !replaceAll {
				return "", editMultipleMatchesError(editIndex, resolved.DisplayPath, count)
			}
			if replaceAll {
				modified = strings.ReplaceAll(modified, oldText, newText)
			} else {
				modified = strings.Replace(modified, oldText, newText, 1)
			}
			continue
		}

		updated, err := editApplyLineWiseFallback(
			modified,
			oldText,
			newText,
			replaceAll,
			editIndex,
			resolved.DisplayPath,
		)
		if err != nil {
			return "", err
		}
		modified = updated
	}

	output := formatFencedDiff(resolved.DisplayPath, normalizedOriginal, modified)
	if !dryRun && modified != normalizedOriginal {
		restored := strings.ReplaceAll(modified, "\n", lineEnding)
		if err := s.writeEditedFile(ctx, resolved, rawPath, readInfo, restored); err != nil {
			return "", err
		}
	}
	return output, nil
}

func (s *Service) writeEditedFile(
	ctx context.Context,
	resolved pathscope.Resolved,
	rawPath string,
	readInfo fs.FileInfo,
	content string,
) error {
	if err := writeContextError(ctx, "edit_file"); err != nil {
		return err
	}
	writeHandle, err := openExistingRegularWrite(resolved.Root.Handle, resolved.Relative)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return fmt.Errorf(
				"edit_file failed for path %q: %q no longer exists because it was removed during editing; the edit was not written. Re-read the file and retry the edit. Allowed directories: %s",
				rawPath, resolved.DisplayPath, s.allowedDirsLabel(),
			)
		}
		return s.PathError("edit_file", "path", rawPath, err)
	}
	writeInfo, err := writeHandle.Stat()
	if err != nil {
		_ = writeHandle.Close()
		return s.PathError(
			"edit_file", "path", rawPath,
			fmt.Errorf("cannot inspect the file before writing the edit: %w; check that the file is accessible, then re-read the file and retry", err),
		)
	}
	if err := editCheckSameFile(readInfo, writeInfo, resolved.DisplayPath); err != nil {
		_ = writeHandle.Close()
		return fmt.Errorf("%w. Allowed directories: %s", err, s.allowedDirsLabel())
	}
	if err := writeContextError(ctx, "edit_file"); err != nil {
		_ = writeHandle.Close()
		return err
	}
	if err := writeRegularFile(writeHandle, strings.NewReader(content)); err != nil {
		_ = writeHandle.Close()
		return s.PathError("edit_file", "path", rawPath, err)
	}
	if err := writeHandle.Close(); err != nil {
		return s.PathError(
			"edit_file", "path", rawPath,
			fmt.Errorf("cannot close the file after writing: %w; verify the edit was saved, then retry if needed", err),
		)
	}
	return nil
}

func editCheckSameFile(readInfo, writeInfo fs.FileInfo, displayPath string) error {
	if readInfo != nil && writeInfo != nil && os.SameFile(readInfo, writeInfo) {
		return nil
	}
	return fmt.Errorf(
		"edit_file failed for path %q: the file changed or was replaced during editing; the edit was not written. Re-read the file and retry the edit",
		displayPath,
	)
}

func writeContextError(ctx context.Context, operation string) error {
	err := ctx.Err()
	if err == nil {
		return nil
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return fmt.Errorf(
			"%s stopped before changing the filesystem: the request deadline was exceeded; no change was made, so retry and allow more time",
			operation,
		)
	}
	return fmt.Errorf(
		"%s stopped before changing the filesystem: the request was canceled; no change was made, so retry with an active request",
		operation,
	)
}

// writeRegularFile truncates and writes on a handle already validated as a
// regular file; callers must not truncate before that check. Once truncation
// starts the write runs to completion without cancellation checks.
func writeRegularFile(file *os.File, content io.Reader) error {
	if err := file.Truncate(0); err != nil {
		return fmt.Errorf(
			"cannot truncate the file before writing: %w; the previous contents should still be intact, but check that the file is writable inside the allowed directories, then retry",
			err,
		)
	}
	if _, err := io.Copy(file, content); err != nil {
		return fmt.Errorf(
			"cannot write the file content after truncating it: %w; the previous file contents may already have been lost and the file may be empty or partially written; check that the disk is writable and has space, then verify or restore the file contents and retry",
			err,
		)
	}
	return nil
}

func (s *Service) checkMoveEndpoint(parameter, rawPath, displayPath string) error {
	for _, root := range s.roots.Roots() {
		if !pathscope.Contains(displayPath, root.DisplayPath) {
			continue
		}
		return fmt.Errorf(
			"move_file failed for %s %q: %q is an allowed root directory or contains an allowed root directory (%q), so it cannot be moved or targeted; choose a path inside the allowed directories that is not an allowed root or an ancestor of one, then retry. Allowed directories: %s",
			parameter, rawPath, displayPath, root.DisplayPath, s.allowedDirsLabel(),
		)
	}
	return nil
}

func (s *Service) rejectMoveDestinationDirectory(rawDestination string, dst pathscope.Resolved) error {
	info, err := dst.Root.Handle.Stat(dst.Relative)
	if err == nil && info.IsDir() {
		return fmt.Errorf(
			"move_file failed for destination %q: %q is an existing directory; existing destination files are overwritten, but moving onto an existing destination directory (empty or not) is not allowed; choose a destination path that does not exist or names an existing file, then retry. Allowed directories: %s",
			rawDestination, dst.DisplayPath, s.allowedDirsLabel(),
		)
	}
	return nil
}

func (s *Service) moveFileError(rawSource, rawDestination string, err error) error {
	if isConfinementEscape(err) {
		return fmt.Errorf(
			"move_file failed for source %q and destination %q: access denied: the path escapes the confined allowed directory or is not reachable through its root; use paths inside one of the allowed directories. Allowed directories: %s",
			rawSource, rawDestination, s.allowedDirsLabel(),
		)
	}
	return fmt.Errorf(
		"move_file failed for source %q and destination %q: %w; check that the source exists, the destination parent directory exists, both paths stay inside the allowed directories, and neither endpoint is an allowed root or an ancestor of one, then retry. Allowed directories: %s",
		rawSource, rawDestination, err, s.allowedDirsLabel(),
	)
}

func editApplyLineWiseFallback(
	content, oldText, newText string,
	replaceAll bool,
	editIndex int,
	displayPath string,
) (string, error) {
	endsWithNewline := strings.HasSuffix(content, "\n")
	contentLines := editLogicalLines(content)
	oldLines := editLogicalLines(oldText)
	if len(oldLines) > len(contentLines) {
		return "", fmt.Errorf(
			"edit_file: edit %d for %q: Cannot apply edit: the original text spans more lines (%d) than the file content (%d). Re-read the file, reduce oldText to lines that exist in the file (use read_file with line numbers to inspect it), and retry",
			editIndex, displayPath, len(oldLines), len(contentLines),
		)
	}
	newLines := strings.Split(newText, "\n")

	if replaceAll {
		result := make([]string, 0, len(contentLines))
		matched := false
		for i := 0; i < len(contentLines); {
			if i+len(oldLines) <= len(contentLines) && editLinesMatch(contentLines, oldLines, i) {
				matched = true
				result = append(result, editBuildReplacement(contentLines[i], oldLines, newLines)...)
				i += len(oldLines)
				continue
			}
			result = append(result, contentLines[i])
			i++
		}
		if !matched {
			return "", editNoMatchError(editIndex, displayPath)
		}
		return editJoinLogicalLines(result, endsWithNewline), nil
	}

	matchCount := 0
	matchStart := -1
	limit := len(contentLines) - len(oldLines)
	for i := 0; i <= limit; i++ {
		if editLinesMatch(contentLines, oldLines, i) {
			matchCount++
			if matchStart < 0 {
				matchStart = i
			}
		}
	}
	if matchCount == 0 {
		return "", editNoMatchError(editIndex, displayPath)
	}
	if matchCount > 1 {
		return "", editMultipleMatchesError(editIndex, displayPath, matchCount)
	}

	result := make([]string, 0, len(contentLines)-len(oldLines)+len(newLines))
	result = append(result, contentLines[:matchStart]...)
	result = append(result, editBuildReplacement(contentLines[matchStart], oldLines, newLines)...)
	result = append(result, contentLines[matchStart+len(oldLines):]...)
	return editJoinLogicalLines(result, endsWithNewline), nil
}

func editLinesMatch(contentLines, oldLines []string, start int) bool {
	for j, oldLine := range oldLines {
		if strings.TrimSpace(contentLines[start+j]) != strings.TrimSpace(oldLine) {
			return false
		}
	}
	return true
}

// editBuildReplacement keeps the matched block's first-line indent, applies the
// leading-trimmed first replacement line, and for later lines adds only the
// non-negative UTF-8 byte delta between the old and new indentation.
func editBuildReplacement(firstContentLine string, oldLines, newLines []string) []string {
	blockIndent := editLeadingWhitespace(firstContentLine)
	indentChar := " "
	if strings.ContainsRune(blockIndent, '\t') {
		indentChar = "\t"
	}
	replacement := make([]string, 0, len(newLines))
	for j, line := range newLines {
		newIndent := editLeadingWhitespace(line)
		trimmed := line[len(newIndent):]
		if j == 0 {
			replacement = append(replacement, fmt.Sprintf("%s%s", blockIndent, trimmed))
			continue
		}
		oldIndent := ""
		if j < len(oldLines) {
			oldIndent = editLeadingWhitespace(oldLines[j])
		}
		relativeIndent := max(0, len(newIndent)-len(oldIndent))
		replacement = append(
			replacement,
			fmt.Sprintf("%s%s%s", blockIndent, strings.Repeat(indentChar, relativeIndent), trimmed),
		)
	}
	return replacement
}

func editJoinLogicalLines(lines []string, endsWithNewline bool) string {
	if !endsWithNewline {
		return strings.Join(lines, "\n")
	}
	lines = append(lines, "")
	return strings.Join(lines, "\n")
}

// editLogicalLines drops one trailing empty element produced by a final "\n".
func editLogicalLines(text string) []string {
	lines := strings.Split(text, "\n")
	if strings.HasSuffix(text, "\n") {
		return lines[:len(lines)-1]
	}
	return lines
}

func editLeadingWhitespace(text string) string {
	length := 0
	for length < len(text) {
		r, size := utf8.DecodeRuneInString(text[length:])
		if !unicode.IsSpace(r) {
			break
		}
		length += size
	}
	return text[:length]
}

func editDetectLineEnding(content string) string {
	if strings.Contains(content, "\r\n") {
		return "\r\n"
	}
	if strings.Contains(content, "\r") {
		return "\r"
	}
	return "\n"
}

func editNormalizeLineEndings(text string) string {
	text = strings.ReplaceAll(text, "\r\n", "\n")
	return strings.ReplaceAll(text, "\r", "\n")
}

func editMultipleMatchesError(editIndex int, displayPath string, count int) error {
	return fmt.Errorf(
		"edit_file: edit %d for %q: Multiple occurrences of oldText found (%d). Use replaceAll=true to replace all occurrences, or provide a more specific oldText, then retry",
		editIndex, displayPath, count,
	)
}

func editNoMatchError(editIndex int, displayPath string) error {
	return fmt.Errorf(
		"edit_file: edit %d for %q: Could not find exact match for edit: no exact substring or whitespace-tolerant line-wise block matched; re-read the file and match its actual text, or inspect it with read_file with line numbers, then retry",
		editIndex, displayPath,
	)
}
