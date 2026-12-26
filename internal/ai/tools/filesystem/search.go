package filesystem

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/internal/ai/tools/pathscope"
)

const (
	searchFilesNoMatches   = "No matches found"
	searchContentNoMatches = "No matches found in the files content."
	snippetMaxChars        = 200
	snippetBackwardBytes   = 30
	searchReadChunkSize    = 32 * 1024
)

// searchOptions carries the shared include/exclude/size filter settings.
type searchOptions struct {
	pattern         string
	excludePatterns []string
	minBytes        *int64
	maxBytes        *int64
}

// contentSearchOptions extends the shared filter settings with a query.
type contentSearchOptions struct {
	searchOptions
	query   string
	isRegex bool
}

type searchFilter struct {
	include  *globMatcher
	excludes []*globMatcher
	minBytes *int64
	maxBytes *int64
}

func compileSearchFilter(opts searchOptions) (*searchFilter, error) {
	include, err := compileIncludeGlob(opts.pattern)
	if err != nil {
		return nil, fmt.Errorf("invalid parameter \"pattern\": %w", err)
	}
	filter := &searchFilter{
		include:  include,
		excludes: make([]*globMatcher, 0, len(opts.excludePatterns)),
		minBytes: opts.minBytes,
		maxBytes: opts.maxBytes,
	}
	for i, pattern := range opts.excludePatterns {
		exclude, err := compileExcludeGlob(pattern)
		if err != nil {
			return nil, fmt.Errorf("invalid parameter \"excludePatterns[%d]\": %w", i, err)
		}
		filter.excludes = append(filter.excludes, exclude)
	}
	return filter, nil
}

func (f *searchFilter) matches(entry Entry, relativePath string) bool {
	for _, exclude := range f.excludes {
		if exclude.match(relativePath) {
			return false
		}
	}
	if !entry.IsDir && !searchSizeInRange(entry.Size, f.minBytes, f.maxBytes) {
		return false
	}
	return f.include.match(strings.ToLower(entry.Name))
}

func searchSizeInRange(size int64, minBytes, maxBytes *int64) bool {
	if minBytes != nil && size < *minBytes {
		return false
	}
	if maxBytes != nil && size > *maxBytes {
		return false
	}
	return true
}

func (s *Service) searchRequireDirectory(operation, rawPath string) (pathscope.Resolved, error) {
	resolved, err := s.ResolvePath(rawPath, "path")
	if err != nil {
		return pathscope.Resolved{}, s.PathError(operation, "path", rawPath, err)
	}
	info, err := s.StatResolved(resolved)
	if err != nil {
		return pathscope.Resolved{}, s.PathError(operation, "path", rawPath, err)
	}
	if !info.IsDir() {
		return pathscope.Resolved{}, s.PathError(
			operation, "path", rawPath,
			fmt.Errorf("a directory is required, but the target is not a directory; provide a directory path inside the allowed directories"),
		)
	}
	return resolved, nil
}

// searchRootRelativePath converts a root-relative entry path to a
// search-root-relative path with "/" separators.
func searchRootRelativePath(searchRelative, entryRelative string) string {
	if searchRelative != "." && searchRelative != "" {
		prefix := fmt.Sprintf("%s%c", searchRelative, os.PathSeparator)
		entryRelative = strings.TrimPrefix(entryRelative, prefix)
	}
	return filepath.ToSlash(entryRelative)
}

func searchContextError(operation string, err error) error {
	switch {
	case errors.Is(err, context.DeadlineExceeded):
		return fmt.Errorf(
			"%s deadline exceeded: %w; retry the search with a larger timeout or a smaller directory",
			operation, err,
		)
	case errors.Is(err, context.Canceled):
		return fmt.Errorf(
			"%s canceled: %w; retry the search if it is still needed",
			operation, err,
		)
	default:
		return fmt.Errorf("%s stopped: %w; retry the search if needed", operation, err)
	}
}

func (s *Service) searchOperationError(ctx context.Context, operation, rawPath string, err error) error {
	if ctxErr := ctx.Err(); ctxErr != nil {
		return searchContextError(operation, ctxErr)
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return searchContextError(operation, err)
	}
	return s.PathError(operation, "path", rawPath, err)
}

func (s *Service) searchFiles(ctx context.Context, rawPath string, opts searchOptions) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", searchContextError(toolSearchFiles, err)
	}
	resolved, err := s.searchRequireDirectory(toolSearchFiles, rawPath)
	if err != nil {
		return "", err
	}
	filter, err := compileSearchFilter(opts)
	if err != nil {
		return "", fmt.Errorf("%s: %w", toolSearchFiles, err)
	}
	matches := make([]string, 0)
	err = s.walkEntriesContext(ctx, resolved, func(entry Entry) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if filter.matches(entry, searchRootRelativePath(resolved.Relative, entry.RelPath)) {
			matches = append(matches, entry.DisplayPath)
		}
		return nil
	})
	if err != nil {
		return "", s.searchOperationError(ctx, toolSearchFiles, rawPath, err)
	}
	if err := ctx.Err(); err != nil {
		return "", searchContextError(toolSearchFiles, err)
	}
	if len(matches) == 0 {
		return searchFilesNoMatches, nil
	}
	return strings.Join(matches, "\n"), nil
}

type contentSearchMatch struct {
	lineNumber int
	startPos   int
	snippet    string
}

type contentSearchFileResult struct {
	displayPath string
	matches     []contentSearchMatch
}

func (s *Service) searchFilesContent(ctx context.Context, rawPath string, opts contentSearchOptions) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", searchContextError(toolSearchFilesContent, err)
	}
	resolved, err := s.searchRequireDirectory(toolSearchFilesContent, rawPath)
	if err != nil {
		return "", err
	}
	filter, err := compileSearchFilter(opts.searchOptions)
	if err != nil {
		return "", fmt.Errorf("%s: %w", toolSearchFilesContent, err)
	}
	query, err := compileContentQuery(opts.query, opts.isRegex)
	if err != nil {
		return "", fmt.Errorf("%s: %w", toolSearchFilesContent, err)
	}
	results := make([]contentSearchFileResult, 0)
	err = s.walkEntriesContext(ctx, resolved, func(entry Entry) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if entry.IsDir {
			return nil
		}
		relativePath := searchRootRelativePath(resolved.Relative, entry.RelPath)
		if !filter.matches(entry, relativePath) {
			return nil
		}
		matches, err := searchFileContents(ctx, resolved.Root.Handle, entry.RelPath, query)
		if err != nil {
			return err
		}
		if len(matches) == 0 {
			return nil
		}
		results = append(results, contentSearchFileResult{
			displayPath: entry.DisplayPath,
			matches:     matches,
		})
		return nil
	})
	if err != nil {
		return "", s.searchOperationError(ctx, toolSearchFilesContent, rawPath, err)
	}
	if err := ctx.Err(); err != nil {
		return "", searchContextError(toolSearchFilesContent, err)
	}
	if len(results) == 0 {
		return searchContentNoMatches, nil
	}
	return formatContentSearchResults(results), nil
}

func compileContentQuery(query string, isRegex bool) (*regexp.Regexp, error) {
	expr := regexp.QuoteMeta(query)
	if isRegex {
		expr = query
	}
	re, err := regexp.Compile(fmt.Sprintf("(?i)%s", expr))
	if err != nil {
		if isRegex {
			return nil, fmt.Errorf(
				"invalid query %q for is_regex=true: %v; provide a valid regular expression or set is_regex to false to search for the literal text and retry",
				query, err,
			)
		}
		return nil, fmt.Errorf("invalid query %q: %v; provide a valid text query and retry", query, err)
	}
	return re, nil
}

// searchFileContents searches one regular-file candidate; open, read, or
// matching-line UTF-8 failures drop the whole file result silently. Only
// context cancellation is returned as an error.
func searchFileContents(ctx context.Context, root *os.Root, rel string, query *regexp.Regexp) ([]contentSearchMatch, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	file, err := openRegularRead(root, rel)
	if err != nil {
		return nil, nil //nolint:nilerr // unreadable or non-regular candidates are skipped by design
	}
	if err := ctx.Err(); err != nil {
		_ = file.Close()
		return nil, err
	}
	scanner := &searchContentScanner{
		ctx:        ctx,
		query:      query,
		lineNumber: 1,
	}
	decodeErr := decodeSearchStream(ctx, file, searchReadChunkSize, scanner.feed)
	var finishErr error
	if decodeErr == nil {
		finishErr = scanner.finish()
	}
	closeErr := file.Close()
	if decodeErr != nil {
		if errors.Is(decodeErr, context.Canceled) || errors.Is(decodeErr, context.DeadlineExceeded) {
			return nil, decodeErr
		}
		return nil, nil
	}
	if finishErr != nil {
		return nil, finishErr
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if closeErr != nil {
		return nil, nil //nolint:nilerr // close failures drop the file result silently
	}
	if scanner.drop {
		return nil, nil
	}
	return scanner.matches, nil
}

type searchContentScanner struct {
	ctx        context.Context
	query      *regexp.Regexp
	matches    []contentSearchMatch
	line       []byte
	lineNumber int
	stopped    bool
	drop       bool
}

// feed returns true when scanning must stop because of NUL or a dropped file.
func (s *searchContentScanner) feed(chunk []byte) (bool, error) {
	if err := s.ctx.Err(); err != nil {
		return false, err
	}
	nul := bytes.IndexByte(chunk, 0)
	limit := len(chunk)
	if nul >= 0 {
		limit = nul
	}
	remaining := chunk[:limit]
	for {
		newline := bytes.IndexByte(remaining, '\n')
		if newline < 0 {
			s.line = append(s.line, remaining...)
			break
		}
		s.line = append(s.line, remaining[:newline]...)
		stop, err := s.processLine()
		if err != nil {
			return false, err
		}
		if stop {
			s.stopped = true
			return true, nil
		}
		s.line = s.line[:0]
		remaining = remaining[newline+1:]
	}
	if nul < 0 {
		return false, nil
	}
	if len(s.line) > 0 {
		stop, err := s.processLine()
		if err != nil {
			return false, err
		}
		if stop {
			s.stopped = true
			return true, nil
		}
	}
	s.stopped = true
	return true, nil
}

func (s *searchContentScanner) finish() error {
	if s.stopped {
		return nil
	}
	if err := s.ctx.Err(); err != nil {
		return err
	}
	if len(s.line) == 0 {
		return nil
	}
	_, err := s.processLine()
	return err
}

func (s *searchContentScanner) processLine() (bool, error) {
	if err := s.ctx.Err(); err != nil {
		return false, err
	}
	location := s.query.FindIndex(s.line)
	if location != nil {
		if !utf8.Valid(s.line) {
			s.drop = true
			return true, nil
		}
		s.matches = append(s.matches, contentSearchMatch{
			lineNumber: s.lineNumber,
			startPos:   location[0],
			snippet:    extractSnippet(string(s.line), location[0]),
		})
	}
	s.lineNumber++
	return false, nil
}

type searchEncoding int

const (
	searchEncodingRaw searchEncoding = iota
	searchEncodingUTF16LE
	searchEncodingUTF16BE
)

func detectSearchEncoding(prefix []byte) (searchEncoding, int) {
	switch {
	case len(prefix) >= 3 && prefix[0] == 0xEF && prefix[1] == 0xBB && prefix[2] == 0xBF:
		return searchEncodingRaw, 3
	case len(prefix) >= 2 && prefix[0] == 0xFF && prefix[1] == 0xFE:
		return searchEncodingUTF16LE, 2
	case len(prefix) >= 2 && prefix[0] == 0xFE && prefix[1] == 0xFF:
		return searchEncodingUTF16BE, 2
	default:
		return searchEncodingRaw, 0
	}
}

func decodeSearchStream(
	ctx context.Context,
	reader io.Reader,
	chunkSize int,
	emit func([]byte) (bool, error),
) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	var prefix [3]byte
	prefixCount, prefixErr := io.ReadFull(reader, prefix[:])
	if prefixErr != nil && !errors.Is(prefixErr, io.EOF) && !errors.Is(prefixErr, io.ErrUnexpectedEOF) {
		return prefixErr
	}
	encoding, consumed := detectSearchEncoding(prefix[:prefixCount])
	content := io.MultiReader(bytes.NewReader(prefix[consumed:prefixCount]), reader)
	buf := make([]byte, chunkSize)
	if encoding == searchEncodingRaw {
		for {
			if err := ctx.Err(); err != nil {
				return err
			}
			n, readErr := io.ReadFull(content, buf)
			if n > 0 {
				stopped, emitErr := emit(buf[:n])
				if emitErr != nil {
					return emitErr
				}
				if stopped {
					return nil
				}
			}
			if readErr == nil {
				continue
			}
			if errors.Is(readErr, io.EOF) || errors.Is(readErr, io.ErrUnexpectedEOF) {
				return nil
			}
			return readErr
		}
	}
	decoder := &searchUTF16Decoder{littleEndian: encoding == searchEncodingUTF16LE}
	out := make([]byte, 0, chunkSize*2+8)
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		n, readErr := io.ReadFull(content, buf)
		if n > 0 {
			out = decoder.decode(buf[:n], false, out[:0])
			if len(out) > 0 {
				stopped, emitErr := emit(out)
				if emitErr != nil {
					return emitErr
				}
				if stopped {
					return nil
				}
			}
		}
		if readErr == nil {
			continue
		}
		if errors.Is(readErr, io.EOF) || errors.Is(readErr, io.ErrUnexpectedEOF) {
			if err := ctx.Err(); err != nil {
				return err
			}
			out = decoder.decode(nil, true, out[:0])
			if len(out) == 0 {
				return nil
			}
			_, emitErr := emit(out)
			return emitErr
		}
		return readErr
	}
}

const (
	searchUTF16HighMin = 0xD800
	searchUTF16HighMax = 0xDBFF
	searchUTF16LowMin  = 0xDC00
	searchUTF16LowMax  = 0xDFFF
)

type searchUTF16Decoder struct {
	littleEndian bool
	hasPending   bool
	pending      byte
	hasHigh      bool
	high         rune
}

func (d *searchUTF16Decoder) decode(chunk []byte, final bool, out []byte) []byte {
	start := 0
	if d.hasPending && len(chunk) > 0 {
		out = d.appendUnit(searchUTF16Unit(d.pending, chunk[0], d.littleEndian), out)
		d.hasPending = false
		start = 1
	}
	end := start + ((len(chunk)-start)/2)*2
	for i := start; i < end; i += 2 {
		out = d.appendUnit(searchUTF16Unit(chunk[i], chunk[i+1], d.littleEndian), out)
	}
	if end < len(chunk) {
		d.pending = chunk[end]
		d.hasPending = true
	}
	if final {
		if d.hasHigh {
			out = utf8.AppendRune(out, utf8.RuneError)
			d.hasHigh = false
		}
		if d.hasPending {
			out = utf8.AppendRune(out, utf8.RuneError)
			d.hasPending = false
		}
	}
	return out
}

func (d *searchUTF16Decoder) appendUnit(unit uint16, out []byte) []byte {
	r := rune(unit)
	if d.hasHigh {
		high := d.high
		d.hasHigh = false
		if r >= searchUTF16LowMin && r <= searchUTF16LowMax {
			combined := 0x10000 + ((high - searchUTF16HighMin) << 10) + (r - searchUTF16LowMin)
			return utf8.AppendRune(out, combined)
		}
		out = utf8.AppendRune(out, utf8.RuneError)
	}
	switch {
	case r >= searchUTF16HighMin && r <= searchUTF16HighMax:
		d.high = r
		d.hasHigh = true
	case r >= searchUTF16LowMin && r <= searchUTF16LowMax:
		out = utf8.AppendRune(out, utf8.RuneError)
	default:
		out = utf8.AppendRune(out, r)
	}
	return out
}

func searchUTF16Unit(first, second byte, littleEndian bool) uint16 {
	if littleEndian {
		return uint16(first) | uint16(second)<<8
	}
	return uint16(first)<<8 | uint16(second)
}

func decodeSearchContent(data []byte) string {
	encoding, consumed := detectSearchEncoding(data)
	if encoding == searchEncodingRaw {
		return string(data[consumed:])
	}
	decoder := &searchUTF16Decoder{littleEndian: encoding == searchEncodingUTF16LE}
	return string(decoder.decode(data[consumed:], true, nil))
}

func formatContentSearchResults(results []contentSearchFileResult) string {
	var b strings.Builder
	for _, result := range results {
		b.WriteString(result.displayPath)
		b.WriteByte('\n')
		for _, match := range result.matches {
			fmt.Fprintf(&b, "  %d:%d: %s\n", match.lineNumber, match.startPos, match.snippet)
		}
		b.WriteByte('\n')
	}
	return b.String()
}

func extractSnippet(line string, matchStart int) string {
	return extractSnippetWith(line, matchStart, snippetMaxChars, snippetBackwardBytes)
}

func extractSnippetWith(line string, matchStart, maxChars, backwardBytes int) string {
	leadingWhitespace := len(line) - len(strings.TrimLeftFunc(line, unicode.IsSpace))
	trimmed := strings.TrimSpace(line)
	relativeMatch := matchStart - leadingWhitespace
	if relativeMatch < 0 {
		relativeMatch = 0
	}
	desiredStart := relativeMatch - backwardBytes
	if desiredStart < 0 {
		desiredStart = 0
	}
	snippetStart := snapForwardToRuneBoundary(trimmed, desiredStart)
	snippetEnd := capSnippetEnd(trimmed, snippetStart, maxChars)
	var b strings.Builder
	if snippetStart > 0 {
		b.WriteString("...")
	}
	b.WriteString(trimmed[snippetStart:snippetEnd])
	if snippetEnd < len(trimmed) {
		b.WriteString("...")
	}
	return b.String()
}

func snapForwardToRuneBoundary(s string, pos int) int {
	if pos <= 0 {
		return 0
	}
	for i := range s {
		if i >= pos {
			return i
		}
	}
	if pos > len(s) {
		return len(s)
	}
	return pos
}

func capSnippetEnd(s string, start, maxChars int) int {
	if start >= len(s) {
		return len(s)
	}
	if maxChars < 0 {
		maxChars = 0
	}
	count := 0
	for i := range s[start:] {
		if count == maxChars {
			return start + i
		}
		count++
	}
	return len(s)
}
