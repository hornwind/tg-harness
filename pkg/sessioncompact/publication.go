package sessioncompact

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sync"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

const maxSessionArchiveDirAttempts = 10000

// ResultWriter publishes the exact original bytes of one tool response before
// the live response body is replaced by a preview reference. WriteResult
// returns the absolute path of the published file.
type ResultWriter interface {
	WriteResult(ctx context.Context, content []byte) (ArchiveReference, error)

	// EstimateResultPath returns the predicted absolute path that the zero-based
	// pending WriteResult call at offset will use, without creating files or
	// consuming sequence numbers. The estimate is only a prediction: callers
	// must revalidate size and budget against the path actually returned by
	// WriteResult, because a concurrent collision can change it. The default
	// publisher requires serial Rewrite calls per session.
	EstimateResultPath(ctx context.Context, offset int) (string, error)
}

// sessionArchiveWriter owns one session's private archive directory and
// publishes transcripts and full tool results into it. The directory is
// created by exclusive directory creation on the first write; collisions use
// a fresh numeric suffix. Sequence numbers are monotonically consumed even
// when a publication fails, and every final path is rejected if it already
// exists.
type sessionArchiveWriter struct {
	mu        sync.Mutex
	rootAbs   string
	identity  string
	dir       string
	regionSeq int
	resultSeq int

	mkdirAll   func(string, os.FileMode) error
	mkdir      func(string, os.FileMode) error
	createTemp func(string, string) (*os.File, error)
	chmodFile  func(*os.File, os.FileMode) error
	writeTemp  func(*os.File, []byte) (int, error)
	closeTemp  func(*os.File) error
	removeFile func(string) error
	renameFile func(string, string) error
	lstat      func(string) (os.FileInfo, error)
}

var (
	_ ArchiveWriter = (*sessionArchiveWriter)(nil)
	_ ResultWriter  = (*sessionArchiveWriter)(nil)
)

func newSessionArchiveWriter(dir, identity string) (*sessionArchiveWriter, error) {
	if dir == "" {
		dir = defaultArchiveDir
	}
	rootAbs, err := filepath.Abs(dir)
	if err != nil {
		return nil, fmt.Errorf("resolve archive directory %q: %w", dir, err)
	}
	base := sanitizeIdentity(identity)
	if base == "" {
		base = "session"
	}
	return &sessionArchiveWriter{
		rootAbs:    rootAbs,
		identity:   base,
		mkdirAll:   os.MkdirAll,
		mkdir:      os.Mkdir,
		createTemp: os.CreateTemp,
		chmodFile: func(file *os.File, mode os.FileMode) error {
			return file.Chmod(mode)
		},
		writeTemp: func(file *os.File, data []byte) (int, error) {
			return file.Write(data)
		},
		closeTemp: func(file *os.File) error {
			return file.Close()
		},
		removeFile: os.Remove,
		renameFile: os.Rename,
		lstat:      os.Lstat,
	}, nil
}

func (w *sessionArchiveWriter) regionFileName(seq int) string {
	return fmt.Sprintf("%s_%03d.md", w.identity, seq)
}

func (w *sessionArchiveWriter) resultFileName(seq int) string {
	return fmt.Sprintf("%s_result_%03d.txt", w.identity, seq)
}

func (w *sessionArchiveWriter) sessionDirName(attempt int) string {
	if attempt == 0 {
		return w.identity
	}
	return fmt.Sprintf("%s_%d", w.identity, attempt+1)
}

func (w *sessionArchiveWriter) claimDirLocked() error {
	if w.dir != "" {
		return nil
	}
	if err := w.mkdirAll(w.rootAbs, 0o755); err != nil {
		return fmt.Errorf("create archive root directory %q: %w", w.rootAbs, err)
	}
	for attempt := 0; attempt < maxSessionArchiveDirAttempts; attempt++ {
		candidate := filepath.Join(w.rootAbs, w.sessionDirName(attempt))
		err := w.mkdir(candidate, 0o700)
		if err == nil {
			w.dir = candidate
			return nil
		}
		if !errors.Is(err, fs.ErrExist) {
			return fmt.Errorf("create session archive directory %q: %w", candidate, err)
		}
	}
	return fmt.Errorf(
		"could not allocate a private archive directory for session identity %q after %d attempts",
		w.identity, maxSessionArchiveDirAttempts,
	)
}

func (w *sessionArchiveWriter) estimateDirLocked() string {
	for attempt := 0; attempt < maxSessionArchiveDirAttempts; attempt++ {
		candidate := filepath.Join(w.rootAbs, w.sessionDirName(attempt))
		_, err := w.lstat(candidate)
		if errors.Is(err, fs.ErrNotExist) {
			return candidate
		}
		if err != nil {
			return filepath.Join(w.rootAbs, w.sessionDirName(0))
		}
	}
	return filepath.Join(w.rootAbs, w.sessionDirName(0))
}

// EstimateRegionArchivePath predicts the absolute path that the one-based
// region archive sequence will use without creating files or consuming
// sequence numbers. It follows the same private-directory collision policy as
// the default archive writer.
func EstimateRegionArchivePath(archiveDir, identity string, sequence int) (string, error) {
	if sequence < 1 {
		return "", fmt.Errorf("region archive sequence must be positive, got %d", sequence)
	}
	writer, err := newSessionArchiveWriter(archiveDir, identity)
	if err != nil {
		return "", err
	}
	writer.mu.Lock()
	defer writer.mu.Unlock()
	dir := writer.dir
	if dir == "" {
		dir = writer.estimateDirLocked()
	}
	return filepath.Join(dir, writer.regionFileName(sequence)), nil
}

func (w *sessionArchiveWriter) nextRegionPath() string {
	w.mu.Lock()
	defer w.mu.Unlock()
	dir := w.dir
	if dir == "" {
		dir = w.estimateDirLocked()
	}
	return filepath.Join(dir, w.regionFileName(w.regionSeq+1))
}

func (w *sessionArchiveWriter) claimResultDir() (string, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := w.claimDirLocked(); err != nil {
		return "", err
	}
	return w.dir, nil
}

func (w *sessionArchiveWriter) EstimateResultPath(ctx context.Context, offset int) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if offset < 0 {
		return "", fmt.Errorf("result path offset must be nonnegative, got %d", offset)
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	dir := w.dir
	if dir == "" {
		dir = w.estimateDirLocked()
	}
	return filepath.Join(dir, w.resultFileName(w.resultSeq+offset+1)), nil
}

func (w *sessionArchiveWriter) WriteRegion(ctx context.Context, _ RegionKind, removed []llms.MessageContent) (ArchiveReference, error) {
	if err := ctx.Err(); err != nil {
		return ArchiveReference{}, err
	}
	data := []byte(renderTranscript(removed))
	if err := ctx.Err(); err != nil {
		return ArchiveReference{}, err
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	w.regionSeq++
	seq := w.regionSeq
	if err := w.claimDirLocked(); err != nil {
		return ArchiveReference{}, err
	}
	finalPath := filepath.Join(w.dir, w.regionFileName(seq))
	if err := w.publishFileLocked(ctx, finalPath, data); err != nil {
		return ArchiveReference{}, err
	}
	if err := ctx.Err(); err != nil {
		return ArchiveReference{}, err
	}
	return ArchiveReference{Path: finalPath}, nil
}

func (w *sessionArchiveWriter) WriteResult(ctx context.Context, content []byte) (ArchiveReference, error) {
	if err := ctx.Err(); err != nil {
		return ArchiveReference{}, err
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	w.resultSeq++
	seq := w.resultSeq
	if err := w.claimDirLocked(); err != nil {
		return ArchiveReference{}, err
	}
	finalPath := filepath.Join(w.dir, w.resultFileName(seq))
	if err := w.publishFileLocked(ctx, finalPath, content); err != nil {
		return ArchiveReference{}, err
	}
	if err := ctx.Err(); err != nil {
		return ArchiveReference{}, err
	}
	return ArchiveReference{Path: finalPath}, nil
}

func (w *sessionArchiveWriter) publishFileLocked(ctx context.Context, finalPath string, data []byte) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	dir := filepath.Dir(finalPath)
	pattern := fmt.Sprintf(".%s-*.tmp", w.identity)
	tempFile, err := w.createTemp(dir, pattern)
	if err != nil {
		return fmt.Errorf("create temporary archive file in %q: %w", dir, err)
	}
	tempPath := tempFile.Name()
	removeTemp := func() error {
		if err := w.removeFile(tempPath); err != nil && !errors.Is(err, fs.ErrNotExist) {
			return fmt.Errorf("remove temporary archive file %q: %w", tempPath, err)
		}
		return nil
	}
	failWithCleanup := func(primary error) error {
		if cleanupErr := removeTemp(); cleanupErr != nil {
			return errors.Join(primary, cleanupErr)
		}
		return primary
	}
	if err := w.chmodFile(tempFile, 0o600); err != nil {
		_ = w.closeTemp(tempFile)
		return failWithCleanup(fmt.Errorf("set temporary archive file permissions in %q: %w", dir, err))
	}
	written, writeErr := w.writeTemp(tempFile, data)
	if writeErr == nil && written != len(data) {
		writeErr = io.ErrShortWrite
	}
	closeErr := w.closeTemp(tempFile)
	if writeErr != nil {
		return failWithCleanup(fmt.Errorf("write temporary archive file in %q: %w", dir, writeErr))
	}
	if closeErr != nil {
		return failWithCleanup(fmt.Errorf("close temporary archive file in %q: %w", dir, closeErr))
	}
	if err := ctx.Err(); err != nil {
		return failWithCleanup(err)
	}
	if _, err := w.lstat(finalPath); err == nil {
		return failWithCleanup(fmt.Errorf("archive final path %q already exists and will not be replaced", finalPath))
	} else if !errors.Is(err, fs.ErrNotExist) {
		return failWithCleanup(fmt.Errorf("inspect archive final path %q: %w", finalPath, err))
	}
	if err := w.renameFile(tempPath, finalPath); err != nil {
		return failWithCleanup(fmt.Errorf("rename temporary archive file to %q: %w", finalPath, err))
	}
	return nil
}
