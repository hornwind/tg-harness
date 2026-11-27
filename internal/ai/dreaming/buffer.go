package dreaming

import (
	"cmp"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// DefaultBufferRoot is the dreaming buffer root used when the configured
// buffer_dir is empty. It must stay in sync with the dreaming.buffer_dir
// default in pkg/config.
const DefaultBufferRoot = "./dreaming_buffer"

// Kind is the buffer input kind encoded in a final file name.
type Kind string

// The two published input kinds.
const (
	KindCompaction Kind = "compaction"
	KindTail       Kind = "tail"
)

// Deterministic per-file defect reasons reported by Classify. Stable
// machine-readable strings for log filtering; the classification itself is
// pure Go and never delegated to a model.
const (
	DefectMissing     = "missing"
	DefectUnreadable  = "unreadable"
	DefectEmpty       = "empty"
	DefectInvalidUTF8 = "invalid_utf8"
)

// finalNameRe matches completed, atomically published buffer files:
// <captureUnixNano>-<kind>.md. Anything else found in a chat folder (a
// leftover temporary from a crashed publication, host junk) is ineligible
// for snapshots; the timestamp is bounded to 19 digits so digit-run junk
// never enters a snapshot either. The kind literals must stay in sync with
// KindCompaction and KindTail.
var finalNameRe = regexp.MustCompile(`^[0-9]{1,19}-(compaction|tail)\.md$`)

// maxNameBump bounds the nanosecond collision-bump loop. Real clocks never
// approach it; a pathological folder state surfaces as a truthful
// non-fatal error instead of an endless loop.
const maxNameBump = 4096

// Buffer is the per-chat filesystem store of published dreaming inputs.
// Each chat owns one folder <root>/<chatID>/ named by the exact canonical
// Telegram ID with no prefix. Files are published atomically: content is
// written to a temporary file inside the chat folder, finished and closed,
// then hard-linked to the final name, which fails instead of replacing an
// existing file. A Buffer is immutable after construction and safe for
// concurrent use; the filesystem is the only shared state. No fsync or
// crash-durability guarantee is intended: a crash between the temporary
// write and the link leaves an ineligible temporary for the host's
// external cleanup.
type Buffer struct {
	root string
	now  func() time.Time
}

// NewBuffer returns a buffer rooted at dir. An empty dir selects
// DefaultBufferRoot.
func NewBuffer(dir string) *Buffer {
	if dir == "" {
		dir = DefaultBufferRoot
	}
	return &Buffer{root: dir, now: time.Now}
}

// chatDir returns the per-chat buffer folder path.
func (b *Buffer) chatDir(chatID int64) string {
	return filepath.Join(b.root, strconv.FormatInt(chatID, 10))
}

// Publish atomically writes content as one new immutable final file for
// the chat and returns its final name. The final name is
// <captureUnixNano>-<kind>.md; when the chosen name already exists the
// capture timestamp is bumped forward one nanosecond at a time (bounded),
// so an existing final file is never overwritten and timestamp order is
// preserved. A failed publication is logged (Warn, typed fields) and the
// error returned; no partial final file is ever visible. The returned name
// is the current-run identity of a freshly written tail: callers that just
// published the run's tail hold this name so selection counts that file
// first, while retained prior-run tails stay ordinary timestamp-ordered
// files with no kind-based promotion.
func (b *Buffer) Publish(chatID int64, kind Kind, content string) (string, error) {
	if kind != KindCompaction && kind != KindTail {
		err := fmt.Errorf("dreaming buffer publish rejected unknown kind %q; use compaction or tail", string(kind))
		b.logPublishFailure(chatID, kind, "", err)
		return "", err
	}

	dir := b.chatDir(chatID)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		err = fmt.Errorf("dreaming buffer publish could not create the chat folder %s: %w", dir, err)
		b.logPublishFailure(chatID, kind, "", err)
		return "", err
	}

	// The temporary lives in the same directory so the link below stays on
	// one filesystem. Its name starts with ".tmp-" and never matches
	// finalNameRe, so a crashed publication is never mistaken for input.
	temp, err := os.CreateTemp(dir, fmt.Sprintf(".tmp-%d-*.md", b.now().UnixNano()))
	if err != nil {
		err = fmt.Errorf("dreaming buffer publish could not create a temporary file in %s: %w", dir, err)
		b.logPublishFailure(chatID, kind, "", err)
		return "", err
	}
	tempName := temp.Name()
	if err := b.writeTemp(temp, content); err != nil {
		//nolint:errcheck // discarding a failed temporary: a leftover is ineligible for snapshots and host cleanup removes it
		temp.Close()
		//nolint:errcheck // see above
		os.Remove(tempName)
		b.logPublishFailure(chatID, kind, tempName, err)
		return "", err
	}
	if err := temp.Close(); err != nil {
		//nolint:errcheck // see above
		os.Remove(tempName)
		err = fmt.Errorf("dreaming buffer publish could not close the temporary file %s: %w", tempName, err)
		b.logPublishFailure(chatID, kind, tempName, err)
		return "", err
	}

	// Publish by hard link: link(2) fails with EEXIST when the final name
	// exists, giving atomic no-replace publication that a plain rename
	// cannot (rename silently replaces the target on POSIX).
	ts := b.now().UnixNano()
	for bump := int64(0); bump <= maxNameBump; bump++ {
		finalName := fmt.Sprintf("%d-%s.md", ts+bump, string(kind))
		if err := os.Link(tempName, filepath.Join(dir, finalName)); err != nil {
			if errors.Is(err, fs.ErrExist) {
				continue
			}
			//nolint:errcheck // discarding the temporary after a failed publication: a leftover is ineligible for snapshots
			os.Remove(tempName)
			err = fmt.Errorf("dreaming buffer publish could not atomically publish %s: %w", finalName, err)
			b.logPublishFailure(chatID, kind, finalName, err)
			return "", err
		}
		// Best-effort temporary cleanup: a leftover temporary after a
		// successful publication is ineligible for snapshots and the
		// host's external cleanup removes it.
		if rmErr := os.Remove(tempName); rmErr != nil {
			logging.GetLogger().
				WithString("component", "dreaming").
				WithString("file", tempName).
				WithError(rmErr).
				Debug("dreaming buffer temporary file left behind after publication")
		}
		return finalName, nil
	}
	//nolint:errcheck // see above
	os.Remove(tempName)
	err = fmt.Errorf("dreaming buffer publish found no free final name after %d collision bumps in %s", maxNameBump, dir)
	b.logPublishFailure(chatID, kind, "", err)
	return "", err
}

// writeTemp writes the full content to the temporary file.
func (b *Buffer) writeTemp(f *os.File, content string) error {
	if _, err := f.WriteString(content); err != nil {
		return fmt.Errorf("dreaming buffer publish could not write the temporary file %s: %w", f.Name(), err)
	}
	return nil
}

// logPublishFailure reports a failed publication with typed fields. The
// failure is non-fatal by contract; callers decide how to surface it.
func (b *Buffer) logPublishFailure(chatID int64, kind Kind, name string, err error) {
	log := logging.GetLogger().
		WithString("component", "dreaming").
		WithInt64("chatID", chatID).
		WithString("kind", string(kind)).
		WithError(err)
	if name != "" {
		log = log.WithString("file", name)
	}
	log.Warn("dreaming buffer publication failed; the input is absent from the buffer")
}

// File is one published final buffer file.
type File struct {
	// Name is the final file name (<captureUnixNano>-<kind>.md).
	Name string
	// CapturedAt is the nanosecond capture timestamp parsed from the name.
	CapturedAt int64
	// Kind is the parsed kind (compaction or tail).
	Kind Kind
}

// ListFinal returns the chat's final files only, ordered by capture
// timestamp with the full file name breaking ties. Temporary files and
// unrecognized names never appear. A chat with no buffer folder yet yields
// an empty slice.
func (b *Buffer) ListFinal(chatID int64) ([]File, error) {
	entries, err := os.ReadDir(b.chatDir(chatID))
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return []File{}, nil
		}
		return nil, fmt.Errorf("dreaming buffer could not list the chat folder for chat %d: %w", chatID, err)
	}
	files := make([]File, 0, len(entries))
	for _, entry := range entries {
		if entry.IsDir() || !finalNameRe.MatchString(entry.Name()) {
			continue
		}
		files = append(files, parseFinalName(entry.Name()))
	}
	slices.SortFunc(files, func(a, c File) int {
		if d := cmp.Compare(a.CapturedAt, c.CapturedAt); d != 0 {
			return d
		}
		return strings.Compare(a.Name, c.Name)
	})
	return files, nil
}

// parseFinalName splits a final name into its timestamp and kind parts.
// The caller must already have matched the name against finalNameRe.
func parseFinalName(name string) File {
	dash := strings.IndexByte(name, '-')
	ns, err := strconv.ParseInt(name[:dash], 10, 64)
	if err != nil {
		// finalNameRe still admits 19-digit values above the int64 range;
		// this zero-value fallback is the defensive default for that
		// overflow, sorting such a file oldest.
		return File{Name: name}
	}
	return File{
		Name:       name,
		CapturedAt: ns,
		Kind:       Kind(strings.TrimSuffix(name[dash+1:], ".md")),
	}
}

// Validity is the deterministic classification of one snapshot file. A
// valid file carries its content; an excluded file carries a truthful
// machine-readable reason instead.
type Validity struct {
	Filename string
	Valid    bool
	Reason   string
	Content  string
}

// Classify classifies each named file deterministically, preserving input
// order. Defect classes: missing at read, unreadable (I/O or permissions),
// empty (zero bytes or whitespace only), and invalid UTF-8. Buffer files
// are untrusted data: classification only reads bytes and never interprets
// content.
func (b *Buffer) Classify(chatID int64, filenames []string) []Validity {
	results := make([]Validity, 0, len(filenames))
	for _, name := range filenames {
		results = append(results, b.classifyOne(chatID, name))
	}
	return results
}

func (b *Buffer) classifyOne(chatID int64, name string) Validity {
	data, err := os.ReadFile(filepath.Join(b.chatDir(chatID), name))
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return Validity{Filename: name, Reason: DefectMissing}
		}
		return Validity{Filename: name, Reason: DefectUnreadable}
	}
	content := string(data)
	if strings.TrimSpace(content) == "" {
		return Validity{Filename: name, Reason: DefectEmpty}
	}
	if !utf8.ValidString(content) {
		return Validity{Filename: name, Reason: DefectInvalidUTF8}
	}
	return Validity{Filename: name, Valid: true, Content: content}
}

// DeleteOutcome is the per-file result of Delete.
type DeleteOutcome struct {
	Filename string
	// Err is nil when the file was removed or was already absent; a
	// non-nil Err reports the removal failure truthfully.
	Err error
}

// Delete removes the named files from the chat folder, one outcome per
// input name in order. A file already absent counts as deleted. Removal
// failures are logged (Warn, typed fields) and never fatal; the file
// simply stays eligible for a later run.
func (b *Buffer) Delete(chatID int64, filenames []string) []DeleteOutcome {
	outcomes := make([]DeleteOutcome, 0, len(filenames))
	for _, name := range filenames {
		err := os.Remove(filepath.Join(b.chatDir(chatID), name))
		if err != nil && errors.Is(err, fs.ErrNotExist) {
			err = nil
		}
		if err != nil {
			logging.GetLogger().
				WithString("component", "dreaming").
				WithInt64("chatID", chatID).
				WithString("file", name).
				WithError(err).
				Warn("dreaming buffer deletion failed; the file stays in the buffer")
		}
		outcomes = append(outcomes, DeleteOutcome{Filename: name, Err: err})
	}
	return outcomes
}

// WordCount returns the whitespace-field count of content, the per-file
// unit for word-budget window selection.
func WordCount(content string) int {
	return len(strings.Fields(content))
}

// CaptureFunc returns the compaction capture callback for this buffer.
// Enablement is evaluated inside the callback at capture time: only a chat
// with a dreaming job configured in the current config captures, a chat
// without one captures nothing, and a chat enabled later starts from its
// next compaction with no backfill. An enabled chat's committed summary is
// published as one immutable compaction input; the publication error (if
// any) is returned for the caller to log and never fails the compaction
// commit.
func (b *Buffer) CaptureFunc() ctxbuild.CaptureFunc {
	return func(chatID int64, summary string) error {
		if !chatHasDreamingJob(chatID) {
			return nil
		}
		_, err := b.Publish(chatID, KindCompaction, summary)
		return err
	}
}

// chatHasDreamingJob reports whether the current config carries a dreaming
// job for the chat. Job chat IDs are canonical decimal strings, so the
// comparison is exact string equality after canonical formatting.
func chatHasDreamingJob(chatID int64) bool {
	cfg := config.GetConfig()
	if cfg == nil {
		return false
	}
	want := strconv.FormatInt(chatID, 10)
	for _, job := range cfg.GetDreamingConfig().Jobs {
		if job.ChatID == want {
			return true
		}
	}
	return false
}
