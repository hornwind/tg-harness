package imageagent

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"io/fs"
	"net/url"
	"os"
	"regexp"
	"strings"
	"time"

	visiontool "github.com/hornwind/tg-harness/internal/ai/tools/vision"
	imagevision "github.com/hornwind/tg-harness/internal/ai/vision"
)

const (
	referenceKindLocal = "local_path"
	referenceKindURL   = "url"
)

// Package-level seams default to the shared vision helpers so tests can drive
// reference preparation without filesystem, network, or image-decoder work.
var (
	scopeReferencePath     = visiontool.ScopeImagePath
	readReferenceFile      = os.ReadFile
	fetchReferenceURL      = visiontool.FetchImageFromURL
	validateReferenceImage = imagevision.ValidateImage
	prepareReferenceImage  = imagevision.PrepareImage
)

var errRunDeadline = errors.New("image agent run deadline exceeded")

// referencePreparationError carries the failing reference's position and
// source for logs and the history-only notice, with a URL-free detail string.
type referencePreparationError struct {
	position   int
	sourceKind string
	host       string
	detail     string
}

func (e *referencePreparationError) Error() string {
	label := "local path"
	if e.sourceKind == referenceKindURL {
		label = "url"
		if e.host != "" {
			label = fmt.Sprintf("url host %q", e.host)
		}
	}
	if e.detail == "" {
		return fmt.Sprintf("reference[%d] (%s)", e.position, label)
	}
	return fmt.Sprintf("reference[%d] (%s): %s", e.position, label, e.detail)
}

func (r referenceSpec) kind() string {
	if r.url != "" {
		return referenceKindURL
	}
	return referenceKindLocal
}

func (r referenceSpec) host() string {
	if r.url == "" {
		return ""
	}
	return urlHostname(r.url)
}

func urlHostname(rawURL string) string {
	parsed, err := url.Parse(rawURL)
	if err != nil {
		return ""
	}
	return parsed.Hostname()
}

var urlTextPattern = regexp.MustCompile(`(?i)https?://[^\s"'<>]+`)

// sanitizeURLText replaces any full http(s) URL in text with only its host,
// stripping paths, query strings, credentials, and fragments.
func sanitizeURLText(text string) string {
	return urlTextPattern.ReplaceAllStringFunc(text, func(match string) string {
		trimmed := strings.TrimRight(match, ").,;:")
		suffix := match[len(trimmed):]
		parsed, err := url.Parse(trimmed)
		if err != nil || parsed.Hostname() == "" {
			return fmt.Sprintf("the image host%s", suffix)
		}
		return fmt.Sprintf("%s%s", parsed.Hostname(), suffix)
	})
}

// checkRunDeadline converts context expiry into the run's deadline error so the
// caller can classify it as a runtime failure rather than a reference error.
func checkRunDeadline(ctx context.Context, phase string) error {
	err := ctx.Err()
	if err == nil {
		return nil
	}
	return fmt.Errorf("%w %s: %s", errRunDeadline, phase, err.Error())
}

// prepareReferences acquires, validates, and prepares every reference in input
// order, returning base64 data URLs. It performs no pass or budget work.
func prepareReferences(ctx context.Context, refs []referenceSpec, userAgent string, timeout time.Duration) ([]string, error) {
	if err := checkRunDeadline(ctx, "before reference preparation"); err != nil {
		return nil, err
	}
	dataURLs := make([]string, 0, len(refs))
	for _, ref := range refs {
		if err := checkRunDeadline(ctx, "before preparing a reference image"); err != nil {
			return nil, err
		}
		raw, err := acquireReference(ref, userAgent, timeout)
		if err := checkRunDeadline(ctx, "after acquiring a reference image"); err != nil {
			return nil, err
		}
		if err != nil {
			return nil, newReferenceError(ref, err)
		}
		dataURL, err := encodeReferenceImage(ctx, raw)
		if err != nil {
			if errors.Is(err, errRunDeadline) {
				return nil, err
			}
			return nil, newReferenceError(ref, err)
		}
		dataURLs = append(dataURLs, dataURL)
	}
	if err := checkRunDeadline(ctx, "after reference preparation"); err != nil {
		return nil, err
	}
	return dataURLs, nil
}

func newReferenceError(ref referenceSpec, err error) *referencePreparationError {
	return &referencePreparationError{
		position:   ref.position,
		sourceKind: ref.kind(),
		host:       ref.host(),
		detail:     sanitizeURLText(err.Error()),
	}
}

func acquireReference(ref referenceSpec, userAgent string, timeout time.Duration) ([]byte, error) {
	if ref.url != "" {
		return fetchURLReference(ref, userAgent, timeout)
	}
	return readLocalReference(ref)
}

func readLocalReference(ref referenceSpec) ([]byte, error) {
	resolved, err := scopeReferencePath(ref.path)
	if err != nil {
		return nil, fmt.Errorf("local path was rejected: %s", err.Error())
	}
	data, err := readReferenceFile(resolved)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, fmt.Errorf("local file %q was not found. Use a path from the <list_of_images> block under ./images", ref.path)
		}
		return nil, fmt.Errorf("failed to read local file %q: %s. Check that it is a readable file under ./images and try again", ref.path, err.Error())
	}
	return data, nil
}

func fetchURLReference(ref referenceSpec, userAgent string, timeout time.Duration) ([]byte, error) {
	data, _, err := fetchReferenceURL(ref.url, userAgent, timeout)
	if err != nil {
		host := ref.host()
		if host == "" {
			host = "the image host"
		}
		return nil, fmt.Errorf("fetching from host %q failed: %s", host, sanitizeURLText(err.Error()))
	}
	return data, nil
}

func encodeReferenceImage(ctx context.Context, raw []byte) (string, error) {
	if _, err := validateReferenceImage(raw); err != nil {
		return "", fmt.Errorf("image data is not a supported image: %s", err.Error())
	}
	prepared, mime, err := prepareReferenceImage(ctx, raw)
	if err != nil {
		if deadlineErr := checkRunDeadline(ctx, "during reference preparation"); deadlineErr != nil {
			return "", deadlineErr
		}
		return "", fmt.Errorf("image preparation failed: %s", err.Error())
	}
	if mime == "" {
		return "", fmt.Errorf("image preparation did not report a MIME type")
	}
	return fmt.Sprintf("data:%s;base64,%s", mime, base64.StdEncoding.EncodeToString(prepared)), nil
}
