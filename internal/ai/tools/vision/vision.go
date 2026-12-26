// Package vision implements the vision_analyze tool for image analysis via a
// vision-capable LLM subagent. See doc.go for build/runtime prerequisites.
package vision

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	imagevision "github.com/hornwind/tg-harness/internal/ai/vision"
	"github.com/hornwind/tg-harness/internal/metrics"
	llms "github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// imagesDir is the scoped image directory; the tool only reads files under here
// (FR-5/SEC-1). Package var per spec Decision 7 (no config; auditable in one
// place). It is a var so scoping unit tests can override it with a t.TempDir().
var imagesDir = "./images"

// vision_analyze result vocabulary for metrics.ToolCallsTotal. The universal
// error value comes from metrics; the single success value marks a Call that
// returned the vision model's text answer.
const (
	resultAnalyzed metrics.ToolResult = "analyzed"
)

// langChainTool is the local compile-time mirror of the tools.LangChainTool
// interface (internal/ai/tools/langchain_integration.go:189). Defined locally
// rather than imported to avoid an import cycle: the parent tools package will
// import vision once TASK-005 registers the tool. TASK-005's
// `entityTools := []LangChainTool{...vision.NewVisionTool(ua, timeout)}` is the
// authoritative build-time check; this local assertion gives earlier feedback.
type langChainTool interface {
	Name() string
	Description() string
	Call(ctx context.Context, input string) (string, error)
	GetOpenAISchema() llms.Tool
	ValidateParameters(params map[string]interface{}) error
	HasRequestScopedState() bool
}

// Compile-time interface verification.
var _ langChainTool = (*visionTool)(nil)

// visionTool implements the vision_analyze tool. It is stateless per call;
// the fetch fields below are immutable configuration set at construction, not
// per-call data.
type visionTool struct {
	// fetchUserAgent is the User-Agent header sent when downloading an image
	// from a URL.
	fetchUserAgent string
	// fetchTimeout caps a single URL-download attempt. It is distinct from
	// the shared analyzer timeout, which caps the vision-LLM call.
	fetchTimeout time.Duration
}

// NewVisionTool creates a new vision_analyze tool instance. fetchUserAgent is
// the User-Agent header sent when downloading an image from a URL;
// fetchTimeout caps a single download attempt and is distinct from the
// vision-LLM call timeout.
func NewVisionTool(fetchUserAgent string, fetchTimeout time.Duration) *visionTool {
	return &visionTool{
		fetchUserAgent: fetchUserAgent,
		fetchTimeout:   fetchTimeout,
	}
}

// Name returns the tool name (FR-1).
func (t *visionTool) Name() string {
	return "vision_analyze"
}

// Description returns the tool description for AI understanding.
// A raw string literal cannot be used because the text contains backticks;
// this is one continuous double-quoted string literal (no concatenation,
// per .claude/rules/no-string-concatenation.md).
func (t *visionTool) Description() string {
	return "Analyze an image with the vision model and return a text description/analysis. Provide exactly one image source: `image_path` for a local image whose path appears in a `<list_of_images>` block (for example `./images/tg_...`), or `image_url` for an http(s) image URL. Pass the user's question; if the user sent the image with no question, pass 'describe this image'. Only files under `./images` can be read via `image_path`"
}

// GetOpenAISchema returns the OpenAI function-calling schema.
func (t *visionTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.Name(),
			Description: t.Description(),
			Parameters: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"image_path": map[string]interface{}{
						"type":        "string",
						"description": "A local file path under ./images (e.g. ./images/tg_...). The path from the <list_of_images> block. Provide exactly one of image_path or image_url"},
					"image_url": map[string]interface{}{
						"type":        "string",
						"description": "An http(s) URL of the image to analyze (e.g. https://example.com/photo.jpg). Provide exactly one of image_path or image_url"},
					"question": map[string]interface{}{
						"type":        "string",
						"description": "The analysis question or task. If the user sent no question, pass 'describe this image'"},
				},
				"required": []string{"question"},
			},
		},
	}
}

// HasRequestScopedState returns false: the vision tool carries no per-request
// state (each Call is self-contained).
func (t *visionTool) HasRequestScopedState() bool {
	return false
}

// visionInput holds the parsed tool parameters. The manual empty checks in
// ValidateParameters mirror the sibling tools (e.g. memorygraph.SearchEntitiesTool);
// SEC-3 input validation is satisfied without importing go-playground/validator
// for two string fields.
type visionInput struct {
	ImagePath string `json:"image_path"`
	ImageURL  string `json:"image_url"`
	Question  string `json:"question"`
}

// ValidateParameters validates the tool parameters. It follows the manual-check
// pattern used by sibling tools: nil map check, source-presence rule, type
// assertions, non-empty checks. Every error is actionable and self-contained.
// The exactly-one-of image source rule is enforced here rather than at the
// schema level because JSON Schema cannot express it unconditionally.
func (t *visionTool) ValidateParameters(params map[string]interface{}) error {
	if params == nil {
		return fmt.Errorf("vision_analyze parameters cannot be nil: provide 'question' and exactly one of 'image_path' or 'image_url'")
	}

	// Exactly one image source: image_path (local) or image_url (http(s)).
	// Empty or whitespace-only values count as absent.
	imagePathStr, err := optionalString(params, "image_path")
	if err != nil {
		return err
	}
	imageURLStr, err := optionalString(params, "image_url")
	if err != nil {
		return err
	}
	hasPath := strings.TrimSpace(imagePathStr) != ""
	hasURL := strings.TrimSpace(imageURLStr) != ""
	if hasPath == hasURL {
		return fmt.Errorf("vision_analyze requires exactly one image source: provide either 'image_path' (a path under %q) or 'image_url' (an http(s) URL), not both and not neither", imagesDir)
	}

	// question: required, must be a non-empty string.
	question, exists := params["question"]
	if !exists {
		return fmt.Errorf("vision_analyze requires a 'question' parameter (the analysis question or task)")
	}
	questionStr, ok := question.(string)
	if !ok {
		return fmt.Errorf("vision_analyze 'question' must be a string, got %T", question)
	}
	if strings.TrimSpace(questionStr) == "" {
		return fmt.Errorf("vision_analyze 'question' cannot be empty: provide the analysis question (or 'describe this image' if the user sent no question)")
	}

	return nil
}

// optionalString extracts a string parameter that may be absent; a present
// non-string value is a type error.
func optionalString(params map[string]any, key string) (string, error) {
	v, exists := params[key]
	if !exists {
		return "", nil
	}
	s, ok := v.(string)
	if !ok {
		return "", fmt.Errorf("vision_analyze %q must be a string, got %T", key, v)
	}
	return s, nil
}

// ScopeImagePath resolves imagePath and the fixed ./images containment base
// directory to absolute paths, resolves symlinks on both, and confirms the
// resolved imagePath stays inside the resolved base. The base directory is
// fixed at ./images and is not configurable. Returns the resolved
// (symlink-evaluated) absolute path on success, or an actionable error if the
// path escapes the allowed directory.
//
// Security note: EvalSymlinks is applied to BOTH the directory and the target
// path, so a symlink inside ./images that points outside is resolved to its
// real target before the containment check, causing rejection. The caller MUST
// read using the returned resolvedPath (not the original input) to close the
// check-to-read race as tightly as possible. A residual TOCTOU is accepted by
// the v1 threat model (the model controls the path, not an external attacker
// with filesystem access).
func ScopeImagePath(imagePath string) (string, error) {
	// Resolve the images directory to an absolute, symlink-evaluated path.
	absDir, err := filepath.Abs(imagesDir)
	if err != nil {
		return "", fmt.Errorf(
			"vision_analyze could not resolve the image directory %q to an absolute path: %s. Report this to the operator", imagesDir, err.Error(),
		)
	}
	// EvalSymlinks requires the path to exist; if the directory is absent the
	// scope base is the absolute path (a missing dir means no file can be in
	// scope anyway, and the read step will surface a clear not-found error).
	resolvedDir, err := filepath.EvalSymlinks(absDir)
	if err != nil {
		resolvedDir = absDir
	}

	// Resolve the requested path to absolute, then symlink-evaluated.
	absPath, err := filepath.Abs(imagePath)
	if err != nil {
		return "", fmt.Errorf(
			"vision_analyze could not resolve image_path %q to an absolute path: %s. Check the path and try again", imagePath, err.Error(),
		)
	}
	// EvalSymlinks on the target: if the file does not exist yet, scope-check
	// the unresolved absolute path (the read step will report the missing
	// file with an actionable error). If it exists and is a symlink, it is
	// resolved to the real target so an escape via symlink is caught here.
	resolvedPath, err := filepath.EvalSymlinks(absPath)
	if err != nil {
		resolvedPath = absPath
	}

	// Containment check: filepath.Rel direction matters. Rel(dir, path) returns
	// a path relative to dir; if path is outside dir, the result starts with "..".
	rel, err := filepath.Rel(resolvedDir, resolvedPath)
	if err != nil {
		return "", fmt.Errorf(
			"vision_analyze can only read files under %q. The path %q could not be checked against that directory. Use a path from the <list_of_images> block (e.g. ./images/tg_...)", imagesDir, imagePath,
		)
	}
	if rel == ".." || strings.HasPrefix(rel, fmt.Sprintf("..%c", filepath.Separator)) {
		return "", fmt.Errorf(
			"vision_analyze can only read files under the %q directory for security. The path %q resolves outside that directory and was rejected. Use a path from the <list_of_images> block (e.g. ./images/tg_...)", imagesDir, imagePath,
		)
	}
	return resolvedPath, nil
}

// Call validates and acquires the image source, then delegates analysis.
func (t *visionTool) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	log := logging.GetLogger().WithString("component", "vision_analyze")

	// Step 1: parse and validate parameters.
	var in visionInput
	if err := json.Unmarshal([]byte(input), &in); err != nil {
		return "", fmt.Errorf(
			"vision_analyze received invalid parameters (expected JSON with string 'question' and exactly one of string 'image_path' or string 'image_url'): %s",
			err.Error(),
		)
	}
	if err := t.ValidateParameters(paramsMap(in)); err != nil {
		return "", err
	}

	// Steps 2-3: obtain image bytes from the supplied source. The URL branch
	// downloads into memory and never touches the filesystem; the local branch
	// scopes the path under the images directory and reads the file.
	var imgBytes []byte
	var fetchedContentType string
	if strings.TrimSpace(in.ImageURL) != "" {
		imageURL := strings.TrimSpace(in.ImageURL)
		var ferr error
		imgBytes, fetchedContentType, ferr = FetchImageFromURL(imageURL, t.fetchUserAgent, t.fetchTimeout)
		if ferr != nil {
			return "", ferr
		}
		log.WithString("host", fetchURLHost(imageURL)).WithInt("bytes", len(imgBytes)).Debug("image fetched from URL")
	} else {
		// Scope the path (security boundary).
		resolvedPath, err := ScopeImagePath(in.ImagePath)
		if err != nil {
			return "", err
		}
		log.WithString("resolvedPath", resolvedPath).Debug("image path scoped to allowed directory")

		// Read the file bytes using the RESOLVED path (closes the TOCTOU window
		// as tightly as possible: the scope check and read use the same
		// symlink-evaluated path).
		imgBytes, err = os.ReadFile(resolvedPath)
		if err != nil {
			if os.IsNotExist(err) {
				return "", fmt.Errorf(
					"the image file %q was not found (resolved to %q). Check the path (it must be under %q) and try again", in.ImagePath, resolvedPath, imagesDir,
				)
			}
			return "", fmt.Errorf(
				"failed to read the image file %q: %s. Check file permissions and try again", in.ImagePath, err.Error(),
			)
		}
	}

	prompt := fmt.Sprintf("Fully describe and explain everything about this image, then answer the following question: %s", in.Question)
	answer, err := analyzeImage(ctx, imgBytes, prompt)
	if err != nil {
		if _, invalid := errors.AsType[*imagevision.InvalidImageError](err); invalid && fetchedContentType != "" {
			// URL source: the decode failure is authoritative, but the observed
			// Content-Type tells the model "server returned text/html" vs "corrupt
			// image". The truncation hint is conditional on the body being close
			// to the download cap: the fetcher already rejects bodies at/above
			// the cap, so a successful fetch is strictly below it - the hint only
			// fires for a near-cap body, where silent truncation is a live
			// possibility.
			nearCap := len(imgBytes) >= maxDownloadBytes*9/10
			truncHint := ""
			if nearCap {
				truncHint = " The download was close to the size cap, so the bytes may be truncated"
			}
			return "", fmt.Errorf(
				"the image downloaded from the URL could not be decoded (server Content-Type: %q).%s Otherwise the URL likely does not serve a supported image (JPEG, PNG, WebP). %s",
				fetchedContentType, truncHint, err.Error(),
			)
		}
		return "", err
	}
	callResult = resultAnalyzed
	return answer, nil
}

var analyzeImage = imagevision.Analyze

// paramsMap converts a visionInput into the map shape ValidateParameters expects.
// Used by Call to feed parsed values back through the same validation path.
func paramsMap(in visionInput) map[string]interface{} {
	return map[string]interface{}{
		"image_path": in.ImagePath,
		"image_url":  in.ImageURL,
		"question":   in.Question,
	}
}
