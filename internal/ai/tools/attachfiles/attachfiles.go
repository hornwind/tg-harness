// Package attachfiles implements the attach_files tool: it validates
// model-supplied local file paths against a configured allowlist and
// accumulates the valid ones in request-scoped state so the response
// pipeline can deliver them with the reply.
package attachfiles

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/logging"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// ToolName is the registry name and the requeststate key for this tool.
const ToolName = "attach_files"

// defaultAllowedDirs is applied when the configured list is empty: the
// scoped images directory the vision tool already trusts.
var defaultAllowedDirs = []string{"./images"}

// maxFileSizeBytes is the Telegram bot upload cap (50 MiB). Files of this
// size or larger are rejected before they can fail at send time.
const maxFileSizeBytes = 50 << 20

// attach_files result vocabulary for metrics.ToolCallsTotal. The universal
// error value comes from metrics. Mixed outcomes (some paths attached, some
// rejected) count as attached; the classification is derived from the
// per-file outcomes Call already computed.
const (
	resultAttached    metrics.ToolResult = "attached"
	resultRejectedAll metrics.ToolResult = "rejected_all"
	resultEmpty       metrics.ToolResult = "empty"
)

// FileList is the request-scoped attachment accumulator. The state
// manager's mutex protects individual Get/Set calls only, so concurrent
// tool calls mutating one entry synchronize here.
type FileList struct {
	mu    sync.Mutex
	files []string
}

// Add appends path unless already present. Returns true when newly added.
func (fl *FileList) Add(path string) bool {
	fl.mu.Lock()
	defer fl.mu.Unlock()
	if slices.Contains(fl.files, path) {
		return false
	}
	fl.files = append(fl.files, path)
	return true
}

// Snapshot returns a copy of the accumulated paths in first-attachment order.
func (fl *FileList) Snapshot() []string {
	fl.mu.Lock()
	defer fl.mu.Unlock()
	return slices.Clone(fl.files)
}

// Clear empties the accumulated paths (drain side; the per-request cleanup
// removes the entry itself afterwards).
func (fl *FileList) Clear() {
	fl.mu.Lock()
	defer fl.mu.Unlock()
	fl.files = nil
}

// NewFileList returns an empty accumulator.
func NewFileList() *FileList { return &FileList{} }

// AttachFilesTool attaches local files from allowlisted directories to the
// current request's outgoing response.
type AttachFilesTool struct {
	allowedDirs []string // resolved absolute, symlink-evaluated
	manager     requeststate.RequestStateManager
	log         *logging.Logger
}

// NewAttachFilesTool resolves rawAllowedDirs (config values, possibly
// relative to the process working directory, possibly empty for the
// default) into validated absolute directories. Invalid entries are
// dropped with a warning naming the entry and the reason. An empty
// resolved list never re-triggers the default: every path is then
// rejected, because the allowlist is the single source of truth.
func NewAttachFilesTool(rawAllowedDirs []string, manager requeststate.RequestStateManager) *AttachFilesTool {
	raw := rawAllowedDirs
	if len(raw) == 0 {
		raw = defaultAllowedDirs
	}
	log := logging.GetLogger().WithString("component", "attach_files")
	resolvedDirs := make([]string, 0, len(raw))
	for _, entry := range raw {
		resolved, reason := resolveAllowedDir(entry)
		if reason != "" {
			log.WithString("dir", entry).WithString("reason", reason).Warn("attach_files allowed directory entry dropped")
			continue
		}
		if !slices.Contains(resolvedDirs, resolved) {
			resolvedDirs = append(resolvedDirs, resolved)
		}
	}
	return &AttachFilesTool{
		allowedDirs: resolvedDirs,
		manager:     manager,
		log:         log,
	}
}

// resolveAllowedDir resolves one allowlist entry to an absolute,
// symlink-evaluated, existing directory. A non-empty reason means the
// entry is invalid and must be dropped.
func resolveAllowedDir(entry string) (resolved, reason string) {
	abs, err := filepath.Abs(entry)
	if err != nil {
		return "", fmt.Sprintf("cannot be resolved to an absolute path (%v)", err)
	}
	eval, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return "", "does not exist or is inaccessible"
	}
	info, err := os.Stat(eval)
	if err != nil {
		return "", fmt.Sprintf("cannot be inspected (%v)", err)
	}
	if !info.IsDir() {
		return "", "is not a directory"
	}
	return eval, ""
}

// Name returns the tool name for LangChain integration.
func (t *AttachFilesTool) Name() string { return ToolName }

// Description returns the tool description for AI understanding.
func (t *AttachFilesTool) Description() string {
	if len(t.allowedDirs) == 0 {
		return "Attach local files to your current response. No directories are currently allowed by configuration, so every requested path will be rejected. Do not call this tool until allowed directories are configured."
	}
	return fmt.Sprintf(`Attach local files to your current response; the files are delivered to the user together with your next text reply, not separately.
Each path must point to an existing regular file under one of the allowed directories (%s), and each file must be smaller than 50 MiB.
Calling the tool multiple times within the same request accumulates files in first-attachment order; duplicate paths are attached only once.
The result confirms the attached paths and lists each rejected path with the rule it violated.`, t.allowedDirsLabel())
}

// HasRequestScopedState indicates that this tool maintains request-scoped state.
func (t *AttachFilesTool) HasRequestScopedState() bool { return true }

// GetOpenAISchema returns the OpenAI function calling schema for this tool.
func (t *AttachFilesTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.Name(),
			Description: t.Description(),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"files": map[string]any{
						"type":        "array",
						"description": "Local file paths to attach; each must be an existing regular file under an allowed directory",
						"items": map[string]any{
							"type": "string",
						},
					},
				},
				"required": []string{"files"},
			},
		},
	}
}

// ValidateParameters validates the input parameters for the tool.
func (t *AttachFilesTool) ValidateParameters(params map[string]any) error {
	if params == nil {
		return fmt.Errorf("attach_files: parameters cannot be nil; provide a JSON object with a required \"files\" array of file path strings")
	}
	filesVal, exists := params["files"]
	if !exists {
		return fmt.Errorf("attach_files: missing required parameter \"files\"; provide an array of file path strings")
	}
	files, ok := filesVal.([]any)
	if !ok {
		return fmt.Errorf("attach_files: parameter \"files\" must be an array of strings, got %T", filesVal)
	}
	for i := range files {
		s, ok := files[i].(string)
		if !ok {
			return fmt.Errorf("attach_files: parameter \"files\" must contain only strings; element at index %d has type %T", i, files[i])
		}
		if s == "" {
			return fmt.Errorf("attach_files: parameter \"files\" must not contain empty strings; element at index %d is empty", i)
		}
	}
	return nil
}

// callInput is the JSON shape the model sends: {"files": ["/path", ...]}.
type callInput struct {
	Files []string `json:"files"`
}

// rejection pairs a rejected path with the plain-language rule it violated.
type rejection struct {
	path   string
	reason string
}

// Call validates each path, accumulates the valid ones in request-scoped
// state, and returns a confirmation string for LLM history. Only validated
// paths ever enter state; the confirmation text never does.
func (t *AttachFilesTool) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	requestID, ok := requeststate.GetRequestIDFromContext(ctx)
	if !ok {
		return "", fmt.Errorf("attach_files is unavailable in this execution context because no request ID is present. The tool records attachments per request and needs a request-scoped context to store them. Retry the tool call from within the request handling pipeline; if the error persists, tell the user that file attachments are currently unavailable")
	}

	var in callInput
	if err := json.Unmarshal([]byte(input), &in); err != nil {
		return "", fmt.Errorf("attach_files could not parse its arguments: %v. The arguments must be a JSON object like {\"files\": [\"/path/to/file.png\"]} where files is an array of file path strings. Fix the arguments and retry", err)
	}

	var attached []string
	var rejections []rejection
	for _, rawPath := range in.Files {
		resolved, reason, valid := t.validatePath(rawPath)
		if !valid {
			rejections = append(rejections, rejection{path: rawPath, reason: reason})
			t.log.WithString("path", rawPath).WithString("reason", reason).Warn("attach_files path rejected")
			continue
		}
		if slices.Contains(attached, resolved) {
			continue
		}
		attached = append(attached, resolved)
	}

	if len(attached) > 0 {
		if err := t.storeAttachments(requestID, attached); err != nil {
			return "", err
		}
		t.log.WithString("requestID", requestID).WithInt("attached", len(attached)).Info("attach_files attached files")
	} else {
		t.log.WithString("requestID", requestID).Debug("attach_files attached no files")
	}

	switch {
	case len(attached) == 0 && len(rejections) == 0:
		callResult = resultEmpty
	case len(attached) == 0:
		callResult = resultRejectedAll
	default:
		callResult = resultAttached
	}
	return t.buildConfirmation(attached, rejections), nil
}

// validatePath runs one candidate path through the full security checks
// and returns its resolved form on success, or the violated rule on failure.
// The model controls these strings, so containment is decided on the
// symlink-evaluated absolute path. A file may still change between
// validation and send time; that window is accepted.
func (t *AttachFilesTool) validatePath(rawPath string) (resolved, reason string, valid bool) {
	if rawPath == "" {
		return "", "path is empty; provide a non-empty absolute or relative file path", false
	}
	abs, err := filepath.Abs(rawPath)
	if err != nil {
		return "", fmt.Sprintf("path cannot be resolved to an absolute path (%v); provide a valid file path", err), false
	}
	eval, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return "", fmt.Sprintf("file does not exist or is not accessible (%v); check the path and retry", err), false
	}
	if len(t.allowedDirs) == 0 {
		return "", "no directories are allowed by the attach_files configuration, so no file can be attached; ask the user to have the allowed directories configured", false
	}
	if !t.isAllowed(eval) {
		return "", fmt.Sprintf("path is outside the allowed directories; only files under %s can be attached", t.allowedDirsLabel()), false
	}
	info, err := os.Stat(eval)
	if err != nil {
		return "", fmt.Sprintf("file metadata could not be read (%v); check that the file exists and is readable, then retry", err), false
	}
	if !info.Mode().IsRegular() {
		return "", "path is not a regular file; directories and special files cannot be attached, provide a path to a regular file", false
	}
	if info.Size() >= maxFileSizeBytes {
		return "", fmt.Sprintf("file size is %d bytes, which meets or exceeds the per-file limit of %d bytes (50 MiB); choose a smaller file", info.Size(), maxFileSizeBytes), false
	}
	return eval, "", true
}

// isAllowed reports whether resolved lies under at least one allowed
// directory on a path-element boundary.
func (t *AttachFilesTool) isAllowed(resolved string) bool {
	for _, dir := range t.allowedDirs {
		if isUnder(resolved, dir) {
			return true
		}
	}
	return false
}

// storeAttachments fetches (or creates) the request's FileList entry and
// appends the validated paths. No entry is created unless there is
// something to store.
func (t *AttachFilesTool) storeAttachments(requestID string, paths []string) error {
	var fl *FileList
	if s, exists := t.manager.GetState(requestID, ToolName); exists {
		fl, _ = s.(*FileList)
	}
	if fl == nil {
		fl = NewFileList()
		if err := t.manager.SetState(requestID, ToolName, fl); err != nil {
			return fmt.Errorf("attach_files could not record the attachments for the current request: %v. The files were validated but per-request storage failed, so they would not reach the user. Retry the tool call; if the error persists, tell the user that file attachments are currently unavailable", err)
		}
	}
	for _, p := range paths {
		fl.Add(p)
	}
	return nil
}

// buildConfirmation renders the result for LLM history: the attached
// paths, every rejected path with its reason, and, when anything was
// rejected, the allowed directories so the model can self-correct.
func (t *AttachFilesTool) buildConfirmation(attached []string, rejections []rejection) string {
	if len(attached) == 0 && len(rejections) == 0 {
		return "attach_files: no files were attached because the files array was empty. Call the tool again with at least one file path located under an allowed directory."
	}
	var sections []string
	if len(attached) > 0 {
		lines := make([]string, 0, len(attached))
		for _, p := range attached {
			lines = append(lines, fmt.Sprintf("- %s", p))
		}
		sections = append(sections, fmt.Sprintf("Attached %d file(s); they will be delivered to the user together with your next reply:\n%s", len(attached), strings.Join(lines, "\n")))
	} else {
		sections = append(sections, "No files were attached.")
	}
	if len(rejections) > 0 {
		lines := make([]string, 0, len(rejections))
		for _, r := range rejections {
			lines = append(lines, fmt.Sprintf("- %s: %s", r.path, r.reason))
		}
		sections = append(sections, fmt.Sprintf("Rejected %d path(s):\n%s", len(rejections), strings.Join(lines, "\n")))
		sections = append(sections, fmt.Sprintf("Allowed directories: %s. Retry with corrected paths if you need those files.", t.allowedDirsLabel()))
	}
	return strings.Join(sections, "\n")
}

// allowedDirsLabel renders the allowlist for model-facing messages.
func (t *AttachFilesTool) allowedDirsLabel() string {
	if len(t.allowedDirs) == 0 {
		return "(none configured)"
	}
	return strings.Join(t.allowedDirs, ", ")
}

// isUnder reports whether resolved lies at or beneath root on a
// path-element boundary. A textual-prefix sibling (root "/a", path "/ab")
// must be rejected, so containment is computed with filepath.Rel, never
// with strings.HasPrefix.
func isUnder(resolved, root string) bool {
	rel, err := filepath.Rel(root, resolved)
	if err != nil {
		return false
	}
	return rel == "." || (rel != ".." && !strings.HasPrefix(rel, fmt.Sprintf("..%s", string(os.PathSeparator))))
}
