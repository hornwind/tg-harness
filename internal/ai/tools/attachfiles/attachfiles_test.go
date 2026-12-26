package attachfiles

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const testRequestID = "req_test_1"

// newTestTool builds a tool whose allowlist is a fresh temp directory,
// with a private state manager, mirroring the production wiring shape.
func newTestTool(t *testing.T) (*AttachFilesTool, *requeststate.DefaultRequestStateManager, string) {
	t.Helper()
	root := t.TempDir()
	dir := filepath.Join(root, "allow")
	require.NoError(t, os.Mkdir(dir, 0o755))
	manager := requeststate.NewDefaultRequestStateManager()
	return NewAttachFilesTool([]string{dir}, manager), manager, dir
}

func testCtx(t *testing.T) context.Context {
	t.Helper()
	return requeststate.SetRequestIDInContext(t.Context(), testRequestID)
}

// resolved applies the same absolute + symlink-evaluation the tool uses,
// so assertions compare against the canonical stored form.
func resolved(t *testing.T, path string) string {
	t.Helper()
	abs, err := filepath.Abs(path)
	require.NoError(t, err)
	eval, err := filepath.EvalSymlinks(abs)
	require.NoError(t, err)
	return eval
}

func filesInput(paths ...string) string {
	quoted := make([]string, 0, len(paths))
	for _, p := range paths {
		quoted = append(quoted, fmt.Sprintf("%q", p))
	}
	return fmt.Sprintf("{\"files\": [%s]}", strings.Join(quoted, ", "))
}

func writeFile(t *testing.T, path, content string) {
	t.Helper()
	require.NoError(t, os.WriteFile(path, []byte(content), 0o644))
}

func snapshotOf(t *testing.T, manager *requeststate.DefaultRequestStateManager) []string {
	t.Helper()
	s, exists := manager.GetState(testRequestID, ToolName)
	if !exists {
		return nil
	}
	fl, ok := s.(*FileList)
	require.True(t, ok, "state entry must be *FileList")
	return fl.Snapshot()
}

func TestNameAndRequestScopedState(t *testing.T) {
	tool, _, _ := newTestTool(t)
	assert.Equal(t, "attach_files", tool.Name())
	assert.True(t, tool.HasRequestScopedState())
}

func TestGetOpenAISchema(t *testing.T) {
	tool, _, _ := newTestTool(t)
	schema := tool.GetOpenAISchema()
	assert.Equal(t, "function", schema.Type)
	require.NotNil(t, schema.Function)
	assert.Equal(t, ToolName, schema.Function.Name)
	params, ok := schema.Function.Parameters.(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "object", params["type"])
	required, ok := params["required"].([]string)
	require.True(t, ok)
	assert.Equal(t, []string{"files"}, required)
	props, ok := params["properties"].(map[string]any)
	require.True(t, ok)
	filesProp, ok := props["files"].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "array", filesProp["type"])
	items, ok := filesProp["items"].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "string", items["type"])
}

func TestValidateParameters(t *testing.T) {
	tool, _, _ := newTestTool(t)
	cases := []struct {
		name    string
		params  map[string]any
		wantErr bool
	}{
		{"nil params", nil, true},
		{"missing files", map[string]any{}, true},
		{"files not array", map[string]any{"files": "a.png"}, true},
		{"element not string", map[string]any{"files": []any{1}}, true},
		{"empty string element", map[string]any{"files": []any{""}}, true},
		{"valid", map[string]any{"files": []any{"/tmp/a.png", "/tmp/b.jpg"}}, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := tool.ValidateParameters(tc.params)
			if tc.wantErr {
				require.Error(t, err)
				assert.Contains(t, err.Error(), "attach_files")
				return
			}
			require.NoError(t, err)
		})
	}
}

func TestCall_ContainmentAccept(t *testing.T) {
	tool, manager, dir := newTestTool(t)
	file := filepath.Join(dir, "a.png")
	writeFile(t, file, "png")

	out, err := tool.Call(testCtx(t), filesInput(file))
	require.NoError(t, err)
	assert.Contains(t, out, resolved(t, file))
	assert.Equal(t, []string{resolved(t, file)}, snapshotOf(t, manager))
}

func TestCall_ContainmentReject_OutsidePath(t *testing.T) {
	tool, manager, dir := newTestTool(t)
	outside := filepath.Join(filepath.Dir(dir), "secret.txt")
	writeFile(t, outside, "secret")

	out, err := tool.Call(testCtx(t), filesInput(outside))
	require.NoError(t, err)
	assert.Contains(t, out, "Rejected")
	assert.Contains(t, out, outside)
	assert.Contains(t, out, resolved(t, dir))
	assert.Nil(t, snapshotOf(t, manager))
}

func TestCall_SymlinkEscapeRejected(t *testing.T) {
	tool, manager, dir := newTestTool(t)
	outsideFile := filepath.Join(filepath.Dir(dir), "secret.txt")
	writeFile(t, outsideFile, "secret")
	link := filepath.Join(dir, "escape.png")
	if err := os.Symlink(outsideFile, link); err != nil {
		t.Skipf("symlinks are not supported on this filesystem: %v", err)
	}

	out, err := tool.Call(testCtx(t), filesInput(link))
	require.NoError(t, err)
	assert.Contains(t, out, "Rejected")
	assert.Contains(t, out, link)
	assert.Contains(t, out, resolved(t, dir))
	assert.Nil(t, snapshotOf(t, manager))
}

func TestCall_AllowlistSymlinkParentKeepsLegacyLexicalScope(t *testing.T) {
	root := t.TempDir()
	allow := filepath.Join(root, "allow")
	target := filepath.Join(root, "target")
	require.NoError(t, os.Mkdir(allow, 0o755))
	require.NoError(t, os.Mkdir(target, 0o755))
	if err := os.Symlink(target, filepath.Join(allow, "link")); err != nil {
		t.Skipf("symlinks are not supported on this filesystem: %v", err)
	}
	allowedFile := filepath.Join(allow, "allowed.png")
	targetFile := filepath.Join(target, "secret.txt")
	writeFile(t, allowedFile, "png")
	writeFile(t, targetFile, "secret")

	entry := fmt.Sprintf("%s%clink%c..", allow, os.PathSeparator, os.PathSeparator)
	manager := requeststate.NewDefaultRequestStateManager()
	tool := NewAttachFilesTool([]string{entry}, manager)
	require.Len(t, tool.allowedDirs, 1)
	assert.Equal(t, resolved(t, allow), tool.allowedDirs[0])

	out, err := tool.Call(testCtx(t), filesInput(allowedFile, targetFile))
	require.NoError(t, err)
	assert.Contains(t, out, resolved(t, allowedFile))
	assert.Contains(t, out, "Rejected")
	assert.Contains(t, out, targetFile)
	assert.Contains(t, out, "outside the allowed directories")
	assert.Contains(t, out, resolved(t, allow))
	assert.Equal(t, []string{resolved(t, allowedFile)}, snapshotOf(t, manager))
}

func TestCall_SiblingPrefixDirectoryRejected(t *testing.T) {
	tool, manager, dir := newTestTool(t)
	sibling := fmt.Sprintf("%s_extra", dir)
	require.NoError(t, os.Mkdir(sibling, 0o755))
	file := filepath.Join(sibling, "b.png")
	writeFile(t, file, "png")

	out, err := tool.Call(testCtx(t), filesInput(file))
	require.NoError(t, err)
	assert.Contains(t, out, "Rejected")
	assert.Contains(t, out, file)
	assert.Nil(t, snapshotOf(t, manager))
}

func TestCall_MissingFileRejected(t *testing.T) {
	tool, manager, dir := newTestTool(t)
	missing := filepath.Join(dir, "nope.png")

	out, err := tool.Call(testCtx(t), filesInput(missing))
	require.NoError(t, err)
	assert.Contains(t, out, "Rejected")
	assert.Contains(t, out, missing)
	assert.Contains(t, out, "does not exist")
	assert.Nil(t, snapshotOf(t, manager))
}

func TestCall_SizeBoundary(t *testing.T) {
	tool, manager, dir := newTestTool(t)
	atCap := filepath.Join(dir, "at-cap.bin")
	writeFile(t, atCap, "x")
	require.NoError(t, os.Truncate(atCap, maxFileSizeBytes))
	underCap := filepath.Join(dir, "under-cap.bin")
	writeFile(t, underCap, "x")
	require.NoError(t, os.Truncate(underCap, maxFileSizeBytes-1))

	out, err := tool.Call(testCtx(t), filesInput(atCap))
	require.NoError(t, err)
	assert.Contains(t, out, "Rejected")
	assert.Contains(t, out, atCap)
	assert.Contains(t, out, "50 MiB")

	out, err = tool.Call(testCtx(t), filesInput(underCap))
	require.NoError(t, err)
	assert.Contains(t, out, resolved(t, underCap))
	assert.Equal(t, []string{resolved(t, underCap)}, snapshotOf(t, manager))
}

func TestCall_ZeroByteFileAccepted(t *testing.T) {
	tool, manager, dir := newTestTool(t)
	empty := filepath.Join(dir, "empty.png")
	writeFile(t, empty, "")

	out, err := tool.Call(testCtx(t), filesInput(empty))
	require.NoError(t, err)
	assert.Contains(t, out, resolved(t, empty))
	assert.Equal(t, []string{resolved(t, empty)}, snapshotOf(t, manager))
}

func TestCall_PartialSuccess(t *testing.T) {
	tool, manager, dir := newTestTool(t)
	good := filepath.Join(dir, "good.png")
	writeFile(t, good, "png")
	missing := filepath.Join(dir, "missing.png")

	out, err := tool.Call(testCtx(t), filesInput(good, missing))
	require.NoError(t, err)
	assert.Contains(t, out, resolved(t, good))
	assert.Contains(t, out, "Rejected")
	assert.Contains(t, out, missing)
	assert.Contains(t, out, resolved(t, dir))
	assert.Equal(t, []string{resolved(t, good)}, snapshotOf(t, manager))
}

func TestCall_DuplicateDedupAcrossCalls(t *testing.T) {
	tool, manager, dir := newTestTool(t)
	a := filepath.Join(dir, "a.png")
	b := filepath.Join(dir, "b.png")
	writeFile(t, a, "png")
	writeFile(t, b, "png")

	_, err := tool.Call(testCtx(t), filesInput(a))
	require.NoError(t, err)
	_, err = tool.Call(testCtx(t), filesInput(a, b))
	require.NoError(t, err)
	assert.Equal(t, []string{resolved(t, a), resolved(t, b)}, snapshotOf(t, manager))
}

func TestCall_DuplicateWithinOneCall(t *testing.T) {
	tool, manager, dir := newTestTool(t)
	a := filepath.Join(dir, "a.png")
	writeFile(t, a, "png")

	out, err := tool.Call(testCtx(t), filesInput(a, a))
	require.NoError(t, err)
	assert.Equal(t, strings.Count(out, resolved(t, a)), 1)
	assert.Equal(t, []string{resolved(t, a)}, snapshotOf(t, manager))
}

func TestCall_AccumulationOrder(t *testing.T) {
	tool, manager, dir := newTestTool(t)
	a := filepath.Join(dir, "a.png")
	b := filepath.Join(dir, "b.png")
	c := filepath.Join(dir, "c.png")
	writeFile(t, a, "png")
	writeFile(t, b, "png")
	writeFile(t, c, "png")

	_, err := tool.Call(testCtx(t), filesInput(a, b))
	require.NoError(t, err)
	_, err = tool.Call(testCtx(t), filesInput(c))
	require.NoError(t, err)
	assert.Equal(t,
		[]string{resolved(t, a), resolved(t, b), resolved(t, c)},
		snapshotOf(t, manager))
}

func TestCall_MissingRequestID(t *testing.T) {
	tool, manager, dir := newTestTool(t)
	file := filepath.Join(dir, "a.png")
	writeFile(t, file, "png")

	out, err := tool.Call(t.Context(), filesInput(file))
	require.Error(t, err)
	assert.Empty(t, out)
	assert.Contains(t, err.Error(), "attach_files")
	assert.Contains(t, err.Error(), "request ID")
	assert.Zero(t, manager.GetActiveRequestCount())
}

func TestCall_InvalidInput(t *testing.T) {
	tool, _, _ := newTestTool(t)
	cases := []struct {
		name  string
		input string
	}{
		{"not json", "not json at all"},
		{"files is a string", "{\"files\": \"a.png\"}"},
		{"files has non-string element", "{\"files\": [42]}"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			out, err := tool.Call(testCtx(t), tc.input)
			require.Error(t, err)
			assert.Empty(t, out)
			assert.Contains(t, err.Error(), "attach_files")
		})
	}
}

func TestCall_EmptyFilesArray(t *testing.T) {
	tool, manager, _ := newTestTool(t)

	out, err := tool.Call(testCtx(t), filesInput())
	require.NoError(t, err)
	assert.Contains(t, out, "no files were attached")
	assert.Nil(t, snapshotOf(t, manager))
}

func TestCall_AllRejectedNoStateEntry(t *testing.T) {
	tool, manager, dir := newTestTool(t)
	missing := filepath.Join(dir, "nope.png")
	outside := filepath.Join(filepath.Dir(dir), "secret.txt")
	writeFile(t, outside, "secret")

	out, err := tool.Call(testCtx(t), filesInput(missing, outside))
	require.NoError(t, err)
	assert.Contains(t, out, "No files were attached")
	assert.Contains(t, out, resolved(t, dir))
	assert.Nil(t, snapshotOf(t, manager))
}

func TestCall_EmptyStringPathRejected(t *testing.T) {
	tool, manager, _ := newTestTool(t)

	out, err := tool.Call(testCtx(t), filesInput(""))
	require.NoError(t, err)
	assert.Contains(t, out, "Rejected")
	assert.Contains(t, out, "path is empty")
	assert.Nil(t, snapshotOf(t, manager))
}

func TestCall_DirectoryPathRejected(t *testing.T) {
	tool, manager, dir := newTestTool(t)

	out, err := tool.Call(testCtx(t), filesInput(dir))
	require.NoError(t, err)
	assert.Contains(t, out, "Rejected")
	assert.Contains(t, out, "not a regular file")
	assert.Nil(t, snapshotOf(t, manager))
}

func TestNewAttachFilesTool_DefaultDirs(t *testing.T) {
	tmp := t.TempDir()
	images := filepath.Join(tmp, "images")
	require.NoError(t, os.Mkdir(images, 0o755))
	t.Chdir(tmp)

	tool := NewAttachFilesTool(nil, requeststate.NewDefaultRequestStateManager())
	require.NotNil(t, tool)
	require.Len(t, tool.allowedDirs, 1)
	assert.Equal(t, resolved(t, images), tool.allowedDirs[0])
}

func TestNewAttachFilesTool_DropsInvalidEntry(t *testing.T) {
	root := t.TempDir()
	valid := filepath.Join(root, "valid")
	require.NoError(t, os.Mkdir(valid, 0o755))

	tool := NewAttachFilesTool(
		[]string{filepath.Join(root, "does-not-exist"), valid},
		requeststate.NewDefaultRequestStateManager())
	require.NotNil(t, tool)
	assert.Equal(t, []string{resolved(t, valid)}, tool.allowedDirs)
}

func TestNewAttachFilesTool_DropsFileEntry(t *testing.T) {
	root := t.TempDir()
	notADir := filepath.Join(root, "file.txt")
	writeFile(t, notADir, "content")

	tool := NewAttachFilesTool([]string{notADir}, requeststate.NewDefaultRequestStateManager())
	require.NotNil(t, tool)
	assert.Empty(t, tool.allowedDirs)

	// An empty resolved allowlist is fail-closed, not the default.
	file := filepath.Join(root, "other.txt")
	writeFile(t, file, "content")
	out, err := tool.Call(testCtx(t), filesInput(file))
	require.NoError(t, err)
	assert.Contains(t, out, "no directories are allowed")
	assert.Contains(t, out, "Rejected")
}

func TestNewAttachFilesTool_DeduplicatesResolvedDirs(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "allow")
	require.NoError(t, os.Mkdir(dir, 0o755))
	dup := fmt.Sprintf("%s%c", dir, os.PathSeparator)

	tool := NewAttachFilesTool([]string{dir, dup, dir},
		requeststate.NewDefaultRequestStateManager())
	require.Len(t, tool.allowedDirs, 1)
	assert.Equal(t, resolved(t, dir), tool.allowedDirs[0])
}

func countOpenDescriptorsForPath(t *testing.T, target string) int {
	t.Helper()
	entries, err := os.ReadDir("/proc/self/fd")
	if err != nil {
		t.Skipf("open descriptor inspection unavailable: %v", err)
	}
	count := 0
	for _, entry := range entries {
		link, linkErr := os.Readlink(filepath.Join("/proc/self/fd", entry.Name()))
		if linkErr != nil {
			continue
		}
		if link == target {
			count++
		}
	}
	return count
}

func TestNewAttachFilesTool_ExecuteOnlyAllowedDirectoryAcceptedWithoutOpenHandles(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("execute-only directory permissions are not enforced on Windows")
	}
	if os.Geteuid() == 0 {
		t.Skip("running as root bypasses execute-only directory permissions")
	}
	root := t.TempDir()
	dir := filepath.Join(root, "exec-only")
	require.NoError(t, os.Mkdir(dir, 0o755))
	file := filepath.Join(dir, "image.png")
	writeFile(t, file, "png")
	require.NoError(t, os.Chmod(dir, 0o111))
	t.Cleanup(func() { _ = os.Chmod(dir, 0o755) })

	canonicalDir := resolved(t, dir)
	before := 0
	if runtime.GOOS == "linux" {
		before = countOpenDescriptorsForPath(t, canonicalDir)
	}
	tool := NewAttachFilesTool([]string{dir}, requeststate.NewDefaultRequestStateManager())
	require.NotNil(t, tool)
	assert.Equal(t, []string{canonicalDir}, tool.allowedDirs)
	if runtime.GOOS == "linux" {
		assert.Equal(t, before, countOpenDescriptorsForPath(t, canonicalDir),
			"attach_files must not retain confined root handles")
	}

	out, err := tool.Call(testCtx(t), filesInput(file))
	require.NoError(t, err)
	assert.Contains(t, out, resolved(t, file))
}

func TestFileList_ClearAndSnapshotIsolation(t *testing.T) {
	fl := NewFileList()
	assert.True(t, fl.Add("a"))
	assert.False(t, fl.Add("a"))
	assert.True(t, fl.Add("b"))

	snap := fl.Snapshot()
	assert.Equal(t, []string{"a", "b"}, snap)
	snap[0] = "mutated"
	assert.Equal(t, []string{"a", "b"}, fl.Snapshot())

	fl.Clear()
	assert.Empty(t, fl.Snapshot())
}

// --- metrics assertion matrix -----------------------------------------------

// chatCtx builds a context whose request ID embeds chatID, so metric tuples
// land on the numeric chat label instead of "unknown". Distinct from testCtx,
// whose constant request ID is not chat-parseable; existing tests keep it.
func chatCtx(t *testing.T, chatID int64) context.Context {
	t.Helper()
	requestID := requeststate.GenerateRequestID(chatID)
	return requeststate.SetRequestIDInContext(context.Background(), requestID)
}

// tupleValue returns the current counter value for one exact label tuple.
// Calling WithLabelValues lazily creates the series at 0, which keeps the
// before/after delta pattern valid.
func tupleValue(chatID, result string) float64 {
	return testutil.ToFloat64(metrics.ToolCallsTotal.WithLabelValues(chatID, "attach_files", result))
}

// sumAttachFilesCalls sums every tool_calls_total sample whose tool label is
// attach_files, across all chat_id and result values.
func sumAttachFilesCalls(t *testing.T) float64 {
	t.Helper()
	mfs, err := prometheus.DefaultGatherer.Gather()
	require.NoError(t, err)
	var sum float64
	for _, mf := range mfs {
		if mf.GetName() != "tool_calls_total" {
			continue
		}
		for _, m := range mf.GetMetric() {
			for _, lp := range m.GetLabel() {
				if lp.GetName() == "tool" && lp.GetValue() == "attach_files" {
					sum += m.GetCounter().GetValue()
				}
			}
		}
	}
	return sum
}

// TestAttachFilesTool_MetricIncrements drives every exit of the instrumented
// Call and asserts each invocation increments metrics.ToolCallsTotal exactly
// once with the exact expected label tuple. Every subtest uses before/after
// deltas because all subtests share the process-global registry; the
// per-tool whole-vector sum guards against double counting.
func TestAttachFilesTool_MetricIncrements(t *testing.T) {
	tool, _, dir := newTestTool(t)
	ctx := chatCtx(t, 123456)

	t.Run("valid file attaches", func(t *testing.T) {
		file := filepath.Join(dir, "metric-a.png")
		writeFile(t, file, "png")

		beforeTuple := tupleValue("123456", "attached")
		beforeAll := sumAttachFilesCalls(t)

		_, err := tool.Call(ctx, filesInput(file))

		require.NoError(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "attached"))
		assert.Equal(t, beforeAll+1, sumAttachFilesCalls(t), "exactly one increment per invocation")
	})

	t.Run("path outside allowlist", func(t *testing.T) {
		outside := filepath.Join(filepath.Dir(dir), "metric-secret.txt")
		writeFile(t, outside, "secret")

		beforeTuple := tupleValue("123456", "rejected_all")
		beforeAll := sumAttachFilesCalls(t)

		_, err := tool.Call(ctx, filesInput(outside))

		require.NoError(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "rejected_all"))
		assert.Equal(t, beforeAll+1, sumAttachFilesCalls(t), "exactly one increment per invocation")
	})

	t.Run("empty files array", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "empty")
		beforeAll := sumAttachFilesCalls(t)

		_, err := tool.Call(ctx, filesInput())

		require.NoError(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "empty"))
		assert.Equal(t, beforeAll+1, sumAttachFilesCalls(t), "exactly one increment per invocation")
	})

	t.Run("malformed JSON", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "error")
		beforeAll := sumAttachFilesCalls(t)

		_, err := tool.Call(ctx, "not json at all")

		require.Error(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "error"))
		assert.Equal(t, beforeAll+1, sumAttachFilesCalls(t), "exactly one increment per invocation")
	})

	t.Run("sentinel: context without request ID", func(t *testing.T) {
		file := filepath.Join(dir, "metric-b.png")
		writeFile(t, file, "png")

		beforeTuple := tupleValue("unknown", "error")
		beforeAll := sumAttachFilesCalls(t)

		_, err := tool.Call(context.Background(), filesInput(file))

		require.Error(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("unknown", "error"))
		assert.Equal(t, beforeAll+1, sumAttachFilesCalls(t), "exactly one increment per invocation")
	})
}
