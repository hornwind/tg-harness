package sessioncompact

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

func TestSessionArchiveWriter_PublishesPrivateSessionDirectoryAndFiles(t *testing.T) {
	root := filepath.Join(t.TempDir(), "archive-root")
	identity := "orch/mki../.."
	safeIdentity := sanitizeIdentity(identity)
	writer, err := newSessionArchiveWriter(root, identity)
	require.NoError(t, err)
	require.Equal(t, safeIdentity, writer.identity)
	sessionDir := filepath.Join(root, safeIdentity)
	require.NoDirExists(t, sessionDir)

	region := []llms.MessageContent{sys("SYSTEM"), human("USER")}
	archiveRef, err := writer.WriteRegion(t.Context(), RegionWorking, region)
	require.NoError(t, err)
	assert.True(t, filepath.IsAbs(archiveRef.Path))
	assert.Equal(t, sessionDir, filepath.Dir(archiveRef.Path))
	assert.Equal(t, fmt.Sprintf("%s_001.md", safeIdentity), filepath.Base(archiveRef.Path))

	archiveData, err := os.ReadFile(archiveRef.Path)
	require.NoError(t, err)
	assert.Equal(t, renderTranscript(region), string(archiveData))
	archiveInfo, err := os.Stat(archiveRef.Path)
	require.NoError(t, err)
	assert.Equal(t, os.FileMode(0o600), archiveInfo.Mode().Perm())
	dirInfo, err := os.Stat(sessionDir)
	require.NoError(t, err)
	assert.True(t, dirInfo.IsDir())
	assert.Equal(t, os.FileMode(0o700), dirInfo.Mode().Perm())
	rootInfo, err := os.Stat(root)
	require.NoError(t, err)
	assert.True(t, rootInfo.IsDir())
	assert.Equal(t, os.FileMode(0o755), rootInfo.Mode().Perm())

	resultBytes := []byte("{\"result\":\"exact bytes\"}\x00\xff")
	resultRef, err := writer.WriteResult(t.Context(), resultBytes)
	require.NoError(t, err)
	assert.True(t, filepath.IsAbs(resultRef.Path))
	assert.Equal(t, sessionDir, filepath.Dir(resultRef.Path))
	assert.Equal(t, fmt.Sprintf("%s_result_001.txt", safeIdentity), filepath.Base(resultRef.Path))
	assert.Equal(t, resultRef.Path, filepath.Join(sessionDir, fmt.Sprintf("%s_result_001.txt", safeIdentity)))
	publishedResult, err := os.ReadFile(resultRef.Path)
	require.NoError(t, err)
	assert.Equal(t, resultBytes, publishedResult)
	resultInfo, err := os.Stat(resultRef.Path)
	require.NoError(t, err)
	assert.Equal(t, os.FileMode(0o600), resultInfo.Mode().Perm())

	// A distinct session writer uses its own private directory and cannot
	// reuse the first session's directory.
	otherWriter, err := newSessionArchiveWriter(root, "other/session")
	require.NoError(t, err)
	otherRef, err := otherWriter.WriteRegion(t.Context(), RegionWorking, []llms.MessageContent{human("OTHER")})
	require.NoError(t, err)
	assert.NotEqual(t, sessionDir, filepath.Dir(otherRef.Path))
	assert.Equal(t, filepath.Join(root, "other_session"), filepath.Dir(otherRef.Path))
	firstContent, err := os.ReadFile(resultRef.Path)
	require.NoError(t, err)
	assert.Equal(t, resultBytes, firstContent, "another session must not alter published files")
}

func TestSessionArchiveWriter_EstimateDoesNotCreateDirectory(t *testing.T) {
	root := filepath.Join(t.TempDir(), "not-created-yet")
	writer, err := newSessionArchiveWriter(root, "idle/session")
	require.NoError(t, err)
	estimate, err := writer.EstimateResultPath(t.Context(), 0)
	require.NoError(t, err)
	assert.True(t, filepath.IsAbs(estimate))
	assert.Equal(t, filepath.Join(root, "idle_session", "idle_session_result_001.txt"), estimate)
	assert.NoDirExists(t, root)
	assert.NoDirExists(t, filepath.Join(root, "idle_session"))
	_, err = writer.EstimateResultPath(t.Context(), -1)
	require.Error(t, err)
}

func TestEstimateRegionArchivePath_FollowsCollisionAndSequencePolicy(t *testing.T) {
	root := t.TempDir()
	require.NoError(t, os.Mkdir(filepath.Join(root, "session_ident"), 0o700))
	estimate, err := EstimateRegionArchivePath(root, "session/ident", 2)
	require.NoError(t, err)
	assert.Equal(t, filepath.Join(root, "session_ident_2", "session_ident_002.md"), estimate)
	assert.NoDirExists(t, filepath.Join(root, "session_ident_2"), "estimating must not create the directory")

	_, err = EstimateRegionArchivePath(root, "session/ident", 0)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "positive")
}

func TestSessionArchiveWriter_CollisionRetriesFreshSuffixAndPreservesExisting(t *testing.T) {
	root := t.TempDir()
	identity := "same/id"
	safeIdentity := sanitizeIdentity(identity)
	existingFirst := filepath.Join(root, safeIdentity)
	existingSecond := filepath.Join(root, fmt.Sprintf("%s_2", safeIdentity))
	require.NoError(t, os.Mkdir(existingFirst, 0o700))
	require.NoError(t, os.Mkdir(existingSecond, 0o700))
	firstSentinel := filepath.Join(existingFirst, fmt.Sprintf("%s_001.md", safeIdentity))
	secondSentinel := filepath.Join(existingSecond, "keep.txt")
	require.NoError(t, os.WriteFile(firstSentinel, []byte("existing-first"), 0o600))
	require.NoError(t, os.WriteFile(secondSentinel, []byte("existing-second"), 0o600))

	writer, err := newSessionArchiveWriter(root, identity)
	require.NoError(t, err)
	region := []llms.MessageContent{human("COLLISION-REGION")}
	ref, err := writer.WriteRegion(t.Context(), RegionWorking, region)
	require.NoError(t, err)
	expectedDir := filepath.Join(root, fmt.Sprintf("%s_3", safeIdentity))
	assert.Equal(t, expectedDir, filepath.Dir(ref.Path))
	assert.Equal(t, fmt.Sprintf("%s_001.md", safeIdentity), filepath.Base(ref.Path))

	secondRef, err := writer.WriteResult(t.Context(), []byte("COLLISION-RESULT"))
	require.NoError(t, err)
	assert.Equal(t, expectedDir, filepath.Dir(secondRef.Path), "transcripts and results share the claimed session directory")

	firstContent, err := os.ReadFile(firstSentinel)
	require.NoError(t, err)
	assert.Equal(t, "existing-first", string(firstContent))
	secondContent, err := os.ReadFile(secondSentinel)
	require.NoError(t, err)
	assert.Equal(t, "existing-second", string(secondContent))
	regionData, err := os.ReadFile(ref.Path)
	require.NoError(t, err)
	assert.Equal(t, renderTranscript(region), string(regionData))
}

func TestSessionArchiveWriter_RejectsExistingFinalPathAndCleansTemp(t *testing.T) {
	root := t.TempDir()
	writer, err := newSessionArchiveWriter(root, "existingfinal")
	require.NoError(t, err)
	first, err := writer.WriteRegion(t.Context(), RegionWorking, []llms.MessageContent{human("FIRST")})
	require.NoError(t, err)
	sessionDir := filepath.Dir(first.Path)
	existingFinal := filepath.Join(sessionDir, "existingfinal_002.md")
	require.NoError(t, os.WriteFile(existingFinal, []byte("KEEP-ORIGINAL"), 0o600))

	_, err = writer.WriteRegion(t.Context(), RegionWorking, []llms.MessageContent{human("SECOND")})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "already exists")
	kept, err := os.ReadFile(existingFinal)
	require.NoError(t, err)
	assert.Equal(t, "KEEP-ORIGINAL", string(kept))
	assertNoTemporaryArchiveFiles(t, sessionDir)

	third, err := writer.WriteRegion(t.Context(), RegionWorking, []llms.MessageContent{human("THIRD")})
	require.NoError(t, err)
	assert.Equal(t, "existingfinal_003.md", filepath.Base(third.Path), "failed publication consumes its sequence")
	thirdData, err := os.ReadFile(third.Path)
	require.NoError(t, err)
	assert.Contains(t, string(thirdData), "THIRD")
}

func TestSessionArchiveWriter_RenameFailureCleansTempAndConsumesSequence(t *testing.T) {
	root := t.TempDir()
	writer, err := newSessionArchiveWriter(root, "renamefail")
	require.NoError(t, err)
	renameCalls := 0
	writer.renameFile = func(oldPath, newPath string) error {
		renameCalls++
		if renameCalls == 1 {
			return errors.New("injected rename failure")
		}
		return os.Rename(oldPath, newPath)
	}
	_, err = writer.WriteResult(t.Context(), []byte("FIRST-RESULT"))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "injected rename failure")
	sessionDir := filepath.Join(root, "renamefail")
	assertNoTemporaryArchiveFiles(t, sessionDir)
	_, statErr := os.Stat(filepath.Join(sessionDir, "renamefail_result_001.txt"))
	assert.True(t, errors.Is(statErr, os.ErrNotExist), "failed publication must not create its final path")

	ref, err := writer.WriteResult(t.Context(), []byte("SECOND-RESULT"))
	require.NoError(t, err)
	assert.Equal(t, "renamefail_result_002.txt", filepath.Base(ref.Path))
	data, err := os.ReadFile(ref.Path)
	require.NoError(t, err)
	assert.Equal(t, []byte("SECOND-RESULT"), data)
	assertNoTemporaryArchiveFiles(t, sessionDir)
}

func TestSessionArchiveWriter_SimultaneousIdenticalIdentities(t *testing.T) {
	root := t.TempDir()
	safeIdentity := sanitizeIdentity("shared/id")
	preexistingDir := filepath.Join(root, safeIdentity)
	require.NoError(t, os.Mkdir(preexistingDir, 0o700))
	sentinel := filepath.Join(preexistingDir, "sentinel.txt")
	require.NoError(t, os.WriteFile(sentinel, []byte("DO-NOT-TOUCH"), 0o600))

	const writers = 8
	start := make(chan struct{})
	refs := make([][]ArchiveReference, writers)
	errs := make([]error, writers)
	var wg sync.WaitGroup
	for i := range writers {
		wg.Add(1)
		go func(index int) {
			defer wg.Done()
			writer, err := newSessionArchiveWriter(root, "shared/id")
			if err != nil {
				errs[index] = err
				return
			}
			<-start
			regionMarker := fmt.Sprintf("SIMULTANEOUS-REGION-%d", index)
			resultMarker := fmt.Sprintf("SIMULTANEOUS-RESULT-%d", index)
			archiveRef, err := writer.WriteRegion(t.Context(), RegionWorking, []llms.MessageContent{human(regionMarker)})
			if err != nil {
				errs[index] = err
				return
			}
			resultRef, err := writer.WriteResult(t.Context(), []byte(resultMarker))
			if err != nil {
				errs[index] = err
				return
			}
			refs[index] = []ArchiveReference{archiveRef, resultRef}
		}(i)
	}
	close(start)
	wg.Wait()

	dirs := make(map[string]int, writers)
	for i := range writers {
		require.NoError(t, errs[i])
		require.Len(t, refs[i], 2)
		archiveRef := refs[i][0]
		resultRef := refs[i][1]
		assert.True(t, filepath.IsAbs(archiveRef.Path))
		assert.True(t, filepath.IsAbs(resultRef.Path))
		assert.Equal(t, filepath.Dir(archiveRef.Path), filepath.Dir(resultRef.Path))
		assert.Equal(t, root, filepath.Dir(filepath.Dir(archiveRef.Path)))
		dirs[filepath.Dir(archiveRef.Path)]++
		archiveData, err := os.ReadFile(archiveRef.Path)
		require.NoError(t, err)
		assert.Contains(t, string(archiveData), fmt.Sprintf("SIMULTANEOUS-REGION-%d", i))
		resultData, err := os.ReadFile(resultRef.Path)
		require.NoError(t, err)
		assert.Equal(t, []byte(fmt.Sprintf("SIMULTANEOUS-RESULT-%d", i)), resultData)
		info, err := os.Stat(resultRef.Path)
		require.NoError(t, err)
		assert.Equal(t, os.FileMode(0o600), info.Mode().Perm())
		assertNoTemporaryArchiveFiles(t, filepath.Dir(archiveRef.Path))
	}
	assert.Len(t, dirs, writers, "simultaneous runs with identical identities must claim distinct directories")
	for dir := range dirs {
		assert.NotEqual(t, preexistingDir, dir)
		assert.Equal(t, 1, dirs[dir])
	}
	sentinelData, err := os.ReadFile(sentinel)
	require.NoError(t, err)
	assert.Equal(t, "DO-NOT-TOUCH", string(sentinelData))
}

func assertNoTemporaryArchiveFiles(t *testing.T, dir string) {
	t.Helper()
	entries, err := os.ReadDir(dir)
	require.NoError(t, err)
	for _, entry := range entries {
		assert.False(t, strings.HasSuffix(entry.Name(), ".tmp"), "temporary file %q was not cleaned", entry.Name())
		assert.False(t, strings.HasPrefix(entry.Name(), "."), "hidden temporary file %q was not cleaned", entry.Name())
	}
}

func TestSummaryRewriter_NoArchiveDirectoryWithoutWrites(t *testing.T) {
	root := filepath.Join(t.TempDir(), "archives")
	summaryCalls := 0
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation {
			summaryCalls++
			return nil
		}},
		ArchiveDir: root,
		Identity:   "idle/session",
	})
	require.NoError(t, err)
	assert.NoDirExists(t, root, "construction must not create archive storage")

	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 10000, TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	state := fixedDensityState(0.45)
	history := []llms.MessageContent{sys("S"), human("TASK")}
	layout := NewMinimalLayout(2)
	input, plan, planner := offloadTestInput(t, limits, state, RequestShape{}, history, layout, len(history))
	require.True(t, planner.limits.Fits(plan.Before.Forecast.SafeTokens))
	require.Empty(t, plan.Regions)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	assert.Nil(t, result.History)
	assert.Zero(t, summaryCalls)
	assert.NoDirExists(t, root, "fitting session without writes must not create archive storage")
}

func TestSessionArchiveWriter_PublicationFailureSeams(t *testing.T) {
	type seamCase struct {
		name       string
		preclaimed bool
		arm        func(t *testing.T, writer *sessionArchiveWriter) (func(t *testing.T, err error), func())
	}
	cases := []seamCase{
		{
			name: "mkdirAll failure",
			arm: func(t *testing.T, writer *sessionArchiveWriter) (func(t *testing.T, err error), func()) {
				original := writer.mkdirAll
				cause := errors.New("injected mkdirAll failure")
				writer.mkdirAll = func(string, os.FileMode) error { return cause }
				return func(t *testing.T, err error) {
					require.ErrorIs(t, err, cause)
					assert.Contains(t, err.Error(), "archive root directory")
				}, func() { writer.mkdirAll = original }
			},
		},
		{
			name: "non-ErrExist mkdir failure",
			arm: func(t *testing.T, writer *sessionArchiveWriter) (func(t *testing.T, err error), func()) {
				original := writer.mkdir
				cause := errors.New("injected mkdir failure")
				writer.mkdir = func(string, os.FileMode) error { return cause }
				return func(t *testing.T, err error) {
					require.ErrorIs(t, err, cause)
					assert.Contains(t, err.Error(), "session archive directory")
				}, func() { writer.mkdir = original }
			},
		},
		{
			name: "directory attempt exhaustion",
			arm: func(t *testing.T, writer *sessionArchiveWriter) (func(t *testing.T, err error), func()) {
				original := writer.mkdir
				attempts := 0
				writer.mkdir = func(string, os.FileMode) error {
					attempts++
					return os.ErrExist
				}
				return func(t *testing.T, err error) {
					require.Error(t, err)
					assert.Equal(t, maxSessionArchiveDirAttempts, attempts)
					assert.Contains(t, err.Error(), "could not allocate a private archive directory")
				}, func() { writer.mkdir = original }
			},
		},
		{
			name:       "createTemp failure",
			preclaimed: true,
			arm: func(t *testing.T, writer *sessionArchiveWriter) (func(t *testing.T, err error), func()) {
				original := writer.createTemp
				cause := errors.New("injected createTemp failure")
				writer.createTemp = func(string, string) (*os.File, error) { return nil, cause }
				return func(t *testing.T, err error) {
					require.ErrorIs(t, err, cause)
					assert.Contains(t, err.Error(), "temporary archive file")
				}, func() { writer.createTemp = original }
			},
		},
		{
			name:       "chmod failure",
			preclaimed: true,
			arm: func(t *testing.T, writer *sessionArchiveWriter) (func(t *testing.T, err error), func()) {
				original := writer.chmodFile
				cause := errors.New("injected chmod failure")
				writer.chmodFile = func(*os.File, os.FileMode) error { return cause }
				return func(t *testing.T, err error) {
					require.ErrorIs(t, err, cause)
					assert.Contains(t, err.Error(), "permissions")
				}, func() { writer.chmodFile = original }
			},
		},
		{
			name:       "write failure",
			preclaimed: true,
			arm: func(t *testing.T, writer *sessionArchiveWriter) (func(t *testing.T, err error), func()) {
				original := writer.writeTemp
				cause := errors.New("injected write failure")
				writer.writeTemp = func(*os.File, []byte) (int, error) { return 0, cause }
				return func(t *testing.T, err error) {
					require.ErrorIs(t, err, cause)
					assert.Contains(t, err.Error(), "write temporary archive file")
				}, func() { writer.writeTemp = original }
			},
		},
		{
			name:       "short write",
			preclaimed: true,
			arm: func(t *testing.T, writer *sessionArchiveWriter) (func(t *testing.T, err error), func()) {
				original := writer.writeTemp
				writer.writeTemp = func(_ *os.File, data []byte) (int, error) {
					return len(data) - 1, nil
				}
				return func(t *testing.T, err error) {
					require.ErrorIs(t, err, io.ErrShortWrite)
					assert.Contains(t, err.Error(), "write temporary archive file")
				}, func() { writer.writeTemp = original }
			},
		},
		{
			name:       "close failure",
			preclaimed: true,
			arm: func(t *testing.T, writer *sessionArchiveWriter) (func(t *testing.T, err error), func()) {
				original := writer.closeTemp
				cause := errors.New("injected close failure")
				writer.closeTemp = func(file *os.File) error {
					if err := file.Close(); err != nil {
						return err
					}
					return cause
				}
				return func(t *testing.T, err error) {
					require.ErrorIs(t, err, cause)
					assert.Contains(t, err.Error(), "close temporary archive file")
				}, func() { writer.closeTemp = original }
			},
		},
		{
			name:       "lstat error other than NotExist",
			preclaimed: true,
			arm: func(t *testing.T, writer *sessionArchiveWriter) (func(t *testing.T, err error), func()) {
				original := writer.lstat
				cause := errors.New("injected lstat failure")
				writer.lstat = func(string) (os.FileInfo, error) { return nil, cause }
				return func(t *testing.T, err error) {
					require.ErrorIs(t, err, cause)
					assert.Contains(t, err.Error(), "inspect archive final path")
				}, func() { writer.lstat = original }
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			root := t.TempDir()
			writer, err := newSessionArchiveWriter(root, "seams/id")
			require.NoError(t, err)
			sessionDir := filepath.Join(root, "seams_id")
			failedSequence := 1
			var firstPath string
			if tc.preclaimed {
				firstRef, err := writer.WriteResult(t.Context(), []byte("first"))
				require.NoError(t, err)
				firstPath = firstRef.Path
				require.Equal(t, sessionDir, filepath.Dir(firstPath))
				failedSequence = 2
			}
			sentinelPath := filepath.Join(root, "keep-existing.txt")
			if tc.preclaimed {
				sentinelPath = filepath.Join(sessionDir, "keep-existing.txt")
			}
			require.NoError(t, os.WriteFile(sentinelPath, []byte("KEEP-EXISTING"), 0o600))

			check, restore := tc.arm(t, writer)
			_, err = writer.WriteResult(t.Context(), []byte("failing"))
			require.Error(t, err)
			check(t, err)
			assert.NoFileExists(t, filepath.Join(sessionDir, fmt.Sprintf("seams_id_result_%03d.txt", failedSequence)))
			assertNoTemporaryFilesUnder(t, root)
			sentinelData, err := os.ReadFile(sentinelPath)
			require.NoError(t, err)
			assert.Equal(t, "KEEP-EXISTING", string(sentinelData))
			if tc.preclaimed {
				firstData, err := os.ReadFile(firstPath)
				require.NoError(t, err)
				assert.Equal(t, []byte("first"), firstData, "existing published file must not be overwritten")
			}

			restore()
			retry, err := writer.WriteResult(t.Context(), []byte("after-failure"))
			require.NoError(t, err)
			assert.Equal(
				t,
				filepath.Join(sessionDir, fmt.Sprintf("seams_id_result_%03d.txt", failedSequence+1)),
				retry.Path,
				"failed publication must consume its sequence number",
			)
			retryData, err := os.ReadFile(retry.Path)
			require.NoError(t, err)
			assert.Equal(t, []byte("after-failure"), retryData)
			assertNoTemporaryFilesUnder(t, root)
		})
	}
}

func TestSessionArchiveWriter_JoinsTempCleanupFailure(t *testing.T) {
	root := t.TempDir()
	writer, err := newSessionArchiveWriter(root, "cleanup/id")
	require.NoError(t, err)
	first, err := writer.WriteResult(t.Context(), []byte("first"))
	require.NoError(t, err)
	sessionDir := filepath.Dir(first.Path)

	writeCause := errors.New("injected write failure")
	removeCause := errors.New("injected temp removal failure")
	writer.writeTemp = func(*os.File, []byte) (int, error) { return 0, writeCause }
	writer.removeFile = func(string) error { return removeCause }
	_, err = writer.WriteResult(t.Context(), []byte("failing"))
	require.Error(t, err)
	assert.ErrorIs(t, err, writeCause)
	assert.ErrorIs(t, err, removeCause)
	assert.Contains(t, err.Error(), "remove temporary archive file")
	entries, err := os.ReadDir(sessionDir)
	require.NoError(t, err)
	assert.NotEmpty(t, entries, "injected removal failure leaves the temporary file for external cleanup")
}

func TestNewSummaryRewriter_WarnsOnSplitPublicationWriters(t *testing.T) {
	root := filepath.Join(t.TempDir(), "split-archive")
	logger, logs := observedLogger()
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return nil }},
		ArchiveWriter: &rwTestArchiveWriter{},
		ArchiveDir:    root,
		Identity:      "split/id",
		Logger:        logger,
	})
	require.NoError(t, err)
	require.NotNil(t, rewriter)
	warnings := logs.FilterMessage("session archives and tool results publish into separate directories; supply an ArchiveWriter implementing ResultWriter or a paired ResultWriter for single-directory publication").All()
	require.Len(t, warnings, 1)
	fields := warnings[0].ContextMap()
	assert.Equal(t, root, fields["archive_root"])
	assert.Equal(t, "split_id", fields["session_identity"])
	assert.NoDirExists(t, root)
}

func assertNoTemporaryFilesUnder(t *testing.T, root string) {
	t.Helper()
	err := filepath.WalkDir(root, func(path string, entry os.DirEntry, err error) error {
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				return nil
			}
			return err
		}
		if entry.IsDir() {
			return nil
		}
		name := entry.Name()
		assert.False(t, strings.HasSuffix(name, ".tmp"), "temporary file %q was not cleaned", path)
		assert.False(t, strings.HasPrefix(name, "."), "hidden temporary file %q was not cleaned", path)
		return nil
	})
	require.NoError(t, err)
}
