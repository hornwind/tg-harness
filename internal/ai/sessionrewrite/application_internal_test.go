package sessionrewrite

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

func TestReminderReservations_MinimalLayoutUsesWorkingSequenceOne(t *testing.T) {
	root := t.TempDir()
	inherited, working, err := reminderReservations(root, "orch_1_2", sessioncompact.NewMinimalLayout(3))
	require.NoError(t, err)
	assert.Zero(t, inherited)
	workingPath, pathErr := sessioncompact.EstimateRegionArchivePath(root, "orch_1_2", 1)
	require.NoError(t, pathErr)
	assert.Equal(t, sessioncompact.ArchiveReminderBytes(workingPath), working)
	assert.Equal(t, int64(len(sessioncompact.ArchiveReminder(workingPath))), working)
}

func TestReminderReservations_InheritedLayoutAdvancesWorkingSequence(t *testing.T) {
	root := t.TempDir()
	layout := sessioncompact.NewForkLayout(sessioncompact.ForkCounts{
		ProtectedStatic:      1,
		EligiblePriorSummary: 1,
		EligibleInherited:    2,
		ProtectedTask:        1,
	})
	inherited, working, err := reminderReservations(root, "fork identity", layout)
	require.NoError(t, err)
	firstPath, firstErr := sessioncompact.EstimateRegionArchivePath(root, "fork identity", 1)
	require.NoError(t, firstErr)
	secondPath, secondErr := sessioncompact.EstimateRegionArchivePath(root, "fork identity", 2)
	require.NoError(t, secondErr)
	assert.Equal(t, sessioncompact.ArchiveReminderBytes(firstPath), inherited)
	assert.Equal(t, sessioncompact.ArchiveReminderBytes(secondPath), working)
	assert.Contains(t, secondPath, "_002.md")
	assert.NotEqual(t, firstPath, secondPath)
}

func TestReminderReservations_EmptyInheritedSegmentsKeepWorkingSequenceOne(t *testing.T) {
	root := t.TempDir()
	layout := sessioncompact.NewForkLayout(sessioncompact.ForkCounts{
		ProtectedStatic: 2,
		ProtectedTask:   1,
	})
	inherited, working, err := reminderReservations(root, "fork_empty", layout)
	require.NoError(t, err)
	assert.Zero(t, inherited)
	firstPath, pathErr := sessioncompact.EstimateRegionArchivePath(root, "fork_empty", 1)
	require.NoError(t, pathErr)
	assert.Equal(t, sessioncompact.ArchiveReminderBytes(firstPath), working)
	assert.Contains(t, firstPath, "_001.md")
}

func TestReminderReservations_AccountsForCollisionSuffix(t *testing.T) {
	root := t.TempDir()
	require.NoError(t, os.Mkdir(filepath.Join(root, "leaf_9_1"), 0o700))
	_, working, err := reminderReservations(root, "leaf_9_1", sessioncompact.NewMinimalLayout(1))
	require.NoError(t, err)
	expectedPath := filepath.Join(root, "leaf_9_1_2", "leaf_9_1_001.md")
	assert.Equal(t, sessioncompact.ArchiveReminderBytes(expectedPath), working)
}
