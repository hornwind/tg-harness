package memory

import (
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"go.etcd.io/bbolt"
)

// openOwnerDB opens one temp bbolt database and closes it on cleanup.
func openOwnerDB(t *testing.T) *bbolt.DB {
	t.Helper()
	db, err := bbolt.Open(filepath.Join(t.TempDir(), "owner.db"), 0600, &bbolt.Options{Timeout: 5 * time.Second})
	require.NoError(t, err)
	t.Cleanup(func() { _ = db.Close() })
	return db
}

// TestOwnerRegistryRejectsDuplicateLiveService proves a second claim on
// the same database handle fails with the self-contained rejection error
// naming the remedy.
func TestOwnerRegistryRejectsDuplicateLiveService(t *testing.T) {
	db := openOwnerDB(t)
	release, err := claimRepositoryOwnership(db)
	require.NoError(t, err)
	t.Cleanup(release)

	_, err = claimRepositoryOwnership(db)
	require.Error(t, err, "a second live service over one repository must be rejected")
	assert.Contains(t, err.Error(), "another live memory service already owns this bbolt repository")
	assert.Contains(t, err.Error(), "close it before constructing a replacement")
	assert.Contains(t, err.Error(), "the bbolt file lock only excludes other processes")
}

// TestOwnerRegistryReleaseAllowsReclaim proves the release frees the
// repository for a new claim and that releasing twice is safe.
func TestOwnerRegistryReleaseAllowsReclaim(t *testing.T) {
	db := openOwnerDB(t)
	release, err := claimRepositoryOwnership(db)
	require.NoError(t, err)
	release()
	release() // idempotent: double release must be safe

	again, err := claimRepositoryOwnership(db)
	require.NoError(t, err, "a released repository must be reclaimable")
	again()
}

// TestOwnerRegistryIndependentRepositories claims two distinct database
// handles concurrently and proves both live together while each keeps
// rejecting its own duplicate.
func TestOwnerRegistryIndependentRepositories(t *testing.T) {
	db1 := openOwnerDB(t)
	db2 := openOwnerDB(t)

	releases := make([]func(), 2)
	var wg sync.WaitGroup
	for i, db := range []*bbolt.DB{db1, db2} {
		wg.Add(1)
		go func() {
			defer wg.Done()
			release, err := claimRepositoryOwnership(db)
			assert.NoError(t, err, "claims on distinct repositories must coexist")
			releases[i] = release
		}()
	}
	wg.Wait()
	for _, release := range releases {
		if release != nil {
			defer release()
		}
	}

	releases[0]() // release db1 only
	reclaim, err := claimRepositoryOwnership(db1)
	require.NoError(t, err, "releasing one repository must free it independently of the other")
	t.Cleanup(reclaim)
	_, err = claimRepositoryOwnership(db2)
	require.Error(t, err, "the still-held repository must keep rejecting duplicates")
}
