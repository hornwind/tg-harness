package memory

import (
	"fmt"
	"sync"

	"github.com/hornwind/tg-harness/pkg/logging"

	"go.etcd.io/bbolt"
)

// repoOwners is the process-local live-owner registry keyed by the bbolt
// handle. bbolt's exclusive open lock only excludes other processes; it
// cannot detect two service objects over the same database handle in this
// process, which is exactly the duplicate this registry rejects — two
// services would double-process one journal and race every transition.
var repoOwners = struct {
	mu     sync.Mutex
	living map[*bbolt.DB]struct{}
}{living: make(map[*bbolt.DB]struct{})}

// claimRepositoryOwnership atomically registers the caller as the one live
// memory service for this bbolt repository. The service constructor calls
// it before building anything else; the returned release function is
// called from the service close path. bbolt is opened once per repository
// in this process, so the handle pointer is a complete identity: two
// handles for one file cannot coexist (the exclusive file lock rejects
// the second open), and test databases need no path for identity.
func claimRepositoryOwnership(db *bbolt.DB) (release func(), err error) {
	repoOwners.mu.Lock()
	if _, dup := repoOwners.living[db]; dup {
		repoOwners.mu.Unlock()
		err := fmt.Errorf("memory service construction refused: another live memory service already owns this bbolt repository in this process; close it before constructing a replacement (the bbolt file lock only excludes other processes)")
		logging.GetLogger().
			WithString("component", "graphmemory-lifecycle").
			Warn("duplicate live memory service rejected by the owner registry")
		return nil, err
	}
	repoOwners.living[db] = struct{}{}
	repoOwners.mu.Unlock()
	var once sync.Once
	return func() {
		once.Do(func() {
			repoOwners.mu.Lock()
			delete(repoOwners.living, db)
			repoOwners.mu.Unlock()
		})
	}, nil
}
