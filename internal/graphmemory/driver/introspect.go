package driver

import "maps"

// Snapshot reports what the driver already knows about one graph key. It
// carries no initialization, no network request and no side effects, so
// health reporting can never trigger first-use DDL. Data may be stale: it
// reflects only recorded state, never a live server query.
type Snapshot struct {
	State   ReadinessState
	Err     error // per-attempt failure cause when failed
	Indexes map[string]IndexState
}

// Readiness takes the GRAPH KEY as resolved by View (default_db for unset
// and underscore groups, the empty string preserved verbatim) - not the
// user-facing group ID. Callers holding a group ID resolve it through View
// first; passing the raw underscore reports uninitialized forever because
// the real key is default_db. The key's map copy in the snapshot is owned
// by the caller; mutating it never touches driver state. Readiness keeps
// reporting after Close: it dispatches nothing and remains useful for
// diagnostics, while every dispatching operation is rejected.
func (r *Root) Readiness(key string) Snapshot {
	r.mu.Lock()
	defer r.mu.Unlock()
	rec, ok := r.readiness[key]
	if !ok || rec == nil {
		return Snapshot{State: StateUninitialized}
	}
	indexes := make(map[string]IndexState, len(rec.indexes))
	maps.Copy(indexes, rec.indexes)
	return Snapshot{State: rec.state, Err: rec.err, Indexes: indexes}
}
