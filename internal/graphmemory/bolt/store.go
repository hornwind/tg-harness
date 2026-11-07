package bolt

import (
	"context"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// Store is the persistence adapter of one configured storage target, built
// over the transport root that a provider constructor returns. The
// composition root constructs exactly one Store per target, so the keyed
// guard spans every concurrent caller of the supported writer process.
//
// Every statement of this adapter runs through the root's withSession
// (reads and auto-commit statements) or withWriteUnit (one explicit
// persistence-unit transaction). Those primitives own admission, the
// per-statement bound, session and transaction cleanup and the translation
// of transport failures, so no operation file opens a session, dials a
// connection or sees a vendor error type.
type Store struct {
	root  *Root
	guard *keyedGuard
	// facts is the dialect-selected derived-record policy. It is bound once at
	// construction, so every operation of this store sees the same profile and
	// no call site has to know which provider it runs on.
	facts factProjection
}

// NewStore builds a Store over the given transport root, which must not be
// nil: it is the only way this adapter reaches a database.
func NewStore(root *Root) *Store {
	return &Store{root: root, guard: newKeyedGuard(), facts: root.dialect.factProjection()}
}

// query runs one statement on a fresh session and returns its rows. It is
// the only read dispatch path of this adapter, and it rejects a caller that
// already gave up before readiness, the connection or the statement is
// touched.
func (s *Store) query(ctx context.Context, op, cypher string, params map[string]any) ([]map[string]any, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(op, err)
	}
	var rows []map[string]any
	err := s.root.withSession(ctx, op, func(ctx context.Context, session sessionHandle) error {
		var err error
		rows, err = session.runStatement(ctx, cypher, params)
		return err
	})
	if err != nil {
		return nil, err
	}
	return rows, nil
}

// exec runs one statement on a fresh session and discards the rows it
// returns.
func (s *Store) exec(ctx context.Context, op, cypher string, params map[string]any) error {
	_, err := s.query(ctx, op, cypher, params)
	return err
}
