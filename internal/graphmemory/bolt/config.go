package bolt

import (
	"fmt"
	"strings"
	"time"
	"unicode"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// metricCosine is the only supported similarity metric: the vector index
// DDL of every Bolt provider pins it and the normalized score contract
// assumes it.
const metricCosine = "cosine"

// Config is the self-contained transport configuration; the composition
// root maps the loaded configuration section onto it and parses the
// duration strings. Read/write socket timeouts are FalkorDB-only and
// deliberately absent: Bolt bounds come from ConnectTimeout, QueryTimeout
// and caller contexts.
type Config struct {
	// URI is the direct server address; userinfo is forbidden and only the
	// direct Bolt schemes are accepted.
	URI string
	// Database empty resolves to the selected provider's default name; the
	// resolved name is always handed to the session as an option, never
	// interpolated into query text.
	Database string
	// Username and Password: both empty select no authentication, a nonempty
	// username selects basic authentication.
	Username string
	Password string
	// VectorDimension is the width every vector index is built with.
	VectorDimension int
	// Metric must be exactly "cosine".
	Metric string
	// ConnectTimeout bounds connection establishment, both through the
	// driver's own knobs and through a context derived from the caller.
	ConnectTimeout time.Duration
	// QueryTimeout is the per-statement ceiling; a statement is never
	// bounded by more than this and the caller's remaining deadline.
	QueryTimeout time.Duration
}

// resolveDatabase returns the name every session receives: an empty
// configured name resolves to the provider's own default, so no session
// ever rides the server's implicit default routing, and the resolved name
// is always nonempty and free of control characters.
func resolveDatabase(configured string, dialect schemaDialect) (string, error) {
	name := configured
	if name == "" {
		name = dialect.defaultDatabase()
	}
	if name == "" {
		return "", grapherr.NewValidationError(opNew, fmt.Sprintf(
			"the %s provider supplies no default database name and none is configured: set the database name explicitly; no connection was attempted", dialect.name()))
	}
	if strings.ContainsFunc(name, unicode.IsControl) {
		return "", grapherr.NewValidationError(opNew, fmt.Sprintf(
			"the resolved database name %q contains control characters: use a plain database name; no connection was attempted", name))
	}
	return name, nil
}
