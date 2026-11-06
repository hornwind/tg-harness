package bolt

import (
	"fmt"
	"net/url"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// Direct URI schemes the adapter accepts. TLS trust is decided by the
// scheme alone: "+s" means normal certificate verification and "+ssc" is
// the explicit self-signed choice the driver implements for that scheme.
// The adapter never sets a verification-disabling option itself and never
// rewrites a scheme.
const (
	schemeBolt             = "bolt"
	schemeBoltVerified     = "bolt+s"
	schemeBoltSelfSigned   = "bolt+ssc"
	routingUnsupportedHint = "cluster routing is deliberately unsupported"
)

// directSchemes is the allowlist, exact after url.Parse lowercasing.
var directSchemes = []string{schemeBolt, schemeBoltVerified, schemeBoltSelfSigned}

// uriParts is the validated, redaction-safe form of a configured URI: the
// scheme and authority only. The userinfo and the query string are absent
// by construction, so nothing built from it can leak a credential or a
// sensitive parameter.
type uriParts struct {
	scheme string
	host   string
}

// validateURI re-validates the configured URI at the boundary that actually
// dials; the static configuration check upstream is defense in depth, not a
// substitute. Order matters for redaction: a URI that fails parsing or
// carries userinfo is never echoed.
func validateURI(raw string) (uriParts, error) {
	if strings.TrimSpace(raw) == "" {
		return uriParts{}, grapherr.NewValidationError(opNew,
			"bolt.uri is empty: set a direct address such as bolt://localhost:7687; no connection was attempted")
	}
	parsed, err := url.Parse(raw)
	if err != nil {
		return uriParts{}, grapherr.NewValidationErrorWithCause(opNew,
			"bolt.uri is not a parseable URI: use a direct address such as bolt://host:port. The URI is not repeated here because it may carry credentials", err)
	}
	if parsed.User != nil {
		return uriParts{}, grapherr.NewValidationError(opNew,
			"bolt.uri carries embedded credentials: remove the user:pass@ part and set bolt.username and bolt.password instead. The URI is not repeated here because it may carry credentials")
	}
	switch {
	case slices.Contains(directSchemes, parsed.Scheme):
	case strings.HasPrefix(parsed.Scheme, routingSchemePrefix):
		return uriParts{}, grapherr.NewValidationError(opNew, fmt.Sprintf(
			"bolt.uri uses the routing scheme %q: only direct bolt://, bolt+s:// and bolt+ssc:// addresses are supported and %s; point the URI at a single server",
			parsed.Scheme, routingUnsupportedHint))
	default:
		return uriParts{}, grapherr.NewValidationError(opNew, fmt.Sprintf(
			"bolt.uri uses the unsupported scheme %q: only direct bolt://, bolt+s:// and bolt+ssc:// addresses are supported", parsed.Scheme))
	}
	if parsed.Host == "" {
		return uriParts{}, grapherr.NewValidationError(opNew, fmt.Sprintf(
			"bolt.uri has no host in its %s:// address: add the server host, for example bolt://localhost:7687", parsed.Scheme))
	}
	return uriParts{scheme: parsed.Scheme, host: parsed.Host}, nil
}

// sanitizeTarget renders the only form of the target that may appear in an
// error detail or a log field: scheme and authority plus the resolved
// database name. Userinfo is absent by construction and the query string is
// dropped, so sensitive parameters cannot reach a log line.
func sanitizeTarget(raw, database string) string {
	parsed, err := url.Parse(raw)
	if err != nil || parsed.Host == "" {
		return fmt.Sprintf("unparseable bolt target, database %q", database)
	}
	return fmt.Sprintf("%s://%s, database %q", parsed.Scheme, parsed.Host, database)
}
