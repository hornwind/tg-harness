// Package usercontext contains the provider-neutral parts of bounded participant reads.
package usercontext

import (
	"fmt"
	"strings"
	"time"
)

// NamePattern matches Telegram username spellings without depending on a
// database's trim or Unicode case-folding implementation. Telegram usernames
// use ASCII letters, digits and underscores; surrounding whitespace follows
// Go's Unicode whitespace set.
func NamePattern(username string) (string, bool) {
	username = strings.ToLower(strings.TrimPrefix(strings.TrimSpace(username), "@"))
	if username == "" {
		return "", false
	}
	// Literal alternatives work in both ECMAScript regexes (Memgraph) and
	// the other providers' engines. Unicode escape syntax differs between them.
	const space = "(?:\t|\n|\v|\f|\r| |\u0085|\u00a0|\u1680|\u2000|\u2001|\u2002|\u2003|\u2004|\u2005|\u2006|\u2007|\u2008|\u2009|\u200a|\u2028|\u2029|\u202f|\u205f|\u3000)*"
	var pattern strings.Builder
	pattern.WriteString("^")
	pattern.WriteString(space)
	pattern.WriteString("@?")
	for _, ch := range username {
		switch {
		case ch >= 'a' && ch <= 'z':
			pattern.WriteByte('[')
			pattern.WriteRune(ch)
			pattern.WriteRune(ch - 'a' + 'A')
			pattern.WriteByte(']')
		case ch >= '0' && ch <= '9', ch == '_':
			pattern.WriteRune(ch)
		default:
			return "", false
		}
	}
	pattern.WriteString(space)
	pattern.WriteString("$")
	return pattern.String(), true
}

// TimeKey expands the UTC Python-ISO strings written by graph persistence to
// fixed microsecond precision. Comparing the original mixed-precision strings
// would misorder whole-second and fractional values in the same second.
func TimeKey(property string) string {
	return fmt.Sprintf("substring(%s, 0, 19) + CASE WHEN substring(%s, 19, 1) = '.' THEN substring(%s, 20, 6) ELSE '000000' END", property, property, property)
}

// EvaluationKey uses the same fixed precision as TimeKey.
func EvaluationKey(at time.Time) string {
	text := at.UTC().Format("2006-01-02T15:04:05.000000")
	return fmt.Sprintf("%s%s", text[:19], text[20:])
}

const IdentityQuery = `MATCH (n:Entity {group_id: $group_id})
WHERE n.name =~ $name_pattern
RETURN DISTINCT n.uuid AS uuid
LIMIT 2`

// FalkorDB's pinned version provides a regex function instead of =~.
const FalkorIdentityQuery = `MATCH (n:Entity {group_id: $group_id})
WHERE size(string.matchRegEx(n.name, $name_pattern)) > 0
RETURN DISTINCT n.uuid AS uuid
LIMIT 2`

// TimePattern admits the canonical UTC representation written by persistence.
const TimePattern = `^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}([.][0-9]{6})?[+]00:00$`

// FactsHead applies scope, either endpoint and the half-open valid-time
// interval before any ordering or candidate cap.
func FactsHead() string {
	return factsHead(func(property string) string { return fmt.Sprintf("%s =~ $time_pattern", property) })
}

func FalkorFactsHead() string {
	return factsHead(func(property string) string {
		return fmt.Sprintf("size(string.matchRegEx(%s, $time_pattern)) > 0", property)
	})
}

func factsHead(matches func(string) string) string {
	return fmt.Sprintf(`MATCH (n:Entity {group_id: $group_id})-[e:RELATES_TO {group_id: $group_id}]->(m:Entity {group_id: $group_id})
WHERE (n.uuid = $node_uuid OR m.uuid = $node_uuid)
AND (e.valid_at IS NULL OR (%s AND (%s) <= $evaluated_at))
AND (e.invalid_at IS NULL OR (%s AND (%s) > $evaluated_at))
AND (e.created_at IS NULL OR %s)`, matches("e.valid_at"), TimeKey("e.valid_at"), matches("e.invalid_at"), TimeKey("e.invalid_at"), matches("e.created_at"))
}

func RecencyOrder() string {
	return fmt.Sprintf(`ORDER BY CASE WHEN e.created_at IS NULL THEN 1 ELSE 0 END ASC,
(%s) DESC, e.uuid ASC
LIMIT $candidate_limit`, TimeKey("e.created_at"))
}

func SemanticOrder() string {
	return fmt.Sprintf(`ORDER BY score DESC, CASE WHEN e.created_at IS NULL THEN 1 ELSE 0 END ASC,
(%s) DESC, e.uuid ASC
LIMIT $candidate_limit`, TimeKey("e.created_at"))
}
