// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package driver

import (
	"fmt"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// maxQueryTokens is the pinned fulltext token budget: a query whose
// token count reaches it renders empty.
const maxQueryTokens = 128

// fulltextSeparators are the FalkorDB separator characters that break
// text into tokens; each is replaced by whitespace before splitting.
const fulltextSeparators = ",.<>{}[]\"':;!@#$%^&*()-+=~?|/\\`"

// Stopwords is the pinned 33-word English stopword list removed from every
// fulltext query (graphiti_core/driver/falkordb/__init__.py, STOPWORDS).
// Membership is checked through stopwordKey.
var Stopwords = []string{
	"a", "is", "the", "an", "and", "are", "as", "at", "be", "but", "by",
	"for", "if", "in", "into", "it", "no", "not", "of", "on", "or",
	"such", "that", "their", "then", "there", "these", "they", "this",
	"to", "was", "will", "with",
}

// russianStopwords is the conservative Russian function-word companion
// list: prepositions, conjunctions and particles, pronouns, question and
// function adverbs, modals and copula forms only. Content words stay out —
// including frequency adverbs such as всегда and никогда, which carry
// meaning in a memory domain — so the list is deliberately much shorter
// than a full Snowball stoplist. Entries are spelled with е; membership
// folds ё to е. The other adapter carries an identical copy, held together
// by the parity test.
var russianStopwords = []string{
	// Prepositions.
	"в", "во", "на", "с", "со", "к", "ко", "у", "о", "об", "обо",
	"от", "до", "по", "под", "над", "за", "из", "без", "для", "при",
	"про", "через", "между", "перед",
	// Conjunctions and particles.
	"и", "а", "но", "или", "ни", "да", "же", "бы", "ли", "то", "не",
	"только", "лишь", "вот", "ну", "вдруг", "даже", "почти", "совсем",
	// Pronouns.
	"я", "мы", "ты", "вы", "он", "она", "оно", "они", "меня", "мне",
	"тебя", "тебе", "его", "ее", "их", "него", "нее", "ему", "ней",
	"им", "ним", "нами", "вами", "ними", "себя", "мой", "моя", "мое",
	"твой", "ваш", "наш", "этот", "эта", "это", "эти", "тот", "та",
	"те", "весь", "вся", "все", "сам", "что",
	// Question and function adverbs.
	"где", "куда", "откуда", "зачем", "когда", "как", "сколько",
	"тогда", "теперь", "тут", "здесь", "потом", "уже", "еще", "опять",
	// Modals and copula forms.
	"можно", "надо", "нужно", "быть", "был", "была", "было", "были",
	"будет", "есть", "нет",
}

var stopwordSet = func() map[string]struct{} {
	words := slices.Concat(Stopwords, russianStopwords)
	set := make(map[string]struct{}, len(words))
	for _, word := range words {
		set[word] = struct{}{}
	}
	return set
}()

// stopwordKey normalizes a word for stopword membership only: lowercase
// with ё folded to е, so «Её» and «ее» are one stopword. Emitted tokens
// never pass through it.
func stopwordKey(word string) string {
	return strings.ReplaceAll(strings.ToLower(word), "ё", "е")
}

// SanitizeFulltext strips separator characters, drops the pinned
// stopwords (case-insensitively with ё folded to е, keeping the original
// casing and spelling of surviving words) and joins the remaining tokens
// with the OR separator " | ". It returns the empty string when no token
// survives.
func SanitizeFulltext(query string) string {
	return strings.Join(stopwordFreeTokens(query), " | ")
}

// QueryIsEmpty applies the pinned empty-query rule: a query is empty when
// sanitization leaves zero tokens, or when the token budget is reached.
// The budget counts the OR-join "|" separators as tokens - a W-word query
// contributes 2*W-1 tokens - and adds the number of supplied group IDs:
// (2*W - 1) + len(groupIDs) >= 128 means empty. With three group IDs the
// boundary sits at 63 words (128: empty); 62 words (126) is kept.
func QueryIsEmpty(query string, groupIDs []string) bool {
	words := stopwordFreeTokens(query)
	if len(words) == 0 {
		return true
	}
	return tokenCount(len(words), groupIDs) >= maxQueryTokens
}

// tokenCount computes the budget consumption of a W-word sanitized query:
// the words plus one token per " | " separator, plus the group IDs.
func tokenCount(words int, groupIDs []string) int {
	return 2*words - 1 + len(groupIDs)
}

// stopwordFreeTokens splits the query on separators and whitespace and
// drops stopwords, preserving order and casing of the survivors.
func stopwordFreeTokens(query string) []string {
	spaced := strings.Map(func(r rune) rune {
		if strings.ContainsRune(fulltextSeparators, r) {
			return ' '
		}
		return r
	}, query)
	var words []string
	for _, word := range strings.Fields(spaced) {
		if _, stopword := stopwordSet[stopwordKey(word)]; !stopword {
			words = append(words, word)
		}
	}
	return words
}

// buildFulltextQuery composes the complete FalkorDB fulltext query: the
// escaped group prefix when group IDs are supplied, then the
// parenthesized OR-joined body. The empty-query rules apply inline: zero
// surviving tokens or a reached token budget render "" (the caller
// returns no results without dispatching anything).
func buildFulltextQuery(query string, groupIDs []string) string {
	words := stopwordFreeTokens(query)
	if len(words) == 0 || tokenCount(len(words), groupIDs) >= maxQueryTokens {
		return ""
	}
	var b strings.Builder
	if len(groupIDs) > 0 {
		b.WriteString("(@group_id:")
		for i, groupID := range groupIDs {
			if i > 0 {
				b.WriteString("|")
			}
			_, _ = fmt.Fprintf(&b, "\"%s\"", escapeGroupID(groupID))
		}
		b.WriteString(")")
	}
	_, _ = fmt.Fprintf(&b, " (%s)", strings.Join(words, " | "))
	return b.String()
}

// escapeGroupID backslash-escapes every non-alphanumeric character of a
// group ID for the fulltext syntax.
func escapeGroupID(groupID string) string {
	var b strings.Builder
	for _, r := range groupID {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') {
			b.WriteRune(r)
			continue
		}
		b.WriteByte('\\')
		b.WriteRune(r)
	}
	return b.String()
}

// qEdgeFulltext is the BM25 statement over the edge fulltext index. The
// startNode/endNode projection replaces the MATCH-by-uuid shape: the
// pinned server plans that MATCH as a full :Entity label scan for every
// row the fulltext index yields, while the relationship the index already
// returned knows its own endpoints; the label predicate keeps the result
// set identical to the pattern's
// (graphiti_core/search/search_utils.py:207-217).
const qEdgeFulltext = `
CALL db.idx.fulltext.queryRelationships('RELATES_TO', $query)
YIELD relationship AS rel, score
WITH rel AS e, score, startNode(rel) AS n, endNode(rel) AS m
WHERE n:Entity AND m:Entity
WITH e, score, n, m`

// edgeFulltextStatement assembles the BM25 statement: the fulltext call
// with its plan workaround, the filter and group conditions, then the
// scored projection ordered descending and limited. An empty assembled
// fulltext query (sanitize + budget rules) yields no statement at all -
// upstream returns before dispatching.
func edgeFulltextStatement(limit int, filter *search.EdgeSearchFilter, groupIDs []string) (string, map[string]any, error) {
	params := map[string]any{"limit": limit}
	var b strings.Builder
	b.WriteString(qEdgeFulltext)
	clauses, filterParams, err := edgeFilterClauses(filter)
	if err != nil {
		return "", nil, err
	}
	for key, value := range filterParams {
		params[key] = value
	}
	clauses = appendGroupClause(clauses, params, groupIDs, "e")
	if len(clauses) > 0 {
		_, _ = fmt.Fprintf(&b, "\nWHERE %s", strings.Join(clauses, " AND "))
	}
	b.WriteString(`
WITH e, score, n, m
RETURN e.uuid AS uuid, score AS score
ORDER BY score DESC
LIMIT $limit`)
	return b.String(), params, nil
}

// appendGroupClause adds the group membership condition for the bound
// identifier (for example "e" or "n") when group IDs were supplied. Group
// IDs are graph-scope routing input, not filter fields: an absent list
// adds no condition, and the empty list plus the singleton [""] both
// normalize to absent before this point.
func appendGroupClause(clauses []string, params map[string]any, groupIDs []string, bound string) []string {
	if len(groupIDs) == 0 {
		return clauses
	}
	params["group_ids"] = groupIDs
	return append(clauses, fmt.Sprintf("%s.group_id IN $group_ids", bound))
}
