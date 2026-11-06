package bolt

import (
	"strings"
)

// This file is the sanitizer-meaning bridge of the Bolt search side. The
// meaning being translated is the incumbent lexical sanitization: separator
// stripping, stopword removal with the surviving casing kept, OR-query
// meaning (any surviving token matches), and the pinned token budget whose
// emptiness decision renders no statement at all.
//
// The meaning is implemented here rather than imported from the FalkorDB
// adapter package: a production dependency of these adapters on another
// backend's adapter would couple two providers that must be free to
// diverge. The two implementations are held together by a parity test that
// drives both over the same corpus, so a rule changed on one side and not
// the other fails that test instead of drifting silently.
//
// The budget counts the group identifiers supplied with the call, which is
// the subtle part of the translation: on these providers a group identifier
// reaches the server as a partition predicate rather than as query text, so
// a translation that dropped the group term would quietly change which
// queries dispatch.

// maxQueryTokens is the pinned fulltext token budget: a query whose token
// count reaches it renders empty and dispatches nothing.
const maxQueryTokens = 128

// fulltextSeparators are the characters the sanitizer replaces with
// whitespace before splitting, so a stored value holding them still matches
// as plain tokens on every provider's engine.
const fulltextSeparators = ",.<>{}[]\"':;!@#$%^&*()-+=~?|/\\`"

// stopwords is the pinned 33-word list removed from every query.
// Membership is checked case-insensitively; a surviving word keeps its own
// casing.
var stopwords = []string{
	"a", "is", "the", "an", "and", "are", "as", "at", "be", "but", "by",
	"for", "if", "in", "into", "it", "no", "not", "of", "on", "or",
	"such", "that", "their", "then", "there", "these", "they", "this",
	"to", "was", "will", "with",
}

var stopwordSet = func() map[string]struct{} {
	set := make(map[string]struct{}, len(stopwords))
	for _, word := range stopwords {
		set[word] = struct{}{}
	}
	return set
}()

// QueryIsEmptyMirrored applies the pinned empty-query rule, including the
// group-count term of the token budget: with W surviving words and G
// supplied group identifiers, 2*W-1+G reaching the budget means empty. Zero
// surviving tokens is empty as well. An empty query returns no candidates
// and dispatches nothing.
func QueryIsEmptyMirrored(query string, groupIDs []string) bool {
	words := survivingTokens(query)
	if len(words) == 0 {
		return true
	}
	return queryTokenCount(len(words), groupIDs) >= maxQueryTokens
}

// SurvivingTokens returns the sanitized, stopword-free token list in
// first-survivor order with its casing preserved. It is the input of each
// provider's OR-body renderer, and it is empty exactly when the sanitizer
// leaves nothing.
func SurvivingTokens(query string) []string {
	words := survivingTokens(query)
	if len(words) == 0 {
		return nil
	}
	return words
}

// survivingTokens splits the query on the separator set and on whitespace
// and drops the stopwords, preserving order and casing of the survivors.
func survivingTokens(query string) []string {
	spaced := strings.Map(func(r rune) rune {
		if strings.ContainsRune(fulltextSeparators, r) {
			return ' '
		}
		return r
	}, query)
	var words []string
	for word := range strings.FieldsSeq(spaced) {
		if _, stopword := stopwordSet[strings.ToLower(word)]; !stopword {
			words = append(words, word)
		}
	}
	return words
}

// queryTokenCount computes the budget consumption of a W-word sanitized
// query: the words plus one token per OR separator between them, plus the
// supplied group identifiers.
func queryTokenCount(words int, groupIDs []string) int {
	return 2*words - 1 + len(groupIDs)
}
