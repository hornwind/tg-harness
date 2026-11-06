package bolt

// MemgraphLexicalDeviations is the accepted lexical deviation register of
// this provider: one row per accepted difference between the incumbent
// lexical meaning and what the pinned Memgraph server can express. The
// identifiers are the accepted rows of the project decision record's
// lexical-deviation slot for this provider; the shared rows apply to every
// provider and appear in each register.
//
// Each row is classified by where its difference is provable. A unit row
// is a difference this package's own rendering or translation introduces or
// compensates for, and the deviations fixture executes it. A live row is
// server behavior no scripted runner reproduces, so it names the live check
// that verifies it against the pinned server.
var MemgraphLexicalDeviations = []Deviation{
	{
		ID:           "memgraph-all-field",
		Source:       sourceDecisionRecord,
		Scope:        "shared",
		Kind:         "match-set",
		Example:      `a property-qualified body "name:alpha" fails with Field does not exist: 'name' even when the index was created with an explicit property list`,
		Downstream:   "every body is rendered catch-all qualified, so no property-qualified body is ever built and no scope can silently lose its match set to an unknown field",
		Verification: VerifUnit,
	},
	{
		ID:           "memgraph-or-body",
		Source:       sourceDecisionRecord,
		Scope:        "shared",
		Kind:         "operator",
		Example:      `the incumbent OR body "(a | b)" is not Tantivy syntax`,
		Downstream:   "the sanitized token list is re-rendered as all:(a OR b), which preserves the any-token match meaning of the incumbent query",
		Verification: VerifUnit,
	},
	{
		ID:           "memgraph-default-limit",
		Source:       sourceDecisionRecord,
		Scope:        "shared",
		Kind:         "limit",
		Example:      "the procedure's default candidate limit is 1000 documents and it truncates before any downstream predicate",
		Downstream:   "every statement passes an explicit candidate limit above the surface's candidate volume, so eligibility predicates see the whole match set instead of an arbitrary window",
		Verification: VerifLive,
		LiveCheckID:  "L1-memgraph-internal-cap",
	},
	{
		ID:           "memgraph-property-documents",
		Source:       sourceDecisionRecord,
		Scope:        "shared",
		Kind:         "match-set",
		Example:      "one node matching through two indexed properties is yielded once per matching document",
		Downstream:   "each statement aggregates by candidate identity keeping the maximum score, so a candidate occupies one rank position and cannot crowd the limit with duplicates",
		Verification: VerifUnit,
	},
	{
		ID:           "shared-tokenization",
		Source:       sourceDecisionRecord,
		Scope:        "shared",
		Kind:         "tokenization",
		Example:      `stored text such as "C++", "O'Brien" or "foo(bar)" tokenizes on non-alphanumerics`,
		Downstream:   "the sanitizer's separator stripping aligns with the engine tokenizer, so the sanitized OR form needs no further escaping and matches the same rows",
		Verification: VerifLive,
		LiveCheckID:  "L1-tokenizer-alignment",
	},
	{
		ID:           "shared-token-budget",
		Source:       sourceDecisionRecord,
		Scope:        "shared",
		Kind:         "limit",
		Example:      "a 62-word query with three group identifiers renders 126 budget tokens and dispatches; a 63-word query renders 128 and is never dispatched",
		Downstream:   "the emptiness decision stays client side and keeps the group-count term even though group scope reaches this server as a predicate",
		Verification: VerifUnit,
	},
	{
		ID:           "memgraph-node-side-fact-scope",
		Source:       sourceAdjudication5,
		Scope:        "fact",
		Kind:         "match-set",
		Example:      "a fact whose content matches the query but whose source endpoint's name and summary do not is unreachable by the fact-scope lexical search",
		Downstream:   "the fact scope searches the Entity text index (name, summary, group_id) and expands RELATES_TO out of each matched source entity, deduplicating by relationship UUID; the relationship's own fact text never matches, which the project owner accepted on 2026-11-06 as the adjudication-5 derivation, and the live acceptance matrix must show it as a documented limitation, never as a pass and never skipped",
		Verification: VerifLive,
		LiveCheckID:  "L1-memgraph-node-side-fact-scope",
	},
}
