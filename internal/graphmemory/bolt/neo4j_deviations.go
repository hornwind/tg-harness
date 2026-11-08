package bolt

// Neo4jLexicalDeviations is the accepted lexical deviation register of this
// provider: one row per accepted difference between the incumbent lexical
// meaning and what the pinned Neo4j server expresses. The identifiers are
// the accepted rows of the project decision record's lexical-deviation slot
// for this provider; the shared rows apply to every provider and appear in
// each register.
//
// Each row is classified by where its difference is provable. A unit row is
// a difference this package's own rendering or translation introduces or
// compensates for, and the deviations fixture executes it. A live row is
// server behavior no scripted runner reproduces, so it names the live check
// that verifies it against the pinned server.
var Neo4jLexicalDeviations = []Deviation{
	{
		ID:           "neo4j-operator-word",
		Source:       sourceDecisionRecord,
		Scope:        "shared",
		Kind:         "operator",
		Example:      `the raw query "AND" raises a Lucene parse exception instead of matching`,
		Downstream:   "operator words are stopwords, so the sanitizer removes them before any body is rendered and they can never reach the parser as syntax",
		Verification: VerifUnit,
	},
	{
		ID:           "neo4j-group-field",
		Source:       sourceDecisionRecord,
		Scope:        "shared",
		Kind:         "match-set",
		Example:      `the field query group_id:"pilot-group-a" matches the whole group by tokenization rather than by exact value`,
		Downstream:   "group scope rides as a post-yield partition predicate, so a group whose identifier tokenizes into common words cannot widen the match set",
		Verification: VerifUnit,
	},
	{
		ID:           "neo4j-procedure-limit",
		Source:       sourceDecisionRecord,
		Scope:        "shared",
		Kind:         "limit",
		Example:      "the procedure options map {limit: N} truncates the yield before any downstream predicate",
		Downstream:   "every statement calls the procedure with its index and body only, so the eligibility predicates run over the whole match set and the Cypher limit applies last",
		Verification: VerifUnit,
	},
	{
		ID:           "shared-tokenization",
		Source:       sourceDecisionRecord,
		Scope:        "shared",
		Kind:         "tokenization",
		Example:      `the stored name "O'Brien Keep" is not reached by a query for "O'Brien": the sanitizer splits on the apostrophe and renders "(O | Brien)", and a probe of the same index on the pinned server answers no document for that body, "O", "Brien" or "OBrien", while the raw term "O'Brien" matches the single indexed token (probe 2026-11-08; live failure at live-matrix/neo4j/run-2.log:155)`,
		Downstream:   "the analyzer keeps an ASCII apostrophe inside a word, so the sanitizer's split tokens do not reach it either and no sanitized body can spell the token: the whole apostrophe-bearing word is unsearchable, while the record stays reachable through its other tokens and every other separator still splits and matches (foo(bar) through (foo | bar)). This row is the provider-local qualification of the shared accepted row and disproves the decision-record sentence that C++, O'Brien and foo(bar) all match the sanitized OR form on every provider",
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
		ID:           "neo4j-true-edge-index-fact-scope",
		Source:       sourceAdjudication5,
		Scope:        "fact",
		Kind:         "match-set",
		Example:      "the relationship fulltext index covers the relationship's name, fact and group_id, so a fact matches on its own text",
		Downstream:   "this provider keeps its proven true-edge-index path: the fact scope matches relationship text directly and needs no completion loop, because the index yields the relationship itself. The live acceptance matrix verifies the index shape on the pinned server",
		Verification: VerifLive,
		LiveCheckID:  "L1-neo4j-true-edge-index-fact-scope",
	},
}
