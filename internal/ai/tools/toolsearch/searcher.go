package toolsearch

import (
	"math"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"golang.org/x/text/cases"
)

// ToolDoc is the immutable searchable view of one deferred tool.
type ToolDoc struct {
	Name        string
	Description string
	ParamNames  []string // schema property + required names, recursively collected
}

// NewToolDoc collects ParamNames recursively from a JSON-Schema-style
// parameters map: properties keys and required entries at every nesting
// level, including items, anyOf/allOf/oneOf members, and the subschemas
// under $defs and definitions when present as maps.
func NewToolDoc(name, description string, parameters map[string]any) ToolDoc {
	return ToolDoc{
		Name:        name,
		Description: description,
		ParamNames:  collectParamNames(parameters, nil),
	}
}

// collectParamNames walks one schema map depth-first. Property keys and
// definition-container keys are visited in sorted order so equal schemas
// always produce equal slices, independent of Go map iteration order. A
// definition container contributes the names inside its subschemas, never
// its own keys; required arrives as []string from hand-built structured
// schemas and as []any from JSON decoding, so both shapes are accepted.
func collectParamNames(schema map[string]any, names []string) []string {
	if props, ok := schema["properties"].(map[string]any); ok {
		keys := make([]string, 0, len(props))
		for key := range props {
			keys = append(keys, key)
		}
		slices.Sort(keys)
		for _, key := range keys {
			names = append(names, key)
			if sub, ok := props[key].(map[string]any); ok {
				names = collectParamNames(sub, names)
			}
		}
	}
	if required, ok := schema["required"].([]string); ok {
		names = append(names, required...)
	}
	if required, ok := schema["required"].([]any); ok {
		for _, entry := range required {
			if name, ok := entry.(string); ok {
				names = append(names, name)
			}
		}
	}
	if items, ok := schema["items"].(map[string]any); ok {
		names = collectParamNames(items, names)
	}
	for _, combiner := range []string{"anyOf", "allOf", "oneOf"} {
		if members, ok := schema[combiner].([]any); ok {
			for _, member := range members {
				if sub, ok := member.(map[string]any); ok {
					names = collectParamNames(sub, names)
				}
			}
		}
	}
	for _, defsKey := range []string{"$defs", "definitions"} {
		if defs, ok := schema[defsKey].(map[string]any); ok {
			keys := make([]string, 0, len(defs))
			for key := range defs {
				keys = append(keys, key)
			}
			slices.Sort(keys)
			for _, key := range keys {
				if sub, ok := defs[key].(map[string]any); ok {
					names = collectParamNames(sub, names)
				}
			}
		}
	}
	return names
}

// Searcher ranks eligible tool names for a query. Implementations must be
// deterministic for identical inputs and have no dispatch capability.
type Searcher interface {
	Search(query string, docs []ToolDoc, limit int) []string
}

// NewLexicalSearcher returns the deterministic lexical engine: BM25 ranking
// over one uniformly weighted token stream per tool.
func NewLexicalSearcher() Searcher { return lexicalSearcher{} }

var _ Searcher = lexicalSearcher{}

type lexicalSearcher struct{}

const (
	bm25K1 = 1.5
	bm25B  = 0.75

	// Minimum folded length, in Unicode code points, for a query token to
	// act as a name-token prefix. One-code-point fragments are too short.
	minPrefixCodePoints = 2
)

// Case classes used to detect word boundaries inside identifiers.
const (
	caselessClass = iota // digits and letters without case (e.g. CJK)
	lowerClass
	upperClass
)

func caseClass(r rune) int {
	switch {
	case unicode.IsUpper(r):
		return upperClass
	case unicode.IsLower(r):
		return lowerClass
	default:
		return caselessClass
	}
}

// tokenize splits one raw string on separators (underscore, hyphen,
// punctuation, whitespace — anything not a letter or digit), on camelCase
// humps, and on acronym-to-word boundaries, then folds each token.
// Splitting runs on raw runes so case information survives until after the
// split; folding is what compared tokens are made of.
func tokenize(caser cases.Caser, s string) []string {
	var tokens []string
	word := make([]rune, 0, 16)
	flush := func() {
		if len(word) > 0 {
			tokens = append(tokens, caser.String(string(word)))
			word = word[:0]
		}
	}
	for _, r := range s {
		if !unicode.IsLetter(r) && !unicode.IsDigit(r) {
			flush()
			continue
		}
		if len(word) > 0 {
			last := word[len(word)-1]
			lastClass, rClass := caseClass(last), caseClass(r)
			switch {
			case rClass == upperClass && lastClass != upperClass:
				// camelCase hump, or a Capitalized word after digits or
				// caseless letters: start a new token before r.
				flush()
			case rClass == lowerClass && lastClass == upperClass &&
				len(word) >= 2 && caseClass(word[len(word)-2]) == upperClass:
				// Acronym-to-word boundary: the trailing uppercase rune
				// belongs to the next word (ParseHTTPResponse ->
				// Parse | HTTP | Response).
				tokens = append(tokens, caser.String(string(word[:len(word)-1])))
				word = append(word[:0], last)
			}
		}
		word = append(word, r)
	}
	flush()
	return tokens
}

// docTokens is the per-call tokenization of one ToolDoc: the single
// uniformly weighted stream formed from name, description, and parameter
// tokens, plus the name-token set used for prefix qualification.
type docTokens struct {
	name   string
	stream []string
	tf     map[string]int
	names  map[string]struct{}
}

func tokenizeDoc(caser cases.Caser, doc ToolDoc) docTokens {
	dt := docTokens{
		name:  doc.Name,
		tf:    map[string]int{},
		names: map[string]struct{}{},
	}
	add := func(tokens []string) {
		dt.stream = append(dt.stream, tokens...)
		for _, tok := range tokens {
			dt.tf[tok]++
		}
	}
	nameTokens := tokenize(caser, doc.Name)
	add(nameTokens)
	add(tokenize(caser, doc.Description))
	for _, param := range doc.ParamNames {
		add(tokenize(caser, param))
	}
	for _, tok := range nameTokens {
		dt.names[tok] = struct{}{}
	}
	return dt
}

// scoredDoc carries one candidate's score through ranking.
type scoredDoc struct {
	name  string
	score float64
}

// Search ranks eligible tools for a query. A trimmed query equal to an
// eligible registry name (case-sensitive) returns exactly that name.
// Otherwise candidates need an exact token overlap with a query token or a
// query-token prefix (two or more folded code points) of a name token.
// Matching prefixes expand into the corpus name tokens they hit; the same
// expanded terms drive qualification and scoring, so prefix-only
// candidates earn real nonzero scores. Exact-overlap candidates rank ahead
// of prefix-only ones; within each group BM25 decides, ties break by exact
// registry-name byte order.
func (lexicalSearcher) Search(query string, docs []ToolDoc, limit int) []string {
	trimmed := strings.TrimSpace(query)
	if trimmed == "" {
		return []string{}
	}
	for _, doc := range docs {
		if doc.Name == trimmed {
			return []string{doc.Name}
		}
	}
	if limit <= 0 || len(docs) == 0 {
		return []string{}
	}

	caser := cases.Fold()
	indexed := make([]docTokens, 0, len(docs))
	for _, doc := range docs {
		indexed = append(indexed, tokenizeDoc(caser, doc))
	}
	queryTokens := tokenize(caser, trimmed)

	// Distinct query tokens long enough to act as name-token prefixes.
	seen := make(map[string]struct{}, len(queryTokens))
	var prefixes []string
	for _, tok := range queryTokens {
		if _, dup := seen[tok]; dup {
			continue
		}
		seen[tok] = struct{}{}
		if utf8.RuneCountInString(tok) >= minPrefixCodePoints {
			prefixes = append(prefixes, tok)
		}
	}

	// Query terms: the query tokens plus every corpus name token a prefix
	// hits. Deduplicated; prefix expansion only ever yields name tokens.
	terms := make(map[string]struct{}, len(queryTokens))
	for _, tok := range queryTokens {
		terms[tok] = struct{}{}
	}
	for i := range indexed {
		for nameTok := range indexed[i].names {
			for _, prefix := range prefixes {
				if strings.HasPrefix(nameTok, prefix) {
					terms[nameTok] = struct{}{}
				}
			}
		}
	}
	// Sorted once so every document sums its score over terms in the same
	// order: identical inputs then produce bit-identical floats.
	termList := make([]string, 0, len(terms))
	for term := range terms {
		termList = append(termList, term)
	}
	slices.Sort(termList)

	// Corpus statistics are computed over the same eligible documents.
	docFreq := make(map[string]int, len(termList))
	totalLen := 0
	for i := range indexed {
		totalLen += len(indexed[i].stream)
		for _, term := range termList {
			if indexed[i].tf[term] > 0 {
				docFreq[term]++
			}
		}
	}
	avgdl := float64(totalLen) / float64(len(indexed))

	var exactGroup, prefixGroup []scoredDoc
	for i := range indexed {
		dt := &indexed[i]
		exact := false
		for tok := range seen {
			if dt.tf[tok] > 0 {
				exact = true
				break
			}
		}
		prefixHit := false
		for nameTok := range dt.names {
			for _, prefix := range prefixes {
				if strings.HasPrefix(nameTok, prefix) {
					prefixHit = true
					break
				}
			}
			if prefixHit {
				break
			}
		}
		if !exact && !prefixHit {
			continue
		}
		entry := scoredDoc{
			name:  dt.name,
			score: bm25(dt, termList, docFreq, avgdl, len(indexed)),
		}
		if exact {
			exactGroup = append(exactGroup, entry)
		} else {
			prefixGroup = append(prefixGroup, entry)
		}
	}

	rank := func(group []scoredDoc) {
		slices.SortFunc(group, func(a, b scoredDoc) int {
			if a.score != b.score {
				if a.score > b.score {
					return -1
				}
				return 1
			}
			return strings.Compare(a.name, b.name)
		})
	}
	rank(exactGroup)
	rank(prefixGroup)

	results := make([]string, 0, len(exactGroup)+len(prefixGroup))
	for _, entry := range exactGroup {
		results = append(results, entry.name)
	}
	for _, entry := range prefixGroup {
		results = append(results, entry.name)
	}
	if len(results) > limit {
		results = results[:limit]
	}
	return results
}

// bm25 scores one document against the query terms using corpus statistics
// computed over the same eligible documents. The plus-one idf form keeps
// every contribution positive.
func bm25(dt *docTokens, terms []string, docFreq map[string]int, avgdl float64, numDocs int) float64 {
	var score float64
	for _, term := range terms {
		tf := dt.tf[term]
		if tf == 0 {
			continue
		}
		idf := math.Log(1 + (float64(numDocs)-float64(docFreq[term])+0.5)/(float64(docFreq[term])+0.5))
		norm := 1 - bm25B + bm25B*float64(len(dt.stream))/avgdl
		score += idf * (float64(tf) * (bm25K1 + 1)) / (float64(tf) + bm25K1*norm)
	}
	return score
}
