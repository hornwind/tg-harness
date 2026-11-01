package search

import (
	"fmt"
	"strings"
	"testing"
)

// Sanitization follows the pinned builder: separators become token
// breaks, the 33 stopwords drop case-insensitively, survivors keep their
// casing and join with " | "; a query of nothing but stopwords and
// punctuation sanitizes to empty.
func TestFulltextSanitizationFixtures(t *testing.T) {
	t.Parallel()
	cases := []struct {
		query string
		want  string
	}{
		{"hello world", "hello | world"},
		{"hello,world.foo", "hello | world | foo"},
		{"hello<world{foo}[bar]\"baz\" 'qux'", "hello | world | foo | bar | baz | qux"},
		{"colon:semi;bang!at@hash$dollar%caret^and*star(paren)-plus=equals~question?pipe/slash\\back`tick",
			"colon | semi | bang | hash | dollar | caret | star | paren | plus | equals | question | pipe | slash | back | tick"},
		{"The AND of", ""},
		{"the fox and the hen", "fox | hen"},
		{"A quick brown fox", "quick | brown | fox"},
		{"...", ""},
		{"", ""},
		{"multiple   spaces\tand\ntabs", "multiple | spaces | tabs"},
		{"Mixed CASE The Words", "Mixed | CASE | Words"},
	}
	for _, tc := range cases {
		if got := SanitizeFulltext(tc.query); got != tc.want {
			t.Errorf("SanitizeFulltext(%q) = %q, want %q", tc.query, got, tc.want)
		}
	}
	// The complete query builder: group prefix, escaping, parentheses.
	prefixCases := []struct {
		query    string
		groupIDs []string
		want     string
	}{
		// The unprefixed form keeps the leading space of the pinned
		// builder: the prefix is interpolated before " (body)".
		{"fox", nil, " (fox)"},
		{"fox", []string{}, " (fox)"},
		{"fox", []string{"g1"}, `(@group_id:"g1") (fox)`},
		{"fox", []string{"my-group"}, `(@group_id:"my\-group") (fox)`},
		{"fox hen", []string{"a", "b-c"}, `(@group_id:"a"|"b\-c") (fox | hen)`},
		{"the fox", []string{"g1"}, `(@group_id:"g1") (fox)`},
	}
	for _, tc := range prefixCases {
		if got := buildFulltextQuery(tc.query, tc.groupIDs); got != tc.want {
			t.Errorf("buildFulltextQuery(%q, %v) = %q, want %q", tc.query, tc.groupIDs, got, tc.want)
		}
	}
	if got := buildFulltextQuery("the and of", nil); got != "" {
		t.Errorf("all-stopword query must build empty, got %q", got)
	}
}

// The token budget counts the OR-join separators as tokens and adds the
// group-ID count: (2*W - 1) + G >= 128 means empty. With three group IDs
// the boundary sits at 63 words; both sides are pinned, plus the
// zero-token and exact-128 shapes.
func TestQueryIsEmptyTokenBudgetWithGroupCount(t *testing.T) {
	t.Parallel()
	words := func(n int) string {
		tokens := make([]string, n)
		for i := range n {
			tokens[i] = fmt.Sprintf("w%d", i)
		}
		return strings.Join(tokens, " ")
	}
	groups3 := []string{"g1", "g2", "g3"}
	if !QueryIsEmpty(words(63), groups3) {
		t.Error("63 words + 3 group IDs = 128 tokens: must be empty")
	}
	if QueryIsEmpty(words(62), groups3) {
		t.Error("62 words + 3 group IDs = 126 tokens: must be kept")
	}
	if !QueryIsEmpty(words(64), []string{"g1"}) {
		t.Error("64 words + 1 group ID = 128 tokens: must be empty")
	}
	if QueryIsEmpty(words(63), []string{"g1"}) {
		t.Error("63 words + 1 group ID = 126 tokens: must be kept")
	}
	if !QueryIsEmpty("", nil) {
		t.Error("empty query must be empty")
	}
	if !QueryIsEmpty("the and of", nil) {
		t.Error("all-stopword query must be empty")
	}
	if QueryIsEmpty("fox", nil) {
		t.Error("single surviving word must be kept")
	}
	// The builder applies the same rule inline.
	if got := buildFulltextQuery(words(63), groups3); got != "" {
		t.Errorf("builder must return empty at the budget boundary, got %q", got)
	}
	if got := buildFulltextQuery(words(62), groups3); got == "" {
		t.Error("builder must keep the query below the budget")
	}
}

// The stopword list carries exactly the pinned 33 words, lowercase and
// duplicate-free.
func TestStopwordCountExactly33(t *testing.T) {
	t.Parallel()
	if len(Stopwords) != 33 {
		t.Fatalf("stopword list has %d entries, want exactly 33", len(Stopwords))
	}
	seen := map[string]bool{}
	for _, word := range Stopwords {
		lower := strings.ToLower(word)
		if seen[lower] {
			t.Errorf("duplicate stopword %q", word)
		}
		seen[lower] = true
	}
	for _, must := range []string{"a", "is", "the", "and", "of", "with", "will", "into", "such", "their"} {
		if !seen[must] {
			t.Errorf("pinned stopword %q missing", must)
		}
	}
	for _, forbidden := range []string{"fox", "hen", "what", "when", "from"} {
		if seen[forbidden] {
			t.Errorf("%q is not a pinned stopword", forbidden)
		}
	}
}
