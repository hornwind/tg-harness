package driver

import "testing"

// The Russian function-word policy applies to the FalkorDB sanitizer
// exactly as to the Bolt mirror: function words drop, content words keep
// their casing and spelling, and an all-stopword query builds empty so the
// caller dispatches nothing.

func TestRussianStopwordSanitization(t *testing.T) {
	t.Parallel()
	cases := []struct {
		query string
		want  string
	}{
		{"что смотрю в телескоп", "смотрю | телескоп"},
		{"где я", ""},
		{"что fox и телескоп the", "fox | телескоп"},
		{"В Её НА ВОЛК закваска", "ВОЛК | закваска"},
		{"ЕЩЁ ещё Её неё моё", ""},
		{"всегда никогда часто редко", "всегда | никогда | часто | редко"},
		{"сказал лучше", "сказал | лучше"},
		{"The AND of fox", "fox"},
	}
	for _, tc := range cases {
		if got := SanitizeFulltext(tc.query); got != tc.want {
			t.Errorf("SanitizeFulltext(%q) = %q, want %q", tc.query, got, tc.want)
		}
	}
}

// An all-stopword Russian query must be empty at every decision point: the
// emptiness rule, the sanitized body and the complete builder, with and
// without group IDs. Empty means the BM25 paths return before dispatching.
func TestRussianAllStopwordQueryBuildsEmpty(t *testing.T) {
	t.Parallel()
	groups := []string{"g1", "g2"}
	for _, query := range []string{"где я", "что это", "в и на", "ЕЁ НЕЁ", "как куда зачем"} {
		if !QueryIsEmpty(query, nil) || !QueryIsEmpty(query, groups) {
			t.Errorf("the all-stopword query %q was not treated as empty", query)
		}
		if got := SanitizeFulltext(query); got != "" {
			t.Errorf("SanitizeFulltext(%q) = %q, want empty", query, got)
		}
		if got := buildFulltextQuery(query, nil); got != "" {
			t.Errorf("buildFulltextQuery(%q, nil) = %q, want empty", query, got)
		}
		if got := buildFulltextQuery(query, groups); got != "" {
			t.Errorf("buildFulltextQuery(%q, %v) = %q, want empty", query, groups, got)
		}
	}
}
