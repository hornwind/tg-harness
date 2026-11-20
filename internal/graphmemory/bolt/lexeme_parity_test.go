package bolt

import (
	"fmt"
	"strings"
	"testing"

	incumbent "github.com/hornwind/tg-harness/internal/graphmemory/driver"
)

// The parity test is the drift guard between this package's sanitizer and
// the incumbent implementation. Production code carries no dependency on the
// other adapter package; the comparison exists only here, and it fails the
// moment one side's rule changes without the other.

// parityCorpus is the fixture corpus both implementations are driven over:
// boundary budgets, stopword-only input, operator words as data,
// separator-heavy stored values, mixed casing and Russian function words
// (including the full policy list, so a word present in one production
// list alone fails the comparison).
func parityCorpus() []string {
	return []string{
		"",
		"   ",
		",,,.",
		"alpha",
		"quick brown Fox",
		"the and of with",
		"AND",
		"AND OR NOT",
		"and or not",
		"C++ O'Brien foo(bar)",
		"group_id:\"alpha beta\"",
		"foo_bar baz",
		`back\slash and "quotes" plus a-b + c=d`,
		"Mixed CASE Words WITH stopwords",
		"что смотрю в телескоп",
		"где я",
		"что fox и телескоп the",
		"В Её НА ВОЛК закваска",
		"ЕЩЁ ещё Её неё моё",
		"всегда никогда часто редко",
		"сказал лучше",
		strings.Join(russianPolicyWords, " "),
		numberedWords(62),
		numberedWords(63),
		numberedWords(64),
		numberedWords(65),
	}
}

// TestSanitizerParityWithTheIncumbent pins the shared meaning: for every
// corpus entry and every group count, the emptiness decision and the
// surviving token list agree.
func TestSanitizerParityWithTheIncumbent(t *testing.T) {
	t.Parallel()
	groupCounts := []int{0, 1, 3, 5}
	for _, query := range parityCorpus() {
		for _, count := range groupCounts {
			groups := make([]string, count)
			for i := range count {
				groups[i] = fmt.Sprintf("g%d", i)
			}
			if got, want := QueryIsEmptyMirrored(query, groups), incumbent.QueryIsEmpty(query, groups); got != want {
				t.Fatalf("emptiness of %q with %d groups = %t, the incumbent says %t", query, count, got, want)
			}
			got := SurvivingTokens(query)
			want := incumbentTokens(query)
			if len(got) != len(want) {
				t.Fatalf("tokens of %q = %v, the incumbent says %v", query, got, want)
			}
			for i := range got {
				if got[i] != want[i] {
					t.Fatalf("tokens of %q = %v, the incumbent says %v", query, got, want)
				}
			}
		}
	}
}

// incumbentTokens recovers the incumbent's surviving token list from its
// sanitized body, the same way the branch view of the meaning does.
func incumbentTokens(query string) []string {
	body := incumbent.SanitizeFulltext(query)
	if body == "" {
		return nil
	}
	return strings.Split(body, " | ")
}

// TestSanitizerBudgetBoundaries pins the exact boundary rows of the budget
// on this side alone, so a boundary change is reported here even if both
// implementations were moved together.
func TestSanitizerBudgetBoundaries(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name   string
		words  int
		groups int
		want   bool
	}{
		{name: "one group exactly at budget", words: 64, groups: 1, want: true},
		{name: "one group one over budget", words: 65, groups: 1, want: true},
		{name: "three groups exactly at budget", words: 63, groups: 3, want: true},
		{name: "three groups one under budget", words: 62, groups: 3, want: false},
		{name: "no group 64 words is under", words: 64, groups: 0, want: false},
		{name: "no group 65 words is over", words: 65, groups: 0, want: true},
		{name: "five groups 62 words reaches 128", words: 62, groups: 5, want: true},
		{name: "five groups 61 words keeps 126", words: 61, groups: 5, want: false},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			groups := make([]string, test.groups)
			for i := range test.groups {
				groups[i] = fmt.Sprintf("g%d", i)
			}
			if got := QueryIsEmptyMirrored(numberedWords(test.words), groups); got != test.want {
				t.Fatalf("%d words with %d groups = %t, want %t", test.words, test.groups, got, test.want)
			}
		})
	}
}
