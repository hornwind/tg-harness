package bolt

import (
	"slices"
	"testing"
)

// Russian function words must drop from the query side exactly like the
// English stopwords: they carry no retrieval meaning, and OR-joining them
// matches nearly every Russian document. Content words — including
// frequency adverbs, which carry meaning in a memory domain — must survive
// with their original casing and spelling.

// russianPolicyWords is the test-owned copy of the conservative Russian
// function-word policy: prepositions, conjunctions and particles, pronouns,
// question/function adverbs, modals and copula forms. It is the oracle the
// membership test and the parity corpus drive both sanitizers over, so a
// word added to or dropped from one production list alone fails a test.
var russianPolicyWords = []string{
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

// TestRussianStopwordFiltering pins the query-side filtering of Russian
// function words and the preservation of content words, casing and
// spelling.
func TestRussianStopwordFiltering(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name  string
		query string
		want  []string
	}{
		{name: "telescope query drops function words", query: "что смотрю в телескоп", want: []string{"смотрю", "телескоп"}},
		{name: "mixed russian and english", query: "что fox и телескоп the", want: []string{"fox", "телескоп"}},
		{name: "casing and yo folded for membership only", query: "В Её НА ВОЛК закваска", want: []string{"ВОЛК", "закваска"}},
		{name: "yo spellings filtered", query: "ЕЩЁ ещё Её неё моё", want: nil},
		{name: "frequency adverbs are content", query: "всегда никогда часто редко", want: []string{"всегда", "никогда", "часто", "редко"}},
		{name: "snowball content words kept", query: "сказал лучше", want: []string{"сказал", "лучше"}},
		{name: "english filtering unchanged", query: "The AND of fox", want: []string{"fox"}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			if got := SurvivingTokens(test.query); !slices.Equal(got, test.want) {
				t.Fatalf("SurvivingTokens(%q) = %v, want %v", test.query, got, test.want)
			}
		})
	}
}

// TestRussianPolicyWordsAllFiltered drives every policy word through the
// sanitizer alone: each must drop, whatever its category.
func TestRussianPolicyWordsAllFiltered(t *testing.T) {
	t.Parallel()
	for _, word := range russianPolicyWords {
		if tokens := SurvivingTokens(word); len(tokens) != 0 {
			t.Fatalf("policy stopword %q survived as %v", word, tokens)
		}
	}
}

// TestRussianAllStopwordQueryIsEmptyChannel pins the empty-query decision
// for queries of nothing but Russian function words: the emptiness check
// returns before any body is rendered, so the lexical channel yields zero
// candidates and dispatches nothing — never a match-all or a parse error.
func TestRussianAllStopwordQueryIsEmptyChannel(t *testing.T) {
	t.Parallel()
	for _, query := range []string{"где я", "что это", "в и на", "ЕЁ НЕЁ", "как куда зачем"} {
		if !QueryIsEmptyMirrored(query, nil) {
			t.Fatalf("the all-stopword query %q was not treated as empty", query)
		}
		if !QueryIsEmptyMirrored(query, []string{"g1", "g2"}) {
			t.Fatalf("the all-stopword query %q with groups was not treated as empty", query)
		}
		if tokens := SurvivingTokens(query); len(tokens) != 0 {
			t.Fatalf("the all-stopword query %q survived as %v", query, tokens)
		}
	}
}

// TestRussianSanitizedBodies pins both providers' rendered bodies for a
// Russian query: only content tokens reach the OR body, casing intact.
func TestRussianSanitizedBodies(t *testing.T) {
	t.Parallel()
	const query = "что смотрю в телескоп"
	if got, want := RenderTantivyBody(SurvivingTokens(query)), "all:(смотрю OR телескоп)"; got != want {
		t.Fatalf("Tantivy body of %q = %q, want %q", query, got, want)
	}
	if got, want := RenderLuceneBody(SurvivingTokens(query)), "(смотрю | телескоп)"; got != want {
		t.Fatalf("Lucene body of %q = %q, want %q", query, got, want)
	}
}
