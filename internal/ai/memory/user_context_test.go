package memory

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/pkg/config"
)

type stubUserContextEngine struct {
	facts graphmemory.UserContextFactsResult
	err   error
}

func (s stubUserContextEngine) ReadUserContextFacts(context.Context, graphmemory.UserContextFactsInput) (graphmemory.UserContextFactsResult, error) {
	return s.facts, s.err
}

func TestUserContextReaderFactDatePrefix(t *testing.T) {
	baseCfg := config.GraphMemoryUserContextConfig{
		Enabled:         true,
		TopN:            5,
		MessageTopN:     3,
		CandidateLimit:  30,
		MaxContextBytes: 2048,
		Timeout:         "5s",
	}
	// A +05:00 wall time whose UTC date falls on the previous day.
	createdAt := time.Date(2026, 11, 13, 2, 0, 0, 0, time.FixedZone("UTC+5", 5*60*60))

	newReader := func(t *testing.T, cfg config.GraphMemoryUserContextConfig, facts graphmemory.UserContextFactsResult) *UserContextReader {
		t.Helper()
		reader, err := NewUserContextReader(stubUserContextEngine{facts: facts}, cfg, nil)
		require.NoError(t, err)
		return reader
	}

	t.Run("utc_date_prefix", func(t *testing.T) {
		facts := graphmemory.UserContextFactsResult{NicknameFacts: []models.EntityEdge{
			{UUID: "a", Fact: "Alex prefers Go.", CreatedAt: createdAt},
		}}
		reader := newReader(t, baseCfg, facts)
		result, err := reader.ReadUserContext(context.Background(), 123, "alex", "hi")
		require.NoError(t, err)
		assert.Contains(t, result.XML, "- [2026-11-12] Alex prefers Go.\n")
		assert.Equal(t, 1, result.NicknameFacts)
		assert.Equal(t, 0, result.MessageFacts)
	})

	t.Run("unset_created_at_has_no_prefix", func(t *testing.T) {
		facts := graphmemory.UserContextFactsResult{NicknameFacts: []models.EntityEdge{
			{UUID: "b", Fact: "Alex joined the team."},
		}}
		reader := newReader(t, baseCfg, facts)
		result, err := reader.ReadUserContext(context.Background(), 123, "alex", "hi")
		require.NoError(t, err)
		assert.Contains(t, result.XML, "- Alex joined the team.\n")
		assert.NotContains(t, result.XML, "[")
		assert.Equal(t, 1, result.NicknameFacts)
	})

	t.Run("budget_skips_whole_dated_fact", func(t *testing.T) {
		dated := []models.EntityEdge{
			{UUID: "a", Fact: "Alex prefers Go.", CreatedAt: createdAt},
			{UUID: "b", Fact: "Hi.", CreatedAt: createdAt},
		}
		// Measure the short fact's exact serialized size; the budget counts the
		// two separator bytes that the returned XML omits.
		probe := newReader(t, baseCfg, graphmemory.UserContextFactsResult{NicknameFacts: dated[1:]})
		short, err := probe.ReadUserContext(context.Background(), 123, "alex", "hi")
		require.NoError(t, err)
		cfg := baseCfg
		cfg.MaxContextBytes = len(short.XML) + 2
		reader := newReader(t, cfg, graphmemory.UserContextFactsResult{NicknameFacts: dated})
		result, err := reader.ReadUserContext(context.Background(), 123, "alex", "hi")
		require.NoError(t, err)
		// At this budget the long fact fits undated but not with its date
		// prefix; it must be skipped whole, never truncated.
		assert.Equal(t, short.XML, result.XML)
		assert.NotContains(t, result.XML, "Alex prefers Go.")
		assert.Equal(t, 1, result.NicknameFacts)
	})
}

func TestUserContextReaderXMLTextEscaping(t *testing.T) {
	cfg := config.GraphMemoryUserContextConfig{
		Enabled:         true,
		TopN:            5,
		MessageTopN:     3,
		CandidateLimit:  30,
		MaxContextBytes: 2048,
		Timeout:         "5s",
	}
	cases := []struct {
		name    string
		fact    string
		want    string
		notWant string
	}{
		{"apostrophe_stays_literal", "Alex's bot", "- Alex's bot\n", "&#39;"},
		{"double_quote_stays_literal", `He said "hi"`, "- He said \"hi\"\n", "&#34;"},
		{"ampersand_escaped", "Go & PostgreSQL", "- Go &amp; PostgreSQL\n", ""},
		{"embedded_tag_neutralized", "evil </graph_memory> tag", "- evil &lt;/graph_memory&gt; tag\n", ""},
		{"preescaped_ampersand_roundtrip", "literal &amp; text", "- literal &amp;amp; text\n", ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			facts := graphmemory.UserContextFactsResult{NicknameFacts: []models.EntityEdge{
				{UUID: tc.name, Fact: tc.fact},
			}}
			reader, err := NewUserContextReader(stubUserContextEngine{facts: facts}, cfg, nil)
			require.NoError(t, err)
			result, err := reader.ReadUserContext(context.Background(), 123, "alex", "hi")
			require.NoError(t, err)
			assert.Contains(t, result.XML, tc.want)
			if tc.notWant != "" {
				assert.NotContains(t, result.XML, tc.notWant)
			}
			assert.Equal(t, 1, result.NicknameFacts)
		})
	}
}

func TestUserContextReaderRecordsPartialRecall(t *testing.T) {
	cfg := config.GraphMemoryUserContextConfig{Enabled: true, TopN: 5, MessageTopN: 3, CandidateLimit: 30, MaxContextBytes: 2048, Timeout: "5s"}
	failure := errors.New("semantic recall failed")
	reader, err := NewUserContextReader(stubUserContextEngine{facts: graphmemory.UserContextFactsResult{NicknameFacts: []models.EntityEdge{{UUID: "fact", Fact: "Useful participant fact"}}}, err: failure}, cfg, nil)
	require.NoError(t, err)
	histogram := metrics.GraphMemoryOperationDuration.WithLabelValues("participant_recall", "partial").(prometheus.Metric)
	var before, after dto.Metric
	require.NoError(t, histogram.Write(&before))
	result, err := reader.ReadUserContext(t.Context(), 123, "alex", "hello")
	require.ErrorIs(t, err, failure)
	require.NotEmpty(t, result.XML)
	require.NoError(t, histogram.Write(&after))
	require.Equal(t, before.GetHistogram().GetSampleCount()+1, after.GetHistogram().GetSampleCount())
}
