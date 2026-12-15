package metrics

import (
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
)

func TestJournalCollectorPublishesOnlySuccessfulSnapshots(t *testing.T) {
	c := newJournalCollector()
	require.Zero(t, testutil.CollectAndCount(c))
	snapshot := &JournalSnapshot{
		States:    map[string]JournalStateSnapshot{"pending": {Rows: 2, Ages: 2, Min: 10, Sum: 40, Max: 30}, "unreadable": {Rows: 1}},
		Capacity:  100,
		Timestamp: time.Unix(1000, 0),
	}
	c.snapshot.Store(snapshot)
	registry := prometheus.NewPedanticRegistry()
	require.NoError(t, registry.Register(c))
	first, err := registry.Gather()
	require.NoError(t, err)
	require.Len(t, first, 4)
	require.Equal(t, 6, testutil.CollectAndCount(c, "graph_memory_journal_rows"))
	require.Equal(t, 3, testutil.CollectAndCount(c, "graph_memory_journal_row_age_seconds"), "unknown ages and empty states have no age series")
	second, err := registry.Gather()
	require.NoError(t, err)
	require.Equal(t, first, second, "scrapes must preserve snapshot ages and freshness until the next successful scan")
	c.snapshot.Store(nil)
	require.Zero(t, testutil.CollectAndCount(c))
}
