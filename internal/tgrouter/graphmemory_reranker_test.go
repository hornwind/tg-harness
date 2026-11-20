package tgrouter

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"

	"github.com/hornwind/tg-harness/internal/ai/rerankers"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// rerankerTestRegistry builds a registry with one llama.cpp entry.
func rerankerTestRegistry(t *testing.T) *rerankers.Registry {
	t.Helper()
	registry := rerankers.NewRegistry()
	require.NoError(t, registry.Register(rerankers.Entry{
		Name:     "bge-m3-reranker",
		BaseURL:  "http://127.0.0.1:1",
		APIKey:   "reranker",
		Model:    "bge-reranker-v2-m3-q8_0",
		Protocol: config.RerankerProtocolLlamaCpp,
		Timeout:  30 * time.Second,
	}))
	return registry
}

func TestResolveRerankerEnabledLogsIdentity(t *testing.T) {
	logs := captureWiringLogs(t)
	g := &config.GraphMemoryConfig{RerankerName: "bge-m3-reranker"}

	ce, err := resolveReranker(g, rerankerTestRegistry(t), logging.GetLogger().WithString("component", "graphmemory"))

	require.NoError(t, err)
	require.NotNil(t, ce, "a resolved reranker must reach the wiring as a non-nil client")
	entries := logs.FilterMessage("graph memory cross-encoder reranker enabled").All()
	require.Len(t, entries, 1)
	assert.Equal(t, zapcore.InfoLevel, entries[0].Level)
	assert.Equal(t, "bge-m3-reranker", entries[0].ContextMap()["reranker"])
	assert.Equal(t, config.RerankerProtocolLlamaCpp, entries[0].ContextMap()["protocol"])
	assert.Equal(t, "graphmemory", entries[0].ContextMap()["component"])
}

func TestResolveRerankerOmittedProtocolLogsTei(t *testing.T) {
	logs := captureWiringLogs(t)
	registry := rerankers.NewRegistry()
	require.NoError(t, registry.Register(rerankers.Entry{
		Name:    "tei-reranker",
		BaseURL: "http://127.0.0.1:1",
		Model:   "bge-reranker-v2-m3",
		Timeout: 30 * time.Second,
	}))
	g := &config.GraphMemoryConfig{RerankerName: "tei-reranker"}

	ce, err := resolveReranker(g, registry, logging.GetLogger().WithString("component", "graphmemory"))

	require.NoError(t, err)
	require.NotNil(t, ce)
	entries := logs.FilterMessage("graph memory cross-encoder reranker enabled").All()
	require.Len(t, entries, 1)
	assert.Equal(t, config.RerankerProtocolTEI, entries[0].ContextMap()["protocol"], "the zero-value protocol resolves to tei in the record")
}

func TestResolveRerankerOmittedIsNilAndSilent(t *testing.T) {
	logs := captureWiringLogs(t)
	g := &config.GraphMemoryConfig{}

	ce, err := resolveReranker(g, rerankerTestRegistry(t), logging.GetLogger().WithString("component", "graphmemory"))

	require.NoError(t, err)
	assert.Nil(t, ce, "an omitted reranker_name keeps today's nil cross-encoder")
	assert.Empty(t, logs.FilterMessage("graph memory cross-encoder reranker enabled").All())
	assert.Empty(t, logs.FilterLevelExact(zapcore.WarnLevel).All())
}

func TestResolveRerankerFloorWithoutRerankerWarns(t *testing.T) {
	logs := captureWiringLogs(t)
	g := &config.GraphMemoryConfig{
		Search: config.GraphMemorySearchConfig{RerankerMinScore: new(0.001)},
	}

	ce, err := resolveReranker(g, rerankerTestRegistry(t), logging.GetLogger().WithString("component", "graphmemory"))

	require.NoError(t, err)
	assert.Nil(t, ce)
	warnings := logs.FilterLevelExact(zapcore.WarnLevel).All()
	require.Len(t, warnings, 1)
	assert.Contains(t, warnings[0].Message, "reranker_min_score")
	assert.Contains(t, warnings[0].Message, "ignored")
	assert.Equal(t, 0.001, warnings[0].ContextMap()["reranker_min_score"])
}

func TestResolveRerankerUnknownNameFails(t *testing.T) {
	logs := captureWiringLogs(t)
	g := &config.GraphMemoryConfig{RerankerName: "missing-reranker"}

	ce, err := resolveReranker(g, rerankerTestRegistry(t), logging.GetLogger().WithString("component", "graphmemory"))

	require.Error(t, err)
	assert.Nil(t, ce)
	assert.Contains(t, err.Error(), "missing-reranker")
	assert.Contains(t, err.Error(), "bge-m3-reranker", "the error lists the registered names")
	assert.Empty(t, logs.FilterMessage("graph memory cross-encoder reranker enabled").All())
}
