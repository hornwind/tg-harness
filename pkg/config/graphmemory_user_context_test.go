package config

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestGraphMemoryUserContextDefaultsAndYAML(t *testing.T) {
	clearUserContextEnvironment(t)
	cfg, err := loadGraphMemoryYAML(t, "graph_memory:\n  enabled: false\n")
	require.NoError(t, err)
	require.Equal(t, GraphMemoryUserContextConfig{
		UseMessageEmbedding: true, TopN: 5, MessageTopN: 3, CandidateLimit: 30, MaxContextBytes: 2048, Timeout: "30s",
	}, cfg.GraphMemory.UserContext)

	cfg, err = loadGraphMemoryYAML(t, `graph_memory:
  user_context:
    enabled: true
    use_message_embedding: false
    top_n: 3
    message_top_n: 2
    candidate_limit: 12
    max_context_bytes: 768
    timeout: "250ms"
`)
	require.NoError(t, err)
	require.Equal(t, GraphMemoryUserContextConfig{
		Enabled: true, TopN: 3, MessageTopN: 2, CandidateLimit: 12, MaxContextBytes: 768, Timeout: "250ms",
	}, cfg.GraphMemory.UserContext)

	cfg, err = loadGraphMemoryYAML(t, "graph_memory:\n  user_context:\n    top_n: 2\n")
	require.NoError(t, err)
	require.Equal(t, 2, cfg.GraphMemory.UserContext.TopN)
	require.Equal(t, 30, cfg.GraphMemory.UserContext.CandidateLimit)
	require.Equal(t, 3, cfg.GraphMemory.UserContext.MessageTopN)
	require.Equal(t, "30s", cfg.GraphMemory.UserContext.Timeout)
	require.True(t, cfg.GraphMemory.UserContext.UseMessageEmbedding)
}

func TestGraphMemoryUserContextValidation(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func(*GraphMemoryUserContextConfig)
		field  string
	}{
		{name: "defaults"},
		{name: "small positive budget", change: func(u *GraphMemoryUserContextConfig) { u.MaxContextBytes = 1 }},
		{name: "candidate bounds each pool independently", change: func(u *GraphMemoryUserContextConfig) { u.CandidateLimit = u.TopN }},
		{name: "candidate equals message top", change: func(u *GraphMemoryUserContextConfig) { u.MessageTopN = u.CandidateLimit }},
		{name: "zero message top", change: func(u *GraphMemoryUserContextConfig) { u.MessageTopN = 0 }, field: "message_top_n"},
		{name: "negative message top", change: func(u *GraphMemoryUserContextConfig) { u.MessageTopN = -1 }, field: "message_top_n"},
		{name: "candidate below message top", change: func(u *GraphMemoryUserContextConfig) { u.MessageTopN = u.CandidateLimit + 1 }, field: "candidate_limit"},
		{name: "message top ignored without embeddings", change: func(u *GraphMemoryUserContextConfig) {
			u.UseMessageEmbedding = false
			u.MessageTopN = -1
		}},
		{name: "zero top", change: func(u *GraphMemoryUserContextConfig) { u.TopN = 0 }, field: "top_n"},
		{name: "negative top", change: func(u *GraphMemoryUserContextConfig) { u.TopN = -1 }, field: "top_n"},
		{name: "zero candidate", change: func(u *GraphMemoryUserContextConfig) { u.CandidateLimit = 0 }, field: "candidate_limit"},
		{name: "negative candidate", change: func(u *GraphMemoryUserContextConfig) { u.CandidateLimit = -1 }, field: "candidate_limit"},
		{name: "candidate below top", change: func(u *GraphMemoryUserContextConfig) { u.CandidateLimit = u.TopN - 1 }, field: "candidate_limit"},
		{name: "zero budget", change: func(u *GraphMemoryUserContextConfig) { u.MaxContextBytes = 0 }, field: "max_context_bytes"},
		{name: "negative budget", change: func(u *GraphMemoryUserContextConfig) { u.MaxContextBytes = -1 }, field: "max_context_bytes"},
		{name: "empty timeout", change: func(u *GraphMemoryUserContextConfig) { u.Timeout = "" }, field: "timeout"},
		{name: "invalid timeout", change: func(u *GraphMemoryUserContextConfig) { u.Timeout = "soon" }, field: "timeout"},
		{name: "zero timeout", change: func(u *GraphMemoryUserContextConfig) { u.Timeout = "0s" }, field: "timeout"},
		{name: "negative timeout", change: func(u *GraphMemoryUserContextConfig) { u.Timeout = "-1s" }, field: "timeout"},
		{name: "below floor timeout", change: func(u *GraphMemoryUserContextConfig) { u.Timeout = "1s" }, field: "timeout"},
		{name: "just below floor timeout", change: func(u *GraphMemoryUserContextConfig) { u.Timeout = "4999ms" }, field: "timeout"},
		{name: "exact floor timeout", change: func(u *GraphMemoryUserContextConfig) { u.Timeout = "5s" }},
		{name: "above floor timeout", change: func(u *GraphMemoryUserContextConfig) { u.Timeout = "10s" }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := graphMemoryBaseConfig()
			cfg.GraphMemory = validEnabledGraphMemory()
			cfg.GraphMemory.UserContext.Enabled = true
			if tc.change != nil {
				tc.change(&cfg.GraphMemory.UserContext)
			}
			err := cfg.validateGraphMemory()
			if tc.field == "" {
				require.NoError(t, err)
			} else {
				require.ErrorContains(t, err, fmt.Sprintf("graph_memory.user_context.%s", tc.field))
			}
		})
	}
}

func TestGraphMemoryUserContextInactiveValidation(t *testing.T) {
	for _, tc := range []struct {
		name         string
		graphEnabled bool
		userEnabled  bool
	}{
		{name: "both disabled"},
		{name: "master disabled", userEnabled: true},
		{name: "user context disabled", graphEnabled: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := graphMemoryBaseConfig()
			cfg.GraphMemory = validEnabledGraphMemory()
			cfg.GraphMemory.Enabled = tc.graphEnabled
			cfg.GraphMemory.UserContext = GraphMemoryUserContextConfig{
				Enabled: tc.userEnabled, UseMessageEmbedding: true, TopN: -1, MessageTopN: -4, CandidateLimit: -2, MaxContextBytes: -3, Timeout: "invalid",
			}
			require.NoError(t, cfg.validateGraphMemory())
		})
	}
}

func TestGraphMemoryUserContextEnvironment(t *testing.T) {
	clearUserContextEnvironment(t)
	t.Setenv("TG_BOT_GRAPHMEMORY_USER_CONTEXT_ENABLED", "true")
	t.Setenv("TG_BOT_GRAPHMEMORY_USER_CONTEXT_USE_MESSAGE_EMBEDDING", "false")
	t.Setenv("TG_BOT_GRAPHMEMORY_USER_CONTEXT_TOP_N", "7")
	t.Setenv("TG_BOT_GRAPHMEMORY_USER_CONTEXT_MESSAGE_TOP_N", "4")
	t.Setenv("TG_BOT_GRAPHMEMORY_USER_CONTEXT_CANDIDATE_LIMIT", "42")
	t.Setenv("TG_BOT_GRAPHMEMORY_USER_CONTEXT_MAX_CONTEXT_BYTES", "4096")
	t.Setenv("TG_BOT_GRAPHMEMORY_USER_CONTEXT_TIMEOUT", "750ms")
	want := GraphMemoryUserContextConfig{
		Enabled: true, TopN: 7, MessageTopN: 4, CandidateLimit: 42, MaxContextBytes: 4096, Timeout: "750ms",
	}
	for _, input := range []string{
		"graph_memory:\n  enabled: false\n",
		`graph_memory:
  enabled: false
  user_context:
    enabled: false
    use_message_embedding: true
    top_n: 2
    message_top_n: 1
    candidate_limit: 10
    max_context_bytes: 512
    timeout: "2s"
`,
	} {
		cfg, err := loadGraphMemoryYAML(t, input)
		require.NoError(t, err)
		require.Equal(t, want, cfg.GraphMemory.UserContext)
	}
}

func clearUserContextEnvironment(t *testing.T) {
	t.Helper()
	for _, key := range []string{
		"TG_BOT_GRAPHMEMORY_USER_CONTEXT_ENABLED",
		"TG_BOT_GRAPHMEMORY_USER_CONTEXT_USE_MESSAGE_EMBEDDING",
		"TG_BOT_GRAPHMEMORY_USER_CONTEXT_TOP_N",
		"TG_BOT_GRAPHMEMORY_USER_CONTEXT_MESSAGE_TOP_N",
		"TG_BOT_GRAPHMEMORY_USER_CONTEXT_CANDIDATE_LIMIT",
		"TG_BOT_GRAPHMEMORY_USER_CONTEXT_MAX_CONTEXT_BYTES",
		"TG_BOT_GRAPHMEMORY_USER_CONTEXT_TIMEOUT",
	} {
		t.Setenv(key, "")
	}
}
