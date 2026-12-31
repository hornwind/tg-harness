# Configuration Management

This package provides a centralized configuration management system for the Telegram bot application. It uses Viper for configuration loading and provides thread-safe access to configuration values from anywhere in the program.

## Delegation limits

`delegate_task.max_depth` is a nonnegative integer. The default of 1 allows one parent-to-child edge. Set 0 to disable delegation or 2 to allow a grandchild. Every isolated task, live fork or isolated fallback consumes one edge. `delegate_task.timeout` defaults to 70m with a 60m floor. Synchronous parents hold their pool workers while waiting, so nested work can time out under saturation.

## Features

- **Centralized Configuration**: Single source of truth for all application settings
- **Thread-Safe Access**: Safe concurrent access to configuration values
- **Multiple Sources**: Support for config files, environment variables, and command-line flags
- **Type Safety**: Strongly typed configuration structure
- **Validation**: Built-in configuration validation
- **Global Access**: Access configuration from anywhere in the program

## Usage

### Basic Usage

```go
import "github.com/hornwind/tg-harness/pkg/config"

// Get configuration (thread-safe)
cfg := config.GetConfig()
if cfg != nil {
    log.Printf("Log level: %s", cfg.LogLevel)
    log.Printf("Database path: %s", cfg.DBPath)
}
```

### Safe Configuration Access

```go
// Check if config is initialized
if config.IsInitialized() {
    cfg := config.GetConfig()
    // Use configuration
}

// Or use MustGetConfig if you're certain config is initialized
// This will panic if config is not initialized
cfg := config.MustGetConfig()
```

### Configuration Sources

The configuration can be loaded from multiple sources in order of precedence:

1. **Command-line flags** (highest priority)
2. **Environment variables** (prefixed with `TG_BOT_`)
3. **Configuration file** (YAML format)
4. **Default values** (lowest priority)

### Configuration File

Configuration files accept canonical `snake_case` keys only; older spellings are not aliases. For example, rename `tgToken` to `tg_token` and `graphmemory.backends` to `graph_memory.llm_backends`. See [config-template.yaml](../../config-template.yaml) for the current schema.

Create a `config.yaml` file in your project root:

```yaml
log_level: "info"
tg_token: "your-telegram-token"
db_path: "./data"
openai_api_key: "your-openai-api-key"
main_system_prompt_file_path: "./prompts/system.txt"
greet_prompt: "Hello! I'm your AI assistant."
cooldown_answer_prompt: "Please wait before asking another question."
reply_answer_prompt: "Here's my response:"

models:
  - name: "gpt-4"
    api_key: "gpt-4-key"
    model: "gpt-4"
    max_tokens: 4096
    temperature: 0.7
    top_p: 0.9
    frequency_penalty: 0.0
    presence_penalty: 0.0

example_dialogue:
  - username: "user1"
    role: "user"
    text: "Hello, how are you?"
  - username: "assistant"
    role: "assistant"
    text: "I'm doing well, thank you for asking!"
```

### Environment Variables

Set environment variables with the `TG_BOT_` prefix:

```bash
export TG_BOT_LOG_LEVEL="debug"
export TG_BOT_TG_TOKEN="your-telegram-token"
export TG_BOT_DB_PATH="./data"
export TG_BOT_OPENAI_API_KEY="your-openai-api-key"
```

The four variables above are explicitly bound and retain these spellings. Graph-memory overrides also retain the explicit `TG_BOT_GRAPHMEMORY...` names documented below. Other automatic environment names follow canonical configuration paths, with underscores preserved; do not rely on compact spellings such as `TG_BOT_LOGLEVEL`.

### Command-Line Flags

```bash
./tg-bot --log-level=debug --token=your-token --db-path=./data --openai-api-key=your-key
```

## Configuration Structure

```go
type Config struct {
    // Logging configuration
    LogLevel string `yaml:"log_level"`

    // Telegram configuration
    TgToken string `yaml:"tg_token"`

    // Database configuration
    DBPath string `yaml:"db_path"`

    // AI Models configuration
    Models []ModelConfig `yaml:"models"`

    // OpenAI configuration
    OpenAIAPIKey             string `yaml:"openai_api_key"`
    MainSystemPromptFilePath string `yaml:"main_system_prompt_file_path"`
    GreetPrompt              string `yaml:"greet_prompt"`
    CooldownAnswerPrompt     string `yaml:"cooldown_answer_prompt"`
    ReplyAnswerPrompt        string `yaml:"reply_answer_prompt"`

    // Example dialogue configuration
    ExampleDialogue []Message `yaml:"example_dialogue"`
}
```

## Admin Users Configuration (`admin_users`)

`admin_users` lists the Telegram user IDs that may run admin-only commands. It is a sibling of `allow_users` and is loaded from the configuration file exactly like the allow lists: there is no command-line flag and no dedicated environment-variable binding. An absent key yields an empty list.

Every entry must be a positive integer (Telegram user IDs are positive). Every entry must also appear in `allow_users`; a configured admin outside `allow_users` is a configuration error, and the bot refuses to start, naming the offending IDs and the violated rule. A non-positive entry refuses startup the same way.

```yaml
allow_users:
  - 123456789
  - 987654321
admin_users:
  - 123456789
```

An absent or empty `admin_users` is a valid configuration, but every admin command is then denied for every sender: with `/ping` currently the only admin command, an empty list leaves the health probe unreachable by anyone. Keep at least one admin configured while you rely on that probe.

Changes take effect only after a process restart; there is no runtime reload. Admin IDs appear in the startup configuration dump alongside the allowed users and groups. Command-menu reconciliation, group migration, and rollback procedures are covered in `features/admin-commands/docs/operator-notes.md`.

## Graph Memory Configuration (`graph_memory`)

The `graph_memory` section configures the durable graph-memory journal and the five graph tools. It is disabled by default, and the tools are main-conversation-only by default: set `graph_memory.allow_delegated` to let `delegate_task` subagents and orchestrator sessions see and run them too. When `graph_memory.enabled` is false, the bot constructs no memory service, registers no graph tools, scans no journal buckets, and creates none; existing journal data is preserved untouched. Enabling the section requires the selected provider's endpoint (`addr` for FalkorDB, `bolt.uri` for a Bolt provider), both backend tier names, and an embedder reference to resolve against the rest of the configuration. FalkorDB is the default provider, so a pre-existing configuration needs no new keys.

```yaml
graph_memory:
  enabled: true
  addr: "localhost:6379"
  connect_timeout: "5s"
  llm_backends:
    default: "gpt-4"
    small: "gpt-4-mini"
  embedder_name: "local-embedder"
  journal:
    retry_base: "1m"
    max_attempts: 3
  entity_types:
    custom:
      - name: "location"
        description: "Places the character visits or mentions"
    excluded:
      - "Entity"
```

The example overrides two journal keys and one entity-type group; every other setting keeps its default. An enabled section also requires the remaining driver timeouts and a positive `vector_dimension` matching the embedder. FalkorDB authentication takes either a username and password or none, as the server demands.

### Connection and engine keys

| Key | Type | Default | Meaning |
|-----|------|---------|---------|
| `graph_memory.enabled` | bool | `false` | Master switch; when false nothing is constructed or scanned |
| `graph_memory.allow_delegated` | bool | `false` | When true, `delegate_task` subagents and orchestrator sessions also see and run the graph tools; when false they run only in the main conversation and the nightly maintenance pass. Cron and wiki agents are never included. While `graph_memory.enabled` is false no graph tools are registered, so the key changes nothing the model can call |
| `graph_memory.database_backend` | string | `falkordb` | Storage provider: exactly `falkordb`, `memgraph`, or `neo4j` (case-sensitive); empty means the legacy default `falkordb` |
| `graph_memory.single_episode_extraction` | string | `separate` | Single-episode extraction mode: exactly `separate` or `combined_english` (case-sensitive); empty resolves to `separate`. Experimental — see the extraction-mode note below. |
| `graph_memory.addr` | string | `localhost:6379` | FalkorDB address; used only by the `falkordb` provider |
| `graph_memory.username` | string | empty | Optional FalkorDB username; used only by the `falkordb` provider |
| `graph_memory.password` | string | empty | Optional FalkorDB password; used only by the `falkordb` provider |
| `graph_memory.bolt.uri` | string | empty | Bolt server address, e.g. `bolt://localhost:7687`; required when an enabled `memgraph` or `neo4j` provider is selected |
| `graph_memory.bolt.database` | string | empty | Logical database for the Bolt provider; empty resolves to `memgraph` or `neo4j` per provider at construction |
| `graph_memory.bolt.username` | string | empty | Bolt username; empty with an empty password selects no authentication |
| `graph_memory.bolt.password` | string | empty | Bolt password; requires `bolt.username` |
| `graph_memory.connect_timeout` | duration | `5s` | FalkorDB connect timeout; also bounds Bolt connection establishment |
| `graph_memory.read_timeout` | duration | `30s` | FalkorDB socket read timeout only; Bolt operations are bounded by contexts and `query_timeout` |
| `graph_memory.write_timeout` | duration | `30s` | FalkorDB socket write timeout only; Bolt operations are bounded by contexts and `query_timeout` |
| `graph_memory.query_timeout` | duration | `60s` | Per-statement query bound (FalkorDB server-side; also the ceiling for Bolt query/transaction bounds) |
| `graph_memory.vector_dimension` | int | `1024` | Must equal the referenced embedder's dimensions |
| `graph_memory.metric` | string | `cosine` | Vector metric; only `cosine` or empty is supported |
| `graph_memory.llm_backends.default` | string | none | Default-tier backend name; required when enabled |
| `graph_memory.llm_backends.small` | string | none | Small-tier backend name; required when enabled |
| `graph_memory.language_instruction` | string | built-in English instruction | Instruction appended to the end of the system message of every live extraction call; a configured non-empty value replaces the built-in default wholesale, and explicit empty appends nothing |
| `graph_memory.embedder_name` | string | none | Embedder reference; required when enabled, must match an `embedders` entry |
| `graph_memory.reranker_name` | string | empty | Optional cross-encoder reranker reference; must match a `rerankers` entry when set; empty disables reranking |

Backend tier values must name a `models[].name` entry or the implicit `default` alias (which aliases the first configured model).

The built-in `graph_memory.language_instruction` asks the model to write all extracted information - entity names, facts, summaries, and attribute values - in English, keeping proper names, product names, and identifiers exactly as written. A non-empty configured value replaces that default wholesale; the two texts are never concatenated. Configuring a source-language-preserving instruction is the supported way to neutralize the English default without a code change. An explicit `language_instruction: ""` loads as empty and appends nothing, leaving the system message unchanged.

### Extraction mode (`graph_memory.single_episode_extraction`)

Experimental; validated only for English-source episodes via the dedicated gate. Do not enable for mixed-language bot traffic — custom instructions win on conflict and would force non-English episodes to English.

When set to `combined_english`, single-episode extraction for text episodes replaces the two separate entity and edge extraction calls with one combined call. The mode is validated only through the dedicated English gate (`tests/graphtools-e2e`), not for general traffic. Inside the combined call, the fixed English custom instructions take priority over the preceding template rules on conflict, which is why enabling the mode for non-English episodes would force their extracted facts to English. Behavioral rollback is `single_episode_extraction: separate` or removing the key; no code change is needed.

### Model capability: native json_schema (`models[].json_schema_response_format`)

`models[].json_schema_response_format` is a per-model capability flag, default `false`. When it is `true`, graphmemory structured calls routed to that model use the native `json_schema` per-call response format: the serialized schema rides the request's `response_format` payload verbatim and no schema framing is appended to the messages. When it is `false` or omitted, the adapter uses the schema-as-prompt fallback: the serialized schema is appended to the final message, wrapped by the fixed "Respond with a JSON object" format plus the fixed anti-echo preamble. The fallback composition is deterministic for a given schema, and that byte stability is the contract the gate's framing comparison relies on.

The capability is per model, so moving one model entry between the two framings requires no code change. Disabling it on a model that honors native `json_schema` poorly is the rollback lever; the existing correction retry covers transient malformed responses in either framing.

The live gate's deployed config is `bin/config-agent.yaml`, loaded by the harness through `defaultConfigPath` in `tests/graphtools-e2e/main.go`. That file's entire `ds-flash-graph` model entry is commented out and both graph-memory tiers bind `glm-flash`; enabling the capability for the extraction model means the operator uncomments that entry and sets `json_schema_response_format` on it before the gate run. The file contains secrets, so this documentation refers to the path and key only and never reproduces its contents.

The harness records the framing each configured model will use: per-model provenance rows derive the mode from the same `ModelConfig.JSONSchemaResponseFormat` flag and label it with the `schemaFramingNative` (native json_schema) or `schemaFramingPrompt` (schema-as-prompt) value. The gate's framing comparison reuses the provenance's default-tier row (derived from the same flag) to join measured recall to the framing that produced it.

### Provider selection

`graph_memory.database_backend` selects the storage provider. Only the selected provider's connection fields are read: when `database_backend` selects one provider, the other provider's connection fields are ignored, so a copied legacy `addr` is not a Bolt endpoint and `bolt.*` settings never reach FalkorDB.

Legacy FalkorDB configuration (no `database_backend` key; still valid and unchanged):

```yaml
graph_memory:
  enabled: true
  addr: "localhost:6379"
  username: "graph"
  password: "secret"
```

Memgraph:

```yaml
graph_memory:
  enabled: true
  database_backend: memgraph
  bolt:
    uri: "bolt://localhost:7687"
    database: "memgraph"
    username: ""
    password: ""
```

Neo4j:

```yaml
graph_memory:
  enabled: true
  database_backend: neo4j
  bolt:
    uri: "bolt+s://neo4j.example:7687"
    database: "neo4j"
    username: "neo4j"
    password: "secret"
```

Only direct `bolt://`, `bolt+s://`, and `bolt+ssc://` addresses are accepted. `neo4j://` routing schemes are rejected (routing is unsupported), as are credentials embedded in the URI; set `bolt.username` and `bolt.password` instead. `bolt+s://` verifies the server certificate against the system CA, while `bolt+ssc://` is an explicit choice to trust a self-signed certificate. An empty `bolt.database` resolves to `memgraph` for Memgraph and `neo4j` for Neo4j at construction.

### Journal keys (`graph_memory.journal`)

| Key | Type | Default | Meaning |
|-----|------|---------|---------|
| `graph_memory.journal.worker_concurrency` | int | `4` | Cross-chat journal workers |
| `graph_memory.journal.retry_base` | duration | `30s` | Exponential backoff base between engine attempts |
| `graph_memory.journal.retry_cap` | duration | `10m` | Backoff ceiling |
| `graph_memory.journal.max_attempts` | int | `5` | Maximum engine attempts per journal job |
| `graph_memory.journal.job_timeout` | duration | `15m` | Per-job engine call timeout |
| `graph_memory.journal.drain_grace` | duration | `30s` | Shutdown drain window before contexts are canceled |
| `graph_memory.journal.per_chat_limit` | int | `128` | Retained journal rows per chat |
| `graph_memory.journal.global_limit` | int | `4096` | Retained journal rows across all chats |
| `graph_memory.journal.max_entry_bytes` | int | `65536` | Maximum encoded journal row size in bytes |

### Tool input caps (`graph_memory.tools`)

| Key | Type | Default | Meaning |
|-----|------|---------|---------|
| `graph_memory.tools.max_raw_args_bytes` | int | `65536` | Maximum raw tool-argument JSON size in bytes |
| `graph_memory.tools.max_name_bytes` | int | `256` | Maximum episode name size in bytes |
| `graph_memory.tools.max_text_bytes` | int | `32768` | Maximum episode text size in bytes |
| `graph_memory.tools.max_source_description_bytes` | int | `2048` | Maximum source description size in bytes |
| `graph_memory.tools.max_query_bytes` | int | `2048` | Maximum search query size in bytes |

### Entity type keys (`graph_memory.entity_types`)

| Key | Type | Default | Meaning |
|-----|------|---------|---------|
| `graph_memory.entity_types.custom` | list of `{name, description}` | empty list | Custom entity types carried into extraction |
| `graph_memory.entity_types.excluded` | list of strings | empty list | Entity types excluded from extraction; each entry must be the built-in `Entity` or a configured custom name |
| `graph_memory.entity_types.max_name_bytes` | int | `64` | Maximum custom type name size in bytes |
| `graph_memory.entity_types.max_description_bytes` | int | `4096` | Maximum custom type description size in bytes |

### Search keys (`graph_memory.search`)

| Key | Type | Default | Meaning |
|-----|------|---------|---------|
| `graph_memory.search.node_cap` | int | `10` | `search_nodes` result cap |
| `graph_memory.search.facts_cap` | int | `20` | `search_memory_facts` result cap |
| `graph_memory.search.overfetch_factor` | int | `3` | Fact over-fetch factor; the candidate window is the facts cap times this factor |
| `graph_memory.search.episodes_default_limit` | int | `10` | `get_episodes` default limit |
| `graph_memory.search.episodes_max_limit` | int | `50` | `get_episodes` hard cap; larger requests clamp and report truncation |
| `graph_memory.search.result_budget_bytes` | int | `16384` | Encoded byte budget applied to complete search result envelopes |
| `graph_memory.search.node_min_cosine_score` | optional float | inherited normalized `0.6` | `search_nodes` cosine floor on the normalized `[0, 1]` scale |
| `graph_memory.search.facts_min_cosine_score` | optional float | inherited normalized `0.6` | `search_memory_facts` cosine floor on the normalized `[0, 1]` scale |
| `graph_memory.search.node_min_bm25_score` | float | `0` | `search_nodes` lexical floor in the selected provider's score units |
| `graph_memory.search.facts_min_bm25_score` | float | `0` | `search_memory_facts` lexical floor in the selected provider's score units |
| `graph_memory.search.reranker_min_score` | optional float | none (no floor) | Cross-encoder reranker floor in sigmoid probability units `[0, 1]`; applied only while a reranker is enabled |

Cosine floors use the normalized cosine scale `(1 + raw cosine) / 2`, in `[0, 1]`. Omission inherits the builtin recipe floor, normalized `0.6`; an explicit `0` is a real floor that admits only candidates strictly above zero. Configured values reach the search engine unchanged. A BM25 value of `0` disables the lexical floor, and a positive value requires a score strictly above the floor in the selected provider's score units. The reranker floor is a sigmoid probability in `[0, 1]`, and a candidate survives only at or above it. Cosine and reranker values must be finite and within `[0, 1]`; BM25 values must be finite and nonnegative.

Configuration files written for the earlier raw-cosine contract must be rewritten to normalized values. A raw value that already lies within `[0, 1]` is silently reinterpreted as normalized, so the change is not detectable at load time; rewriting deployed values is a documentation and release-note obligation, and no migration code runs. Keep the prior raw values with the release record: reverting to the earlier contract restores the deployed configuration to those prior values, and no load-time conversion performs that restore. The relevance-floors knowledge-base article records the normalized contract and marks the raw-unit guidance as superseded.

Each channel applies its own admission rule before reciprocal rank fusion. A candidate qualifies through either passing channel, so tightening the cosine floor still permits passing lexical matches. BM25 scores depend on the provider and corpus. Provider-window score logs retain their existing meaning and can include lexical candidates removed by the configured floor. The existing bounded candidate windows remain in effect.

The following is an explicit trial configuration to calibrate on the deployed provider and embedder. The cosine values are normalized and the values are provisional. Restart the bot after changing these settings.

```yaml
graph_memory:
  search:
    node_min_cosine_score: 0.6
    facts_min_cosine_score: 0.6
    node_min_bm25_score: 1.0
    facts_min_bm25_score: 1.0
```

Environment overrides use `TG_BOT_GRAPHMEMORY_SEARCH_NODE_MIN_COSINE_SCORE`, `TG_BOT_GRAPHMEMORY_SEARCH_FACTS_MIN_COSINE_SCORE`, `TG_BOT_GRAPHMEMORY_SEARCH_NODE_MIN_BM25_SCORE`, and `TG_BOT_GRAPHMEMORY_SEARCH_FACTS_MIN_BM25_SCORE`. For example, `export TG_BOT_GRAPHMEMORY_SEARCH_NODE_MIN_COSINE_SCORE=0.6` sets the node cosine floor on the normalized scale.

### Hybrid fusion (`graph_memory.search.fusion`)

This selects fusion for `search_nodes`, `search_memory_facts`, and their cross-encoder seed order. The default below preserves the existing RRF result ordering exactly; other methods are experimental choices, not calibrated relevance scores.

```yaml
graph_memory:
  search:
    fusion:
      method: rrf
      rank_constant: 0
      bm25_weight: 1.0
      cosine_weight: 1.0
      bm25_temperature: 1.0
      cosine_temperature: 1.0
      normalization: minmax
      power: 1.0
```

| Key | Default | Used by | Meaning |
|-----|---------|---------|---------|
| `method` | `rrf` | all | `rrf`, `softmax`, `smooth_rrf`, `linear`, `power`, or `exponential` |
| `rank_constant` | `0` | `rrf`, `smooth_rrf` | Finite, nonnegative one-based RRF offset `c`; `0` gives `1/rank` and matches the current formula |
| `bm25_weight` | `1` | all | Finite, nonnegative BM25 channel weight |
| `cosine_weight` | `1` | all | Finite, nonnegative cosine channel weight |
| `bm25_temperature` | `1` | `softmax`, `smooth_rrf`, `exponential` | Finite, positive temperature for BM25 score differences/rank discount |
| `cosine_temperature` | `1` | `softmax`, `smooth_rrf`, `exponential` | Finite, positive temperature for cosine score differences/rank discount |
| `normalization` | `minmax` | `linear` | `minmax` or `l2` normalization of each channel's scores |
| `power` | `1` | `power` | Finite, positive rank exponent `p` |

`rrf` sums `weight / (c + one_based_rank)`; `power` sums `weight * rank^-p`; `exponential` sums `weight * exp(-(rank-1)/temperature)`. `softmax` applies a per-channel softmax to candidate scores and combines them as a weighted mean. `linear` normalizes each channel's scores and combines them as a weighted mean. Both means divide by the sum of configured positive weights. `smooth_rrf` combines weighted reciprocal soft-ranks; its pairwise comparisons cost quadratic time in each candidate-list length. Softmax outputs are list-relative weights, not calibrated relevance probabilities; a one-candidate list receives weight 1.

Weights must be finite and nonnegative, with at least one positive weight; a zero-weight channel is excluded. A candidate missing from a channel receives zero contribution, which is not a measured score of zero; for softmax and linear, the configured positive-weight denominator remains in effect. `softmax`, `linear`, and `smooth_rrf` deduplicate repeated UUIDs within each channel by keeping the maximum score and first-seen position. `rrf`, `power`, and `exponential` preserve candidate occurrences, so repeats also occupy rank positions. BM25 scores use provider-specific units, while cosine scores are normalized to `[0,1]`; softmax and smooth-RRF temperatures are independent by channel. Explicit fusion is limited to node/fact RRF or cross-encoder recipes; other scopes or rerankers return a validation error. The cross-encoder minimum applies after reranking, not to its fusion seed. Channel admission floors, group/time filters, and result caps remain separate.

Environment overrides bind explicitly: `TG_BOT_GRAPHMEMORY_SEARCH_FUSION_METHOD`, `TG_BOT_GRAPHMEMORY_SEARCH_FUSION_RANK_CONSTANT`, `TG_BOT_GRAPHMEMORY_SEARCH_FUSION_BM25_WEIGHT`, `TG_BOT_GRAPHMEMORY_SEARCH_FUSION_COSINE_WEIGHT`, `TG_BOT_GRAPHMEMORY_SEARCH_FUSION_BM25_TEMPERATURE`, `TG_BOT_GRAPHMEMORY_SEARCH_FUSION_COSINE_TEMPERATURE`, `TG_BOT_GRAPHMEMORY_SEARCH_FUSION_NORMALIZATION`, and `TG_BOT_GRAPHMEMORY_SEARCH_FUSION_POWER`.

### Cross-encoder reranker (`rerankers`)

The optional `rerankers` root section lists cross-encoder reranker providers, configured exactly like `embedders`. When `graph_memory.reranker_name` names an entry, `search_nodes` and `search_memory_facts` rerank their candidate windows through that provider; when the name is empty or omitted, behavior is unchanged and nothing is constructed.

| Key | Type | Default | Meaning |
|-----|------|---------|---------|
| `rerankers[].name` | string | none | Unique registry key referenced by `graph_memory.reranker_name` |
| `rerankers[].url` | string | none | Absolute reranker base URL; the request goes to `<url>/rerank` |
| `rerankers[].api_key` | string | empty | Bearer token; empty sends no auth header; never logged |
| `rerankers[].model` | string | none | Model id sent to the endpoint, e.g. `bge-reranker-v2-m3-q8_0` |
| `rerankers[].protocol` | string | `tei` | Wire protocol: exactly `tei` or `llamacpp`; omitted or empty means `tei` |
| `rerankers[].request_timeout` | duration | none | Positive bound for one whole rerank round trip, e.g. `30s` |

```yaml
rerankers:
  - name: bge-m3-reranker
    url: "http://192.168.66.77:8181"
    api_key: reranker
    model: "bge-reranker-v2-m3-q8_0"
    protocol: llamacpp
    request_timeout: "30s"
graph_memory:
  reranker_name: bge-m3-reranker
  search:
    reranker_min_score: 0.001
```

Score units and the floor. Both protocols deliver scores on one shared unit: the TEI adapter passes endpoint scores through, and the llama.cpp adapter sigmoid-normalizes its raw logits in the client, so `reranker_min_score` is always a probability in `[0, 1]`. The floor comparator is INCLUSIVE: a candidate survives when its score is greater than or equal to the floor. This differs from the cosine and BM25 admission floors, which require a score strictly above the floor. Omitting `reranker_min_score` (or setting it explicitly to `0`) applies no floor. The floor applies only to reranker scores after reranking; it never filters the reciprocal-rank-fusion seed pool. Setting `reranker_min_score` while `graph_memory.reranker_name` is empty logs a startup warning and the value is ignored.

Provisional trial floor. `0.001` (approximately raw logit `-6.9` on the deployed bge-reranker-v2-m3) is a PROVISIONAL, UNCALIBRATED trial value: live probes observed irrelevant pairs near logit `-11` and relevant pairs between `-6.5` and `+2.9`, but no labeled evaluation has calibrated this threshold yet. Treat it as a starting point for the floor-recalibration work, not a tuned setting.

Rerank window. With the current `maxRerankRunes` value of `0`, cumulative rune-budget admission is disabled. The hard cap of 30 documents still applies. When `maxRerankRunes` is positive, candidates are admitted in fused seed order under a shared rune budget covering the query once and admitted document texts; the first candidate is always admitted even if it exceeds the budget. Node cross-encoder documents contain the entity name and, when nonblank, its summary separated by a newline; a blank summary leaves the name unchanged. Fact cross-encoder documents remain the fact text. Longer node summaries can reduce how many later candidates fit under a positive rune budget. Under the reranker, `scan_limited` in the `search_memory_facts` envelope reports the engine's rerank-window truncation (budget, cap, or floor dropped candidates) instead of the legacy full-window count comparison.

Environment overrides. The two scalar keys bind explicitly: `TG_BOT_GRAPHMEMORY_RERANKER_NAME` and `TG_BOT_GRAPHMEMORY_SEARCH_RERANKER_MIN_SCORE`. The `rerankers` list entries are file-only, exactly like `embedders`; they have no environment override. A `reranker_enabled` key in YAML is deliberately ignored: enablement is derived at startup from the resolved reranker, never decoded from configuration.

### Validation

Validation runs in two tiers. On every load, disabled or not: duration strings must parse; integer settings must be non-negative; `graph_memory.journal.retry_cap` must be at least `graph_memory.journal.retry_base`; `graph_memory.search.episodes_default_limit` must not exceed `graph_memory.search.episodes_max_limit`; `graph_memory.search.facts_cap` times `graph_memory.search.overfetch_factor` must stay inside the candidate-limit bound; `database_backend` must be empty or one of the three provider names; `bolt.password` requires `bolt.username`; a nonempty `bolt.uri` must be a direct, credential-free Bolt address; a nonempty `bolt.database` must contain no control characters; `rerankers` entries must be structurally valid with unique names, an absolute URL, a nonempty model, a positive duration, and a protocol of `tei` or `llamacpp`; and `graph_memory.search.reranker_min_score` must be a finite probability in `[0, 1]`. These checks perform no I/O, so a malformed section fails the load even while disabled. When the section is enabled, durations and integers must additionally be positive, the required references must resolve (the selected provider's endpoint, both backend tiers, embedder, and a nonempty `reranker_name` against the `rerankers` list), and `graph_memory.search.result_budget_bytes` must at least hold the minimal empty result envelope.

Semantic entity-type checks (safe labels, unique names, the reserved built-in `Entity` label, byte caps, known exclusions) run at engine construction, not at configuration validation: a bad entity-type list fails service startup with a validation error, not config load.

All byte caps are exact UTF-8 byte counts. They bound size only; they do not sanitize copied text and are not an injection defense.

## Best Practices

1. **Always check if config is initialized** before using it
2. **Use the safe access methods** (`GetConfig()`) in most cases
3. **Use `MustGetConfig()`** only when you're certain the config is initialized
4. **Validate configuration** before using it in critical operations
5. **Keep sensitive information** (tokens, keys) in environment variables
6. **Use configuration files** for non-sensitive, application-specific settings

## Thread Safety

The configuration system is designed to be thread-safe:

- `GetConfig()` uses read locks for safe concurrent access
- `SetConfig()` uses write locks for safe initialization
- Configuration values are immutable after initialization

## Error Handling

```go
// Initialize configuration
cfg, err := config.InitConfig(cmd)
if err != nil {
    log.Fatalf("Failed to initialize configuration: %v", err)
}

// Use configuration with validation
if cfg.TgToken == "" {
    log.Fatal("Telegram token is required")
}
```

## Examples

See `example_usage.go` for complete examples of how to use the configuration system in different scenarios.
