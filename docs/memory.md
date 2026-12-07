# Memory

The bot has several independent forms of memory. Enable each deliberately; enabling graph memory does not compile a Wiki or replace conversation storage.

| Store | Purpose | Persistence |
| --- | --- | --- |
| Conversation context | Per-chat message history, compacted context, and accumulated group messages used for replies. | `data.db` under `db_path`, using bbolt. |
| Graph memory | Extracted entities, relationships, episodes, and embeddings retrieved through graph tools. | Your graph database; asynchronous write admission is journaled in bbolt. |
| Wiki | Chat-specific Markdown knowledge compiled from archived conversation context. | `chat_wiki.wiki_dir` plus compaction archive inputs. |
| Participant context | Selected graph facts injected into an eligible current request. | The injected context is request-only; this path does not save it to conversation history. |

See [Telegram usage](usage.md) for ordinary context and commands, [configuration](configuration.md) for settings, and [operations](operations.md) for backups and recovery.

## Practical example: Wiki memory

Use the Wiki when you want readable, chat-specific knowledge pages compiled from older conversation context. It needs configured model backends, the agent/tool infrastructure, and writable archive and Wiki directories. It does not need Memgraph or an embedding service.

Add this section to an otherwise working configuration:

```yaml
chat_wiki:
  wiki_dir: "./wiki"
  enabled: true
  auto_compile: true
  auto_compile_interval: "60m"
  timeout: "1200s"
  max_files_per_run: 8
  context_window: 200000
```

These are supported keys. `wiki_dir` is the output root; `enabled` and `auto_compile` enable the automatic pipeline. `auto_compile_interval` controls its per-chat cooldown, `timeout` bounds a compilation, `max_files_per_run` limits archive inputs, and `context_window` sets the compilation context budget. The values above match defaults except for the two enable flags, which default to false.

For example, discuss a participant's preferences in a private chat, then continue using the bot normally. When conversation compaction occurs, it commits the shortened history and archives the compacted portion under `./archive/context_<chatID>/`. The automatic Wiki pipeline runs structural lint and compiles new JSONL archives into Markdown under `./wiki/<chatID>/`. It is triggered after compaction and subject to cooldown; the interval is not a promise of compilation every hour.

Once pages exist, ask the bot to query its Wiki about the recorded preferences. The actual `wiki_query` input is:

```json
{"question":"What preferences have been recorded for Alex? Cite the relevant Wiki pages."}
```

The tool obtains the chat ID from the current request, reads `index.md` and referenced pages, and asks an agent to synthesize an answer. Expect an answer grounded in compiled pages, or missing-information feedback if nothing relevant was compiled. Specific page names and answer text depend on compilation; no fixed generated output is guaranteed. Calling `wiki_query` on an empty directory does not create pages or ingest the live conversation.

Preserve the chat Wiki directory, including `_meta.json`, and the context archives. The compiler tracks compiled archive filenames in `_meta.json` after detecting new Markdown pages; if it detects no new pages, those inputs remain eligible for a later attempt. Wiki answers cover compiled knowledge, not the complete transcript. Enabling this feature does not backfill material that has never been archived. Check [tools and agents](tools-and-agents.md) if the model cannot discover `wiki_query` or `wiki_linter`.

## Practical example: local embedder and Memgraph in Docker

Reuse your working local embedding service and Memgraph container. For a new ARM64 CPU embedding service, use the [local embedding deployment example](deployment.md#local-arm64-cpu-embedding-example), then substitute its `http://127.0.0.1:8383/v1` base URL and `bge-m3` served model below when the bot runs on the Docker host. Do not replace a persistent database with the repository's disposable database fixture. Before enabling graph memory, establish:

- The embedding service's OpenAI-compatible base URL, model ID, actual vector width, and optional bearer credential. The client sends `POST /embeddings` relative to that base URL.
- A Memgraph Bolt endpoint reachable from the bot process, its credentials if enabled, and persistent storage for the container's database.
- Existing `models` entries for both graph LLM tiers. Embeddings alone cannot extract entities and facts; graph processing also calls configured LLM backends.

Merge the following into your configuration, preserving existing model and embedder entries. Every angle-bracket value requires replacement. Both zero dimensions are deliberate edit markers and must become the same actual positive width before startup:

```yaml
embedders:
  - name: "local-embedder"
    url: "<local-OpenAI-compatible-embedding-base-URL>"
    model: "<your-local-embedding-model-ID>"
    dimensions: 0 # Replace with the model's actual positive vector width.
    request_timeout: "30s"
    # api_key: "<credential-if-required>"

graph_memory:
  enabled: true
  database_backend: "memgraph"
  bolt:
    uri: "bolt://127.0.0.1:7687" # Bot runs on the Docker host.
    # database: "memgraph"
    username: "test"
    password: "<your-Memgraph-password>"
  vector_dimension: 0 # Replace with the same actual width as above.
  embedder_name: "local-embedder"
  llm_backends:
    default: "<existing-model-name-or-default>"
    small: "<existing-small-model-name>"
```

`embedders[].name` is referenced by `graph_memory.embedder_name`. `url`, `model`, `dimensions`, `request_timeout`, and optional `api_key` configure the embedding client. The URL must be absolute, and dimensions must match `graph_memory.vector_dimension`; the application checks that match. Use a URL ending in `/v1` only if your embedding service exposes its API there.

`database_backend` explicitly selects Memgraph; omission selects FalkorDB. `bolt.uri` accepts direct `bolt://`, `bolt+s://`, or `bolt+ssc://` schemes. Put credentials in `bolt.username` and `bolt.password`, not in the URI; a password without a username is invalid. The optional `bolt.database` defaults to `memgraph` for this provider. Both `llm_backends` values must resolve to configured model names or the supported `default` alias.

The host-run example uses the standard published port 7687 and the `test` user from the supplied Memgraph setup; replace the password with your own credential and confirm the server's authentication settings. If the bot is containerized, loopback means the bot container; use addresses reachable in your actual container network, such as `bolt://memgraph-test:7687` on the same network as that service. See [deployment](deployment.md) for the sanitized persistent Docker example and its authentication caveats. Its version, flags, and mounted paths describe the supplied setup and were not live validated here.

After startup, check logs for successful graph-memory wiring. A wiring failure can leave the bot running without graph tools, so a normal Telegram reply alone does not verify graph readiness.

### Write, wait, then query

In the main conversation, ask the bot to remember a useful fact, for example that Alex prefers tea without sugar. The corresponding `add_memory` arguments are:

```json
{"name":"Alex's tea preference","text":"Alex prefers tea without sugar.","source_description":"Alex's explicit preference in this chat"}
```

`name` and `text` are required strings. `source_description` and `reference_time` are optional; the latter supplies the episode reference timestamp. The chat comes from the current request, not a JSON `chat_id`. Main-conversation and Dreaming scopes are trusted. Delegated leaf and orchestrator sessions gain graph-tool access only when `graph_memory.allow_delegated: true` grants it; the default is false. Cron jobs and Aletheia verification do not gain that access. See [tools and agents](tools-and-agents.md#delegated-subagents).

An accepted result means the full episode payload was committed to the local bbolt journal. Extraction and graph writing happen asynchronously. It does not promise immediate search visibility or exactly-once processing. Each submission receives a fresh UUID; repeatedly submitting the same sentence can duplicate logical memory.

After processing, ask the bot to look up that preference. The fact tool accepts:

```json
{"query":"What does Alex prefer to drink, and how?"}
```

Use that input with `search_memory_facts`; `search_nodes` also takes `{"query":"Alex"}` for entity lookup. Fact search additionally supports `as_of`, `include_invalidated`, and valid/invalid/created-time bounds; consult its current tool schema before supplying temporal filters. Results depend on extraction, matching, caps, and processing success. An empty result immediately after admission does not prove the write was lost. This example does not predict model-generated facts or returned UUIDs.

The active graph toolbox also includes `get_episodes`, `get_episode_entities`, `add_triplet`, `delete_entity_edge`, `delete_episode`, and `delete_entity_node`. Synchronous mutations such as triplet insertion and deletion are not the journaled episode-admission workflow; inspect partial or unknown outcomes before retrying them. Do not use deletion tools to unblock a quarantined journal row. See [operations](operations.md#graph-write-journal-and-manual-reconciliation).

Graph facts persist in Memgraph, while pending-write state persists in `data.db`. Keep both. Disabling graph memory preserves its local journal but stops construction and journal processing. Changing the embedding model or vector width is not a documented automatic migration of existing graph vectors.

## Example graph configuration

This example shows explicit journal, search, and participant-context settings alongside the local BGE-M3 and Memgraph services. It is an illustration, not recommended tuning or a benchmarked preset; these values are not all application defaults. Merge it into a working configuration, preserving other entries:

```yaml
embedders:
  - name: "bge-m3"
    url: "http://127.0.0.1:8383/v1"
    model: "bge-m3"
    dimensions: 1024
    request_timeout: "30s"

graph_memory:
  enabled: true
  allow_delegated: false
  database_backend: "memgraph"
  bolt:
    database: "memgraph"
    uri: "bolt://127.0.0.1:7687"
    username: "test"
    password: "REPLACE_MEMGRAPH_PASSWORD"
  vector_dimension: 1024
  embedder_name: "bge-m3"
  llm_backends:
    default: "graph-backend"
    small: "graph-backend"
  journal:
    worker_concurrency: 4
  search:
    fusion:
      method: "smooth_rrf"
      rank_constant: 5
      bm25_weight: 1
      cosine_weight: 1
      bm25_temperature: 1.0
      cosine_temperature: 0.05
    node_min_cosine_score: 0.75
    facts_min_cosine_score: 0.75
    node_min_bm25_score: 0
    facts_min_bm25_score: 0
    reranker_min_score: 0.001
  user_context:
    enabled: true
    use_message_embedding: true
```

Replace the password and ensure `graph-backend` names an existing `models[].name`; both tiers may use the same configured backend. The example uses standard Bolt port 7687 and host-loopback addresses. The `bge-m3` embedder registry name must match `embedder_name`. The declared 1024 dimensions must match the service's actual output and the graph's existing vectors; changing these settings does not migrate stored vectors.

The cosine floors use normalized scores `(1 + raw cosine) / 2`; passing lexical matches can still qualify independently. Zero BM25 floors disable lexical filtering. No reranker is configured here, so `reranker_min_score` is ignored and produces a startup warning; it only applies after a matching `reranker_name` and root `rerankers` entry are configured. See [graph search settings](configuration.md#graph-search) for defaults, constraints, and score units.

Participant context retrieves existing graph facts for eligible requests; it does not ingest every incoming message. Its remaining limits inherit defaults. See the [participant-context example below](#optional-automatic-participant-context) for prerequisites and behavior.

## Optional automatic participant context

Once graph memory works, enable its separate retrieval gate if you want facts added automatically to eligible user requests:

```yaml
graph_memory:
  # Merge with the graph settings above; do not replace them.
  user_context:
    enabled: true
    use_message_embedding: true
    top_n: 5
    message_top_n: 3
    candidate_limit: 30
    max_context_bytes: 2048
    timeout: "30s"
```

The feature defaults to disabled. It retrieves nickname facts and, with `use_message_embedding`, topical facts for messages longer than five words. `top_n` and `message_top_n` cap the two selected pools; `candidate_limit` limits candidates per pool; `max_context_bytes` bounds the complete injected XML and separator. `timeout` covers retrieval and must be at least `5s` when enabled.

It applies to eligible private, reply, or mention messages with a matching chat ID and username, excluding non-main tool scopes. Facts are escaped and inserted into the current request only. This feature retrieves existing graph information; it is not automatic ingestion of every incoming message. [Dreaming](scheduled-tasks.md#dreaming) is a separate scheduled capture and maintenance workflow.

These examples were checked against source, not run against live Telegram, embedding, Wiki, or database services. For initial setup, use [getting started](getting-started.md); all guides are indexed in the [documentation home](README.md).
