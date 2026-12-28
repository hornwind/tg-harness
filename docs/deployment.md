# Deployment

The repository supports a host Go build and an arm64 build-container workflow. It does not supply a complete bot runtime Compose deployment. Start with [getting started](getting-started.md), then add only the services you enable.

## Bot process on a host

Build with the Go version in [go.mod](../go.mod), CGO enabled, and libvips/GLib development dependencies available:

```sh
make build
./bin/openai-tgbot --config ./config.yaml
```

The binary also needs its native shared libraries on the runtime host. A process supervisor should preserve the configured working directory, provide access to credentials, grant write access to data directories, and account for termination behavior. The router has teardown logic, but the CLI signal-to-context handler is commented out; SIGINT/SIGTERM draining is not established by that teardown code. Do not start multiple processes against the same bbolt file.

For native arm64 builds, [docker-build-arm64.sh](../docker-build-arm64.sh) uses [Dockerfile.arm64](../Dockerfile.arm64) as a build environment. The image mounts source under `/work` and writes a compiled binary under `/out`. It is not a ready-to-run bot image. Inspect the script before running it, including its host mounts and platform requirements.

## External service requirements

| Feature | External dependency |
| --- | --- |
| Basic chat | Telegram Bot API and an OpenAI-compatible model endpoint. |
| Graph memory | A supported graph database, an embedding endpoint, and configured model backends; optional reranker. |
| [Shell in a Docker container](cri-dockerd.md) | Docker Engine and cri-dockerd on the bot host. |
| MCP | Each configured executable and its own dependencies, credentials, and network access. |
| Wiki, cron, Dreaming | Configured model backends and writable local files; Dreaming additionally uses graph memory for its graph phase. |

Local embedding and Memgraph services can be reused. They are configured independently: the embedding endpoint goes in `embedders[].url`, while the graph address goes in `graph_memory.bolt.uri`.

## Memgraph and a local embedder

The practical graph setup is in [Memory](memory.md). Its configuration needs:

- `graph_memory.database_backend: "memgraph"` and a direct `bolt://`, `bolt+s://`, or `bolt+ssc://` URI.
- An `embedders` entry with `name`, absolute OpenAI-compatible `url`, `model`, positive `dimensions`, and positive `request_timeout`; `api_key` carries the endpoint credential when needed.
- `graph_memory.embedder_name` matching that entry and `graph_memory.vector_dimension` matching the actual returned vector width.
- Both `graph_memory.llm_backends.default` and `.small` naming configured model backends, plus `graph_memory.enabled: true`.

For a bot process on the host, a local Memgraph container published on loopback can use `bolt://127.0.0.1:7687`. The embedding example below uses `http://127.0.0.1:8383/v1`. If you place the bot in your own container, loopback points to that container; configure reachable service addresses accordingly.

### Local ARM64 CPU embedding example

This example adapts the supplied working Text Embeddings Inference setup for an ARM64 CPU host. The image tag is specific to ARM64; it is not an amd64 setup. Save the following separately as `embedder.compose.yaml`:

```yaml
services:
  text-embeddings:
    image: ghcr.io/huggingface/text-embeddings-inference:cpu-arm64-1.9
    networks: [inference]
    ports:
      - "127.0.0.1:8383:80"
    environment:
      MODEL_ID: raludi/bge-m3-onnx-int8
      SERVED_MODEL_NAME: bge-m3
    volumes:
      - models:/data
    restart: unless-stopped
    logging:
      driver: json-file
      options:
        max-size: "10m"
        max-file: "3"
volumes:
  models:
networks:
  inference:
    driver: bridge
```

Start it with:

```sh
docker compose -f embedder.compose.yaml up -d
```

The first start downloads the model. The Docker-managed `models` volume keeps the model cache between container replacements; preserve it to avoid downloading again. Wait for model loading to complete before using the endpoint. This example publishes only on host loopback and sets no container memory limit.

For a bot process running on that host, merge this entry into its configuration, preserving any other embedders:

```yaml
embedders:
  - name: "local-embedder"
    url: "http://127.0.0.1:8383/v1"
    model: "bge-m3"
    dimensions: 1024
    request_timeout: "30s"
```

The configured base URL makes the client send `POST /v1/embeddings`; `model` matches `SERVED_MODEL_NAME`. The supplied BGE-M3 example declares 1024 dimensions; confirm the service returns that width and use the same value for `graph_memory.vector_dimension`. Complete the Memgraph and LLM settings in the [graph-memory example](memory.md#example-graph-configuration). The embedding service does not replace the configured LLM backends.

A bot container attached to the same Compose network uses `http://text-embeddings:80/v1`; it must actually join that network. If you already have a working embedding service, keep it and use its address and served model name. This example has not been live-tested for this documentation.

### Persistent Memgraph example

The following adapts the owner's supplied working Memgraph 3.14.0 setup, using standard host ports and a secret supplied through the environment. It is an owner-provided deployment example, not a Compose file shipped or live-tested by this repository. Save it separately as `compose.memgraph.yaml` if you want to use it:

```yaml
services:
  memgraph-test:
    image: memgraph/memgraph:3.14.0
    container_name: memgraph-test
    networks: [memgraph]
    ports:
      - "127.0.0.1:7687:7687"
      - "127.0.0.1:7444:7444"
    mem_limit: 8gb
    environment:
      MEMGRAPH_USER: "test"
      MEMGRAPH_PASSWORD: "${MEMGRAPH_PASSWORD:?set MEMGRAPH_PASSWORD}"
    command:
      - "--storage-automatic-label-index-creation-enabled=true"
      - "--storage-automatic-edge-type-index-creation-enabled=true"
    volumes:
      - memgraph_test_data:/var/lib/memgraph
      - memgraph_test_log:/var/log/memgraph
    restart: unless-stopped
    logging:
      driver: json-file
      options:
        max-size: "10m"
        max-file: "3"
volumes:
  memgraph_test_data:
    driver: local
    driver_opts:
      type: none
      device: /opt/memgraph/test/data
      o: bind
  memgraph_test_log:
    driver: local
    driver_opts:
      type: none
      device: /opt/memgraph/test/log
      o: bind
networks:
  memgraph:
    driver: bridge
```

Create `/opt/memgraph/test/data` and `/opt/memgraph/test/log` on the Docker host before launch. Give the container's actual runtime user write access; determine the identity for the selected image rather than assuming a numeric UID or making the directories world-writable. The supplied 8 GB memory limit is a host capacity choice, not an application requirement. The owner's `cpu_count: 4` and `cpuset: "4-7"` are omitted because CPU availability and numbering are host-specific; restore only after checking the deployment host.

Supply `MEMGRAPH_PASSWORD` securely in the environment used by Compose, then run:

```sh
docker compose -f compose.memgraph.yaml up -d
```

The `${...}` expression here is Docker Compose interpolation, unlike application YAML configuration. Do not copy it into `graph_memory.bolt.password` expecting expansion. Put the matching actual credential into protected bot configuration using `bolt.username: "test"` and `bolt.password`; do not commit it. Environment settings alone are not proof that authentication is enforced: verify the running database's authentication behavior before relying on it.

A host bot connects to `bolt://127.0.0.1:7687`. A bot container attached to the same Compose network can connect to `bolt://memgraph-test:7687`; it must actually join that network, and host loopback publications do not make a container's own loopback reach the database. Existing Memgraph users should keep their working container and point the bot at it instead of launching a second service on the same ports. Preserve the bind-mounted host data and log directories; a named bind volume is not itself a backup.

### Disposable repository fixture

For isolated experiments only, the repository supplies:

```sh
docker compose -f deployments/graphmemory/compose.yaml --profile memgraph up -d
```

This Memgraph pilot binds `127.0.0.1:7687`, disables telemetry, applies a 2 GB container memory limit and a 1500 MB Memgraph allocation limit, and uses no authentication. It has no volume mapping and is explicitly disposable. Do not run it alongside the persistent example on the same host port or treat it as a persistent production deployment.

## Alternative graph providers

The same fixture file has `falkordb` and `neo4j` profiles:

| Profile | Host address from the supplied fixture | Application settings |
| --- | --- | --- |
| `falkordb` | `127.0.0.1:6390` | `database_backend: falkordb`, `addr: "127.0.0.1:6390"`; optional root graph username/password. |
| `neo4j` | Bolt `127.0.0.1:7688`; browser `127.0.0.1:7475` | `database_backend: neo4j`, `bolt.uri: "bolt://127.0.0.1:7688"`; credentials under `bolt`. |

The omitted FalkorDB application default is `localhost:6379`, which differs from the fixture's published port. Neo4j routing URI schemes are unsupported. Both fixture alternatives also lack volume mounts and use no authentication; keep their ports private. FalkorDB's AOF setting does not supply an operator backup or persistent host-volume strategy.

## Persistent paths and boundaries

| State | Location or setting |
| --- | --- |
| Chat context, cron runs, graph write journal | `data.db` under `db_path`. |
| Graph entities, facts, and vectors | Selected graph database; separate from bbolt. |
| Wiki pages and metadata | `chat_wiki.wiki_dir` (default `./wiki`). |
| Conversation archive inputs | `./archive/context_<chatID>`. |
| Archived cron runs | `cron_tasks.archive_dir` (default `./archive/cron`). |
| Dreaming input buffers | `dreaming.buffer_dir` (default `./dreaming_buffer`). |
| Orchestrator compaction archives | `orchestrator.compaction.archive_dir` (default `./orchestrator_archive`). |
| Media files | Inbound images are stored as local files for analysis; see [configuration](configuration.md#media-and-skills). |

Supply writable persistent storage for the enabled paths and the graph provider. Preserve prompt, agent, skill, and configuration files too. The repository does not establish a coordinated backup/restore procedure across these stores; see [operations](operations.md) for recovery cautions. Metrics have no application authentication: keep the endpoint private or protect it at the network layer before enabling it.

These commands and addresses are derived from source and deployment artifacts. They have not been exercised against live services for this documentation.
