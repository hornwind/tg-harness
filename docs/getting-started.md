# Getting started

This path runs a private Telegram bot with one OpenAI-compatible provider. Wiki, graph memory, MCP, and scheduled tasks can be added later.

## Prerequisites

- A checkout of this repository and the Go version declared in [go.mod](../go.mod) (currently `1.27.1`).
- A C toolchain, `pkg-config`, libvips development files, and GLib development files. The application uses CGO for image processing, including when you start with text chat.
- A Telegram bot token created through Telegram's BotFather, your numeric Telegram user ID, and an API key plus a model ID supported by your provider.
- Outbound connectivity to Telegram and the model endpoint.

On a Debian or Ubuntu host, the native build dependencies are:

```sh
sudo apt-get update
sudo apt-get install build-essential pkg-config libvips-dev libglib2.0-dev
```

The repository's [arm64 builder](../Dockerfile.arm64) uses these native packages too. Package installation requires host administrator access; it has not been executed as part of this guide.

## Create local files

Run the following from the repository root:

```sh
mkdir -p data prompts
printf '%s\n' 'You are a helpful assistant. Answer clearly and concisely.' > prompts/system.txt
```

Create `config.yaml` with this content. Replace all three `REPLACE_...` strings and replace `123456789` with your own numeric user ID. This ID is an allowlist entry, not a username or bot ID.

```yaml
tg_token: "REPLACE_TELEGRAM_BOT_TOKEN"
db_path: "./data"
main_system_prompt_file_path: "./prompts/system.txt"
allow_users:
  - 123456789
models:
  - name: "default"
    api_key: "REPLACE_PROVIDER_API_KEY"
    url: "https://api.openai.com/v1"
    model: "REPLACE_PROVIDER_MODEL_ID"
```

This example uses the OpenAI API endpoint. For another compatible service, replace `url` with its base URL and use that service's key and model ID. The model must support the application's chat/tool requests. A plain text-only endpoint may reject tool definitions or reasoning settings; see [`models`](configuration.md#models).

Do not paste shell expressions such as `${PROVIDER_API_KEY}` into the YAML and expect expansion: the model key is passed as configured. Keep real credentials out of version control and restrict who can read the file. The legacy root `openai_api_key` is not a replacement for `models[].api_key`.

The parent `data/` directory must exist before startup. The database is `./data/data.db`. The prompt file must be readable when the first conversation context is built.

## Run and get an answer

```sh
go run ./cmd/main.go --config ./config.yaml
```

Open your bot in Telegram and send a plain private message such as `Hello`. Private messages from the allowlisted user enter the answer flow; `/start` alone is not a provider connectivity test. Check the process output for initialization or request errors, and wait for an actual reply to confirm the full path.

To build a binary instead:

```sh
make build
./bin/openai-tgbot --config ./config.yaml
```

Run one process against a database path. Keep its working directory stable because relative prompt, data, agent, skill, and archive paths depend on it. Ctrl-C stops the foreground process. The CLI currently has no active signal-to-context shutdown handler, so do not assume SIGINT/SIGTERM drains in-flight graph writes; see [operations](operations.md).

## If it does not answer

| Symptom | First check |
| --- | --- |
| Token validation failure | Replace `tg_token`; `TG_BOT_TG_TOKEN` or `--token` can override it. |
| Database open failure | Create `data/` and check write permissions and whether another process owns the database. |
| Bot runs but ignores you | Check the numeric `allow_users` entry. Group chats use `allow_groups`; see [usage](usage.md). |
| Context construction fails | Check the system prompt path from the process working directory. |
| Provider request fails | Check endpoint, model ID, key, network, and provider support for tools/reasoning. Startup does not make an inference request. |
| Native build fails | Check the Go version, CGO, C compiler, and `pkg-config` discovery of libvips. |

Continue with [usage](usage.md), the [configuration reference](configuration.md), and [operations](operations.md). No live Telegram or provider request was performed to validate this example.
