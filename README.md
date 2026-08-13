# tg-harness

Enterprise-grade Telegram bot with AI-powered conversation capabilities: OpenAI/LangChain integration, MCP (Model Context Protocol) tool support, multi-agent verification, scheduled tasks, and per-chat knowledge compilation.

## Metrics endpoint

The bot can optionally expose a Prometheus `/metrics` scrape endpoint.

- The endpoint has **no built-in authentication or authorization**.
- It is **disabled by default** (`metrics.enabled: false`).
- When enabled, it must only be exposed on a trusted network or behind perimeter protection (firewall, reverse proxy with auth, or binding to a loopback / internal interface). The operator is responsible for network-layer protection.

Enable it in `config.yaml`:

```yaml
metrics:
  enabled: true
  addr: "127.0.0.1:2112"   # bind to loopback for local scrape
  path: "/metrics"
```
