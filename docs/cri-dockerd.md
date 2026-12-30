# Run shell commands in Docker containers

This guide uses Linux, systemd, rootful [Docker Engine](https://docs.docker.com/engine/install/) and [cri-dockerd v0.4.11](https://github.com/Mirantis/cri-dockerd/releases/tag/v0.4.11) on the same host as tg-harness. The bot uses the Container Runtime Interface (CRI) directly to manage named shell environments. No MCP server is needed.

**Keep shell access disabled until you configure named environments intentionally.** Enabling shell with no `environments` mapping creates only the built-in `host` environment, which runs commands on the host with the bot process's permissions. An explicit `environments` mapping replaces the built-in set; only declared host entries can execute on the host. All authorized chats share each configured environment, including its files, processes, logs, and network access.

## 1. Check Docker and the adapter

Start Docker and look for existing services and socket owners.

```sh
sudo systemctl enable --now docker.service
systemctl list-unit-files 'cri-docker*'
sudo ss -xlpn | grep cri-dockerd
```

If you find a service or socket unit, check which endpoint it manages even if `ss` shows no listener. An inactive unit can start later. Keep a single owner for `/run/cri-dockerd.sock`. Avoid changing an adapter shared with Kubernetes.

To reuse an existing adapter, skip the installation commands and check socket access in step 2. The bot needs both the Unix socket for management and a reachable loopback listener for command streams (`--streaming-bind-addr=127.0.0.1`). Mounting the socket alone into a separate network namespace is insufficient.

For a fresh installation, download the Linux archive for your CPU from the [v0.4.11 release](https://github.com/Mirantis/cri-dockerd/releases/tag/v0.4.11), verify its published digest and extract it. From the directory containing the binary, run

```sh
sudo install -m 0755 ./cri-dockerd /usr/local/bin/cri-dockerd
/usr/local/bin/cri-dockerd --version
```

## 2. Install the systemd service

The [provided unit](cri-dockerd.service) creates its own socket and binds streaming to `127.0.0.1`. It uses Docker networking via `--network-plugin=no-op` so this standalone setup needs no CNI configuration. Run these commands from the tg-harness repository root.

```sh
systemd-analyze verify ./docs/cri-dockerd.service
sudo install -m 0644 ./docs/cri-dockerd.service /etc/systemd/system/cri-dockerd.service
sudo systemctl daemon-reload
sudo systemctl enable --now cri-dockerd.service
systemctl is-active cri-dockerd.service
stat -c '%U:%G %a %n' /run/cri-dockerd.sock
```

Expect `active` and `root:docker 770` with this unit. Check access as the account that runs the bot.

```sh
id -nG
test -w /run/cri-dockerd.sock && echo writable
```

**[Docker group membership grants root-level privileges](https://docs.docker.com/engine/install/linux-postinstall/).** If you trust the bot account with this access, an administrator can run `sudo usermod -aG docker BOT_USER` with the actual account name. Start a new login session or restart the bot service to pick up group changes. Keep both Docker and CRI sockets private and outside all workload mounts.

## 3. Prepare writable space

Choose a dedicated filesystem with enough space for temporary container storage. The bot creates private directory generations on the host and passes individual leaf directories to CRI as bind mounts; these disk-backed volumes have no built-in quota.

The bot creates the configured root and missing parents with mode `0700` when it has permission. If the bot cannot create the directory under `/var/lib`, provision it on the runtime host before startup. Replace `BOT_USER` and `BOT_GROUP` with the bot's host account and group.

```sh
sudo install -d -m 0700 -o BOT_USER -g BOT_GROUP /var/lib/tg-harness-shell
stat -c '%U:%G %a %n' /var/lib/tg-harness-shell
```

Use an absolute path without symlinks. Keep its parents under trusted control and avoid overlap with any `hostPath` source, any localhost seccomp profile, and the runtime endpoint socket. The bot account owns the private root with mode `0700`; each container user only needs access to its mounted leaf directories. This root is shared by every CRI environment as the storage parent but each environment gets a distinct managed `tg-harness-<digest>` parent and generation directories.

## 4. Configure named environments

Merge this section into the bot's `config.yaml`, keeping a single top-level `shell` key. The example declares one default CRI environment and a shared global `cri` block; add host entries, additional CRI environments, or per-environment overrides as needed. Environment names are lowercased DNS-1123 labels; use lowercase names and quote numeric-looking names in YAML. With multiple environments, set `default_environment` to an exact lowercase configured name.

```yaml
shell:
  enabled: true
  default_environment: development
  shell: bash
  timeout: 60s
  max_output_bytes: 32768
  cri:
    runtimeEndpoint: unix:///run/cri-dockerd.sock
    instanceName: my-workspace
    emptyDirRoot: /var/lib/tg-harness-shell
    pruneUnconfiguredEnvironments: false
  environments:
    development:
      runtime: cri
      description: Debian shell with a temporary workspace
      cri:
        image: docker.io/library/debian:bookworm-slim
        imagePullPolicy: IfNotPresent
        command: ["sleep"]
        args: ["infinity"]
        workingDir: /workspace
        lifetime: 24h
        prewarm: false
        conflictPolicy: Error
        env:
          - name: HOME
            value: /tmp
        securityContext:
          runAsUser: 65532
          runAsGroup: 65532
          readOnlyRootFilesystem: true
          allowPrivilegeEscalation: false
          capabilities:
            drop: [ALL]
          seccompProfile:
            type: RuntimeDefault
        volumes:
          - name: workspace
            emptyDir: {}
        volumeMounts:
          - name: workspace
            mountPath: /workspace
```

- `shell.cri` is the single global block for endpoint, optional `instanceName`, `emptyDirRoot`, and `pruneUnconfiguredEnvironments`. `instanceName` falls back to `bot-<telegram_bot_id>` when empty; use a distinct instance name for every concurrent installation on one runtime. Without a bot ID and configured name, CRI commands report unavailable/retryable identity errors and never use `bot-0`.
- Each `shell.environments.<name>.cri` block owns its image, startup process, working directory, lifetime, conflict policy, mounts, resources, security, and `prewarm` scheduling. A CRI entry requires the global `cri` block and a non-empty image; every entry is validated before startup even if unused or lazy. Invalid values name environment-scoped paths such as `shell.environments.development.cri.image`.
- With a read-only root and `emptyDirRoot` set, tg-harness adds a writable `tg-harness-tmp` mount at `/tmp` for that environment unless you mount `/tmp` yourself. With `prewarm: true`, preparation runs in the background after successful startup preparation; the default `false` prepares lazily on first command. Inspection never prepares a workload.
- Startup preparation synchronously inventories this instance's sandboxes, checks storage safeguards, and warns about retired workloads by default. `pruneUnconfiguredEnvironments: true` removes retired sandboxes (including missing environment labels, renamed entries, entries converted to host, and explicit host-only configurations with the global block) and all containers inside them, independent of `conflictPolicy`; it never deletes hostPath data. Preparation failures are logged and startup continues with tools registered and host environments usable; prune is not retried until restart.
- For a local image, use its exact tag and set `imagePullPolicy: Never`. Old single-runtime keys (`shell.runtime`, `shell.host.*`, and workload keys such as `shell.cri.image` in the global block) are rejected; there are no compatibility aliases. See the [CRI settings](configuration.md#shell-per-environment-cri-keys), [startup and pruning](configuration.md#startup-pruning-and-degradation), and [migration guide](configuration.md#migration-and-rollback) for limits, isolation, and cleanup details.

## 5. Verify the running shell

Restart tg-harness with the updated configuration. Ask the model to call `shell_info` with `{}` and confirm `default_environment` is `development` and `environments.development.runtime` is `cri`; then call `shell_info` with `{"environment":"development"}` and confirm `container_status` is `running`, the image matches, and the mounts include `/workspace` (and `/tmp` when implicit). If discovery reports `host` or a different environment set, check which configuration the bot loaded and whether an explicit mapping replaced the built-in host.

Ask the model to call `execute_command` with the following arguments.

```json
{"environment":"development","command":"id && pwd && test -w /workspace && test -w /tmp && echo writable"}
```

Expect UID and GID 65532, `/workspace`, `writable`, exit code 0, and the result to include `"environment":"development"`. Omitting `environment`, passing `""`, or passing `"default"` routes to the same default environment; an unknown name returns an actionable error with the sorted available names and default without running anything. A successful bot startup alone does not verify command streaming.

- For adapter failures, inspect `sudo journalctl -u cri-dockerd.service -n 50 --no-pager` and the bot logs. For permission errors, check the actual service account's groups and access to both the socket and scratch directory.
- If discovery works but execution fails, check `--streaming-bind-addr=127.0.0.1` and confirm the bot can reach that loopback interface. The bot rejects wildcard and non-loopback stream addresses.
- If you see `cni config uninitialized`, check which unit owns the socket and whether the standalone adapter is using `--network-plugin=no-op`.

Stopping the bot leaves each environment's workload container running. Reusing the same container preserves its scratch files; replacing it starts with fresh emptyDir generations. Different environments have separate sandboxes, lifetimes, and storage; all authorized chats share each environment. Store durable data on `hostPath` mounts or elsewhere and follow the [emptyDir cleanup guidance](configuration.md#emptydir-storage-and-cleanup) before deleting old directories or changing `emptyDirRoot`.
