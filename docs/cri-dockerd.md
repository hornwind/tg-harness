# Run shell commands in a Docker container

This guide uses Linux, systemd, rootful [Docker Engine](https://docs.docker.com/engine/install/) and [cri-dockerd v0.4.11](https://github.com/Mirantis/cri-dockerd/releases/tag/v0.4.11) on the same host as tg-harness. The bot uses the Container Runtime Interface (CRI) directly. No MCP server is needed.

**Keep shell access disabled until you set `shell.runtime: cri`.** Enabling it without a runtime runs commands on the host. All authorized chats share one container, including its files and processes.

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

The example uses a read-only container root with temporary storage for work and logs. The bot creates directories on the host and passes individual directories to CRI as bind mounts. Choose a dedicated filesystem with enough space. These disk-backed volumes have no built-in quota.

Create a new private directory on the runtime host. Replace `BOT_USER` and `BOT_GROUP` with the bot's host account and group.

```sh
sudo install -d -m 0700 -o BOT_USER -g BOT_GROUP /var/lib/tg-harness-shell
stat -c '%U:%G %a %n' /var/lib/tg-harness-shell
```

Use an absolute path without symlinks. Keep its parents under trusted control and avoid overlap with any `hostPath` mount. The bot account owns the private root. The container user only needs write access to the mounted directories.

## 4. Configure the bot

Merge this section into the bot's `config.yaml`, keeping a single top-level `shell` key. The image provides Bash and a long-running process so subsequent commands can reuse the container.

```yaml
shell:
  enabled: true
  runtime: cri
  shell: bash
  cri:
    runtimeEndpoint: unix:///run/cri-dockerd.sock
    image: docker.io/library/debian:bookworm-slim
    imagePullPolicy: IfNotPresent
    command: ["sleep"]
    args: ["infinity"]
    workingDir: /workspace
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
    emptyDirRoot: /var/lib/tg-harness-shell
    volumes:
      - name: workspace
        emptyDir: {}
    volumeMounts:
      - name: workspace
        mountPath: /workspace
```

With a read-only root and `emptyDirRoot` set, tg-harness adds a separate writable `/tmp` unless you mount it yourself. For a local image, use its exact tag and set `imagePullPolicy: Never`. If several installations use the same Telegram bot ID on one runtime, give each a unique `shell.cri.instanceName`. See the [CRI settings](configuration.md#shell-cri-keys) for limits and mount options.

## 5. Verify the running shell

Restart tg-harness with the updated configuration. In a private chat, ask the model to call `shell_info` with `{}` and report the runtime, image, status and mounts. Check that `runtime` is `cri` and the image matches before asking it to run anything. If it reports `host`, disable shell access and check which configuration the bot loaded.

Ask the model to call `execute_command` with the following arguments.

```json
{"command":"id && pwd && test -w /workspace && test -w /tmp && echo writable"}
```

Expect UID and GID 65532, `/workspace`, `writable` and exit code 0. Check `shell_info` again for `container_status: running`. A successful bot startup alone does not verify command streaming.

- For adapter failures, inspect `sudo journalctl -u cri-dockerd.service -n 50 --no-pager` and the bot logs. For permission errors, check the actual service account's groups and access to both the socket and scratch directory.
- If discovery works but execution fails, check `--streaming-bind-addr=127.0.0.1` and confirm the bot can reach that loopback interface. The bot rejects wildcard and non-loopback stream addresses.
- If you see `cni config uninitialized`, check which unit owns the socket and whether the standalone adapter is using `--network-plugin=no-op`.

Stopping the bot can leave the container running. Reusing the same container preserves scratch files. Replacing it starts with empty directories. Store durable data elsewhere and follow the [cleanup guidance](configuration.md#emptydir-storage-and-cleanup) before deleting old directories.
