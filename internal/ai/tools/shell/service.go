package shell

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/filesystem"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// ServiceOptions carries the immutable named configuration snapshot and the
// shared filesystem service used for mount accessibility reporting.
type ServiceOptions struct {
	Config     config.ShellSnapshot
	Filesystem *filesystem.Service
	BotID      int64
}

// runtimeExecutor is the shared host/CRI command seam.
type runtimeExecutor interface {
	Execute(ctx context.Context, req Request) (Result, error)
}

// criRuntime adds the CRI-only lifecycle operations required by the service.
type criRuntime interface {
	runtimeExecutor
	StartupEnsure(ctx context.Context) error
	Discover(ctx context.Context) criDiscovery
}

var (
	_ runtimeExecutor = (*hostExecutor)(nil)
	_ criRuntime      = (*criExecutor)(nil)
)

type callAuthorizer interface {
	Authorize(ctx context.Context, tool string) error
}

type actorScopeAuthorizer struct{}

func (actorScopeAuthorizer) Authorize(ctx context.Context, tool string) error {
	if ctx == nil {
		ctx = context.TODO()
	}
	scope, present := requeststate.ToolScopeFromContext(ctx)
	if !present {
		return nil
	}
	switch scope {
	case requeststate.ScopeMain,
		requeststate.ScopeSubagentLeaf,
		requeststate.ScopeOrchestrator,
		requeststate.ScopeCron:
		return nil
	default:
		return fmt.Errorf(
			"%s is not available on this execution surface; shell access is allowed only for the main agent, leaf and fork subagents, orchestrator sessions, cron jobs, and Aletheia; do not retry %s from this surface",
			tool, tool,
		)
	}
}

// Service owns the immutable shell configuration and dispatches validated
// requests to the configured runtime. It is safe for concurrent use.
type Service struct {
	authorizer callAuthorizer
	filesystem *filesystem.Service

	snapshot  config.ShellSnapshot
	runtimes  map[string]runtimeExecutor
	client    criClient
	hostPaths []criHostPath
	cancel    context.CancelFunc
	workers   sync.WaitGroup
	calls     sync.RWMutex
	closed    bool
	closeErr  error

	startupOnce sync.Once
	startupErr  error
}

// NewService builds a shell service for the configured snapshot without
// contacting the runtime. CRI client creation is lazy; startup recovery is
// attempted only through Startup.
func NewService(options ServiceOptions) (*Service, error) {
	snapshot := cloneShellSnapshot(options.Config)
	var client criClient
	if snapshot.CRI != nil {
		var err error
		client, err = newCRIClient(snapshot.CRI.RuntimeEndpoint)
		if err != nil {
			return nil, fmt.Errorf("shell CRI setup stage failed: %w", err)
		}
	}
	return newServiceFromSnapshot(snapshot, client, options.BotID, options.Filesystem)
}

func newService(snapshot config.ShellSnapshot, client criClient) (*Service, error) {
	return newServiceFromSnapshot(cloneShellSnapshot(snapshot), client, 0, nil)
}

func newServiceFromSnapshot(
	snapshot config.ShellSnapshot,
	client criClient,
	botID int64,
	filesystemService *filesystem.Service,
) (*Service, error) {
	instanceName := ""
	var globalEndpoint string
	if snapshot.CRI != nil {
		instanceName = effectiveInstanceName(snapshot.CRI.InstanceName, botID)
		snapshot.CRI.InstanceName = instanceName
		globalEndpoint = snapshot.CRI.RuntimeEndpoint
	}
	hostPaths := criHostPaths(snapshot.Environments, globalEndpoint)
	service := &Service{
		snapshot:   snapshot,
		runtimes:   make(map[string]runtimeExecutor, len(snapshot.Environments)),
		client:     client,
		hostPaths:  hostPaths,
		authorizer: actorScopeAuthorizer{},
		filesystem: filesystemService,
	}

	for _, name := range slices.Sorted(maps.Keys(snapshot.Environments)) {
		effective := snapshot.Environments[name]
		switch effective.Runtime {
		case shellRuntimeHost:
			service.runtimes[name] = newHostExecutor(effective)
		case shellRuntimeCRI:
			if snapshot.CRI != nil {
				effective.CRI.InstanceName = instanceName
				if effective.CRI.RuntimeEndpoint == "" {
					effective.CRI.RuntimeEndpoint = snapshot.CRI.RuntimeEndpoint
				}
				if effective.CRI.EmptyDirRoot == "" {
					effective.CRI.EmptyDirRoot = snapshot.CRI.EmptyDirRoot
				}
				snapshot.Environments[name] = effective
			}
			executor, err := newCRIExecutor(effective, client, instanceName, hostPaths)
			if err != nil {
				_ = closeCRIClient(client)
				return nil, fmt.Errorf("environment %q: %w", name, err)
			}
			service.runtimes[name] = executor
		default:
			_ = closeCRIClient(client)
			return nil, fmt.Errorf(
				"environment %q: shell.environments.%s.runtime %q is unsupported; set shell.environments.%s.runtime to %q or %q and restart",
				name, name, effective.Runtime, name, shellRuntimeHost, shellRuntimeCRI,
			)
		}
	}

	return service, nil
}

func closeCRIClient(client criClient) error {
	if client == nil {
		return nil
	}
	return client.Close()
}

// Startup runs preparation, pruning and prewarm once per service.
// Subsequent calls return the original result, including failures.
func (s *Service) Startup(ctx context.Context) error {
	s.startupOnce.Do(func() { s.startupErr = s.startup(ctx) })
	return s.startupErr
}

func (s *Service) startup(ctx context.Context) error {
	if ctx == nil {
		ctx = context.TODO()
	}
	if s.snapshot.CRI == nil {
		return nil
	}
	s.logStartupWarnings()
	if err := prepareCRI(ctx, s.client, s.snapshot, s.hostPaths); err != nil {
		s.logPreparationFailure(err)
		return err
	}

	prewarmCtx, cancel := context.WithCancel(ctx)
	s.cancel = cancel
	for _, name := range slices.Sorted(maps.Keys(s.snapshot.Environments)) {
		effective := s.snapshot.Environments[name]
		if effective.Runtime != shellRuntimeCRI || !effective.Prewarm {
			continue
		}
		executor, ok := s.runtimes[name].(*criExecutor)
		if !ok {
			continue
		}
		s.workers.Go(func() {
			if err := executor.StartupEnsure(prewarmCtx); err != nil && prewarmCtx.Err() == nil {
				logging.GetLogger().
					WithString("component", "shell").
					WithString("stage", "prewarm").
					WithString("outcome", "failed").
					WithString("environment", name).
					WithError(err).
					Warn("CRI shell environment prewarm failed; the next authorized command will retry recovery")
			}
		})
	}
	return nil
}

func (s *Service) logStartupWarnings() {
	for _, name := range slices.Sorted(maps.Keys(s.snapshot.Environments)) {
		effective := s.snapshot.Environments[name]
		if effective.Runtime != shellRuntimeCRI {
			continue
		}
		s.logCRIStartupWarnings(name, effective.CRI)
	}
}

func (s *Service) logCRIStartupWarnings(environment string, cri config.ShellCRIEffective) {
	logger := logging.GetLogger().
		WithString("component", "shell").
		WithString("stage", "startup")
	if environment != "" {
		logger = logger.WithString("environment", environment)
	}
	if cri.RunAsUser == nil {
		logger.WithString("outcome", "warning").
			WithString("config_path", fmt.Sprintf("shell.environments.%s.cri.securityContext.runAsUser", environment)).
			Warn("securityContext.runAsUser is not set; the workload uses the image identity (often root/0); set the configured environment securityContext.runAsUser explicitly")
	}
	if cri.SeccompProfile.Type == "Unconfined" {
		logger.WithString("outcome", "warning").
			WithString("config_path", fmt.Sprintf("shell.environments.%s.cri.securityContext.seccompProfile.type", environment)).
			Warn("securityContext.seccompProfile.type is Unconfined; workload seccomp is disabled; set RuntimeDefault unless explicitly required")
	}
}

func (s *Service) logPreparationFailure(err error) {
	detail := err.Error()
	if s.snapshot.CRI != nil {
		redactor := newSensitiveRedactor(
			s.snapshot.CRI.RuntimeEndpoint,
			s.snapshot.CRI.InstanceName,
			s.snapshot.CRI.EmptyDirRoot,
		)
		detail = redactor.Redact(detail)
	}
	logger := logging.GetLogger().
		WithString("component", "shell").
		WithString("stage", "preparation").
		WithString("outcome", "failed")
	if environments := s.configuredCRIEnvironments(); len(environments) > 0 {
		logger = logger.WithString("environment", strings.Join(environments, ","))
	}
	logger.WithString("error", detail).
		Warn("CRI shell startup preparation failed; shell tools remain registered and per-environment recovery will retry on the next authorized command")
}

func (s *Service) configuredCRIEnvironments() []string {
	names := make([]string, 0, len(s.snapshot.Environments))
	for name, effective := range s.snapshot.Environments {
		if effective.Runtime == shellRuntimeCRI {
			names = append(names, name)
		}
	}
	slices.Sort(names)
	return names
}

func (s *Service) resolve(name string) (config.ShellEffective, error) {
	if name == "" || name == "default" {
		name = s.snapshot.DefaultEnvironment
	}
	env, ok := s.snapshot.Environments[name]
	if !ok {
		names := slices.Sorted(maps.Keys(s.snapshot.Environments))
		//nolint:staticcheck // The environment-selection contract requires this exact sentence ending with a period.
		return env, fmt.Errorf(
			"Unknown environment %q. Available environments: %s. Default: %s.",
			name, strings.Join(names, ", "), s.snapshot.DefaultEnvironment,
		)
	}
	return env, nil
}

// ExecuteCommand authorizes the caller, resolves the selected environment,
// validates and filters the command, dispatches it to that environment's
// runtime, and returns the result JSON object.
func (s *Service) ExecuteCommand(ctx context.Context, input string) (string, error) {
	if ctx == nil {
		ctx = context.TODO()
	}
	if err := s.authorize(ctx, executeCommandToolName); err != nil {
		return "", err
	}
	args, err := decodeToolArgs("execute_command", input)
	if err != nil {
		return "", err
	}
	env, err := s.resolve(args.Environment)
	if err != nil {
		return "", err
	}
	req, err := args.validate(ctx, CommandConfig{
		Shell:          env.Shell,
		DefaultTimeout: env.Timeout,
	})
	if err != nil {
		return "", fmt.Errorf("environment %q: %w", env.Name, err)
	}

	s.calls.RLock()
	defer s.calls.RUnlock()
	if s.closed {
		return "", fmt.Errorf(
			"execute_command failed: shell environment %q: service closed; restart the bot to use shell tools",
			env.Name,
		)
	}
	runtime, ok := s.runtimes[env.Name]
	if !ok || runtime == nil {
		return "", fmt.Errorf(
			"execute_command failed: shell environment %q is not configured; check shell.environments and restart the bot",
			env.Name,
		)
	}
	result, err := runtime.Execute(ctx, req)
	if err != nil {
		return "", fmt.Errorf("environment %q: %w", env.Name, err)
	}
	output, err := result.environmentJSON(env.Name)
	if err != nil {
		return "", fmt.Errorf(
			"execute_command failed while serializing the command result as JSON for environment %q: %w; the command ran, so retry only if running it again is safe",
			env.Name, err,
		)
	}
	return output, nil
}

// ShellInfo authorizes the caller, resolves the selected environment or
// overview selector, and returns a strictly read-only JSON info document.
func (s *Service) ShellInfo(ctx context.Context, input string) (string, error) {
	if ctx == nil {
		ctx = context.TODO()
	}
	if err := s.authorize(ctx, shellInfoToolName); err != nil {
		return "", err
	}
	selector, err := decodeShellInfoArgs(input)
	if err != nil {
		return "", err
	}

	s.calls.RLock()
	defer s.calls.RUnlock()
	if selector == "" {
		if s.closed {
			return "", fmt.Errorf(
				"shell_info failed: service closed; restart the bot to use shell tools",
			)
		}
		data, err := json.Marshal(overview(s.snapshot))
		if err != nil {
			return "", fmt.Errorf(
				"shell_info could not serialize its overview document as JSON: %v; check the shell configuration and retry",
				err,
			)
		}
		return string(data), nil
	}

	env, err := s.resolve(selector)
	if err != nil {
		return "", err
	}
	if s.closed {
		return "", fmt.Errorf(
			"shell_info failed: shell environment %q: service closed; restart the bot to use shell tools",
			env.Name,
		)
	}

	var document any
	switch env.Runtime {
	case shellRuntimeHost:
		hostDocument, err := buildHostInfoDocument(env)
		if err != nil {
			return "", fmt.Errorf("environment %q: %w", env.Name, err)
		}
		document = hostDocument
	case shellRuntimeCRI:
		runtime, ok := s.runtimes[env.Name]
		if !ok || runtime == nil {
			return "", fmt.Errorf(
				"shell_info failed: shell environment %q is not configured; check shell.environments and restart the bot",
				env.Name,
			)
		}
		cri, ok := runtime.(criRuntime)
		if !ok {
			return "", fmt.Errorf(
				"shell_info failed: shell environment %q does not support CRI discovery; check shell.environments and restart the bot",
				env.Name,
			)
		}
		discovery := cri.Discover(ctx)
		criDocument, err := buildCRIInfoDocument(env, s.filesystem, discovery)
		if err != nil {
			return "", fmt.Errorf("environment %q: %w", env.Name, err)
		}
		document = criDocument
	default:
		return "", fmt.Errorf(
			"shell_info failed: shell environment %q has unsupported runtime %q; set shell.environments.%s.runtime to %q or %q and restart",
			env.Name, env.Runtime, env.Name, shellRuntimeHost, shellRuntimeCRI,
		)
	}

	data, err := json.Marshal(document)
	if err != nil {
		return "", fmt.Errorf(
			"shell_info could not serialize its info document as JSON: %v; check the shell configuration and retry",
			err,
		)
	}
	return string(data), nil
}

// Close stops new calls, cancels prewarm, waits for workers, and releases the
// shared CRI connection once. It never stops CRI workloads or host background
// children.
func (s *Service) Close() error {
	if s == nil {
		return nil
	}
	// Wait for worker registration or prevent startup after shutdown.
	s.startupOnce.Do(func() { s.startupErr = fmt.Errorf("cannot start a closed shell service") })
	if s.cancel != nil {
		s.cancel()
	}
	s.calls.Lock()
	defer s.calls.Unlock()
	if s.closed {
		return s.closeErr
	}
	s.closed = true
	s.workers.Wait()
	if s.client != nil {
		s.closeErr = s.client.Close()
		return s.closeErr
	}
	return s.closeErr
}

func (s *Service) authorize(ctx context.Context, tool string) error {
	authorizer := s.authorizer
	if authorizer == nil {
		authorizer = actorScopeAuthorizer{}
	}
	return authorizer.Authorize(ctx, tool)
}

func cloneShellSnapshot(snapshot config.ShellSnapshot) config.ShellSnapshot {
	cloned := config.ShellSnapshot{
		DefaultEnvironment: snapshot.DefaultEnvironment,
	}
	if snapshot.CRI != nil {
		global := *snapshot.CRI
		cloned.CRI = &global
	}
	if snapshot.Environments != nil {
		cloned.Environments = make(map[string]config.ShellEffective, len(snapshot.Environments))
		for name, effective := range snapshot.Environments {
			cloned.Environments[name] = cloneShellEffective(effective)
		}
	}
	return cloned
}

func cloneShellEffective(effective config.ShellEffective) config.ShellEffective {
	cloned := effective
	cloned.Host.InheritEnv = slices.Clone(effective.Host.InheritEnv)
	cloned.Host.Env = slices.Clone(effective.Host.Env)
	cloned.CRI.Command = slices.Clone(effective.CRI.Command)
	cloned.CRI.Args = slices.Clone(effective.CRI.Args)
	cloned.CRI.Env = slices.Clone(effective.CRI.Env)
	cloned.CRI.DropCapabilities = slices.Clone(effective.CRI.DropCapabilities)
	cloned.CRI.Volumes = slices.Clone(effective.CRI.Volumes)
	cloned.CRI.VolumeMounts = slices.Clone(effective.CRI.VolumeMounts)
	if effective.CRI.RunAsUser != nil {
		cloned.CRI.RunAsUser = new(*effective.CRI.RunAsUser)
	}
	if effective.CRI.RunAsGroup != nil {
		cloned.CRI.RunAsGroup = new(*effective.CRI.RunAsGroup)
	}
	return cloned
}
