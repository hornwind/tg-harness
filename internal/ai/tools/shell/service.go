package shell

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"sync"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/filesystem"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// ServiceOptions carries the immutable effective configuration snapshot and
// the shared filesystem service used for mount accessibility reporting.
type ServiceOptions struct {
	Config     config.ShellEffective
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
	Close() error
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
	effective  config.ShellEffective
	runtime    runtimeExecutor
	cri        criRuntime
	authorizer callAuthorizer
	filesystem *filesystem.Service

	closeOnce sync.Once
	closeErr  error

	startupLogOnce sync.Once
}

// NewService builds a shell service for the configured runtime without
// contacting the runtime. CRI client creation is lazy; startup recovery is
// attempted only through Startup.
func NewService(options ServiceOptions) (*Service, error) {
	effective := cloneShellEffective(options.Config)
	switch effective.Runtime {
	case shellRuntimeHost:
		return &Service{
			effective:  effective,
			runtime:    newHostExecutor(effective),
			authorizer: actorScopeAuthorizer{},
			filesystem: options.Filesystem,
		}, nil
	case shellRuntimeCRI:
		client, err := newCRIClient(effective.CRI.RuntimeEndpoint)
		if err != nil {
			return nil, fmt.Errorf("shell CRI setup stage failed: %w", err)
		}
		instanceName := effectiveInstanceName(effective.CRI.InstanceName, options.BotID)
		executor, err := newCRIExecutor(effective, client, instanceName)
		if err != nil {
			_ = client.Close()
			return nil, err
		}
		return &Service{
			effective:  effective,
			runtime:    executor,
			cri:        executor,
			authorizer: actorScopeAuthorizer{},
			filesystem: options.Filesystem,
		}, nil
	default:
		return nil, fmt.Errorf(
			"shell config stage failed: unsupported shell.runtime %q; set shell.runtime to %q or %q and restart",
			effective.Runtime, shellRuntimeHost, shellRuntimeCRI,
		)
	}
}

// Startup attempts CRI startup recovery and readiness probing. Host mode and
// disabled or host services are a no-op.
func (s *Service) Startup(ctx context.Context) error {
	if ctx == nil {
		ctx = context.TODO()
	}
	if s.effective.Runtime != shellRuntimeCRI || s.cri == nil {
		return nil
	}
	s.startupLogOnce.Do(s.logStartupWarnings)
	return s.cri.StartupEnsure(ctx)
}

func (s *Service) logStartupWarnings() {
	logger := logging.GetLogger().
		WithString("component", "shell").
		WithString("stage", "startup")
	if s.effective.CRI.RunAsUser == nil {
		logger.WithString("outcome", "warning").
			Warn("shell.cri.securityContext.runAsUser is not set; the workload uses the image identity (often root/0); set shell.cri.securityContext.runAsUser explicitly")
	}
	if s.effective.CRI.SeccompProfile.Type == "Unconfined" {
		logger.WithString("outcome", "warning").
			Warn("shell.cri.securityContext.seccompProfile.type is Unconfined; workload seccomp is disabled; set RuntimeDefault unless explicitly required")
	}
}

// ExecuteCommand authorizes the caller, validates and filters the command,
// dispatches it to the configured runtime, and returns the result JSON object.
func (s *Service) ExecuteCommand(ctx context.Context, input string) (string, error) {
	if ctx == nil {
		ctx = context.TODO()
	}
	if err := s.authorize(ctx, executeCommandToolName); err != nil {
		return "", err
	}

	req, err := ValidateExecuteCommand(ctx, input, CommandConfig{
		Shell:          s.effective.Shell,
		DefaultTimeout: s.effective.Timeout,
	})
	if err != nil {
		return "", err
	}

	result, err := s.runtime.Execute(ctx, req)
	if err != nil {
		return "", err
	}
	output, err := result.JSON()
	if err != nil {
		return "", fmt.Errorf(
			"execute_command failed while serializing the command result as JSON: %w; the command ran, so retry only if running it again is safe",
			err,
		)
	}
	return output, nil
}

// ShellInfo authorizes the caller, validates the empty argument object, and
// returns a strictly read-only JSON info document.
func (s *Service) ShellInfo(ctx context.Context, input string) (string, error) {
	if ctx == nil {
		ctx = context.TODO()
	}
	if err := s.authorize(ctx, shellInfoToolName); err != nil {
		return "", err
	}
	if err := ValidateShellInfoArgs(input); err != nil {
		return "", err
	}

	var document any
	switch s.effective.Runtime {
	case shellRuntimeHost:
		hostDocument, err := buildHostInfoDocument(s.effective)
		if err != nil {
			return "", err
		}
		document = hostDocument
	case shellRuntimeCRI:
		if s.cri == nil {
			return "", fmt.Errorf(
				"shell_info failed: the CRI runtime is not initialized; restart the bot after fixing the shell configuration",
			)
		}
		discovery := s.cri.Discover(ctx)
		criDocument, err := buildCRIInfoDocument(s.effective, s.filesystem, discovery)
		if err != nil {
			return "", err
		}
		document = criDocument
	default:
		return "", fmt.Errorf(
			"shell_info failed: unsupported shell.runtime %q; set shell.runtime to %q or %q and restart",
			s.effective.Runtime, shellRuntimeHost, shellRuntimeCRI,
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

// Close releases the CRI connection when the service runs in CRI mode. It is
// idempotent, never stops workloads, and never kills host background children.
func (s *Service) Close() error {
	if s == nil {
		return nil
	}
	s.closeOnce.Do(func() {
		if s.effective.Runtime != shellRuntimeCRI || s.cri == nil {
			return
		}
		s.closeErr = s.cri.Close()
	})
	return s.closeErr
}

func (s *Service) authorize(ctx context.Context, tool string) error {
	authorizer := s.authorizer
	if authorizer == nil {
		authorizer = actorScopeAuthorizer{}
	}
	return authorizer.Authorize(ctx, tool)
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
