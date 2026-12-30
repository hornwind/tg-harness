package shell

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"io"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
)

type criStatus string

const (
	criStatusRunning     criStatus = "running"
	criStatusExpired     criStatus = "expired"
	criStatusOutdated    criStatus = "outdated"
	criStatusStopped     criStatus = "stopped"
	criStatusUnready     criStatus = "unready"
	criStatusMissing     criStatus = "missing"
	criStatusConflict    criStatus = "conflict"
	criStatusUnavailable criStatus = "unavailable"

	criConflictPolicyRecreate = "Recreate"
	criLifecycleComponent     = "shell"
)

type criDiscovery struct {
	Status            criStatus
	RecreationPending bool
	ContainerID       string
	SandboxID         string
	SandboxMetadata   *runtimeapi.PodSandboxMetadata
	StartedAt         time.Time
	HasStartTimestamp bool
	StoredConfigHash  string
	emptyDir          emptyDirEvidence
	Details           string
	Err               error
}

type criDiscoveryState struct {
	discovery       criDiscovery
	ownedSandboxIDs []string
	containers      []*runtimeapi.Container
}

type criExecSessionOpener func(context.Context, criClient, string, []string) (*execSession, error)

type criExecSessionStreamer func(context.Context, *execSession, io.Writer, io.Writer) StreamOutcome

type criExecutor struct {
	effective    config.ShellEffective
	model        workloadModel
	client       criClient
	instanceName string
	hostPaths    []criHostPath

	guard         chan struct{}
	guardWaitHook func()
	verified      sync.Mutex

	verifiedContainerID string
	clock               func() time.Time
	random              io.Reader
	redactor            *sensitiveRedactor

	openSession   criExecSessionOpener
	streamSession criExecSessionStreamer
}

func newCRIExecutor(effective config.ShellEffective, client criClient, instanceName string, paths []criHostPath) (*criExecutor, error) {
	redactor := newCRIErrorRedactor(effective, instanceName)

	model, err := newWorkloadModel(effective, paths...)
	if err != nil {
		message := fmt.Sprintf(
			"CRI config stage failed: %s; correct shell.environments.%s.cri and retry",
			redactor.Redact(err.Error()), effective.Name,
		)
		return nil, criErrorWithCause(message, err)
	}
	if client == nil {
		return nil, errors.New(
			"CRI config stage failed: the CRI client is not available; initialize the CRI runtime connection before constructing the shell executor and retry",
		)
	}

	executor := &criExecutor{
		effective:    effective,
		model:        model,
		client:       client,
		instanceName: instanceName,
		hostPaths:    paths,
		guard:        make(chan struct{}, 1),
		clock:        time.Now,
		random:       rand.Reader,
		redactor:     redactor,
	}
	executor.openSession = openExecSession
	executor.streamSession = func(ctx context.Context, session *execSession, stdout, stderr io.Writer) StreamOutcome {
		return session.Stream(ctx, stdout, stderr)
	}
	return executor, nil
}

func newCRIErrorRedactor(effective config.ShellEffective, instanceName string) *sensitiveRedactor {
	values := []string{instanceName, effective.CRI.RuntimeEndpoint, effective.CRI.EmptyDirRoot, effective.CRI.SeccompProfile.LocalhostProfile}
	if parsed, err := url.Parse(effective.CRI.RuntimeEndpoint); err == nil {
		values = append(
			values,
			parsed.String(),
			parsed.Path,
			parsed.RawPath,
			parsed.Host,
			parsed.Hostname(),
			parsed.Port(),
		)
		if index := strings.LastIndex(parsed.Path, "/"); index >= 0 && index+1 < len(parsed.Path) {
			values = append(values, parsed.Path[index+1:])
		}
	}
	for _, entry := range effective.CRI.Env {
		if entry.Value != "" {
			values = append(values, entry.Value)
		}
	}
	values = append(values, effective.CRI.Command...)
	values = append(values, effective.CRI.Args...)
	return newSensitiveRedactor(values...)
}

func criErrorWithCause(message string, cause error) error {
	if cause == nil {
		return errors.New(message)
	}
	return sanitizedCauseErrorWithReason(message, cause, nil, cause, criTransportReasonFor(cause))
}

func (e *criExecutor) redactDetail(value string, extra ...string) string {
	if value == "" {
		return ""
	}
	if e.redactor != nil {
		value = e.redactor.Redact(value)
	} else {
		value = redactURLText(value)
	}
	if len(extra) > 0 {
		value = newSensitiveRedactor(extra...).Redact(value)
	}
	return value
}

func (e *criExecutor) wrapError(prefix, guidance string, cause error, extra ...string) error {
	if cause == nil {
		return fmt.Errorf("%s; %s", prefix, guidance)
	}
	detail := e.redactDetail(cause.Error(), extra...)
	if detail == "" {
		return criErrorWithCause(fmt.Sprintf("%s; %s", prefix, guidance), cause)
	}
	message := fmt.Sprintf("%s: %s; %s", prefix, detail, guidance)
	return criErrorWithCause(message, cause)
}

func (e *criExecutor) wrapErrorFixed(prefix, guidance string, cause error) error {
	return criErrorWithCause(fmt.Sprintf("%s; %s", prefix, guidance), cause)
}

func criLifecycleLogger(stage, outcome string) *logging.Logger {
	return logging.GetLogger().
		WithString("component", criLifecycleComponent).
		WithString("stage", stage).
		WithString("outcome", outcome)
}

func (e *criExecutor) lifecycleLogger(stage, outcome string) *logging.Logger {
	return criLifecycleLogger(stage, outcome).WithString("environment", e.effective.Name)
}

func (e *criExecutor) logStageSuccess(stage string, status criStatus) {
	logger := e.lifecycleLogger(stage, "success")
	if status != "" {
		logger = logger.WithString("status", string(status))
	}
	logger.Info("CRI shell lifecycle stage succeeded")
}

func (e *criExecutor) logStageFailure(stage string, status criStatus, err error) {
	logger := e.lifecycleLogger(stage, "failed")
	if status != "" {
		logger = logger.WithString("status", string(status))
	}
	if err != nil {
		logger = logger.WithError(err)
	}
	logger.Warn("CRI shell lifecycle stage failed")
}

func (e *criExecutor) currentTime() time.Time {
	if e.clock != nil {
		return e.clock()
	}
	return time.Now()
}

func (e *criExecutor) randomSource() io.Reader {
	if e.random != nil {
		return e.random
	}
	return rand.Reader
}

func (e *criExecutor) openSessionFunc() criExecSessionOpener {
	if e.openSession != nil {
		return e.openSession
	}
	return openExecSession
}

func (e *criExecutor) streamSessionFunc() criExecSessionStreamer {
	if e.streamSession != nil {
		return e.streamSession
	}
	return func(ctx context.Context, session *execSession, stdout, stderr io.Writer) StreamOutcome {
		return session.Stream(ctx, stdout, stderr)
	}
}

func (e *criExecutor) identityError() error {
	if e.effective.Name == "" {
		return errors.New("CRI discovery stage failed: the shell environment identity is unavailable")
	}
	return errors.New(
		"CRI config/discovery stage failed: the shell instance identity is unavailable because shell.cri.instanceName is empty and no Telegram bot ID was provided; configure shell.cri.instanceName or start the bot through the router with a valid bot identity, then retry",
	)
}

func (e *criExecutor) isVerified(containerID string) bool {
	if containerID == "" {
		return false
	}
	e.verified.Lock()
	defer e.verified.Unlock()
	return e.verifiedContainerID != "" && e.verifiedContainerID == containerID
}

func (e *criExecutor) markVerified(containerID string) {
	if containerID == "" {
		return
	}
	e.verified.Lock()
	defer e.verified.Unlock()
	e.verifiedContainerID = containerID
}

func (e *criExecutor) clearVerified() {
	e.verified.Lock()
	defer e.verified.Unlock()
	e.verifiedContainerID = ""
}

func (e *criExecutor) acquireGuard(ctx context.Context) error {
	if ctxErr := ctx.Err(); ctxErr != nil {
		return e.guardContextError(ctxErr)
	}
	select {
	case e.guard <- struct{}{}:
		return nil
	case <-ctx.Done():
		return e.guardContextError(ctx.Err())
	default:
	}
	if e.guardWaitHook != nil {
		e.guardWaitHook()
	}
	select {
	case e.guard <- struct{}{}:
		return nil
	case <-ctx.Done():
		return e.guardContextError(ctx.Err())
	}
}

func (e *criExecutor) releaseGuard() {
	<-e.guard
}

func (e *criExecutor) guardContextError(ctxErr error) error {
	reason := "canceled"
	if errors.Is(ctxErr, context.DeadlineExceeded) {
		reason = "deadline exceeded"
	}
	message := fmt.Sprintf(
		"CRI recovery stage failed: the call was %s while waiting for the in-process single-flight recovery guard; another recovery was still running, this call made no CRI calls, and the next valid command will rediscover the runtime state; retry when cancellation is no longer requested",
		reason,
	)
	return criErrorWithCause(message, ctxErr)
}

func (e *criExecutor) StartupEnsure(ctx context.Context) error {
	attemptCtx, cancel := context.WithTimeout(ctx, criStartupAttemptTimeout)
	defer cancel()

	_, status, err := e.ensure(attemptCtx)
	if err != nil {
		if status == "" {
			status = criStatusUnavailable
		}
		e.logStageFailure("startup", status, err)
		return err
	}
	e.logStageSuccess("startup", criStatusRunning)
	return nil
}

func (e *criExecutor) ensure(ctx context.Context) (string, criStatus, error) {
	if e.instanceName == "" || e.effective.Name == "" {
		err := e.identityError()
		e.logStageFailure("recovery", criStatusUnavailable, err)
		return "", criStatusUnavailable, err
	}
	if err := e.acquireGuard(ctx); err != nil {
		e.logStageFailure("recovery", criStatusUnavailable, err)
		return "", criStatusUnavailable, err
	}
	defer e.releaseGuard()

	containerID, status, err := e.ensureLocked(ctx)
	if err != nil {
		e.clearVerified()
		if status == "" {
			status = criStatusUnavailable
		}
		e.logStageFailure("recovery", status, err)
		return "", status, err
	}
	e.logStageSuccess("recovery", criStatusRunning)
	return containerID, status, nil
}

func (e *criExecutor) ensureLocked(ctx context.Context) (string, criStatus, error) {
	state := e.discover(ctx)
	discovery := state.discovery
	status := discovery.Status

	if status == criStatusUnavailable {
		e.clearVerified()
		if discovery.Err != nil {
			return "", status, discovery.Err
		}
		return "", status, errors.New(
			"CRI discovery stage failed: the workload state is unavailable and no safe recovery action could be determined; the next command will rediscover the runtime state; verify the CRI adapter is running and reachable through shell.cri.runtimeEndpoint, then retry",
		)
	}

	switch status {
	case criStatusRunning:
		if err := e.model.checkProvisionedMounts(); err != nil {
			e.clearVerified()
			return "", status, e.wrapError("CRI mount isolation check failed before reuse", "correct the configured host paths before executing commands", err)
		}
		if e.isVerified(discovery.ContainerID) {
			e.lifecycleLogger("probe", "skipped").
				WithString("status", string(criStatusRunning)).
				Info("CRI shell readiness probe skipped for verified workload")
			return discovery.ContainerID, status, nil
		}
		e.clearVerified()
		if err := e.probe(ctx, discovery.ContainerID); err != nil {
			return "", status, err
		}
		return discovery.ContainerID, status, nil

	case criStatusMissing:
		e.clearVerified()
		if err := e.prepareWorkload(ctx); err != nil {
			return "", status, err
		}
		if discovery.SandboxID == "" {
			containerID, err := e.createFreshSandboxWorkload(ctx)
			return containerID, status, err
		}
		containerID, err := e.createWorkloadInReadySandbox(ctx, discovery.SandboxID, discovery.SandboxMetadata)
		return containerID, status, err

	case criStatusUnready:
		e.clearVerified()
		if err := e.prepareWorkload(ctx); err != nil {
			return "", status, err
		}
		if err := e.removePodSandbox(ctx, discovery.SandboxID, status, state.containers); err != nil {
			return "", status, err
		}
		containerID, err := e.createFreshSandboxWorkload(ctx)
		return containerID, status, err

	case criStatusStopped, criStatusOutdated, criStatusExpired:
		e.clearVerified()
		if status == criStatusExpired {
			e.lifecycleLogger("recovery", "expired").
				WithString("status", string(criStatusExpired)).
				Info("CRI shell workload lifetime elapsed; recreating workload")
		}
		if err := e.prepareWorkload(ctx); err != nil {
			return "", status, err
		}
		if err := e.removeWorkloadContainer(ctx, discovery.ContainerID, status); err != nil {
			return "", status, err
		}
		_ = e.emptyDirs().retire(discovery.emptyDir, e.hostPaths, e.lifecycleLogger("recovery", "removed").WithString("container", discovery.ContainerID))
		containerID, err := e.createWorkloadInReadySandbox(ctx, discovery.SandboxID, discovery.SandboxMetadata)
		return containerID, status, err

	case criStatusConflict:
		e.clearVerified()
		e.lifecycleLogger("conflict", "detected").
			WithString("status", string(criStatusConflict)).
			WithString("policy", e.effective.CRI.ConflictPolicy).
			WithInt("count", len(state.ownedSandboxIDs)).
			Warn("CRI shell workload conflict detected")
		if e.effective.CRI.ConflictPolicy != criConflictPolicyRecreate {
			e.lifecycleLogger("conflict", "blocked").
				WithString("status", string(criStatusConflict)).
				WithString("policy", e.effective.CRI.ConflictPolicy).
				Warn("CRI shell workload conflict blocked recovery")
			return "", status, e.conflictError(discovery.Details)
		}
		if err := e.prepareWorkload(ctx); err != nil {
			return "", status, err
		}
		for _, sandboxID := range state.ownedSandboxIDs {
			containers := state.containers
			if len(state.ownedSandboxIDs) > 1 {
				var err error
				containers, err = e.client.ListContainers(ctx, sandboxID)
				if err != nil {
					containers = nil
					e.lifecycleLogger("recovery", "cleanup-unconfirmed").
						WithString("sandbox", sandboxID).
						WithString("error", e.redactDetail(err.Error())).
						Warn("could not inspect retired emptyDir annotations; check the original shell.cri.emptyDirRoot for manual cleanup")
				}
			}
			if err := e.removePodSandbox(ctx, sandboxID, status, containers); err != nil {
				return "", status, err
			}
		}
		e.lifecycleLogger("conflict", "resolved").
			WithString("status", string(criStatusConflict)).
			WithString("policy", e.effective.CRI.ConflictPolicy).
			WithInt("count", len(state.ownedSandboxIDs)).
			Info("CRI shell conflicting sandboxes removed")
		containerID, err := e.createFreshSandboxWorkload(ctx)
		return containerID, status, err

	default:
		e.clearVerified()
		err := fmt.Errorf(
			"CRI discovery stage failed: unexpected workload status %q; no mutation was attempted; verify the CRI runtime and retry",
			string(status),
		)
		return "", criStatusUnavailable, err
	}
}

func (e *criExecutor) conflictError(details string) error {
	message := fmt.Sprintf(
		"CRI conflict stage failed: %s; resolve the duplicate or unexpected resources manually, or set shell.environments.%s.cri.conflictPolicy to %q to remove the owned conflicting sandboxes (including any foreign members) and recreate one workload, then retry; no resources were deleted or created",
		details, e.effective.Name,
		criConflictPolicyRecreate,
	)
	return errors.New(message)
}

func (e *criExecutor) prepareWorkload(ctx context.Context) error {
	if err := e.ensureContextActive(ctx, "before provisioning mounted volumes"); err != nil {
		return err
	}
	if err := e.model.ProvisionVolumes(); err != nil {
		return e.wrapError(
			"CRI workload preparation stage failed while provisioning mounted volume host paths",
			"no destructive or creation RPCs were attempted; fix the configured volume host paths and permissions, then retry",
			err,
		)
	}
	if err := e.checkEmptyDirRoot(); err != nil {
		return e.wrapError("CRI emptyDir preparation failed", "allow the bot user to create shell.cri.emptyDirRoot or provide a private directory owned by it (mode 0700); no workload changes were attempted", err)
	}
	if err := e.ensureContextActive(ctx, "before acquiring the workload image"); err != nil {
		return err
	}
	if err := ensureImage(ctx, e.client, e.effective.Name, e.model.Image(), e.model.ImagePullPolicy()); err != nil {
		return e.wrapError(
			"CRI image stage failed while acquiring the configured shell image",
			fmt.Sprintf("existing workload resources were left untouched; check shell.environments.%[1]s.cri.image and shell.environments.%[1]s.cri.imagePullPolicy, image availability, and CRI runtime connectivity, then retry", e.effective.Name),
			err,
		)
	}
	return nil
}

func (e *criExecutor) ensureContextActive(ctx context.Context, action string) error {
	if ctxErr := ctx.Err(); ctxErr != nil {
		if errors.Is(ctxErr, context.DeadlineExceeded) {
			message := fmt.Sprintf(
				"CRI recovery stage failed %s: the caller or startup deadline expired; no additional mutation was attempted and the next valid command will rediscover the runtime state; retry when the caller context is active",
				action,
			)
			return criErrorWithCause(message, ctxErr)
		}
		message := fmt.Sprintf(
			"CRI recovery stage was canceled %s: no additional mutation was attempted and the next valid command will rediscover the runtime state; retry when cancellation is no longer requested",
			action,
		)
		return criErrorWithCause(message, ctxErr)
	}
	return nil
}

func (e *criExecutor) createFreshSandboxWorkload(ctx context.Context) (string, error) {
	sandboxCfg, err := e.model.NewSandboxConfig(e.instanceName)
	if err != nil {
		return "", e.wrapError(
			"CRI sandbox stage failed while building the pod sandbox configuration",
			"no resources were created; correct the configured shell.cri settings and retry",
			err,
		)
	}
	if err := e.ensureContextActive(ctx, "before creating the pod sandbox"); err != nil {
		return "", err
	}
	sandboxID, err := e.client.RunPodSandbox(ctx, sandboxCfg)
	if err != nil {
		return "", e.wrapError(
			"CRI sandbox stage failed while creating the pod sandbox",
			"no speculative cleanup was attempted and the next valid command will rediscover the runtime state; check CRI runtime availability and shell.cri configuration, then retry",
			err,
		)
	}
	if sandboxID == "" {
		return "", errors.New(
			"CRI sandbox stage failed while creating the pod sandbox: the CRI runtime returned an empty sandbox ID; no workload container was created and the next valid command will rediscover the runtime state; check the CRI runtime and retry",
		)
	}
	containerID, err := e.createContainerInSandbox(ctx, sandboxID, sandboxCfg)
	if err != nil {
		return "", err
	}
	if err := e.startContainer(ctx, containerID); err != nil {
		return "", err
	}
	e.logRecreatedWorkload()
	if err := e.probe(ctx, containerID); err != nil {
		return "", err
	}
	return containerID, nil
}

func (e *criExecutor) createWorkloadInReadySandbox(
	ctx context.Context,
	sandboxID string,
	sandboxMetadata *runtimeapi.PodSandboxMetadata,
) (string, error) {
	if sandboxID == "" {
		return "", errors.New(
			"CRI sandbox stage failed: the owned ready sandbox has no recorded ID to create a workload container; no resources were created and the next valid command will rediscover the runtime state; check the CRI runtime and retry",
		)
	}
	sandboxCfg, err := e.model.NewSandboxConfigForExisting(e.instanceName, sandboxMetadata)
	if err != nil {
		return "", e.wrapError(
			"CRI sandbox stage failed while building the sandbox configuration for workload creation",
			"no resources were created; verify the CRI runtime/adapter status output and retry without deleting the existing sandbox",
			err,
		)
	}
	containerID, err := e.createContainerInSandbox(ctx, sandboxID, sandboxCfg)
	if err != nil {
		return "", err
	}
	if err := e.startContainer(ctx, containerID); err != nil {
		return "", err
	}
	e.logRecreatedWorkload()
	if err := e.probe(ctx, containerID); err != nil {
		return "", err
	}
	return containerID, nil
}

func (e *criExecutor) createContainerInSandbox(
	ctx context.Context,
	sandboxID string,
	sandboxCfg *runtimeapi.PodSandboxConfig,
) (string, error) {
	if err := e.ensureContextActive(ctx, "before creating the workload container"); err != nil {
		return "", err
	}
	// Image acquisition and removal can leave a long gap after provisioning.
	if err := e.model.checkProvisionedMounts(); err != nil {
		return "", e.wrapError("CRI mount isolation check failed before creation", "verify the host paths and retry", err)
	}
	if err := checkVolumeSeparation(e.effective.CRI.EmptyDirRoot, e.hostPaths); err != nil {
		return "", err
	}
	cfg := e.model.NewContainerConfig(e.instanceName)
	if err := e.mountEmptyDirs(cfg); err != nil {
		return "", e.wrapError("CRI emptyDir creation failed", "check free space and permissions under shell.cri.emptyDirRoot", err)
	}
	containerID, err := e.client.CreateContainer(ctx, sandboxID, cfg, sandboxCfg)
	if err != nil {
		return "", e.wrapError(
			"CRI workload stage failed while creating the workload container",
			fmt.Sprintf("no speculative cleanup was attempted and the next valid command will rediscover the runtime state; check the image, command, args, mounts, resources and security settings under shell.environments.%s.cri and CRI runtime availability, then retry", e.effective.Name),
			err,
		)
	}
	if containerID == "" {
		return "", errors.New(
			"CRI workload stage failed while creating the workload container: the CRI runtime returned an empty container ID; no start was attempted and the next valid command will rediscover the runtime state; check the CRI runtime and retry",
		)
	}
	return containerID, nil
}

func (e *criExecutor) startContainer(ctx context.Context, containerID string) error {
	if err := e.ensureContextActive(ctx, "before starting the workload container"); err != nil {
		return err
	}
	if err := e.client.StartContainer(ctx, containerID); err != nil {
		return e.wrapError(
			"CRI workload stage failed while starting the workload container",
			fmt.Sprintf("no speculative cleanup was attempted and the next valid command will rediscover the runtime state; ensure shell.environments.%[1]s.cri.command and shell.environments.%[1]s.cri.args keep the container startup process running, check the image and CRI runtime, then retry", e.effective.Name),
			err,
		)
	}
	return nil
}

func (e *criExecutor) removePodSandbox(ctx context.Context, sandboxID string, reason criStatus, containers []*runtimeapi.Container) error {
	if err := e.ensureContextActive(ctx, "before removing the owned sandbox"); err != nil {
		return err
	}
	if err := checkVolumeSeparation(e.effective.CRI.EmptyDirRoot, e.hostPaths); err != nil {
		return err
	}
	logger := e.lifecycleLogger("recovery", "cleanup").
		WithString("sandbox", sandboxID).
		WithString("status", string(reason))
	evidence := sandboxEmptyDirs(ctx, e.client, containers, sandboxID, e.instanceName, e.effective.Name, logger)
	if err := e.client.RemovePodSandbox(ctx, sandboxID); err != nil {
		if reason == criStatusConflict {
			return e.wrapError(
				"CRI conflict cleanup stage failed while removing an owned conflicting sandbox",
				"no new sandbox or workload was created and the next valid command will rediscover the runtime state; check CRI runtime availability and retry",
				err,
			)
		}
		return e.wrapError(
			"CRI sandbox cleanup stage failed while removing the owned sandbox",
			"no new sandbox or workload was created and the next valid command will rediscover the runtime state; check CRI runtime availability and retry",
			err,
		)
	}
	e.lifecycleLogger("recovery", "removed").
		WithString("sandbox", sandboxID).
		WithString("status", string(reason)).
		Info("CRI shell owned sandbox removed")
	for _, generation := range evidence {
		_ = e.emptyDirs().retire(generation, e.hostPaths, logger)
	}
	return nil
}

func (e *criExecutor) removeWorkloadContainer(ctx context.Context, containerID string, reason criStatus) error {
	if err := e.ensureContextActive(ctx, "before removing the existing workload container"); err != nil {
		return err
	}
	if err := checkVolumeSeparation(e.effective.CRI.EmptyDirRoot, e.hostPaths); err != nil {
		return err
	}
	if err := e.client.RemoveContainer(ctx, containerID); err != nil {
		return e.wrapError(
			"CRI workload cleanup stage failed while removing the existing workload container",
			"no replacement container was created and the next valid command will rediscover the runtime state; check CRI runtime availability and retry",
			err,
		)
	}
	e.lifecycleLogger("recovery", "removed").
		WithString("status", string(reason)).
		Info("CRI shell existing workload container removed")
	return nil
}

func (e *criExecutor) logRecreatedWorkload() {
	e.lifecycleLogger("recovery", "recreated").
		Info("CRI shell workload container started")
}

func (e *criExecutor) Discover(ctx context.Context) criDiscovery {
	return e.discover(ctx).discovery
}

func (e *criExecutor) discover(ctx context.Context) criDiscoveryState {
	if e.instanceName == "" || e.effective.Name == "" {
		err := e.identityError()
		return criDiscoveryState{discovery: criDiscovery{
			Status:            criStatusUnavailable,
			RecreationPending: false,
			Details:           "CRI shell instance identity is unavailable; runtime state is unknown and no mutation was attempted",
			Err:               err,
		}}
	}

	labels := environmentLabels(e.instanceName, e.effective.Name)
	listed, err := e.client.ListPodSandboxes(ctx, labels)
	if err != nil {
		err = e.wrapError(
			"CRI connect/discovery stage failed while listing owned shell sandboxes",
			"the runtime state is unknown and no mutation was attempted; verify the CRI adapter is running and reachable through shell.cri.runtimeEndpoint, then retry",
			err,
		)
		return e.unavailableDiscovery("", "", "CRI shell sandbox discovery failed; runtime state is unknown and no mutation was attempted", err)
	}

	counts := sandboxIDCounts(listed)
	var sandboxes []*runtimeapi.PodSandbox
	var ownedSandboxIDs []string
	for _, sandbox := range listed {
		if sandbox != nil && !matchesOwnership(sandbox.GetLabels(), labels) {
			continue
		}
		if sandbox.GetId() == "" || counts[sandbox.GetId()] != 1 {
			err = errors.New(
				"CRI connect/discovery stage failed while validating owned shell sandboxes: the CRI runtime returned a nil entry or an empty or ambiguous ID for the expected ownership labels; runtime state is unknown and no mutation was attempted; verify the CRI adapter response and shell.cri.instanceName configuration, then retry",
			)
			return e.unavailableDiscovery(
				"",
				"",
				"CRI shell sandbox listing contained malformed or foreign ownership metadata; runtime state is unknown and no mutation was attempted",
				err,
			)
		}
		sandboxes = append(sandboxes, sandbox)
		ownedSandboxIDs = append(ownedSandboxIDs, sandbox.GetId())
	}

	if len(sandboxes) == 0 {
		return criDiscoveryState{
			discovery: criDiscovery{
				Status:            criStatusMissing,
				RecreationPending: true,
				Details:           "no owned shell sandbox exists for the configured environment",
			},
			ownedSandboxIDs: ownedSandboxIDs,
		}
	}

	if len(sandboxes) > 1 {
		details := fmt.Sprintf(
			"found %d owned shell sandboxes for this environment (duplicate resources; exactly one is required)",
			len(sandboxes),
		)
		if len(ownedSandboxIDs) > 0 {
			details = fmt.Sprintf("%s; sandbox IDs: %s", details, strings.Join(ownedSandboxIDs, ", "))
		}
		return criDiscoveryState{
			discovery: criDiscovery{
				Status:            criStatusConflict,
				RecreationPending: e.recreationPending(criStatusConflict),
				Details:           details,
			},
			ownedSandboxIDs: ownedSandboxIDs,
		}
	}

	sandbox := sandboxes[0]
	sandboxID := ""
	if sandbox != nil {
		sandboxID = sandbox.GetId()
	}

	sandboxStatus, err := e.client.PodSandboxStatus(ctx, sandboxID)
	if err != nil {
		err = e.wrapError(
			"CRI connect/discovery stage failed while reading the owned sandbox status",
			"the runtime state is unknown and no mutation was attempted; verify the CRI adapter is running and reachable through shell.cri.runtimeEndpoint, then retry",
			err,
		)
		return e.unavailableDiscovery("", sandboxID, "CRI shell sandbox status lookup failed; runtime state is unknown and no mutation was attempted", err)
	}
	if sandboxStatus == nil {
		err = errors.New(
			"CRI connect/discovery stage failed during sandbox status lookup: the CRI runtime returned an empty sandbox status; the runtime state is unknown and no mutation was attempted; check the CRI runtime and adapter health, then retry",
		)
		return e.unavailableDiscovery("", sandboxID, "CRI shell sandbox status was empty; runtime state is unknown and no mutation was attempted", err)
	}
	if sandboxStatus.GetId() != sandboxID {
		err = errors.New(
			"CRI connect/discovery stage failed during sandbox status lookup: the CRI runtime returned a sandbox status whose ID does not match the requested owned shell sandbox; runtime state is unknown and no mutation was attempted; verify the CRI adapter response and retry",
		)
		return e.unavailableDiscovery(
			"",
			sandboxID,
			"CRI shell sandbox status identity did not match the owned sandbox; runtime state is unknown and no mutation was attempted",
			err,
		)
	}
	if len(sandboxStatus.GetLabels()) > 0 && !matchesOwnership(sandboxStatus.GetLabels(), labels) {
		err = errors.New("CRI discovery stage failed: the listed sandbox and its status disagree on environment ownership")
		return e.unavailableDiscovery("", sandboxID, err.Error(), err)
	}
	if criSandboxMetadataConflicts(sandboxStatus.GetMetadata(), sandbox.GetMetadata()) {
		err = errors.New(
			"CRI connect/discovery stage failed: the listing and PodSandboxStatus returned conflicting immutable sandbox metadata (name, UID, namespace, or attempt); the existing sandbox cannot be reused safely and no mutation was attempted; verify the CRI adapter response and retry",
		)
		return e.unavailableDiscovery(
			"",
			sandboxID,
			"CRI shell sandbox metadata conflicts between the listing and status; runtime state is unknown and no mutation was attempted",
			err,
		)
	}
	sandboxMetadata := criSandboxMetadataForReuse(sandboxStatus.GetMetadata(), sandbox.GetMetadata())

	containers, err := e.client.ListContainers(ctx, sandboxID)
	if err != nil {
		err = e.wrapError(
			"CRI connect/discovery stage failed while listing containers in the owned shell sandbox",
			"the runtime state is unknown and no mutation was attempted; verify the CRI adapter is running and reachable through shell.cri.runtimeEndpoint, then retry",
			err,
		)
		return e.unavailableDiscovery("", sandboxID, "CRI shell container listing failed; runtime state is unknown and no mutation was attempted", err)
	}

	for _, container := range containers {
		if container == nil || container.GetId() == "" || container.GetPodSandboxId() != sandboxID {
			err = errors.New(
				"CRI connect/discovery stage failed while validating containers in the owned shell sandbox: the CRI runtime returned a container with missing identity metadata or a PodSandboxId that does not match the requested sandbox; runtime state is unknown and no mutation was attempted; verify the CRI adapter response and retry",
			)
			return e.unavailableDiscovery(
				"",
				sandboxID,
				"CRI shell container listing contained malformed container metadata; runtime state is unknown and no mutation was attempted",
				err,
			)
		}
	}

	expected := make([]*runtimeapi.Container, 0, 1)
	unexpected := 0
	for _, container := range containers {
		if isExpectedWorkloadContainer(container, e.instanceName, e.effective.Name) {
			expected = append(expected, container)
			continue
		}
		unexpected++
	}

	if unexpected > 0 || len(expected) > 1 {
		containerID := ""
		if len(expected) == 1 {
			containerID = expected[0].GetId()
		}
		return criDiscoveryState{
			discovery: criDiscovery{
				Status:            criStatusConflict,
				RecreationPending: e.recreationPending(criStatusConflict),
				ContainerID:       containerID,
				SandboxID:         sandboxID,
				Details:           membershipConflictDetails(sandboxID, len(containers), len(expected), unexpected),
			},
			ownedSandboxIDs: ownedSandboxIDs,
			containers:      containers,
		}
	}

	// An older sandbox cannot acquire a seccomp profile through CreateContainer.
	ready := sandboxStatus.State == runtimeapi.PodSandboxState_SANDBOX_READY &&
		(sandbox.GetAnnotations()[sandboxSeccompKey] == "RuntimeDefault" || sandboxStatus.GetAnnotations()[sandboxSeccompKey] == "RuntimeDefault")
	if len(expected) == 0 {
		status := criStatusMissing
		details := "owned sandbox is ready but has no workload container"
		if !ready {
			status = criStatusUnready
			details = "owned sandbox is not ready and has no workload container"
		}
		if status == criStatusMissing && !criSandboxMetadataUsable(sandboxMetadata) {
			return e.sandboxMetadataUnavailableDiscovery(
				"",
				sandboxID,
				"CRI shell sandbox metadata or UID is unavailable for workload creation; runtime state is unknown and no mutation was attempted",
			)
		}
		return criDiscoveryState{
			discovery: criDiscovery{
				Status:            status,
				RecreationPending: e.recreationPending(status),
				SandboxID:         sandboxID,
				SandboxMetadata:   sandboxMetadata,
				Details:           details,
			},
			ownedSandboxIDs: ownedSandboxIDs,
			containers:      containers,
		}
	}

	container := expected[0]
	containerID := container.GetId()
	if !ready {
		return criDiscoveryState{
			discovery: criDiscovery{
				Status:            criStatusUnready,
				RecreationPending: e.recreationPending(criStatusUnready),
				ContainerID:       containerID,
				SandboxID:         sandboxID,
				Details:           "owned sandbox is not ready",
			},
			ownedSandboxIDs: ownedSandboxIDs,
			containers:      containers,
		}
	}

	containerStatus, err := e.client.ContainerStatus(ctx, containerID)
	if err != nil {
		err = e.wrapError(
			"CRI connect/discovery stage failed while reading the owned workload container status",
			"the runtime state is unknown and no mutation was attempted; verify the CRI adapter is running and reachable through shell.cri.runtimeEndpoint, then retry",
			err,
		)
		return e.unavailableDiscovery(containerID, sandboxID, "CRI shell workload status lookup failed; runtime state is unknown and no mutation was attempted", err)
	}
	if containerStatus == nil {
		err = errors.New(
			"CRI connect/discovery stage failed during workload container status lookup: the CRI runtime returned an empty container status; the runtime state is unknown and no mutation was attempted; check the CRI runtime and adapter health, then retry",
		)
		return e.unavailableDiscovery(containerID, sandboxID, "CRI shell workload status was empty; runtime state is unknown and no mutation was attempted", err)
	}
	if containerStatus.GetId() != containerID {
		err = errors.New(
			"CRI connect/discovery stage failed during workload container status lookup: the CRI runtime returned a container status whose ID does not match the expected workload container; the runtime state is unknown and no mutation was attempted; verify the CRI adapter response and retry",
		)
		return e.unavailableDiscovery(
			containerID,
			sandboxID,
			"CRI shell workload container status identity did not match the expected container; runtime state is unknown and no mutation was attempted",
			err,
		)
	}

	if len(containerStatus.GetLabels()) > 0 && !matchesOwnership(containerStatus.GetLabels(), labels) {
		err = errors.New("CRI discovery stage failed: the listed workload and its status disagree on environment ownership")
		return e.unavailableDiscovery(containerID, sandboxID, err.Error(), err)
	}

	storedHash := containerStatus.GetAnnotations()[configHashAnnotationKey]
	if storedHash == "" {
		storedHash = container.GetAnnotations()[configHashAnnotationKey]
	}
	startedAt, hasStart := criStartedAt(containerStatus.StartedAt)

	base := criDiscovery{
		ContainerID:       containerID,
		SandboxID:         sandboxID,
		StartedAt:         startedAt,
		HasStartTimestamp: hasStart,
		StoredConfigHash:  storedHash,
		emptyDir:          emptyDirAnnotations(container.GetAnnotations()),
	}

	statusEmptyDir := emptyDirAnnotations(containerStatus.GetAnnotations())
	if statusEmptyDir != (emptyDirEvidence{}) {
		if base.emptyDir == (emptyDirEvidence{}) {
			base.emptyDir = statusEmptyDir
		} else if base.emptyDir != statusEmptyDir {
			// A mismatched annotation pair cannot establish cleanup ownership.
			base.emptyDir.fingerprint = ""
		}
	}

	if containerStatus.State != runtimeapi.ContainerState_CONTAINER_RUNNING {
		if !criSandboxMetadataUsable(sandboxMetadata) {
			return e.sandboxMetadataUnavailableDiscovery(
				containerID,
				sandboxID,
				"CRI shell sandbox metadata or UID is unavailable for workload recovery; runtime state is unknown and no mutation was attempted",
			)
		}
		base.Status = criStatusStopped
		base.RecreationPending = e.recreationPending(criStatusStopped)
		base.SandboxMetadata = sandboxMetadata
		base.Details = "owned workload container is not running"
		return criDiscoveryState{discovery: base, ownedSandboxIDs: ownedSandboxIDs}
	}

	if !hasStart {
		err := errors.New(
			"CRI connect/discovery stage failed: the owned workload container is running but its CRI start timestamp is missing or unusable; the workload state cannot be classified and no mutation was attempted; verify the CRI runtime/adapter status output and retry",
		)
		return e.unavailableDiscovery(containerID, sandboxID, "CRI shell workload start timestamp is unavailable; runtime state is unknown and no mutation was attempted", err)
	}

	if storedHash != e.model.ConfigHash() {
		if !criSandboxMetadataUsable(sandboxMetadata) {
			return e.sandboxMetadataUnavailableDiscovery(
				containerID,
				sandboxID,
				"CRI shell sandbox metadata or UID is unavailable for workload recovery; runtime state is unknown and no mutation was attempted",
			)
		}
		base.Status = criStatusOutdated
		base.RecreationPending = e.recreationPending(criStatusOutdated)
		base.SandboxMetadata = sandboxMetadata
		base.Details = fmt.Sprintf(
			"owned workload container %s annotation does not match the effective configuration hash",
			configHashAnnotationKey,
		)
		return criDiscoveryState{discovery: base, ownedSandboxIDs: ownedSandboxIDs}
	}

	if e.effective.CRI.Lifetime > 0 && e.currentTime().Sub(startedAt) >= e.effective.CRI.Lifetime {
		if !criSandboxMetadataUsable(sandboxMetadata) {
			return e.sandboxMetadataUnavailableDiscovery(
				containerID,
				sandboxID,
				"CRI shell sandbox metadata or UID is unavailable for workload recovery; runtime state is unknown and no mutation was attempted",
			)
		}
		base.Status = criStatusExpired
		base.RecreationPending = e.recreationPending(criStatusExpired)
		base.SandboxMetadata = sandboxMetadata
		base.Details = "owned workload container lifetime has elapsed"
		return criDiscoveryState{discovery: base, ownedSandboxIDs: ownedSandboxIDs}
	}

	base.Status = criStatusRunning
	base.RecreationPending = false
	base.SandboxMetadata = sandboxMetadata
	return criDiscoveryState{discovery: base, ownedSandboxIDs: ownedSandboxIDs}
}

func criSandboxMetadataForReuse(
	statusMetadata, listedMetadata *runtimeapi.PodSandboxMetadata,
) *runtimeapi.PodSandboxMetadata {
	if statusMetadata != nil && statusMetadata.GetUid() != "" {
		return statusMetadata
	}
	if listedMetadata != nil && listedMetadata.GetUid() != "" {
		return listedMetadata
	}
	return nil
}

func criSandboxMetadataConflicts(
	statusMetadata, listedMetadata *runtimeapi.PodSandboxMetadata,
) bool {
	if statusMetadata == nil || listedMetadata == nil {
		return false
	}
	return statusMetadata.GetName() != listedMetadata.GetName() ||
		statusMetadata.GetUid() != listedMetadata.GetUid() ||
		statusMetadata.GetNamespace() != listedMetadata.GetNamespace() ||
		statusMetadata.GetAttempt() != listedMetadata.GetAttempt()
}

func criSandboxMetadataUsable(metadata *runtimeapi.PodSandboxMetadata) bool {
	return metadata != nil && metadata.GetUid() != ""
}

func (e *criExecutor) sandboxMetadataUnavailableDiscovery(
	containerID, sandboxID, details string,
) criDiscoveryState {
	err := errors.New(
		"CRI connect/discovery stage failed: the owned shell sandbox metadata or UID is unavailable, so the existing sandbox cannot be reused safely; runtime state is unknown and no mutation was attempted; verify the CRI runtime/adapter status output, then retry",
	)
	return e.unavailableDiscovery(containerID, sandboxID, details, err)
}

func (e *criExecutor) unavailableDiscovery(containerID, sandboxID, details string, err error) criDiscoveryState {
	return criDiscoveryState{discovery: criDiscovery{
		Status:            criStatusUnavailable,
		RecreationPending: false,
		ContainerID:       containerID,
		SandboxID:         sandboxID,
		Details:           details,
		Err:               err,
	}}
}

func (e *criExecutor) recreationPending(status criStatus) bool {
	switch status {
	case criStatusMissing, criStatusUnready, criStatusStopped, criStatusOutdated, criStatusExpired:
		return true
	case criStatusConflict:
		return e.effective.CRI.ConflictPolicy == criConflictPolicyRecreate
	default:
		return false
	}
}

func membershipConflictDetails(sandboxID string, total, expectedCount, unexpected int) string {
	if expectedCount > 1 {
		return fmt.Sprintf(
			"owned sandbox %q contains %d container(s), including %d expected workload container(s) (multiple expected workload containers) and %d unexpected or foreign container(s); expected exactly one container with all four ownership labels and metadata name %q",
			sandboxID,
			total,
			expectedCount,
			unexpected,
			containerName,
		)
	}
	return fmt.Sprintf(
		"owned sandbox %q contains %d container(s), including %d unexpected or foreign container(s) and %d expected workload container(s); expected exactly one container with all four ownership labels and metadata name %q",
		sandboxID,
		total,
		unexpected,
		expectedCount,
		containerName,
	)
}

func criStartedAt(nanoseconds int64) (time.Time, bool) {
	if nanoseconds <= 0 {
		return time.Time{}, false
	}
	started := time.Unix(0, nanoseconds)
	if started.IsZero() {
		return time.Time{}, false
	}
	return started, true
}

func (e *criExecutor) probe(ctx context.Context, containerID string) error {
	probeCtx, cancel := context.WithTimeout(ctx, criProbeAttemptTimeout)
	defer cancel()

	if containerID == "" {
		err := errors.New(
			"CRI probe stage failed because the workload container ID is empty; the readiness probe could not be executed and no resources were removed; the next valid command will rediscover the runtime state; check the CRI runtime and retry",
		)
		e.failProbe(err)
		return err
	}

	marker, err := newLauncherToken(e.randomSource())
	if err != nil {
		probeErr := e.wrapErrorFixed(
			"CRI probe stage failed before launching the readiness command because the per-call random marker could not be generated",
			"the readiness probe was not executed and the workload container was not stopped or removed; retry when the system random source is available",
			err,
		)
		e.failProbe(probeErr)
		return probeErr
	}
	argv := newForegroundLauncherArgv(e.effective.Shell, "", "true", marker)

	session, openErr := e.openSessionFunc()(probeCtx, e.client, containerID, argv)
	if openErr != nil {
		probeErr := e.probeOpenError(ctx, probeCtx, containerID, openErr)
		e.failProbe(probeErr)
		return probeErr
	}

	outcome := e.streamSessionFunc()(probeCtx, session, io.Discard, io.Discard)
	probeErr := e.classifyProbeOutcome(ctx, probeCtx, outcome, containerID)
	if probeErr != nil {
		e.failProbe(probeErr)
		return probeErr
	}
	e.markVerified(containerID)
	e.logStageSuccess("probe", criStatusRunning)
	return nil
}

func (e *criExecutor) failProbe(err error) {
	e.clearVerified()
	e.logStageFailure("probe", "", err)
}

func (e *criExecutor) probeOpenError(
	ctx, probeCtx context.Context,
	containerID string,
	openErr error,
) error {
	if criErrorIndicatesContainerAbsent(openErr) {
		return e.probeExitedStartupError(0, openErr)
	}
	if criIsUnsupportedStreamProtocolError(openErr) {
		return newCRIUnsupportedStreamProtocolError()
	}
	if parentErr := ctx.Err(); parentErr != nil {
		if errors.Is(parentErr, context.DeadlineExceeded) {
			return criErrorWithCause(
				"CRI probe stage failed: the caller deadline expired before the readiness probe could complete Exec negotiation; the workload container was not stopped or removed; retry when the caller context is active",
				parentErr,
			)
		}
		return criErrorWithCause(
			"CRI probe stage failed: the readiness probe was canceled by the caller before Exec negotiation completed; the workload container was not stopped or removed; retry when cancellation is no longer requested",
			parentErr,
		)
	}
	if errors.Is(openErr, errCRIExecNegotiationEstablishTimeout) {
		return e.wrapErrorFixed(
			"CRI probe stage failed before the readiness command stream was established because Exec negotiation exceeded the 15-second establishment deadline",
			"the workload container was not stopped or removed; verify the workload container is running, the CRI runtime is responsive through shell.cri.runtimeEndpoint, and its streaming listener is bound to loopback (for cri-dockerd use --streaming-bind-addr=127.0.0.1) and reachable from the bot, then retry",
			openErr,
		)
	}
	if errors.Is(probeCtx.Err(), context.DeadlineExceeded) || errors.Is(openErr, context.DeadlineExceeded) {
		return e.probeTimeoutError(openErr, false)
	}
	if criErrorIndicatesConnectFailure(openErr) {
		return e.wrapError(
			"CRI probe stage failed while negotiating Exec because the CRI runtime is unavailable",
			"the workload container was not stopped or removed; verify the CRI adapter is running and reachable through shell.cri.runtimeEndpoint, then retry",
			openErr,
		)
	}
	if criErrorIndicatesStreamListenerFailure(openErr) {
		return e.wrapError(
			"CRI probe stage failed before the readiness command stream was established",
			"the workload container was not stopped or removed; ensure the CRI adapter streaming listener is bound to loopback (for cri-dockerd use --streaming-bind-addr=127.0.0.1) and reachable from the bot, then retry",
			openErr,
		)
	}
	return e.probeOpenGenericError(probeCtx, containerID, openErr)
}

func (e *criExecutor) probeOpenGenericError(
	probeCtx context.Context,
	containerID string,
	openErr error,
) error {
	transportReason := criTransportReasonFor(openErr)
	reason := e.criTransportFailureDescription(openErr)
	prefix := fmt.Sprintf(
		"CRI probe stage failed while negotiating an exec session for the readiness probe (%s)",
		reason,
	)
	runningGuidance := "the workload container remains running and was not stopped or removed; verify the configured shell exists in the image, ensure the CRI adapter is reachable through shell.cri.runtimeEndpoint, and ensure its streaming listener is bound to loopback (for cri-dockerd use --streaming-bind-addr=127.0.0.1) and reachable, then retry"
	unknownGuidance := "the workload container was not stopped or removed; verify the workload container state through shell.cri.runtimeEndpoint, verify the configured shell exists in the image, and ensure the CRI adapter and its loopback streaming listener (for cri-dockerd use --streaming-bind-addr=127.0.0.1) are reachable, then retry"
	if transportReason == criTransportReasonExecutableNotFound {
		runningGuidance = fmt.Sprintf(criExecutableNotFoundRunningGuidance, e.effective.Name)
		unknownGuidance = fmt.Sprintf(criExecutableNotFoundUnknownGuidance, e.effective.Name)
	}

	running, observed, absent := false, false, false
	if containerID != "" && probeCtx.Err() == nil {
		running, observed, absent = e.probeContainerState(probeCtx, containerID)
	}
	if absent || (observed && !running) {
		return e.probeExitedStartupError(0, openErr)
	}
	if observed && running {
		if transportReason == criTransportReasonExecutableNotFound {
			return e.wrapErrorFixed(prefix, runningGuidance, openErr)
		}
		return e.wrapError(prefix, runningGuidance, openErr)
	}
	if transportReason == criTransportReasonExecutableNotFound {
		return e.wrapErrorFixed(
			fmt.Sprintf("%s, and the workload container state could not be verified", prefix),
			unknownGuidance,
			openErr,
		)
	}
	return e.wrapError(
		fmt.Sprintf("%s, and the workload container state could not be verified", prefix),
		unknownGuidance,
		openErr,
	)
}

const (
	criExecutableNotFoundRunningGuidance = "the workload container remains running and was not stopped or removed; verify that the configured shell exists in the image and check shell.environments.%s.cri.image and the configured shell, then retry"
	criExecutableNotFoundUnknownGuidance = "the workload container was not stopped or removed; verify the workload container state through shell.cri.runtimeEndpoint, verify that the configured shell exists in the image, and check shell.environments.%s.cri.image and the configured shell, then retry"
)

func (e *criExecutor) classifyProbeOutcome(ctx, probeCtx context.Context, outcome StreamOutcome, containerID string) error {
	if outcome.Err == nil {
		return nil
	}
	if exitCode, typed := ClassifyStreamError(outcome.Err); typed {
		if exitCode == 0 {
			return nil
		}
		return e.probeExitError(probeCtx, outcome.Err, containerID, exitCode)
	}
	commandStarted := outcome.CommandStarted()
	if criIsUnsupportedStreamProtocolError(outcome.Err) && !commandStarted {
		return newCRIUnsupportedStreamProtocolError()
	}

	if errors.Is(ctx.Err(), context.Canceled) {
		return criErrorWithCause(
			"CRI probe stage failed: the readiness probe was canceled by the caller before completion; the workload container was not stopped or removed; retry when cancellation is no longer requested",
			ctx.Err(),
		)
	}
	if errors.Is(probeCtx.Err(), context.DeadlineExceeded) ||
		errors.Is(ctx.Err(), context.DeadlineExceeded) ||
		errors.Is(outcome.Err, context.DeadlineExceeded) {
		return e.probeTimeoutError(outcome.Err, commandStarted)
	}
	if criErrorIndicatesContainerAbsent(outcome.Err) {
		return e.probeExitedStartupError(0, outcome.Err)
	}
	return e.probeGenericOutcomeError(probeCtx, outcome, containerID, commandStarted)
}

func (e *criExecutor) probeGenericOutcomeError(
	probeCtx context.Context,
	outcome StreamOutcome,
	containerID string,
	commandStarted bool,
) error {
	transportReason := criTransportReasonFor(outcome.Err)
	reason := e.criTransportFailureDescription(outcome.Err)
	prefix := fmt.Sprintf(
		"CRI probe stage failed before the readiness command stream was established: no switched-protocol upgrade was observed (%s)",
		reason,
	)
	runningGuidance := "the workload container remains running and was not stopped or removed; ensure the CRI adapter is reachable through shell.cri.runtimeEndpoint and its streaming listener is bound to loopback (for cri-dockerd use --streaming-bind-addr=127.0.0.1) and reachable from the bot, then retry"
	unknownGuidance := "the workload container was not stopped or removed; verify the workload container state through shell.cri.runtimeEndpoint, ensure the CRI adapter is reachable and its streaming listener is bound to loopback (for cri-dockerd use --streaming-bind-addr=127.0.0.1) and reachable from the bot, then retry"
	if commandStarted {
		prefix = fmt.Sprintf(
			"CRI probe stage failed after the readiness command stream was established: the probe stream did not report a normal exit status (%s)",
			reason,
		)
		runningGuidance = fmt.Sprintf(
			"the workload container remains running and was not stopped or removed; ensure the CRI adapter and its loopback streaming listener (for cri-dockerd use --streaming-bind-addr=127.0.0.1) are healthy and reachable from the bot; %s",
			criUnknownOutcomeWarning,
		)
		unknownGuidance = fmt.Sprintf(
			"the workload container was not stopped or removed; verify the workload container state through shell.cri.runtimeEndpoint, ensure the CRI adapter and its loopback streaming listener (for cri-dockerd use --streaming-bind-addr=127.0.0.1) are healthy and reachable from the bot; %s",
			criUnknownOutcomeWarning,
		)
	}
	if transportReason == criTransportReasonExecutableNotFound {
		if commandStarted {
			runningGuidance = fmt.Sprintf("%s; %s", fmt.Sprintf(criExecutableNotFoundRunningGuidance, e.effective.Name), criUnknownOutcomeWarning)
			unknownGuidance = fmt.Sprintf("%s; %s", fmt.Sprintf(criExecutableNotFoundUnknownGuidance, e.effective.Name), criUnknownOutcomeWarning)
		} else {
			runningGuidance = fmt.Sprintf(criExecutableNotFoundRunningGuidance, e.effective.Name)
			unknownGuidance = fmt.Sprintf(criExecutableNotFoundUnknownGuidance, e.effective.Name)
		}
	}

	running, observed, absent := false, false, false
	if containerID != "" && probeCtx.Err() == nil {
		running, observed, absent = e.probeContainerState(probeCtx, containerID)
	}
	if absent || (observed && !running) {
		return e.probeExitedStartupError(0, outcome.Err)
	}
	if observed && running {
		return e.wrapErrorFixed(prefix, runningGuidance, outcome.Err)
	}
	return e.wrapErrorFixed(
		fmt.Sprintf("%s, and the workload container state could not be verified", prefix),
		unknownGuidance,
		outcome.Err,
	)
}

func (e *criExecutor) probeTimeoutError(cause error, commandStarted bool) error {
	seconds := int(criProbeAttemptTimeout / time.Second)
	if cause == nil {
		cause = context.DeadlineExceeded
	}
	if commandStarted {
		message := fmt.Sprintf(
			"CRI probe stage failed: the readiness probe did not finish within %d seconds after the command stream was established (the %d-second probe attempt deadline or the caller deadline expired first); the workload container was not stopped or removed; ensure the CRI adapter streaming listener is bound to loopback (for cri-dockerd use --streaming-bind-addr=127.0.0.1) and reachable from the bot, then retry",
			seconds,
			seconds,
		)
		return sanitizedCauseErrorWithReason(message, cause, nil, cause, criTransportReasonTimeout)
	}
	message := fmt.Sprintf(
		"CRI probe stage failed: the readiness probe did not finish within %d seconds before the command stream was established (the %d-second probe attempt deadline or the caller deadline expired first); the workload container was not stopped or removed; ensure the CRI adapter streaming listener is bound to loopback (for cri-dockerd use --streaming-bind-addr=127.0.0.1) and reachable from the bot, then retry",
		seconds,
		seconds,
	)
	return sanitizedCauseErrorWithReason(message, cause, nil, cause, criTransportReasonTimeout)
}

func (e *criExecutor) probeExitError(ctx context.Context, cause error, containerID string, exitCode int) error {
	running, observed, absent := e.probeContainerState(ctx, containerID)
	if absent || (observed && !running) {
		return e.probeExitedStartupError(exitCode, cause)
	}
	shellName := e.effective.Shell
	if observed && running {
		if exitCode == 127 {
			message := fmt.Sprintf(
				"CRI probe stage failed: the readiness probe exited with status 127 while the workload container is still running; exit status 127 typically means the configured shell %q could not be found or executed; verify that the configured shell exists in the image and that shell.environments.%[2]s.cri.command and shell.environments.%[2]s.cri.args keep the startup process running, then retry; the workload container remains running and was not stopped or removed",
				shellName, e.effective.Name,
			)
			return criErrorWithCause(message, cause)
		}
		message := fmt.Sprintf(
			"CRI probe stage failed: the readiness probe exited with status %d while the workload container is still running; this is an observation rather than a confirmed cause; check the configured shell %q, shell.environments.%[3]s.cri.command, shell.environments.%[3]s.cri.args, image entrypoint, mounts, and securityContext for conditions that make the probe exit nonzero, then retry; the workload container remains running and was not stopped or removed",
			exitCode,
			shellName, e.effective.Name,
		)
		return criErrorWithCause(message, cause)
	}
	message := fmt.Sprintf(
		"CRI probe stage failed: the readiness probe exited with status %d and the workload container state could not be verified; check shell.environments.%[3]s.cri.command, shell.environments.%[3]s.cri.args, and shell.environments.%[3]s.cri.image so the startup process stays running, verify the configured shell %[2]q exists in the image, and ensure the CRI runtime is reachable through shell.cri.runtimeEndpoint, then retry; the workload container was not stopped or removed",
		exitCode,
		shellName, e.effective.Name,
	)
	return criErrorWithCause(message, cause)
}

func (e *criExecutor) probeExitedStartupError(exitCode int, cause error) error {
	if exitCode == 127 {
		message := fmt.Sprintf("CRI probe stage failed: the readiness probe exited with status 127 and the workload container is no longer running; exit status 127 may indicate the configured shell could not be found or launched, and the workload container likely exited because the startup process ended; ensure the configured shell exists in the image and that shell.environments.%[1]s.cri.command and shell.environments.%[1]s.cri.args keep the container's main process running, then retry; the workload container was not stopped or removed and the next valid command will rediscover the runtime state", e.effective.Name)
		return criErrorWithCause(message, cause)
	}
	message := fmt.Sprintf("CRI probe stage failed: the workload container is no longer running, so the readiness probe could not run or complete; the configured startup process likely exited immediately; ensure shell.environments.%[1]s.cri.command and shell.environments.%[1]s.cri.args keep the container's main process running (and that the image entrypoint stays running), then retry; the workload container was not stopped or removed and the next valid command will rediscover the runtime state", e.effective.Name)
	return criErrorWithCause(message, cause)
}

func (e *criExecutor) probeContainerState(ctx context.Context, containerID string) (running, observed, absent bool) {
	status, err := e.client.ContainerStatus(ctx, containerID)
	if err != nil {
		return false, false, criErrorIndicatesContainerAbsent(err)
	}
	if status == nil || status.GetId() != containerID {
		return false, false, false
	}
	return status.State == runtimeapi.ContainerState_CONTAINER_RUNNING, true, false
}

func criErrorIndicatesContainerAbsent(err error) bool {
	if err == nil {
		return false
	}
	if criIsGRPCNotFound(err) {
		return true
	}
	lower := strings.ToLower(err.Error())
	for _, fragment := range []string{
		"runtime resource was not found",
		"container not found",
		"sandbox not found",
		"no such container",
		"no such sandbox",
		"container not running",
		"container is not running",
		"container is absent",
		"container absent",
		"container exited",
		"container is exited",
		"container has exited",
	} {
		if strings.Contains(lower, fragment) {
			return true
		}
	}
	return false
}

func criErrorIndicatesConnectFailure(err error) bool {
	if err == nil {
		return false
	}
	if criIsGRPCUnavailable(err) {
		return true
	}
	lower := strings.ToLower(err.Error())
	if strings.Contains(lower, "runtime is unavailable") ||
		strings.Contains(lower, "cri adapter is running") ||
		strings.Contains(lower, "dial unix") ||
		strings.Contains(lower, "failed to connect") {
		return true
	}
	return strings.Contains(lower, "connection refused") &&
		!strings.Contains(lower, "streaming") &&
		!strings.Contains(lower, "loopback")
}

func criErrorIndicatesStreamListenerFailure(err error) bool {
	if err == nil {
		return false
	}
	lower := strings.ToLower(err.Error())
	for _, fragment := range []string{
		"streaming listener",
		"streaming request",
		"streaming connection",
		"loopback",
		"--streaming-bind-addr",
		"redirect not allowed",
		"redirected the upgrade",
		"destination url",
		"exec session url",
		"switched-protocol upgrade",
	} {
		if strings.Contains(lower, fragment) {
			return true
		}
	}
	return false
}
