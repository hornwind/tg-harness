package shell

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
)

func prepareCRI(ctx context.Context, client criClient, cfg config.ShellSnapshot, paths []criHostPath) error {
	cri := cfg.CRI
	if cri == nil {
		return nil
	}
	if cri.InstanceName == "" {
		return errors.New(
			"CRI startup preparation failed: the shell instance identity is unavailable because shell.cri.instanceName is empty and no Telegram bot ID was provided; configure shell.cri.instanceName or start the bot through the router with a valid bot identity, then retry",
		)
	}
	if client == nil {
		return errors.New(
			"CRI startup preparation failed: the CRI client is not available; initialize the CRI runtime connection before startup preparation and retry",
		)
	}
	redactor := newSensitiveRedactor(cri.RuntimeEndpoint, cri.InstanceName, cri.EmptyDirRoot)
	labels := ownershipLabels(cri.InstanceName)
	sandboxes, err := client.ListPodSandboxes(ctx, labels)
	if err != nil {
		return fmt.Errorf("inventory CRI sandboxes through shell.cri.runtimeEndpoint: %w", err)
	}

	if err := checkVolumeSeparation(cri.EmptyDirRoot, paths); err != nil {
		return err
	}
	for _, name := range slices.Sorted(maps.Keys(cfg.Environments)) {
		effective := cfg.Environments[name]
		if effective.Runtime != "cri" || !environmentUsesTemporaryStorage(effective) {
			continue
		}
		location := newEmptyDirLocation(cri.EmptyDirRoot, cri.RuntimeEndpoint, cri.InstanceName, name)
		if err := location.checkParent(); err != nil {
			return fmt.Errorf("check shell.cri.emptyDirRoot for environment %q: %w", name, err)
		}
	}

	counts := sandboxIDCounts(sandboxes)
	var failures []error
	for _, sandbox := range sandboxes {
		if !matchesOwnership(sandbox.GetLabels(), labels) {
			continue
		}
		id := sandbox.GetId()
		environment := sandbox.GetLabels()[environmentLabelKey]
		if effective, ok := cfg.Environments[environment]; ok && effective.Runtime == "cri" {
			continue
		}
		logger := criLifecycleLogger("prune", "retired").
			WithString("environment", environment).
			WithString("sandbox", id)
		if !cri.PruneUnconfiguredEnvironments {
			logger.Warn("unconfigured CRI sandbox remains on the runtime; restore its environment or enable shell.cri.pruneUnconfiguredEnvironments")
			continue
		}
		if id == "" || counts[id] != 1 {
			failures = append(failures, fmt.Errorf("confirm CRI sandbox identity for environment %q: missing or duplicate sandbox ID %q", environment, id))
			continue
		}
		var evidence []emptyDirEvidence
		if environmentLabel.MatchString(environment) && environment != "host" && environment != "default" {
			containers, err := client.ListContainers(ctx, id)
			if err != nil {
				logger.WithString("error", redactor.Redact(err.Error())).Warn("could not inspect retired emptyDir annotations; check the original shell.cri.emptyDirRoot for manual cleanup")
			} else {
				evidence = sandboxEmptyDirs(ctx, client, containers, id, cri.InstanceName, environment, logger)
			}
		} else {
			logger.Warn("retired sandbox has no usable environment label for emptyDir attribution; check the original shell.cri.emptyDirRoot for manual cleanup")
		}

		if err := checkVolumeSeparation(cri.EmptyDirRoot, paths); err != nil {
			failures = append(failures, fmt.Errorf("prune CRI sandbox %q for environment %q: %w", id, environment, err))
			continue
		}
		// Sandbox removal also removes its member containers.
		if err := client.RemovePodSandbox(ctx, id); err != nil {
			failures = append(failures, fmt.Errorf("prune CRI sandbox %q for environment %q: %w", id, environment, err))
			continue
		}
		logger.Info("removed unconfigured CRI sandbox")
		location := newEmptyDirLocation(cri.EmptyDirRoot, cri.RuntimeEndpoint, cri.InstanceName, environment)
		for _, generation := range evidence {
			if err := location.retire(generation, paths, logger); err != nil {
				failures = append(failures, fmt.Errorf("prune CRI sandbox %q for environment %q: %w", id, environment, err))
			}
		}
	}
	return errors.Join(failures...)
}

func environmentUsesTemporaryStorage(effective config.ShellEffective) bool {
	for _, volume := range effective.CRI.Volumes {
		if volume.EmptyDir != nil {
			return true
		}
	}
	return implicitEmptyDirTmpEnabled(effective.CRI)
}

func sandboxIDCounts(sandboxes []*runtimeapi.PodSandbox) map[string]int {
	counts := make(map[string]int, len(sandboxes))
	for _, sandbox := range sandboxes {
		counts[sandbox.GetId()]++
	}
	return counts
}

func sandboxEmptyDirs(ctx context.Context, client criClient, containers []*runtimeapi.Container, id, instance, environment string, logger *logging.Logger) []emptyDirEvidence {
	counts := make(map[string]int, len(containers))
	for _, container := range containers {
		counts[container.GetId()]++
	}
	var evidence []emptyDirEvidence
	for _, container := range containers {
		if container.GetPodSandboxId() != id || !isExpectedWorkloadContainer(container, instance, environment) {
			continue
		}
		generation := emptyDirAnnotations(container.GetAnnotations())
		if generation == (emptyDirEvidence{}) {
			continue
		}
		if container.GetId() == "" || counts[container.GetId()] != 1 {
			logger.WithString("container", container.GetId()).Warn("could not attribute retired emptyDir to a unique container; check the original shell.cri.emptyDirRoot for manual cleanup")
			continue
		}
		status, err := client.ContainerStatus(ctx, container.Id)
		if err != nil || status.GetId() != container.Id || status.GetMetadata().GetName() != containerName ||
			!matchesOwnership(status.GetLabels(), environmentLabels(instance, environment)) {
			logger.WithString("container", container.Id).Warn("could not confirm retired container ownership; check the original shell.cri.emptyDirRoot for manual cleanup")
			continue
		}
		if emptyDirAnnotations(status.GetAnnotations()) != generation {
			logger.WithString("container", container.Id).Warn("retired emptyDir annotations disagree; check the original shell.cri.emptyDirRoot for manual cleanup")
			continue
		}
		evidence = append(evidence, generation)
	}
	return evidence
}
