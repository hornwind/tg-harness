package shell

import (
	"cmp"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/pkg/config"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
)

const (
	workloadNamespace       = "tg-harness"
	containerName           = "shell"
	sandboxSeccompKey       = "tg-harness.io/sandbox-seccomp"
	configHashAnnotationKey = "tg-harness.io/config-hash"

	managedByLabelKey   = "app.kubernetes.io/managed-by"
	componentLabelKey   = "app.kubernetes.io/component"
	instanceLabelKey    = "app.kubernetes.io/instance"
	environmentLabelKey = "tg-harness.io/environment"

	managedByValue = "tg-harness"
	componentValue = "shell"
)

const (
	workloadImagePullPolicyIfNotPresent = "IfNotPresent"
	workloadImagePullPolicyAlways       = "Always"
	workloadImagePullPolicyNever        = "Never"

	workloadHostPathTypeDirectory         = "Directory"
	workloadHostPathTypeDirectoryOrCreate = "DirectoryOrCreate"

	workloadDefaultDropCapability = "ALL"

	workloadCPUPeriodMicroseconds = 100000
	workloadCPUQuotaScale         = 100

	workloadMetadataAttempt   = 1
	workloadConfigHashVersion = 2

	implicitEmptyDirTmpVolumeName = "tg-harness-tmp"
	implicitEmptyDirTmpMountPath  = "/tmp"
)

func effectiveInstanceName(configured string, botID int64) string {
	if configured != "" {
		return configured
	}
	if botID <= 0 {
		return ""
	}
	return fmt.Sprintf("bot-%d", botID)
}

func ownershipLabels(instanceName string) map[string]string {
	return map[string]string{
		managedByLabelKey: managedByValue,
		componentLabelKey: componentValue,
		instanceLabelKey:  instanceName,
	}
}

func environmentLabels(instanceName, environment string) map[string]string {
	labels := ownershipLabels(instanceName)
	labels[environmentLabelKey] = environment
	return labels
}

func matchesOwnership(labels, expected map[string]string) bool {
	for key, value := range expected {
		if actual, ok := labels[key]; !ok || actual != value {
			return false
		}
	}
	return true
}

func isExpectedWorkloadContainer(container *runtimeapi.Container, instanceName, environment string) bool {
	return container.GetMetadata().GetName() == containerName &&
		matchesOwnership(container.GetLabels(), environmentLabels(instanceName, environment))
}

func workloadSandboxName(instanceName, environment string) string {
	// Share one DNS label between both ASCII names, reserving a hyphen.
	const budget = 63 - 1
	ownerLen := min(len(instanceName), max(budget/2, budget-len(environment)))
	owner := strings.NewReplacer("_", "-", ".", "-").Replace(strings.ToLower(instanceName[:ownerLen]))
	env := environment[:min(len(environment), budget-ownerLen)]
	return strings.TrimRight(owner, "-") + "-" + strings.TrimRight(env, "-")
}

type imageClient interface {
	ImageStatus(ctx context.Context, image string) (*runtimeapi.Image, error)
	PullImage(ctx context.Context, image string) (string, error)
}

func ensureImage(ctx context.Context, client imageClient, environment, image, pullPolicy string) error {
	prefix := fmt.Sprintf("shell.environments.%s.cri", environment)
	if err := validateWorkloadImagePullPolicy(prefix, pullPolicy); err != nil {
		return err
	}
	if client == nil {
		return fmt.Errorf("failed to acquire image %q: image client is not configured; connect to the CRI runtime and retry", image)
	}

	if pullPolicy == workloadImagePullPolicyAlways {
		return pullWorkloadImage(ctx, client, image)
	}

	status, err := lookupWorkloadImageStatus(ctx, client, image)
	if err != nil {
		return err
	}
	if status != nil {
		return nil
	}
	if pullPolicy == workloadImagePullPolicyIfNotPresent {
		return pullWorkloadImage(ctx, client, image)
	}
	return fmt.Errorf(
		"image %q is not present on the runtime and %s.imagePullPolicy is %q; pre-pull the image or change the policy to %q or %q and retry",
		image, prefix,
		workloadImagePullPolicyNever,
		workloadImagePullPolicyIfNotPresent,
		workloadImagePullPolicyAlways,
	)
}

func lookupWorkloadImageStatus(ctx context.Context, client imageClient, image string) (*runtimeapi.Image, error) {
	status, err := client.ImageStatus(ctx, image)
	if err != nil {
		return nil, fmt.Errorf("failed to look up image %q status: %w; local presence is unknown and the image was not pulled; check CRI runtime connectivity and retry", image, err)
	}
	return status, nil
}

func pullWorkloadImage(ctx context.Context, client imageClient, image string) error {
	if _, err := client.PullImage(ctx, image); err != nil {
		return fmt.Errorf("failed to pull image %q: %w; check the image reference, registry access, and CRI runtime connectivity, then retry", image, err)
	}
	return nil
}

func validateWorkloadImagePullPolicy(prefix, pullPolicy string) error {
	switch pullPolicy {
	case workloadImagePullPolicyIfNotPresent, workloadImagePullPolicyAlways, workloadImagePullPolicyNever:
		return nil
	default:
		return fmt.Errorf(
			"%s.imagePullPolicy must be %q, %q, or %q, got %q; set a supported pull policy and retry", prefix,
			workloadImagePullPolicyIfNotPresent,
			workloadImagePullPolicyAlways,
			workloadImagePullPolicyNever,
			pullPolicy,
		)
	}
}

type workloadEnv struct {
	Name  string
	Value string
}

type workloadVolume struct {
	Name        string
	ConfigIndex int
	HostPath    string
	Type        string
}

type workloadMount struct {
	VolumeName string
	HostPath   string
	MountPath  string
	ReadOnly   bool
}

type workloadModel struct {
	environment              string
	image                    string
	imagePullPolicy          string
	command                  []string
	args                     []string
	workingDir               string
	env                      []workloadEnv
	cpuLimitMillis           int64
	memoryLimitBytes         int64
	runAsUser                *int64
	runAsGroup               *int64
	allowPrivilegeEscalation bool
	readOnlyRootFilesystem   bool
	dropCapabilities         []string
	seccomp                  config.ShellSeccompProfile
	volumes                  []workloadVolume
	mounts                   []workloadMount
	emptyDirRoot             string
	usesEmptyDir             bool
	protectedMountPaths      []criHostPath
	configHash               string
}

func newWorkloadModel(cfg config.ShellEffective, configuredHostPaths ...criHostPath) (workloadModel, error) {
	cri := cfg.CRI
	prefix := fmt.Sprintf("shell.environments.%s.cri", cfg.Name)

	if err := validateWorkloadImage(prefix, cri.Image); err != nil {
		return workloadModel{}, err
	}
	if err := validateWorkloadImagePullPolicy(prefix, cri.ImagePullPolicy); err != nil {
		return workloadModel{}, err
	}

	command, err := copyWorkloadStrings(cri.Command, prefix+".command")
	if err != nil {
		return workloadModel{}, err
	}
	args, err := copyWorkloadStrings(cri.Args, prefix+".args")
	if err != nil {
		return workloadModel{}, err
	}
	if err := validateWorkloadWorkingDir(prefix, cri.WorkingDir); err != nil {
		return workloadModel{}, err
	}
	env, err := buildWorkloadEnv(prefix, cri.Env)
	if err != nil {
		return workloadModel{}, err
	}
	if err := validateWorkloadResources(prefix, cri.CPULimitMillis, cri.MemoryLimitBytes); err != nil {
		return workloadModel{}, err
	}
	runAsUser, runAsGroup, dropCapabilities, err := normalizeWorkloadSecurity(prefix, cri)
	if err != nil {
		return workloadModel{}, err
	}
	volumes, mounts, err := buildWorkloadVolumesAndMounts(prefix, cri.Volumes, cri.VolumeMounts)
	if err != nil {
		return workloadModel{}, err
	}
	seccomp, err := normalizeWorkloadSeccomp(prefix, cri.SeccompProfile)
	if err != nil {
		return workloadModel{}, err
	}
	if implicitEmptyDirTmpEnabled(cri) {
		volumes = append(volumes, workloadVolume{
			Name:        implicitEmptyDirTmpVolumeName,
			ConfigIndex: -1,
			Type:        "emptyDir",
		})
		mounts = append(mounts, workloadMount{
			VolumeName: implicitEmptyDirTmpVolumeName,
			MountPath:  implicitEmptyDirTmpMountPath,
		})
	}

	model := workloadModel{
		environment:              cfg.Name,
		image:                    cri.Image,
		imagePullPolicy:          cri.ImagePullPolicy,
		command:                  command,
		args:                     args,
		workingDir:               cri.WorkingDir,
		env:                      env,
		cpuLimitMillis:           cri.CPULimitMillis,
		memoryLimitBytes:         cri.MemoryLimitBytes,
		runAsUser:                runAsUser,
		runAsGroup:               runAsGroup,
		allowPrivilegeEscalation: cri.AllowPrivilegeEscalation,
		readOnlyRootFilesystem:   cri.ReadOnlyRootFilesystem,
		dropCapabilities:         dropCapabilities,
		seccomp:                  seccomp,
		emptyDirRoot:             cri.EmptyDirRoot,
		volumes:                  volumes,
		mounts:                   mounts,
	}
	if parsed, parseErr := url.Parse(cri.RuntimeEndpoint); parseErr == nil && parsed.Scheme == "unix" && parsed.Path != "" {
		model.protectedMountPaths = append(model.protectedMountPaths, criHostPath{
			configPath: "the CRI runtime endpoint socket",
			path:       parsed.Path,
		})
	}
	if cri.EmptyDirRoot != "" {
		model.protectedMountPaths = append(model.protectedMountPaths, criHostPath{
			configPath: "shell.cri.emptyDirRoot",
			path:       cri.EmptyDirRoot,
		})
	}
	for _, protected := range configuredHostPaths {
		if protected.seccompProfile {
			model.protectedMountPaths = append(model.protectedMountPaths, protected)
		}
	}
	if seccomp.LocalhostProfile != "" {
		profile := criSeccompHostPath(cfg.Name, seccomp.LocalhostProfile)
		if !slices.Contains(model.protectedMountPaths, profile) {
			model.protectedMountPaths = append(model.protectedMountPaths, profile)
		}
	}
	for _, volume := range volumes {
		if volume.Type == "emptyDir" {
			if !filepath.IsAbs(cri.EmptyDirRoot) {
				return workloadModel{}, fmt.Errorf("shell.cri.emptyDirRoot must be an absolute path when emptyDir volumes or an implicit /tmp mount are configured; set shell.cri.emptyDirRoot and retry")
			}
			model.usesEmptyDir = true
			break
		}
	}
	model.configHash, err = computeWorkloadConfigHash(model)
	if err != nil {
		return workloadModel{}, err
	}
	return model, nil
}

func (m workloadModel) Image() string {
	return m.image
}

func (m workloadModel) ImagePullPolicy() string {
	return m.imagePullPolicy
}

func (m workloadModel) ConfigHash() string {
	return m.configHash
}

// Record every directory entered, including those left via ".." or another link.
func resolveProtectedPath(name string, visited map[string]bool) (string, error) {
	const maxLinks = 40 // Linux path resolution limit.
	links := 0
	dir, rest := "/", name
	for rest != "" {
		part, tail, _ := strings.Cut(rest, "/")
		rest = tail
		if part == "" || part == "." {
			continue
		}
		next := filepath.Join(dir, part)
		visited[next] = true
		info, err := os.Lstat(next)
		if errors.Is(err, fs.ErrNotExist) {
			// A socket may not exist yet. Preserve its resolved parent and missing suffix.
			return filepath.Join(next, rest), nil
		}
		if err != nil {
			return "", err
		}
		if info.Mode()&os.ModeSymlink == 0 {
			dir = next
			continue
		}
		links++
		if links > maxLinks {
			return "", fmt.Errorf("too many symbolic links")
		}
		target, err := os.Readlink(next)
		if err != nil {
			return "", err
		}
		if filepath.IsAbs(target) {
			dir = "/"
		}
		// Resolve links before processing any subsequent ".." component.
		rest = fmt.Sprintf("%s/%s", target, rest)
	}
	return dir, nil
}

func (m workloadModel) checkMountIsolation() error {
	for _, volume := range m.volumes {
		if volume.Type == "emptyDir" {
			continue
		}
		key := fmt.Sprintf("shell.environments.%s.cri.volumes[%d]", m.environment, volume.ConfigIndex)
		if volume.HostPath == "/" {
			return fmt.Errorf(
				"%s.hostPath.path must not be %q for volume %q; choose a dedicated host directory and retry",
				key, "/", volume.Name,
			)
		}
	}
	for _, protected := range m.protectedMountPaths {
		var visited map[string]bool
		var resolved string
		for _, mount := range m.mounts {
			if mount.HostPath == "" || (protected.seccompProfile && mount.ReadOnly) {
				continue
			}
			if visited == nil {
				visited = make(map[string]bool)
				var err error
				resolved, err = resolveProtectedPath(protected.path, visited)
				if err != nil {
					if pathErr, ok := errors.AsType[*os.PathError](err); ok && protected.seccompProfile {
						err = pathErr.Err
					}
					return fmt.Errorf("cannot resolve %s for mount isolation: %w; verify the host path and permissions", protected.configPath, err)
				}
			}
			if visited[mount.HostPath] || hostPathsOverlap(mount.HostPath, protected.path) || hostPathsOverlap(mount.HostPath, resolved) {
				return fmt.Errorf("hostPath for volume %q overlaps %s; choose a separate host directory and retry", mount.VolumeName, protected.configPath)
			}
		}
	}
	return nil
}

func (m workloadModel) ProvisionVolumes() error {
	if err := m.checkMountIsolation(); err != nil {
		return err
	}
	for _, volume := range m.volumes {
		if volume.Type == "emptyDir" {
			continue
		}
		key := fmt.Sprintf("shell.environments.%s.cri.volumes[%d]", m.environment, volume.ConfigIndex)
		err := checkHostDirectory(volume.HostPath)
		if err != nil {
			if !errors.Is(err, fs.ErrNotExist) {
				return fmt.Errorf("%s.hostPath.path %q for volume %q is unsafe: %w; check parent directories and permissions and retry", key, volume.HostPath, volume.Name, err)
			}
			if volume.Type != workloadHostPathTypeDirectoryOrCreate {
				return fmt.Errorf(
					"volume %q host path %q does not exist and hostPath type is %q; create the directory first, correct %s.hostPath.path, or use hostPath type %q and retry",
					volume.Name,
					volume.HostPath,
					workloadHostPathTypeDirectory,
					key,
					workloadHostPathTypeDirectoryOrCreate,
				)
			}
			if err := os.MkdirAll(volume.HostPath, 0o755); err != nil {
				return fmt.Errorf("could not create volume %q host path %q with mode 0755: %w; check parent directory permissions and retry", volume.Name, volume.HostPath, err)
			}
		}
	}
	return nil
}

func (m workloadModel) checkProvisionedMounts() error {
	if err := m.checkMountIsolation(); err != nil {
		return err
	}
	for _, volume := range m.volumes {
		if volume.Type == "emptyDir" {
			continue
		}
		if err := checkHostDirectory(volume.HostPath); err != nil {
			return fmt.Errorf("shell.environments.%s.cri.volumes[%d].hostPath.path for volume %q is no longer a safe directory: %w", m.environment, volume.ConfigIndex, volume.Name, err)
		}
	}
	return nil
}

func checkHostDirectory(hostPath string) error {
	cleaned := path.Clean(hostPath)
	cur := "/"
	for _, part := range strings.Split(strings.TrimPrefix(cleaned, "/"), "/") {
		if part == "" {
			continue
		}
		cur = path.Join(cur, part)
		info, err := os.Lstat(cur)
		if err != nil {
			return err
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return fmt.Errorf("path component %q is a symlink", cur)
		}
		if !info.IsDir() {
			return fmt.Errorf("path component %q is not a directory", cur)
		}
	}
	return nil
}

func hostPathsOverlap(a, b string) bool {
	a = path.Clean(a)
	b = path.Clean(b)
	if a == "/" || b == "/" {
		return true
	}
	return a == b || strings.HasPrefix(a, fmt.Sprintf("%s/", b)) || strings.HasPrefix(b, fmt.Sprintf("%s/", a))
}

func implicitEmptyDirTmpEnabled(cri config.ShellCRIEffective) bool {
	if !cri.ReadOnlyRootFilesystem || cri.EmptyDirRoot == "" {
		return false
	}
	for _, mount := range cri.VolumeMounts {
		if path.Clean(mount.MountPath) == implicitEmptyDirTmpMountPath {
			return false
		}
	}
	return true
}

func normalizeWorkloadSeccomp(prefix string, profile config.ShellSeccompProfile) (config.ShellSeccompProfile, error) {
	switch profile.Type {
	case "":
		profile.Type = "RuntimeDefault"
	case "RuntimeDefault", "Localhost", "Unconfined":
	default:
		return config.ShellSeccompProfile{}, fmt.Errorf(
			"%s.securityContext.seccompProfile.type must be %q, %q, or %q, got %q; correct the configured seccomp profile and retry", prefix,
			"RuntimeDefault", "Localhost", "Unconfined", profile.Type,
		)
	}
	if profile.Type == "Localhost" {
		if strings.ContainsRune(profile.LocalhostProfile, '\x00') || !path.IsAbs(profile.LocalhostProfile) || path.Clean(profile.LocalhostProfile) != profile.LocalhostProfile {
			return config.ShellSeccompProfile{}, fmt.Errorf(
				"%s.securityContext.seccompProfile.localhostProfile must be a clean absolute path without NUL, got %q; correct the profile path and retry", prefix,
				profile.LocalhostProfile,
			)
		}
	} else if profile.LocalhostProfile != "" {
		return config.ShellSeccompProfile{}, fmt.Errorf(
			"%s.securityContext.seccompProfile.localhostProfile must be empty unless %s.securityContext.seccompProfile.type is %q, got %q; remove localhostProfile or set type to %q and retry", prefix, prefix,
			"Localhost", profile.LocalhostProfile, "Localhost",
		)
	}
	return profile, nil
}

func (m workloadModel) NewSandboxConfig(instanceName string) (*runtimeapi.PodSandboxConfig, error) {
	if !utf8.ValidString(instanceName) {
		return nil, fmt.Errorf("cannot build sandbox config: instance name must be valid UTF-8; configure a valid shell.cri.instanceName or bot identity and retry")
	}
	uid, err := newWorkloadSandboxUID()
	if err != nil {
		return nil, err
	}
	return m.buildSandboxConfig(instanceName, &runtimeapi.PodSandboxMetadata{
		Name:      workloadSandboxName(instanceName, m.environment),
		Uid:       uid,
		Namespace: workloadNamespace,
		Attempt:   workloadMetadataAttempt,
	}), nil
}

func (m workloadModel) NewSandboxConfigForExisting(
	instanceName string,
	metadata *runtimeapi.PodSandboxMetadata,
) (*runtimeapi.PodSandboxConfig, error) {
	if !utf8.ValidString(instanceName) {
		return nil, fmt.Errorf("cannot build sandbox config for the existing sandbox: instance name must be valid UTF-8; configure a valid shell.cri.instanceName or bot identity and retry")
	}
	if metadata == nil || metadata.GetUid() == "" {
		return nil, fmt.Errorf("cannot build sandbox config for the existing sandbox: the discovered pod sandbox metadata or UID is unavailable; do not create a container in an unidentified sandbox, verify the CRI runtime/adapter status output, then retry")
	}
	return m.buildSandboxConfig(instanceName, &runtimeapi.PodSandboxMetadata{
		Name:      metadata.GetName(),
		Uid:       metadata.GetUid(),
		Namespace: metadata.GetNamespace(),
		Attempt:   metadata.GetAttempt(),
	}), nil
}

func (m workloadModel) buildSandboxConfig(
	instanceName string,
	metadata *runtimeapi.PodSandboxMetadata,
) *runtimeapi.PodSandboxConfig {
	return &runtimeapi.PodSandboxConfig{
		Metadata:    metadata,
		Annotations: map[string]string{sandboxSeccompKey: "RuntimeDefault"},
		Labels:      environmentLabels(instanceName, m.environment),
		Linux: &runtimeapi.LinuxPodSandboxConfig{
			SecurityContext: &runtimeapi.LinuxSandboxSecurityContext{
				Seccomp: &runtimeapi.SecurityProfile{ProfileType: runtimeapi.SecurityProfile_RuntimeDefault},
				NamespaceOptions: &runtimeapi.NamespaceOption{
					Network: runtimeapi.NamespaceMode_POD,
				},
			},
		},
	}
}

func (m workloadModel) NewContainerConfig(instanceName string) *runtimeapi.ContainerConfig {
	containerConfig := &runtimeapi.ContainerConfig{
		Metadata: &runtimeapi.ContainerMetadata{
			Name:    containerName,
			Attempt: workloadMetadataAttempt,
		},
		Image:       &runtimeapi.ImageSpec{Image: m.image},
		WorkingDir:  m.workingDir,
		Labels:      environmentLabels(instanceName, m.environment),
		Annotations: map[string]string{configHashAnnotationKey: m.configHash},
		Linux: &runtimeapi.LinuxContainerConfig{
			Resources:       m.newContainerResources(),
			SecurityContext: m.newContainerSecurityContext(),
		},
	}
	if len(m.command) > 0 {
		containerConfig.Command = copyStringSlice(m.command)
	}
	if len(m.args) > 0 {
		containerConfig.Args = copyStringSlice(m.args)
	}
	if len(m.env) > 0 {
		containerConfig.Envs = make([]*runtimeapi.KeyValue, 0, len(m.env))
		for _, entry := range m.env {
			value := make([]byte, len(entry.Value))
			copy(value, entry.Value)
			containerConfig.Envs = append(containerConfig.Envs, &runtimeapi.KeyValue{
				Key:   entry.Name,
				Value: value,
			})
		}
	}
	if len(m.mounts) > 0 {
		containerConfig.Mounts = make([]*runtimeapi.Mount, 0, len(m.mounts))
		for _, mount := range m.mounts {
			containerConfig.Mounts = append(containerConfig.Mounts, &runtimeapi.Mount{
				ContainerPath: mount.MountPath,
				HostPath:      mount.HostPath,
				Readonly:      mount.ReadOnly,
			})
		}
	}
	return containerConfig
}

func (m workloadModel) newContainerResources() *runtimeapi.LinuxContainerResources {
	resources := &runtimeapi.LinuxContainerResources{}
	if m.cpuLimitMillis > 0 {
		resources.CpuPeriod = workloadCPUPeriodMicroseconds
		resources.CpuQuota = m.cpuLimitMillis * workloadCPUQuotaScale
	}
	if m.memoryLimitBytes > 0 {
		resources.MemoryLimitInBytes = m.memoryLimitBytes
		resources.MemorySwapLimitInBytes = m.memoryLimitBytes
	}
	return resources
}

func (m workloadModel) newContainerSecurityContext() *runtimeapi.LinuxContainerSecurityContext {
	profile := &runtimeapi.SecurityProfile{ProfileType: runtimeapi.SecurityProfile_RuntimeDefault}
	switch m.seccomp.Type {
	case "Unconfined":
		profile.ProfileType = runtimeapi.SecurityProfile_Unconfined
	case "Localhost":
		profile.ProfileType = runtimeapi.SecurityProfile_Localhost
		profile.LocalhostRef = m.seccomp.LocalhostProfile
	}
	securityContext := &runtimeapi.LinuxContainerSecurityContext{
		Seccomp:        profile,
		Capabilities:   &runtimeapi.Capability{DropCapabilities: copyStringSlice(m.dropCapabilities)},
		NoNewPrivs:     !m.allowPrivilegeEscalation,
		ReadonlyRootfs: m.readOnlyRootFilesystem,
	}
	if m.runAsUser != nil {
		securityContext.RunAsUser = &runtimeapi.Int64Value{Value: *m.runAsUser}
	}
	if m.runAsGroup != nil {
		securityContext.RunAsGroup = &runtimeapi.Int64Value{Value: *m.runAsGroup}
	}
	return securityContext
}

func newWorkloadSandboxUID() (string, error) {
	var raw [16]byte
	if _, err := io.ReadFull(rand.Reader, raw[:]); err != nil {
		return "", fmt.Errorf("could not generate sandbox UID: %w; the system random source failed, retry workload creation", err)
	}
	return hex.EncodeToString(raw[:]), nil
}

func validateWorkloadImage(prefix, image string) error {
	if image == "" {
		return fmt.Errorf("%s.image must not be empty; set the configured container image and retry", prefix)
	}
	if !utf8.ValidString(image) {
		return fmt.Errorf("%s.image must be valid UTF-8; correct the configured image reference and retry", prefix)
	}
	if strings.ContainsRune(image, '\x00') {
		return fmt.Errorf("%s.image must not contain NUL bytes; correct the configured image reference and retry", prefix)
	}
	return nil
}

func copyWorkloadStrings(values []string, key string) ([]string, error) {
	if len(values) == 0 {
		return nil, nil
	}
	for i, value := range values {
		if !utf8.ValidString(value) {
			return nil, fmt.Errorf("%s[%d] must be valid UTF-8; remove or replace invalid bytes and retry", key, i)
		}
		if strings.ContainsRune(value, '\x00') {
			return nil, fmt.Errorf("%s[%d] must not contain NUL bytes; remove NUL bytes and retry", key, i)
		}
	}
	return copyStringSlice(values), nil
}

func validateWorkloadWorkingDir(prefix, workingDir string) error {
	if workingDir == "" {
		return nil
	}
	if !utf8.ValidString(workingDir) {
		return fmt.Errorf("%s.workingDir must be valid UTF-8; correct the configured working directory and retry", prefix)
	}
	if strings.ContainsRune(workingDir, '\x00') {
		return fmt.Errorf("%s.workingDir must not contain NUL bytes; correct the configured working directory and retry", prefix)
	}
	if !strings.HasPrefix(workingDir, "/") {
		return fmt.Errorf("%s.workingDir must be an absolute container path starting with \"/\", got %q; use an absolute path or leave it empty to use the image working directory", prefix, workingDir)
	}
	return nil
}

func buildWorkloadEnv(prefix string, env []config.ShellEnvVar) ([]workloadEnv, error) {
	out := make([]workloadEnv, 0, len(env))
	seen := make(map[string]int, len(env))
	for i, entry := range env {
		if entry.Name == "" {
			return nil, fmt.Errorf("%s.env[%d].name must not be empty; set a static environment variable name and retry", prefix, i)
		}
		if !utf8.ValidString(entry.Name) {
			return nil, fmt.Errorf("%s.env[%d].name must be valid UTF-8; correct the environment variable name and retry", prefix, i)
		}
		if strings.ContainsRune(entry.Name, '\x00') {
			return nil, fmt.Errorf("%s.env[%d].name must not contain NUL bytes; correct the environment variable name and retry", prefix, i)
		}
		if strings.ContainsRune(entry.Name, '=') {
			return nil, fmt.Errorf("%s.env[%d].name must not contain \"=\", got %q; use a valid environment variable name and retry", prefix, i, entry.Name)
		}
		if !utf8.ValidString(entry.Value) {
			return nil, fmt.Errorf("%s.env[%d].value must be valid UTF-8; correct the value and retry", prefix, i)
		}
		if strings.ContainsRune(entry.Value, '\x00') {
			return nil, fmt.Errorf("%s.env[%d].value must not contain NUL bytes; correct the value and retry", prefix, i)
		}
		if first, ok := seen[entry.Name]; ok {
			return nil, fmt.Errorf("%s.env[%d].name duplicates %s.env[%d].name (%q); static environment variable names must be unique", prefix, i, prefix, first, entry.Name)
		}
		seen[entry.Name] = i
		out = append(out, workloadEnv{Name: entry.Name, Value: entry.Value})
	}
	slices.SortFunc(out, func(a, b workloadEnv) int {
		return cmp.Compare(a.Name, b.Name)
	})
	return out, nil
}

func validateWorkloadResources(prefix string, cpuLimitMillis, memoryLimitBytes int64) error {
	if cpuLimitMillis < 0 {
		return fmt.Errorf("%s.resources.limits.cpu must not be negative, got %d milli-CPU; use 0 to disable the limit or a positive limit and retry", prefix, cpuLimitMillis)
	}
	if cpuLimitMillis > math.MaxInt64/workloadCPUQuotaScale {
		return fmt.Errorf("%s.resources.limits.cpu limit %d milli-CPU is too large to convert to a CRI CPU quota; choose a smaller limit or 0 to disable it", prefix, cpuLimitMillis)
	}
	if memoryLimitBytes < 0 {
		return fmt.Errorf("%s.resources.limits.memory must not be negative, got %d bytes; use 0 to disable the limit or a positive byte count and retry", prefix, memoryLimitBytes)
	}
	return nil
}

func normalizeWorkloadSecurity(prefix string, cri config.ShellCRIEffective) (*int64, *int64, []string, error) {
	var runAsUser *int64
	if cri.RunAsUser != nil {
		if *cri.RunAsUser < 0 {
			return nil, nil, nil, fmt.Errorf("%s.securityContext.runAsUser must be non-negative, got %d; set a non-negative user ID or omit it to use the image identity", prefix, *cri.RunAsUser)
		}
		runAsUser = new(*cri.RunAsUser)
	}

	var runAsGroup *int64
	if cri.RunAsGroup != nil {
		if *cri.RunAsGroup < 0 {
			return nil, nil, nil, fmt.Errorf("%s.securityContext.runAsGroup must be non-negative, got %d; set a non-negative group ID or omit it", prefix, *cri.RunAsGroup)
		}
		if cri.RunAsUser == nil {
			return nil, nil, nil, fmt.Errorf("%s.securityContext.runAsGroup requires %s.securityContext.runAsUser; set runAsUser or omit runAsGroup to use the image identity", prefix, prefix)
		}
		runAsGroup = new(*cri.RunAsGroup)
	}

	drops := cri.DropCapabilities
	if drops == nil {
		drops = []string{workloadDefaultDropCapability}
	}
	dropCapabilities := make([]string, len(drops))
	seen := make(map[string]int, len(drops))
	for i, capability := range drops {
		if capability == "" {
			return nil, nil, nil, fmt.Errorf("%s.securityContext.capabilities.drop[%d] must not be empty; use a capability name such as \"ALL\" or remove the entry", prefix, i)
		}
		if !utf8.ValidString(capability) {
			return nil, nil, nil, fmt.Errorf("%s.securityContext.capabilities.drop[%d] must be valid UTF-8; correct the capability name and retry", prefix, i)
		}
		if strings.ContainsRune(capability, '\x00') {
			return nil, nil, nil, fmt.Errorf("%s.securityContext.capabilities.drop[%d] must not contain NUL bytes; correct the capability name and retry", prefix, i)
		}
		if first, ok := seen[capability]; ok {
			return nil, nil, nil, fmt.Errorf("%s.securityContext.capabilities.drop[%d] duplicates drop[%d] (%q); capability drops must be unique", prefix, i, first, capability)
		}
		seen[capability] = i
		dropCapabilities[i] = capability
	}
	return runAsUser, runAsGroup, dropCapabilities, nil
}

func buildWorkloadVolumesAndMounts(prefix string, configuredVolumes []config.ShellVolume, configuredMounts []config.ShellVolumeMount) ([]workloadVolume, []workloadMount, error) {
	volumeByName := make(map[string]workloadVolume, len(configuredVolumes))
	volumeIndexByName := make(map[string]int, len(configuredVolumes))
	volumeOrder := make([]workloadVolume, 0, len(configuredVolumes))
	for i, entry := range configuredVolumes {
		if entry.Name == "" {
			return nil, nil, fmt.Errorf("%s.volumes[%d].name must not be empty; set a unique volume name and retry", prefix, i)
		}
		if !utf8.ValidString(entry.Name) {
			return nil, nil, fmt.Errorf("%s.volumes[%d].name must be valid UTF-8; correct the volume name and retry", prefix, i)
		}
		if strings.ContainsRune(entry.Name, '\x00') {
			return nil, nil, fmt.Errorf("%s.volumes[%d].name must not contain NUL bytes; correct the volume name and retry", prefix, i)
		}
		if entry.Name == implicitEmptyDirTmpVolumeName {
			return nil, nil, fmt.Errorf(
				"%s.volumes[%d].name %q is reserved for the implicit /tmp emptyDir volume; choose another volume name and retry", prefix,
				i, entry.Name,
			)
		}
		if first, ok := volumeIndexByName[entry.Name]; ok {
			return nil, nil, fmt.Errorf("%s.volumes[%d].name duplicates %s.volumes[%d].name (%q); volume names must be unique", prefix, i, prefix, first, entry.Name)
		}
		volume := workloadVolume{Name: entry.Name, ConfigIndex: i, Type: "emptyDir"}
		if entry.EmptyDir == nil {
			if err := validateWorkloadHostPath(prefix, i, entry.HostPath); err != nil {
				return nil, nil, err
			}
			volume.HostPath = entry.HostPath.Path
			volume.Type = entry.HostPath.Type
		}
		volumeByName[entry.Name] = volume
		volumeIndexByName[entry.Name] = i
		volumeOrder = append(volumeOrder, volume)
	}

	referenced := make(map[string]bool, len(volumeOrder))
	mountPathIndex := make(map[string]int, len(configuredMounts))
	mounts := make([]workloadMount, 0, len(configuredMounts))
	for i, entry := range configuredMounts {
		if entry.Name == "" {
			return nil, nil, fmt.Errorf("%s.volumeMounts[%d].name must not be empty; reference a configured volume name and retry", prefix, i)
		}
		volume, ok := volumeByName[entry.Name]
		if !ok {
			return nil, nil, fmt.Errorf("%s.volumeMounts[%d].name references unknown volume %q; declare it under %s.volumes and retry", prefix, i, entry.Name, prefix)
		}
		if !utf8.ValidString(entry.MountPath) {
			return nil, nil, fmt.Errorf("%s.volumeMounts[%d].mountPath must be valid UTF-8; correct the mount path and retry", prefix, i)
		}
		if strings.ContainsRune(entry.MountPath, '\x00') {
			return nil, nil, fmt.Errorf("%s.volumeMounts[%d].mountPath must not contain NUL bytes; correct the mount path and retry", prefix, i)
		}
		if !strings.HasPrefix(entry.MountPath, "/") {
			return nil, nil, fmt.Errorf("%s.volumeMounts[%d].mountPath must be an absolute container path starting with \"/\", got %q; use an absolute path and retry", prefix, i, entry.MountPath)
		}
		if first, duplicate := mountPathIndex[entry.MountPath]; duplicate {
			return nil, nil, fmt.Errorf("%s.volumeMounts[%d].mountPath duplicates %s.volumeMounts[%d].mountPath (%q); mount paths must be unique", prefix, i, prefix, first, entry.MountPath)
		}
		mountPathIndex[entry.MountPath] = i
		referenced[entry.Name] = true
		mounts = append(mounts, workloadMount{
			VolumeName: entry.Name,
			HostPath:   volume.HostPath,
			MountPath:  entry.MountPath,
			ReadOnly:   entry.ReadOnly,
		})
	}

	volumes := make([]workloadVolume, 0, len(volumeOrder))
	for _, volume := range volumeOrder {
		if referenced[volume.Name] {
			volumes = append(volumes, volume)
		}
	}
	return volumes, mounts, nil
}

func validateWorkloadHostPath(prefix string, index int, hostPath config.ShellHostPath) error {
	if hostPath.Type != workloadHostPathTypeDirectory && hostPath.Type != workloadHostPathTypeDirectoryOrCreate {
		return fmt.Errorf(
			"%s.volumes[%d].hostPath.type must be %q or %q, got %q; use one of the supported hostPath types and retry", prefix,
			index,
			workloadHostPathTypeDirectory,
			workloadHostPathTypeDirectoryOrCreate,
			hostPath.Type,
		)
	}
	if !utf8.ValidString(hostPath.Path) {
		return fmt.Errorf("%s.volumes[%d].hostPath.path must be valid UTF-8; correct the path and retry", prefix, index)
	}
	if strings.ContainsRune(hostPath.Path, '\x00') {
		return fmt.Errorf("%s.volumes[%d].hostPath.path must not contain NUL bytes; correct the path and retry", prefix, index)
	}
	if !strings.HasPrefix(hostPath.Path, "/") {
		return fmt.Errorf("%s.volumes[%d].hostPath.path must be an absolute host path starting with \"/\", got %q; use an absolute path and retry", prefix, index, hostPath.Path)
	}
	if path.Clean(hostPath.Path) != hostPath.Path {
		return fmt.Errorf("%s.volumes[%d].hostPath.path must be a clean absolute path (no trailing slash or dot segments), got %q; correct the path and retry", prefix, index, hostPath.Path)
	}
	return nil
}

func copyStringSlice(values []string) []string {
	out := make([]string, len(values))
	copy(out, values)
	return out
}

type workloadHashEnv struct {
	Name  string `json:"name"`
	Value string `json:"value"`
}

type workloadHashVolume struct {
	Name     string `json:"name"`
	HostPath string `json:"host_path"`
	Type     string `json:"type"`
}

type workloadHashMount struct {
	VolumeName string `json:"volume_name"`
	MountPath  string `json:"mount_path"`
	ReadOnly   bool   `json:"read_only"`
}

type workloadConfigHashInput struct {
	Version                  int                        `json:"version"`
	Image                    string                     `json:"image"`
	Command                  []string                   `json:"command"`
	Args                     []string                   `json:"args"`
	WorkingDir               string                     `json:"working_dir"`
	Env                      []workloadHashEnv          `json:"env"`
	CPUUnlimited             bool                       `json:"cpu_unlimited"`
	CPULimitMillis           int64                      `json:"cpu_limit_millis"`
	MemoryUnlimited          bool                       `json:"memory_unlimited"`
	MemoryLimitBytes         int64                      `json:"memory_limit_bytes"`
	RunAsUser                *int64                     `json:"run_as_user"`
	RunAsGroup               *int64                     `json:"run_as_group"`
	AllowPrivilegeEscalation bool                       `json:"allow_privilege_escalation"`
	ReadOnlyRootFilesystem   bool                       `json:"read_only_root_filesystem"`
	DropCapabilities         []string                   `json:"drop_capabilities"`
	Seccomp                  config.ShellSeccompProfile `json:"seccomp"`
	EmptyDirRoot             string                     `json:"empty_dir_root,omitempty"`
	Volumes                  []workloadHashVolume       `json:"volumes"`
	Mounts                   []workloadHashMount        `json:"mounts"`
}

func computeWorkloadConfigHash(m workloadModel) (string, error) {
	env := make([]workloadHashEnv, 0, len(m.env))
	for _, entry := range m.env {
		env = append(env, workloadHashEnv(entry))
	}
	slices.SortFunc(env, func(a, b workloadHashEnv) int {
		return cmp.Compare(a.Name, b.Name)
	})

	dropCapabilities := copyStringSlice(m.dropCapabilities)
	slices.Sort(dropCapabilities)

	volumes := make([]workloadHashVolume, 0, len(m.volumes))
	for _, volume := range m.volumes {
		volumes = append(volumes, workloadHashVolume{
			Name:     volume.Name,
			HostPath: volume.HostPath,
			Type:     volume.Type,
		})
	}
	slices.SortFunc(volumes, func(a, b workloadHashVolume) int {
		return cmp.Compare(a.Name, b.Name)
	})

	mounts := make([]workloadHashMount, 0, len(m.mounts))
	for _, mount := range m.mounts {
		mounts = append(mounts, workloadHashMount{
			VolumeName: mount.VolumeName,
			MountPath:  mount.MountPath,
			ReadOnly:   mount.ReadOnly,
		})
	}
	slices.SortFunc(mounts, func(a, b workloadHashMount) int {
		if order := cmp.Compare(a.MountPath, b.MountPath); order != 0 {
			return order
		}
		return cmp.Compare(a.VolumeName, b.VolumeName)
	})

	var activeRoot string
	if m.usesEmptyDir {
		activeRoot = m.emptyDirRoot
	}
	canonical, err := json.Marshal(workloadConfigHashInput{
		Version:                  workloadConfigHashVersion,
		Image:                    m.image,
		Command:                  copyStringSlice(m.command),
		Args:                     copyStringSlice(m.args),
		WorkingDir:               m.workingDir,
		Env:                      env,
		CPUUnlimited:             m.cpuLimitMillis == 0,
		CPULimitMillis:           m.cpuLimitMillis,
		MemoryUnlimited:          m.memoryLimitBytes == 0,
		MemoryLimitBytes:         m.memoryLimitBytes,
		RunAsUser:                m.runAsUser,
		RunAsGroup:               m.runAsGroup,
		AllowPrivilegeEscalation: m.allowPrivilegeEscalation,
		ReadOnlyRootFilesystem:   m.readOnlyRootFilesystem,
		DropCapabilities:         dropCapabilities,
		Seccomp:                  m.seccomp,
		EmptyDirRoot:             activeRoot,
		Volumes:                  volumes,
		Mounts:                   mounts,
	})
	if err != nil {
		return "", fmt.Errorf("could not serialize shell workload configuration for hashing: %w; report this internal error and retry", err)
	}
	sum := sha256.Sum256(canonical)
	return fmt.Sprintf("sha256:%s", hex.EncodeToString(sum[:])), nil
}
