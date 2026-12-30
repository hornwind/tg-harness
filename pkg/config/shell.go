package config

import (
	"cmp"
	"fmt"
	"maps"
	"math"
	"net/url"
	"path"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"k8s.io/apimachinery/pkg/api/resource"
)

const (
	shellRuntimeCRI  = "cri"
	shellRuntimeHost = "host"

	shellNameSH   = "sh"
	shellNameBash = "bash"
	shellNameZsh  = "zsh"

	shellConflictPolicyError    = "Error"
	shellConflictPolicyRecreate = "Recreate"

	shellImagePullIfNotPresent = "IfNotPresent"
	shellImagePullAlways       = "Always"
	shellImagePullNever        = "Never"

	shellHostPathDirectory         = "Directory"
	shellHostPathDirectoryOrCreate = "DirectoryOrCreate"

	defaultShellRuntime         = shellRuntimeHost
	defaultShellName            = shellNameBash
	defaultShellTimeoutText     = "60s"
	defaultShellMaxOutputBytes  = 32768
	defaultShellCRIEndpoint     = "unix:///run/cri-dockerd.sock"
	defaultShellCRILifetimeText = "0"
	defaultShellCRIConflict     = shellConflictPolicyError
	defaultShellCRIPullPolicy   = shellImagePullIfNotPresent
	defaultShellCRICPU          = "1000m"
	defaultShellCRIMemory       = "1Gi"

	shellSeccompRuntimeDefault = "RuntimeDefault"
	shellSeccompLocalhost      = "Localhost"
	shellSeccompUnconfined     = "Unconfined"

	shellReservedImplicitTmpVolumeName = "tg-harness-tmp"
)

var (
	defaultShellInheritEnv     = []string{"PATH", "HOME", "LANG", "USER", "TZ"}
	defaultShellDropCapability = []string{"ALL"}

	shellInstanceLabelValueRE = regexp.MustCompile(`^[A-Za-z0-9]([A-Za-z0-9._-]{0,61}[A-Za-z0-9])?$`)
	environmentNameRE         = regexp.MustCompile(`^[a-z0-9]([-a-z0-9]*[a-z0-9])?$`)
)

// ShellEnvVar is a static environment entry. Names are non-empty and contain
// no '=' or NUL; values contain no NUL and are never expanded.
type ShellEnvVar struct {
	Name  string `yaml:"name" mapstructure:"name"`
	Value string `yaml:"value" mapstructure:"value"`
}

// ShellHostPath is a named hostPath volume source. Type is Directory or
// DirectoryOrCreate.
type ShellHostPath struct {
	Path string `yaml:"path" mapstructure:"path"`
	Type string `yaml:"type" mapstructure:"type"`
}

// ShellEmptyDir is an emptyDir volume source with no configurable options.
// A non-zero blank field keeps distinct clones from sharing an address.
type ShellEmptyDir struct {
	_ byte
}

// ShellVolume is a named hostPath or emptyDir volume referenced by mounts.
type ShellVolume struct {
	Name     string         `yaml:"name" mapstructure:"name"`
	HostPath ShellHostPath  `yaml:"hostPath" mapstructure:"hostPath"`
	EmptyDir *ShellEmptyDir `yaml:"emptyDir" mapstructure:"emptyDir"`
}

// ShellVolumeMount mounts a named volume into the workload container.
type ShellVolumeMount struct {
	Name      string `yaml:"name" mapstructure:"name"`
	MountPath string `yaml:"mountPath" mapstructure:"mountPath"`
	ReadOnly  bool   `yaml:"readOnly" mapstructure:"readOnly"`
}

// ShellHostEffective is the normalized host-runtime configuration.
type ShellHostEffective struct {
	InheritEnv []string
	Env        []ShellEnvVar
	WorkingDir string
}

// ShellCRIEffective is the normalized CRI-runtime configuration.
type ShellCRIEffective struct {
	RuntimeEndpoint          string
	InstanceName             string
	Lifetime                 time.Duration
	LifetimeText             string
	ConflictPolicy           string
	Image                    string
	ImagePullPolicy          string
	Command                  []string
	Args                     []string
	WorkingDir               string
	Env                      []ShellEnvVar
	CPULimitMillis           int64
	MemoryLimitBytes         int64
	RunAsUser                *int64
	RunAsGroup               *int64
	AllowPrivilegeEscalation bool
	ReadOnlyRootFilesystem   bool
	DropCapabilities         []string
	SeccompProfile           ShellSeccompProfile
	EmptyDirRoot             string
	Volumes                  []ShellVolume
	VolumeMounts             []ShellVolumeMount
}

// ShellSeccompProfile selects the container's seccomp policy.
type ShellSeccompProfile struct {
	Type             string `yaml:"type" mapstructure:"type"`
	LocalhostProfile string `yaml:"localhostProfile" mapstructure:"localhostProfile"`
}

// ShellEffective is the normalized per-environment configuration snapshot
// consumed by the shell tool package.
type ShellEffective struct {
	Name           string
	Description    string
	Prewarm        bool
	Runtime        string
	Shell          string
	Timeout        time.Duration
	TimeoutText    string
	MaxOutputBytes int
	Host           ShellHostEffective
	CRI            ShellCRIEffective
}

// ShellGlobalCRIConfig is the raw shared CRI block. A nil pointer on
// ShellConfig means no global CRI block was configured.
type ShellGlobalCRIConfig struct {
	RuntimeEndpoint               string `yaml:"runtimeEndpoint" mapstructure:"runtimeEndpoint"`
	InstanceName                  string `yaml:"instanceName" mapstructure:"instanceName"`
	EmptyDirRoot                  string `yaml:"emptyDirRoot" mapstructure:"emptyDirRoot"`
	PruneUnconfiguredEnvironments bool   `yaml:"pruneUnconfiguredEnvironments" mapstructure:"pruneUnconfiguredEnvironments"`
}

// ShellEnvironmentConfig is the raw configuration for one named environment.
type ShellEnvironmentConfig struct {
	Runtime        string          `yaml:"runtime" mapstructure:"runtime"`
	Description    string          `yaml:"description" mapstructure:"description"`
	Shell          string          `yaml:"shell" mapstructure:"shell"`
	Timeout        string          `yaml:"timeout" mapstructure:"timeout"`
	MaxOutputBytes int             `yaml:"max_output_bytes" mapstructure:"max_output_bytes"`
	Host           ShellHostConfig `yaml:"host" mapstructure:"host"`
	CRI            ShellCRIConfig  `yaml:"cri" mapstructure:"cri"`
}

// ShellGlobalCRI is the normalized shared CRI configuration.
type ShellGlobalCRI struct {
	RuntimeEndpoint               string
	InstanceName                  string
	EmptyDirRoot                  string
	PruneUnconfiguredEnvironments bool
}

// ShellSnapshot is the normalized immutable set of effective shell
// environments and shared CRI settings.
type ShellSnapshot struct {
	DefaultEnvironment string
	Environments       map[string]ShellEffective
	CRI                *ShellGlobalCRI
}

// ShellConfig holds the named-environment shell section: the enabled gate,
// shared command settings, optional global CRI settings, and the named
// environments mapping. Disabled by default.
//
// Presence-sensitive defaults are contractual. Nil pointer fields mean the
// key was omitted and defaults apply; a non-nil pointer to an empty slice or
// zero value is an explicit operator setting. Effective resolves both forms.
//
// Env: shell configuration is YAML-only and carries no explicit bindings;
// underscore spellings such as TG_BOT_SHELL_ENABLED never resolve. However,
// the production load runs a whole-struct decode after the section loads, and
// that decode resolves every leaf through AutomaticEnv, whose nested spelling
// joins the key path with dots: TG_BOT_SHELL.ENABLED can incidentally
// override enabled from the environment. That dotted spelling is unsupported
// and unstable, not an interface. Config.String does not render this section.
type ShellConfig struct {
	Enabled            bool                              `yaml:"enabled" mapstructure:"enabled"`
	DefaultEnvironment string                            `yaml:"default_environment" mapstructure:"default_environment"`
	Shell              string                            `yaml:"shell" mapstructure:"shell"`
	Timeout            string                            `yaml:"timeout" mapstructure:"timeout"`
	MaxOutputBytes     int                               `yaml:"max_output_bytes" mapstructure:"max_output_bytes"`
	CRI                *ShellGlobalCRIConfig             `yaml:"cri" mapstructure:"cri"`
	Environments       map[string]ShellEnvironmentConfig `yaml:"environments" mapstructure:"environments"`
}

// ShellHostConfig is the raw host-runtime block. A nil InheritEnv uses the
// default five variable names; a non-nil pointer (including an empty slice)
// is an explicit list.
type ShellHostConfig struct {
	InheritEnv *[]string     `yaml:"inheritEnv" mapstructure:"inheritEnv"`
	Env        []ShellEnvVar `yaml:"env" mapstructure:"env"`
	WorkingDir string        `yaml:"workingDir" mapstructure:"workingDir"`
}

// ShellCRIConfig is the raw per-environment CRI-runtime block using
// Kubernetes-style keys.
type ShellCRIConfig struct {
	Prewarm         bool                       `yaml:"prewarm" mapstructure:"prewarm"`
	Lifetime        string                     `yaml:"lifetime" mapstructure:"lifetime"`
	ConflictPolicy  string                     `yaml:"conflictPolicy" mapstructure:"conflictPolicy"`
	Image           string                     `yaml:"image" mapstructure:"image"`
	ImagePullPolicy string                     `yaml:"imagePullPolicy" mapstructure:"imagePullPolicy"`
	Command         []string                   `yaml:"command" mapstructure:"command"`
	Args            []string                   `yaml:"args" mapstructure:"args"`
	WorkingDir      string                     `yaml:"workingDir" mapstructure:"workingDir"`
	Env             []ShellEnvVar              `yaml:"env" mapstructure:"env"`
	Resources       ShellResourcesConfig       `yaml:"resources" mapstructure:"resources"`
	SecurityContext ShellSecurityContextConfig `yaml:"securityContext" mapstructure:"securityContext"`
	Volumes         []ShellVolume              `yaml:"volumes" mapstructure:"volumes"`
	VolumeMounts    []ShellVolumeMount         `yaml:"volumeMounts" mapstructure:"volumeMounts"`
}

// ShellResourcesConfig holds the supported resource limit subset.
type ShellResourcesConfig struct {
	Limits ShellResourceLimitsConfig `yaml:"limits" mapstructure:"limits"`
}

// ShellResourceLimitsConfig holds CPU and memory quantities. Nil pointers use
// the defaults; non-nil pointers are explicit quantities, including "0" to
// disable a limit.
type ShellResourceLimitsConfig struct {
	CPU    *string `yaml:"cpu" mapstructure:"cpu"`
	Memory *string `yaml:"memory" mapstructure:"memory"`
}

// ShellSecurityContextConfig holds the supported security context subset.
type ShellSecurityContextConfig struct {
	RunAsUser                *int64                  `yaml:"runAsUser" mapstructure:"runAsUser"`
	RunAsGroup               *int64                  `yaml:"runAsGroup" mapstructure:"runAsGroup"`
	AllowPrivilegeEscalation bool                    `yaml:"allowPrivilegeEscalation" mapstructure:"allowPrivilegeEscalation"`
	ReadOnlyRootFilesystem   bool                    `yaml:"readOnlyRootFilesystem" mapstructure:"readOnlyRootFilesystem"`
	Capabilities             ShellCapabilitiesConfig `yaml:"capabilities" mapstructure:"capabilities"`
	SeccompProfile           *ShellSeccompProfile    `yaml:"seccompProfile" mapstructure:"seccompProfile"`
}

// ShellCapabilitiesConfig holds capability drops. A nil Drop uses the default
// ["ALL"]; a non-nil pointer (including an empty slice) is an explicit list.
type ShellCapabilitiesConfig struct {
	Drop *[]string `yaml:"drop" mapstructure:"drop"`
}

// DefaultShellConfig returns the raw shell configuration populated with the
// global command defaults. Environments and the global CRI block are absent
// until configured.
func DefaultShellConfig() ShellConfig {
	return ShellConfig{
		Enabled:        false,
		Shell:          defaultShellName,
		Timeout:        defaultShellTimeoutText,
		MaxOutputBytes: defaultShellMaxOutputBytes,
	}
}

func defaultShellEnvironmentConfig(settings shellCommandSettings) ShellEnvironmentConfig {
	inheritEnv := cloneShellSlice(defaultShellInheritEnv)
	cpu := defaultShellCRICPU
	memory := defaultShellCRIMemory
	drop := cloneShellSlice(defaultShellDropCapability)
	seccompProfile := &ShellSeccompProfile{Type: shellSeccompRuntimeDefault}
	return ShellEnvironmentConfig{
		Shell:          settings.shell,
		Timeout:        settings.timeout,
		MaxOutputBytes: settings.maxOutputBytes,
		Host: ShellHostConfig{
			InheritEnv: &inheritEnv,
			Env:        []ShellEnvVar{},
			WorkingDir: "",
		},
		CRI: ShellCRIConfig{
			Lifetime:        defaultShellCRILifetimeText,
			ConflictPolicy:  defaultShellCRIConflict,
			ImagePullPolicy: defaultShellCRIPullPolicy,
			Command:         []string{},
			Args:            []string{},
			Env:             []ShellEnvVar{},
			Resources: ShellResourcesConfig{
				Limits: ShellResourceLimitsConfig{
					CPU:    &cpu,
					Memory: &memory,
				},
			},
			SecurityContext: ShellSecurityContextConfig{
				Capabilities: ShellCapabilitiesConfig{
					Drop: &drop,
				},
				SeccompProfile: seccompProfile,
			},
			Volumes:      []ShellVolume{},
			VolumeMounts: []ShellVolumeMount{},
		},
	}
}

// GetShellConfig returns the shell configuration from the main config. Read
// it at use time, never at package initialization.
func (c *Config) GetShellConfig() *ShellConfig {
	return &c.Shell
}

// UnmarshalMapstructure decodes the raw shell section. The enabled gate is
// evaluated first so disabled configurations ignore every other field.
// Enabled decoding rejects unknown keys, nulls, wrong types, empty or null
// structural blocks, and mismatched runtime blocks while preserving
// omitted-versus-explicit values across both production decode passes.
func (s *ShellConfig) UnmarshalMapstructure(data any) error {
	*s = DefaultShellConfig()
	if data == nil {
		return nil
	}
	raw, err := shellMapValue("shell section", data)
	if err != nil {
		return err
	}
	if enabledRaw, ok := shellLookup(raw, "enabled"); ok {
		if enabledRaw == nil {
			return fmt.Errorf("shell.enabled must be a boolean (true or false), got null")
		}
		enabled, err := shellDecodeBool("shell.enabled", enabledRaw)
		if err != nil {
			return err
		}
		s.Enabled = enabled
	}
	if !s.Enabled {
		return nil
	}
	if err := shellRejectUnknownKeys("shell", raw, "enabled", "default_environment", "shell", "timeout", "max_output_bytes", "cri", "environments"); err != nil {
		return err
	}
	if value, ok := shellLookup(raw, "default_environment"); ok {
		if err := shellRequireNonNull("shell.default_environment", value); err != nil {
			return err
		}
		text, ok := value.(string)
		if !ok {
			return fmt.Errorf("shell.default_environment must be a string, got %T", value)
		}
		if text == "" {
			return fmt.Errorf("shell.default_environment must not be empty; omit it or name a configured environment")
		}
		s.DefaultEnvironment = text
	}
	if value, ok := shellLookup(raw, "shell"); ok {
		if err := shellRequireNonNull("shell.shell", value); err != nil {
			return err
		}
		text, ok := value.(string)
		if !ok {
			return fmt.Errorf("shell.shell must be a string, got %T", value)
		}
		s.Shell = text
	}
	if value, ok := shellLookup(raw, "timeout"); ok {
		if err := shellRequireNonNull("shell.timeout", value); err != nil {
			return err
		}
		text, ok := value.(string)
		if !ok {
			return fmt.Errorf("shell.timeout must be a string, got %T", value)
		}
		s.Timeout = text
	}
	if value, ok := shellLookup(raw, "max_output_bytes"); ok {
		if err := shellRequireNonNull("shell.max_output_bytes", value); err != nil {
			return err
		}
		decoded, err := shellDecodeInt64("shell.max_output_bytes", value)
		if err != nil {
			return err
		}
		if int64(int(decoded)) != decoded {
			return fmt.Errorf("shell.max_output_bytes must be an integer within the platform int range, got a value outside that range")
		}
		s.MaxOutputBytes = int(decoded)
	}

	if value, ok := shellLookup(raw, "cri"); ok {
		if value == nil {
			return fmt.Errorf("shell.cri must not be null; omit the block or configure shared CRI settings")
		}
		criRaw, err := shellMapValue("shell.cri", value)
		if err != nil {
			return err
		}
		if len(criRaw) == 0 {
			return fmt.Errorf("shell.cri must not be empty when present; configure at least one shared CRI setting or omit the block")
		}
		if err := shellRejectUnknownKeys("shell.cri", criRaw, "runtimeEndpoint", "instanceName", "emptyDirRoot", "pruneUnconfiguredEnvironments"); err != nil {
			return err
		}
		global := &ShellGlobalCRIConfig{}
		if field, ok := shellLookup(criRaw, "runtimeEndpoint"); ok {
			text, err := shellDecodeNonNullString("shell.cri.runtimeEndpoint", field)
			if err != nil {
				return err
			}
			if text == "" {
				return fmt.Errorf("shell.cri.runtimeEndpoint must not be empty when present; fix the configured runtime endpoint")
			}
			global.RuntimeEndpoint = text
		}
		if field, ok := shellLookup(criRaw, "instanceName"); ok {
			text, err := shellDecodeNonNullString("shell.cri.instanceName", field)
			if err != nil {
				return err
			}
			global.InstanceName = text
		}
		if field, ok := shellLookup(criRaw, "emptyDirRoot"); ok {
			text, err := shellDecodeNonNullString("shell.cri.emptyDirRoot", field)
			if err != nil {
				return err
			}
			if text == "" {
				return fmt.Errorf("shell.cri.emptyDirRoot must not be empty when present; omit it or set a clean absolute path")
			}
			global.EmptyDirRoot = text
		}
		if field, ok := shellLookup(criRaw, "pruneUnconfiguredEnvironments"); ok {
			if err := shellRequireNonNull("shell.cri.pruneUnconfiguredEnvironments", field); err != nil {
				return err
			}
			decoded, err := shellDecodeStrictBool("shell.cri.pruneUnconfiguredEnvironments", field)
			if err != nil {
				return err
			}
			global.PruneUnconfiguredEnvironments = decoded
		}
		s.CRI = global
	}

	if value, ok := shellLookup(raw, "environments"); ok {
		if value == nil {
			return fmt.Errorf("shell.environments must not be null; declare at least one environment or omit the mapping")
		}
		environmentsRaw, err := shellMapValue("shell.environments", value)
		if err != nil {
			return err
		}
		if len(environmentsRaw) == 0 {
			return fmt.Errorf("shell.environments must declare at least one entry")
		}
		normalized, err := normalizeShellEnvironments(environmentsRaw)
		if err != nil {
			return err
		}
		settings := s.commandSettings()
		s.Environments = make(map[string]ShellEnvironmentConfig, len(normalized))
		for _, name := range slices.Sorted(maps.Keys(normalized)) {
			entryValue := normalized[name]
			prefix := fmt.Sprintf("shell.environments.%s", name)
			if entryValue == nil {
				return fmt.Errorf("%s must be a mapping with runtime (got null)", prefix)
			}
			entryRaw, err := shellMapValue(prefix, entryValue)
			if err != nil {
				return err
			}
			environment, err := decodeShellEnvironment(name, prefix, entryRaw, settings)
			if err != nil {
				return err
			}
			s.Environments[name] = environment
		}
	}
	return s.validateShellEnvironmentMapping()
}

func decodeShellEnvironment(name, prefix string, raw map[string]any, settings shellCommandSettings) (ShellEnvironmentConfig, error) {
	environment := defaultShellEnvironmentConfig(settings)
	runtimeRaw, ok := shellLookup(raw, "runtime")
	if !ok {
		return ShellEnvironmentConfig{}, fmt.Errorf(
			"%s.runtime is required; set it to %q or %q",
			prefix, shellRuntimeCRI, shellRuntimeHost,
		)
	}
	if err := shellRequireNonNull(fmt.Sprintf("%s.runtime", prefix), runtimeRaw); err != nil {
		return ShellEnvironmentConfig{}, err
	}
	runtime, ok := runtimeRaw.(string)
	if !ok {
		return ShellEnvironmentConfig{}, fmt.Errorf(
			"%s.runtime must be a string (%q or %q), got %T",
			prefix, shellRuntimeCRI, shellRuntimeHost, runtimeRaw,
		)
	}
	environment.Runtime = runtime
	if name == "host" && runtime != shellRuntimeHost {
		return ShellEnvironmentConfig{}, fmt.Errorf(
			"%s.runtime must be %q for the environment named host, got %q",
			prefix, shellRuntimeHost, runtime,
		)
	}
	if err := shellRejectUnknownKeys(prefix, raw, "runtime", "description", "shell", "timeout", "max_output_bytes", "host", "cri"); err != nil {
		return ShellEnvironmentConfig{}, err
	}
	if value, ok := shellLookup(raw, "description"); ok {
		text, err := shellDecodeNonNullString(fmt.Sprintf("%s.description", prefix), value)
		if err != nil {
			return ShellEnvironmentConfig{}, err
		}
		environment.Description = text
	}
	if value, ok := shellLookup(raw, "shell"); ok {
		text, err := shellDecodeNonNullString(fmt.Sprintf("%s.shell", prefix), value)
		if err != nil {
			return ShellEnvironmentConfig{}, err
		}
		if text == "" {
			return ShellEnvironmentConfig{}, fmt.Errorf(
				"%s.shell must be %q, %q, or %q, got %q",
				prefix, shellNameSH, shellNameBash, shellNameZsh, text,
			)
		}
		environment.Shell = text
	}
	if value, ok := shellLookup(raw, "timeout"); ok {
		text, err := shellDecodeNonNullString(fmt.Sprintf("%s.timeout", prefix), value)
		if err != nil {
			return ShellEnvironmentConfig{}, err
		}
		if text == "" {
			return ShellEnvironmentConfig{}, fmt.Errorf(
				"%s.timeout must be a positive Go duration such as %q, got %q",
				prefix, defaultShellTimeoutText, text,
			)
		}
		environment.Timeout = text
	}
	if value, ok := shellLookup(raw, "max_output_bytes"); ok {
		maxKey := fmt.Sprintf("%s.max_output_bytes", prefix)
		if err := shellRequireNonNull(maxKey, value); err != nil {
			return ShellEnvironmentConfig{}, err
		}
		decoded, err := shellDecodeInt64(maxKey, value)
		if err != nil {
			return ShellEnvironmentConfig{}, err
		}
		if int64(int(decoded)) != decoded {
			return ShellEnvironmentConfig{}, fmt.Errorf(
				"%s must be an integer within the platform int range, got a value outside that range",
				maxKey,
			)
		}
		if decoded <= 0 {
			return ShellEnvironmentConfig{}, fmt.Errorf("%s must be a positive integer, got %d", maxKey, decoded)
		}
		environment.MaxOutputBytes = int(decoded)
	}

	hostValue, hostPresent := shellLookup(raw, "host")
	criValue, criPresent := shellLookup(raw, "cri")
	if hostPresent && runtime != shellRuntimeHost {
		return ShellEnvironmentConfig{}, fmt.Errorf(
			"%s.host is invalid for runtime %q; configure only the block matching runtime",
			prefix, runtime,
		)
	}
	if criPresent && runtime != shellRuntimeCRI {
		return ShellEnvironmentConfig{}, fmt.Errorf(
			"%s.cri is invalid for runtime %q; configure only the block matching runtime",
			prefix, runtime,
		)
	}
	if hostPresent {
		if hostValue == nil {
			return ShellEnvironmentConfig{}, fmt.Errorf("%s.host must not be null; omit it or configure an empty mapping {}", prefix)
		}
		if err := environment.Host.unmarshalShell(fmt.Sprintf("%s.host", prefix), hostValue); err != nil {
			return ShellEnvironmentConfig{}, err
		}
	}
	if criPresent {
		if criValue == nil {
			return ShellEnvironmentConfig{}, fmt.Errorf("%s.cri must not be null; configure the CRI workload block", prefix)
		}
		if err := environment.CRI.unmarshalShell(fmt.Sprintf("%s.cri", prefix), criValue); err != nil {
			return ShellEnvironmentConfig{}, err
		}
	}
	return environment, nil
}

func (h *ShellHostConfig) unmarshalShell(prefix string, data any) error {
	raw, err := shellMapValue(prefix, data)
	if err != nil {
		return err
	}
	if err := shellRejectUnknownKeys(prefix, raw, "inheritEnv", "env", "workingDir"); err != nil {
		return err
	}
	if value, ok := shellLookup(raw, "inheritEnv"); ok {
		if value == nil {
			return fmt.Errorf("%s.inheritEnv must not be null; omit it for defaults or use [] to inherit nothing", prefix)
		}
		names, err := shellDecodeStringList(fmt.Sprintf("%s.inheritEnv", prefix), value)
		if err != nil {
			return err
		}
		h.InheritEnv = &names
	}
	if value, ok := shellLookup(raw, "env"); ok {
		if value == nil {
			return fmt.Errorf("%s.env must not be null; use [] for an empty list", prefix)
		}
		envVars, err := shellDecodeEnvVars(fmt.Sprintf("%s.env", prefix), value)
		if err != nil {
			return err
		}
		h.Env = envVars
	}
	if value, ok := shellLookup(raw, "workingDir"); ok {
		text, err := shellDecodeNonNullString(fmt.Sprintf("%s.workingDir", prefix), value)
		if err != nil {
			return err
		}
		h.WorkingDir = text
	}
	return nil
}

func (c *ShellCRIConfig) unmarshalShell(prefix string, data any) error {
	raw, err := shellMapValue(prefix, data)
	if err != nil {
		return err
	}
	if err := shellRejectUnknownKeys(prefix, raw, "prewarm", "lifetime", "conflictPolicy", "image", "imagePullPolicy", "command", "args", "workingDir", "env", "resources", "securityContext", "volumes", "volumeMounts"); err != nil {
		return err
	}
	if value, ok := shellLookup(raw, "prewarm"); ok {
		if err := shellRequireNonNull(fmt.Sprintf("%s.prewarm", prefix), value); err != nil {
			return err
		}
		decoded, err := shellDecodeStrictBool(fmt.Sprintf("%s.prewarm", prefix), value)
		if err != nil {
			return err
		}
		c.Prewarm = decoded
	}
	stringFields := []struct {
		field string
		path  string
		dst   *string
	}{
		{field: "lifetime", path: fmt.Sprintf("%s.lifetime", prefix), dst: &c.Lifetime},
		{field: "conflictPolicy", path: fmt.Sprintf("%s.conflictPolicy", prefix), dst: &c.ConflictPolicy},
		{field: "image", path: fmt.Sprintf("%s.image", prefix), dst: &c.Image},
		{field: "imagePullPolicy", path: fmt.Sprintf("%s.imagePullPolicy", prefix), dst: &c.ImagePullPolicy},
		{field: "workingDir", path: fmt.Sprintf("%s.workingDir", prefix), dst: &c.WorkingDir},
	}
	for _, field := range stringFields {
		if value, ok := shellLookup(raw, field.field); ok {
			text, err := shellDecodeNonNullString(field.path, value)
			if err != nil {
				return err
			}
			switch field.field {
			case "lifetime":
				if text == "" {
					return fmt.Errorf(
						"%s must be a non-negative Go duration such as %q or %q, got %q",
						field.path, defaultShellCRILifetimeText, "24h", text,
					)
				}
			case "conflictPolicy":
				if text == "" {
					return fmt.Errorf(
						"%s must be %q or %q, got %q",
						field.path, shellConflictPolicyError, shellConflictPolicyRecreate, text,
					)
				}
			case "imagePullPolicy":
				if text == "" {
					return fmt.Errorf(
						"%s must be %q, %q, or %q, got %q",
						field.path, shellImagePullIfNotPresent, shellImagePullAlways, shellImagePullNever, text,
					)
				}
			}
			*field.dst = text
		}
	}
	if value, ok := shellLookup(raw, "command"); ok {
		if value == nil {
			return fmt.Errorf("%s.command must not be null; use [] for an empty list", prefix)
		}
		command, err := shellDecodeStringList(fmt.Sprintf("%s.command", prefix), value)
		if err != nil {
			return err
		}
		c.Command = command
	}
	if value, ok := shellLookup(raw, "args"); ok {
		if value == nil {
			return fmt.Errorf("%s.args must not be null; use [] for an empty list", prefix)
		}
		args, err := shellDecodeStringList(fmt.Sprintf("%s.args", prefix), value)
		if err != nil {
			return err
		}
		c.Args = args
	}
	if value, ok := shellLookup(raw, "env"); ok {
		if value == nil {
			return fmt.Errorf("%s.env must not be null; use [] for an empty list", prefix)
		}
		envVars, err := shellDecodeEnvVars(fmt.Sprintf("%s.env", prefix), value)
		if err != nil {
			return err
		}
		c.Env = envVars
	}
	if value, ok := shellLookup(raw, "resources"); ok {
		if value == nil {
			return fmt.Errorf("%s.resources must not be null; omit it for defaults or use an empty mapping {}", prefix)
		}
		if err := c.Resources.unmarshalShell(fmt.Sprintf("%s.resources", prefix), value); err != nil {
			return err
		}
	}
	if value, ok := shellLookup(raw, "securityContext"); ok {
		if value == nil {
			return fmt.Errorf("%s.securityContext must not be null; omit it for defaults or use an empty mapping {}", prefix)
		}
		if err := c.SecurityContext.unmarshalShell(fmt.Sprintf("%s.securityContext", prefix), value); err != nil {
			return err
		}
	}
	if value, ok := shellLookup(raw, "volumes"); ok {
		if value == nil {
			return fmt.Errorf("%s.volumes must not be null; use [] for an empty list", prefix)
		}
		volumes, err := shellDecodeVolumes(fmt.Sprintf("%s.volumes", prefix), value)
		if err != nil {
			return err
		}
		c.Volumes = volumes
	}
	if value, ok := shellLookup(raw, "volumeMounts"); ok {
		if value == nil {
			return fmt.Errorf("%s.volumeMounts must not be null; use [] for an empty list", prefix)
		}
		mounts, err := shellDecodeVolumeMounts(fmt.Sprintf("%s.volumeMounts", prefix), value)
		if err != nil {
			return err
		}
		c.VolumeMounts = mounts
	}
	return nil
}

func (r *ShellResourcesConfig) unmarshalShell(prefix string, data any) error {
	raw, err := shellMapValue(prefix, data)
	if err != nil {
		return err
	}
	if err := shellRejectUnknownKeys(prefix, raw, "limits"); err != nil {
		return err
	}
	limitsRaw, ok := shellLookup(raw, "limits")
	if !ok {
		return nil
	}
	if limitsRaw == nil {
		return fmt.Errorf("%s.limits must not be null; omit it for defaults or use an empty mapping {}", prefix)
	}
	limits, err := shellMapValue(fmt.Sprintf("%s.limits", prefix), limitsRaw)
	if err != nil {
		return err
	}
	if err := shellRejectUnknownKeys(fmt.Sprintf("%s.limits", prefix), limits, "cpu", "memory"); err != nil {
		return err
	}
	if value, ok := shellLookup(limits, "cpu"); ok {
		if err := shellRequireNonNull(fmt.Sprintf("%s.limits.cpu", prefix), value); err != nil {
			return err
		}
		text, err := shellDecodeQuantityString(fmt.Sprintf("%s.limits.cpu", prefix), value)
		if err != nil {
			return err
		}
		r.Limits.CPU = new(text)
	}
	if value, ok := shellLookup(limits, "memory"); ok {
		if err := shellRequireNonNull(fmt.Sprintf("%s.limits.memory", prefix), value); err != nil {
			return err
		}
		text, err := shellDecodeQuantityString(fmt.Sprintf("%s.limits.memory", prefix), value)
		if err != nil {
			return err
		}
		r.Limits.Memory = new(text)
	}
	return nil
}

func (s *ShellSecurityContextConfig) unmarshalShell(prefix string, data any) error {
	raw, err := shellMapValue(prefix, data)
	if err != nil {
		return err
	}
	if err := shellRejectUnknownKeys(prefix, raw, "runAsUser", "runAsGroup", "allowPrivilegeEscalation", "readOnlyRootFilesystem", "capabilities", "seccompProfile"); err != nil {
		return err
	}
	if value, ok := shellLookup(raw, "runAsUser"); ok {
		if err := shellRequireNonNull(fmt.Sprintf("%s.runAsUser", prefix), value); err != nil {
			return err
		}
		decoded, err := shellDecodeInt64(fmt.Sprintf("%s.runAsUser", prefix), value)
		if err != nil {
			return err
		}
		s.RunAsUser = new(decoded)
	}
	if value, ok := shellLookup(raw, "runAsGroup"); ok {
		if err := shellRequireNonNull(fmt.Sprintf("%s.runAsGroup", prefix), value); err != nil {
			return err
		}
		decoded, err := shellDecodeInt64(fmt.Sprintf("%s.runAsGroup", prefix), value)
		if err != nil {
			return err
		}
		s.RunAsGroup = new(decoded)
	}
	for _, field := range []struct {
		name string
		dst  *bool
	}{
		{name: "allowPrivilegeEscalation", dst: &s.AllowPrivilegeEscalation},
		{name: "readOnlyRootFilesystem", dst: &s.ReadOnlyRootFilesystem},
	} {
		if value, ok := shellLookup(raw, field.name); ok {
			if err := shellRequireNonNull(fmt.Sprintf("%s.%s", prefix, field.name), value); err != nil {
				return err
			}
			decoded, err := shellDecodeStrictBool(fmt.Sprintf("%s.%s", prefix, field.name), value)
			if err != nil {
				return err
			}
			*field.dst = decoded
		}
	}
	if value, ok := shellLookup(raw, "seccompProfile"); ok {
		if value == nil {
			return fmt.Errorf("%s.seccompProfile must not be null; omit it for the default profile or use an empty mapping {}", prefix)
		}
		seccompKey := fmt.Sprintf("%s.seccompProfile", prefix)
		seccomp, err := shellMapValue(seccompKey, value)
		if err != nil {
			return err
		}
		if err := shellRejectUnknownKeys(seccompKey, seccomp, "type", "localhostProfile"); err != nil {
			return err
		}
		profile := ShellSeccompProfile{Type: shellSeccompRuntimeDefault}
		if s.SeccompProfile != nil {
			profile = *s.SeccompProfile
		}
		if field, ok := shellLookup(seccomp, "type"); ok {
			text, err := shellDecodeNonNullString(fmt.Sprintf("%s.type", seccompKey), field)
			if err != nil {
				return err
			}
			profile.Type = text
		}
		if field, ok := shellLookup(seccomp, "localhostProfile"); ok {
			text, err := shellDecodeNonNullString(fmt.Sprintf("%s.localhostProfile", seccompKey), field)
			if err != nil {
				return err
			}
			profile.LocalhostProfile = text
		}
		s.SeccompProfile = &profile
	}
	if value, ok := shellLookup(raw, "capabilities"); ok {
		if value == nil {
			return fmt.Errorf("%s.capabilities must not be null; omit it for defaults or use an empty mapping {}", prefix)
		}
		capabilitiesKey := fmt.Sprintf("%s.capabilities", prefix)
		capabilities, err := shellMapValue(capabilitiesKey, value)
		if err != nil {
			return err
		}
		if err := shellRejectUnknownKeys(capabilitiesKey, capabilities, "drop"); err != nil {
			return err
		}
		if dropValue, ok := shellLookup(capabilities, "drop"); ok {
			if dropValue == nil {
				return fmt.Errorf("%s.drop must not be null; omit it for the default list or use [] for an empty list", capabilitiesKey)
			}
			drop, err := shellDecodeStringList(fmt.Sprintf("%s.drop", capabilitiesKey), dropValue)
			if err != nil {
				return err
			}
			s.Capabilities.Drop = &drop
		}
	}
	return nil
}

func shellRequireNonNull(key string, value any) error {
	if value == nil {
		return fmt.Errorf("%s must not be null", key)
	}
	return nil
}

func shellDecodeNonNullString(key string, value any) (string, error) {
	if err := shellRequireNonNull(key, value); err != nil {
		return "", err
	}
	text, ok := value.(string)
	if !ok {
		return "", fmt.Errorf("%s must be a string, got %T", key, value)
	}
	return text, nil
}

func shellRejectUnknownKeys(prefix string, raw map[string]any, allowed ...string) error {
	for _, key := range slices.Sorted(maps.Keys(raw)) {
		known := false
		for _, candidate := range allowed {
			if strings.EqualFold(key, candidate) {
				known = true
				break
			}
		}
		if !known {
			return fmt.Errorf(
				"%s.%s is not a recognized setting; supported keys are %s",
				prefix, strings.ToLower(key), strings.Join(allowed, ", "),
			)
		}
	}
	return nil
}

func validateShellEnvironmentName(name string) error {
	if name == "default" || len(name) > 63 || !environmentNameRE.MatchString(name) {
		return fmt.Errorf(
			"shell.environments: name %q must be a DNS-1123 label of at most 63 characters and cannot be reserved name %q",
			name, "default",
		)
	}
	return nil
}

func shellMapValue(key string, value any) (map[string]any, error) {
	switch m := value.(type) {
	case map[string]any:
		return m, nil
	case map[any]any:
		out := make(map[string]any, len(m))
		for k, v := range m {
			text, ok := k.(string)
			if !ok {
				return nil, fmt.Errorf("%s must use string keys, got %T", key, k)
			}
			out[text] = v
		}
		return out, nil
	default:
		return nil, fmt.Errorf("%s must be a mapping, got %T", key, value)
	}
}

func shellLookup(raw map[string]any, key string) (any, bool) {
	if value, ok := raw[key]; ok {
		return value, true
	}
	for name, value := range raw {
		if strings.EqualFold(name, key) {
			return value, true
		}
	}
	return nil, false
}

func shellDecodeBool(key string, value any) (bool, error) {
	switch v := value.(type) {
	case bool:
		return v, nil
	case string:
		parsed, err := strconv.ParseBool(v)
		if err != nil {
			return false, fmt.Errorf("%s must be a boolean (true or false), got a string that is not a boolean", key)
		}
		return parsed, nil
	default:
		return false, fmt.Errorf("%s must be a boolean, got %T", key, value)
	}
}

func shellDecodeStrictBool(key string, value any) (bool, error) {
	switch v := value.(type) {
	case bool:
		return v, nil
	case string:
		return false, fmt.Errorf("%s must be a boolean (true or false), got a string; remove quotes and use true or false", key)
	default:
		return false, fmt.Errorf("%s must be a boolean (true or false), got %T", key, value)
	}
}

func shellDecodeInt64(key string, value any) (int64, error) {
	switch v := value.(type) {
	case int:
		return int64(v), nil
	case int8:
		return int64(v), nil
	case int16:
		return int64(v), nil
	case int32:
		return int64(v), nil
	case int64:
		return v, nil
	case uint:
		if uint64(v) > math.MaxInt64 {
			return 0, shellIntegerRangeError(key)
		}
		return int64(v), nil
	case uint8:
		return int64(v), nil
	case uint16:
		return int64(v), nil
	case uint32:
		return int64(v), nil
	case uint64:
		if v > math.MaxInt64 {
			return 0, shellIntegerRangeError(key)
		}
		return int64(v), nil
	case float32, float64:
		return 0, fmt.Errorf("%s must be an integer (whole number), got a floating-point number; provide an integer value", key)
	default:
		return 0, fmt.Errorf("%s must be an integer, got %T; provide an integer value", key, value)
	}
}

func shellIntegerRangeError(key string) error {
	return fmt.Errorf(
		"%s must be an integer in the signed 64-bit range (%d to %d), got a value outside that range",
		key, int64(math.MinInt64), int64(math.MaxInt64),
	)
}

func shellDecodeStringList(key string, value any) ([]string, error) {
	switch v := value.(type) {
	case []string:
		return cloneShellSlice(v), nil
	case []any:
		out := make([]string, 0, len(v))
		for i, item := range v {
			text, ok := item.(string)
			if !ok {
				return nil, fmt.Errorf("%s[%d] must be a string, got %T", key, i, item)
			}
			out = append(out, text)
		}
		return out, nil
	default:
		return nil, fmt.Errorf("%s must be a list of strings, got %T", key, value)
	}
}

func shellDecodeQuantityString(key string, value any) (string, error) {
	switch v := value.(type) {
	case string:
		return v, nil
	case int:
		return strconv.FormatInt(int64(v), 10), nil
	case int8:
		return strconv.FormatInt(int64(v), 10), nil
	case int16:
		return strconv.FormatInt(int64(v), 10), nil
	case int32:
		return strconv.FormatInt(int64(v), 10), nil
	case int64:
		return strconv.FormatInt(v, 10), nil
	case uint:
		return strconv.FormatUint(uint64(v), 10), nil
	case uint8:
		return strconv.FormatUint(uint64(v), 10), nil
	case uint16:
		return strconv.FormatUint(uint64(v), 10), nil
	case uint32:
		return strconv.FormatUint(uint64(v), 10), nil
	case uint64:
		return strconv.FormatUint(v, 10), nil
	case float32:
		return strconv.FormatFloat(float64(v), 'f', -1, 32), nil
	case float64:
		return strconv.FormatFloat(v, 'f', -1, 64), nil
	default:
		return "", fmt.Errorf("%s must be a Kubernetes quantity string such as %q or %q, got %T", key, defaultShellCRICPU, "0", value)
	}
}

func shellDecodeEnvVars(key string, value any) ([]ShellEnvVar, error) {
	switch v := value.(type) {
	case []ShellEnvVar:
		return cloneShellSlice(v), nil
	case []any:
		out := make([]ShellEnvVar, 0, len(v))
		for i, item := range v {
			entryKey := fmt.Sprintf("%s[%d]", key, i)
			if item == nil {
				return nil, fmt.Errorf("%s must not be null", entryKey)
			}
			entry, err := shellMapValue(entryKey, item)
			if err != nil {
				return nil, err
			}
			if err := shellRejectUnknownKeys(entryKey, entry, "name", "value"); err != nil {
				return nil, err
			}
			var envVar ShellEnvVar
			if field, ok := shellLookup(entry, "name"); ok {
				text, err := shellDecodeNonNullString(fmt.Sprintf("%s.name", entryKey), field)
				if err != nil {
					return nil, err
				}
				envVar.Name = text
			}
			if field, ok := shellLookup(entry, "value"); ok {
				text, err := shellDecodeNonNullString(fmt.Sprintf("%s.value", entryKey), field)
				if err != nil {
					return nil, err
				}
				envVar.Value = text
			}
			out = append(out, envVar)
		}
		return out, nil
	default:
		return nil, fmt.Errorf("%s must be a list of name/value mappings, got %T", key, value)
	}
}

func shellDecodeVolumes(key string, value any) ([]ShellVolume, error) {
	switch v := value.(type) {
	case []ShellVolume:
		return cloneShellVolumes(v), nil
	case []any:
		out := make([]ShellVolume, 0, len(v))
		for i, item := range v {
			entryKey := fmt.Sprintf("%s[%d]", key, i)
			if item == nil {
				return nil, fmt.Errorf("%s must not be null", entryKey)
			}
			entry, err := shellMapValue(entryKey, item)
			if err != nil {
				return nil, err
			}
			if err := shellRejectUnknownKeys(entryKey, entry, "name", "hostPath", "emptyDir"); err != nil {
				return nil, err
			}
			var volume ShellVolume
			if field, ok := shellLookup(entry, "name"); ok {
				text, err := shellDecodeNonNullString(fmt.Sprintf("%s.name", entryKey), field)
				if err != nil {
					return nil, err
				}
				volume.Name = text
			}
			hostPathRaw, hasHostPath := shellLookup(entry, "hostPath")
			emptyDirRaw, hasEmptyDir := shellLookup(entry, "emptyDir")
			if hasHostPath && hasEmptyDir {
				return nil, fmt.Errorf("%s must configure exactly one volume source: hostPath or emptyDir", entryKey)
			}
			if hasHostPath {
				if hostPathRaw == nil {
					return nil, fmt.Errorf("%s.hostPath must not be null", entryKey)
				}
				hostPathKey := fmt.Sprintf("%s.hostPath", entryKey)
				hostPath, err := shellMapValue(hostPathKey, hostPathRaw)
				if err != nil {
					return nil, err
				}
				if err := shellRejectUnknownKeys(hostPathKey, hostPath, "path", "type"); err != nil {
					return nil, err
				}
				if field, ok := shellLookup(hostPath, "path"); ok {
					text, err := shellDecodeNonNullString(fmt.Sprintf("%s.path", hostPathKey), field)
					if err != nil {
						return nil, err
					}
					volume.HostPath.Path = text
				}
				if field, ok := shellLookup(hostPath, "type"); ok {
					text, err := shellDecodeNonNullString(fmt.Sprintf("%s.type", hostPathKey), field)
					if err != nil {
						return nil, err
					}
					volume.HostPath.Type = text
				}
			}
			if hasEmptyDir {
				if emptyDirRaw == nil {
					return nil, fmt.Errorf("%s.emptyDir must not be null; use an empty mapping {} for an emptyDir volume", entryKey)
				}
				emptyDirKey := fmt.Sprintf("%s.emptyDir", entryKey)
				emptyDir, err := shellMapValue(emptyDirKey, emptyDirRaw)
				if err != nil {
					return nil, err
				}
				if len(emptyDir) != 0 {
					firstKey := slices.Sorted(maps.Keys(emptyDir))[0]
					return nil, fmt.Errorf(
						"%s.%s is not supported; emptyDir accepts only an empty mapping {}",
						emptyDirKey, strings.ToLower(firstKey),
					)
				}
				volume.EmptyDir = &ShellEmptyDir{}
			}
			out = append(out, volume)
		}
		return out, nil
	default:
		return nil, fmt.Errorf("%s must be a list of volume mappings, got %T", key, value)
	}
}

func shellDecodeVolumeMounts(key string, value any) ([]ShellVolumeMount, error) {
	switch v := value.(type) {
	case []ShellVolumeMount:
		return cloneShellSlice(v), nil
	case []any:
		out := make([]ShellVolumeMount, 0, len(v))
		for i, item := range v {
			entryKey := fmt.Sprintf("%s[%d]", key, i)
			if item == nil {
				return nil, fmt.Errorf("%s must not be null", entryKey)
			}
			entry, err := shellMapValue(entryKey, item)
			if err != nil {
				return nil, err
			}
			if err := shellRejectUnknownKeys(entryKey, entry, "name", "mountPath", "readOnly"); err != nil {
				return nil, err
			}
			var mount ShellVolumeMount
			if field, ok := shellLookup(entry, "name"); ok {
				text, err := shellDecodeNonNullString(fmt.Sprintf("%s.name", entryKey), field)
				if err != nil {
					return nil, err
				}
				mount.Name = text
			}
			if field, ok := shellLookup(entry, "mountPath"); ok {
				text, err := shellDecodeNonNullString(fmt.Sprintf("%s.mountPath", entryKey), field)
				if err != nil {
					return nil, err
				}
				mount.MountPath = text
			}
			if field, ok := shellLookup(entry, "readOnly"); ok {
				if err := shellRequireNonNull(fmt.Sprintf("%s.readOnly", entryKey), field); err != nil {
					return nil, err
				}
				readOnly, err := shellDecodeStrictBool(fmt.Sprintf("%s.readOnly", entryKey), field)
				if err != nil {
					return nil, err
				}
				mount.ReadOnly = readOnly
			}
			out = append(out, mount)
		}
		return out, nil
	default:
		return nil, fmt.Errorf("%s must be a list of volume mount mappings, got %T", key, value)
	}
}

// Effective resolves defaults, presence distinctions, and environment
// selection into an immutable normalized snapshot. It runs even while the
// section is disabled so callers can inspect normalized values; tool
// construction remains gated by Enabled on the raw config. It returns an
// error when selection is ambiguous or a configured duration or resource
// quantity cannot be resolved.
func (s *ShellConfig) Effective() (ShellSnapshot, error) {
	if s == nil {
		return ShellSnapshot{}, fmt.Errorf("shell configuration is missing")
	}
	settings := s.commandSettings()
	if _, err := time.ParseDuration(settings.timeout); err != nil {
		return ShellSnapshot{}, fmt.Errorf(
			"shell.timeout must be a valid Go duration such as %q, got %q: %v",
			defaultShellTimeoutText, settings.timeout, err,
		)
	}
	if err := s.validateShellEnvironmentMapping(); err != nil {
		return ShellSnapshot{}, err
	}
	environments, err := s.normalizedEnvironments()
	if err != nil {
		return ShellSnapshot{}, err
	}
	snapshot := ShellSnapshot{
		Environments: make(map[string]ShellEffective, len(environments)),
		CRI:          s.CRI.effective(),
	}
	for _, name := range slices.Sorted(maps.Keys(environments)) {
		prefix := fmt.Sprintf("shell.environments.%s", name)
		effective, err := resolveShellEnvironment(name, prefix, environments[name], settings, snapshot.CRI)
		if err != nil {
			return ShellSnapshot{}, err
		}
		snapshot.Environments[name] = effective
	}
	snapshot.DefaultEnvironment, err = s.resolveDefaultEnvironment(environments)
	if err != nil {
		return ShellSnapshot{}, err
	}
	return snapshot, nil
}

type shellCommandSettings struct {
	shell          string
	timeout        string
	maxOutputBytes int
}

func (s *ShellConfig) commandSettings() shellCommandSettings {
	return shellCommandSettings{
		shell:          cmp.Or(s.Shell, defaultShellName),
		timeout:        cmp.Or(s.Timeout, defaultShellTimeoutText),
		maxOutputBytes: cmp.Or(s.MaxOutputBytes, defaultShellMaxOutputBytes),
	}
}

func (s ShellEnvironmentConfig) commandSettings(global shellCommandSettings) shellCommandSettings {
	return shellCommandSettings{
		shell:          cmp.Or(s.Shell, global.shell),
		timeout:        cmp.Or(s.Timeout, global.timeout),
		maxOutputBytes: cmp.Or(s.MaxOutputBytes, global.maxOutputBytes),
	}
}

func (s *ShellGlobalCRIConfig) effective() *ShellGlobalCRI {
	if s == nil {
		return nil
	}
	return &ShellGlobalCRI{
		RuntimeEndpoint:               cmp.Or(s.RuntimeEndpoint, defaultShellCRIEndpoint),
		InstanceName:                  s.InstanceName,
		EmptyDirRoot:                  s.EmptyDirRoot,
		PruneUnconfiguredEnvironments: s.PruneUnconfiguredEnvironments,
	}
}

func (s *ShellConfig) validateShellEnvironmentMapping() error {
	if s.CRI != nil && s.Environments == nil {
		return fmt.Errorf("shell.cri requires an explicit shell.environments mapping; add environments or remove shell.cri")
	}
	return nil
}

func (s *ShellConfig) normalizedEnvironments() (map[string]ShellEnvironmentConfig, error) {
	if s.Environments == nil {
		return map[string]ShellEnvironmentConfig{shellRuntimeHost: {Runtime: shellRuntimeHost}}, nil
	}
	if len(s.Environments) == 0 {
		return nil, fmt.Errorf("shell.environments must declare at least one entry")
	}
	return normalizeShellEnvironments(s.Environments)
}

func (s *ShellConfig) resolveDefaultEnvironment(environments map[string]ShellEnvironmentConfig) (string, error) {
	if s.DefaultEnvironment != "" {
		if _, ok := environments[s.DefaultEnvironment]; !ok {
			return "", fmt.Errorf("shell.default_environment must name a configured environment, got %q", s.DefaultEnvironment)
		}
		return s.DefaultEnvironment, nil
	}
	if len(environments) > 1 {
		return "", fmt.Errorf("shell.default_environment is required when multiple environments are configured")
	}
	for name := range environments {
		return name, nil
	}
	return "", fmt.Errorf("shell.environments must declare at least one entry")
}

func normalizeShellEnvironments[T any](environments map[string]T) (map[string]T, error) {
	byName := make(map[string]T, len(environments))
	for _, rawName := range slices.Sorted(maps.Keys(environments)) {
		name := strings.ToLower(rawName)
		if _, duplicate := byName[name]; duplicate {
			return nil, fmt.Errorf(
				"shell.environments.%s duplicates another environment name after lowercase normalization",
				name,
			)
		}
		if err := validateShellEnvironmentName(name); err != nil {
			return nil, err
		}
		byName[name] = environments[rawName]
	}
	return byName, nil
}

func resolveShellEnvironment(name, prefix string, raw ShellEnvironmentConfig, global shellCommandSettings, globalCRI *ShellGlobalCRI) (ShellEffective, error) {
	if name == "host" && raw.Runtime != shellRuntimeHost {
		return ShellEffective{}, fmt.Errorf(
			"%s.runtime must be %q for the environment named host, got %q",
			prefix, shellRuntimeHost, raw.Runtime,
		)
	}
	settings := raw.commandSettings(global)
	timeout, err := time.ParseDuration(settings.timeout)
	if err != nil {
		return ShellEffective{}, fmt.Errorf(
			"%s.timeout must be a valid Go duration such as %q, got %q: %v",
			prefix, defaultShellTimeoutText, settings.timeout, err,
		)
	}
	effective := ShellEffective{
		Name:           name,
		Description:    raw.Description,
		Prewarm:        raw.CRI.Prewarm,
		Runtime:        cmp.Or(raw.Runtime, defaultShellRuntime),
		Shell:          settings.shell,
		Timeout:        timeout,
		TimeoutText:    settings.timeout,
		MaxOutputBytes: settings.maxOutputBytes,
	}
	effective.Host = ShellHostEffective{
		Env:        cloneShellSlice(raw.Host.Env),
		WorkingDir: raw.Host.WorkingDir,
	}
	if raw.Host.InheritEnv == nil {
		effective.Host.InheritEnv = cloneShellSlice(defaultShellInheritEnv)
	} else {
		effective.Host.InheritEnv = cloneShellSlice(*raw.Host.InheritEnv)
	}
	cri := ShellCRIEffective{
		RuntimeEndpoint:          defaultShellCRIEndpoint,
		ConflictPolicy:           raw.CRI.ConflictPolicy,
		Image:                    raw.CRI.Image,
		ImagePullPolicy:          raw.CRI.ImagePullPolicy,
		Command:                  cloneShellSlice(raw.CRI.Command),
		Args:                     cloneShellSlice(raw.CRI.Args),
		WorkingDir:               raw.CRI.WorkingDir,
		Env:                      cloneShellSlice(raw.CRI.Env),
		AllowPrivilegeEscalation: raw.CRI.SecurityContext.AllowPrivilegeEscalation,
		ReadOnlyRootFilesystem:   raw.CRI.SecurityContext.ReadOnlyRootFilesystem,
		RunAsUser:                cloneShellInt64(raw.CRI.SecurityContext.RunAsUser),
		RunAsGroup:               cloneShellInt64(raw.CRI.SecurityContext.RunAsGroup),
		Volumes:                  cloneShellVolumes(raw.CRI.Volumes),
		VolumeMounts:             cloneShellSlice(raw.CRI.VolumeMounts),
	}
	cri.SeccompProfile.Type = shellSeccompRuntimeDefault
	if raw.CRI.SecurityContext.SeccompProfile != nil {
		cri.SeccompProfile = *raw.CRI.SecurityContext.SeccompProfile
	}
	if cri.ConflictPolicy == "" {
		cri.ConflictPolicy = defaultShellCRIConflict
	}
	if cri.ImagePullPolicy == "" {
		cri.ImagePullPolicy = defaultShellCRIPullPolicy
	}
	if raw.CRI.SecurityContext.Capabilities.Drop == nil {
		cri.DropCapabilities = cloneShellSlice(defaultShellDropCapability)
	} else {
		cri.DropCapabilities = cloneShellSlice(*raw.CRI.SecurityContext.Capabilities.Drop)
	}
	if effective.Runtime == shellRuntimeCRI {
		if globalCRI == nil {
			return ShellEffective{}, fmt.Errorf(
				"%s.runtime %q requires a shell.cri block",
				prefix, effective.Runtime,
			)
		}
		criPrefix := fmt.Sprintf("%s.cri", prefix)
		cri.RuntimeEndpoint = globalCRI.RuntimeEndpoint
		cri.InstanceName = globalCRI.InstanceName
		cri.EmptyDirRoot = globalCRI.EmptyDirRoot
		lifetimeText := raw.CRI.Lifetime
		if lifetimeText == "" {
			lifetimeText = defaultShellCRILifetimeText
		}
		lifetime, err := time.ParseDuration(lifetimeText)
		if err != nil {
			return ShellEffective{}, fmt.Errorf(
				"%s.lifetime must be a valid Go duration such as %q, got %q: %v",
				criPrefix, defaultShellCRILifetimeText, lifetimeText, err,
			)
		}
		cri.Lifetime = lifetime
		cri.LifetimeText = lifetimeText
		cpuText := defaultShellCRICPU
		if raw.CRI.Resources.Limits.CPU != nil {
			cpuText = *raw.CRI.Resources.Limits.CPU
		}
		cpuQuantity, err := resource.ParseQuantity(cpuText)
		if err != nil {
			return ShellEffective{}, fmt.Errorf(
				"%s.resources.limits.cpu must be a valid Kubernetes quantity such as %q or %q, got %q: %v",
				criPrefix, defaultShellCRICPU, "0", cpuText, err,
			)
		}
		cpuMillis, ok := shellCPUMillis(&cpuQuantity)
		if !ok {
			return ShellEffective{}, shellQuantityRangeError(
				fmt.Sprintf("%s.resources.limits.cpu", criPrefix),
				cpuText, "milli-CPU units",
			)
		}
		cri.CPULimitMillis = cpuMillis
		memoryText := defaultShellCRIMemory
		if raw.CRI.Resources.Limits.Memory != nil {
			memoryText = *raw.CRI.Resources.Limits.Memory
		}
		memoryQuantity, err := resource.ParseQuantity(memoryText)
		if err != nil {
			return ShellEffective{}, fmt.Errorf(
				"%s.resources.limits.memory must be a valid Kubernetes quantity such as %q or %q, got %q: %v",
				criPrefix, defaultShellCRIMemory, "0", memoryText, err,
			)
		}
		memoryBytes, ok := shellMemoryBytes(&memoryQuantity)
		if !ok {
			return ShellEffective{}, shellQuantityRangeError(
				fmt.Sprintf("%s.resources.limits.memory", criPrefix),
				memoryText, "bytes",
			)
		}
		cri.MemoryLimitBytes = memoryBytes
	}
	effective.CRI = cri
	return effective, nil
}

// validate checks the enabled shell configuration. A disabled section is a
// no-op. When enabled, global settings and every environment entry are
// validated with environment-scoped paths.
func (s *ShellConfig) validate() error {
	if !s.Enabled {
		return nil
	}
	if err := validateShellCommandSettings("shell", s.Shell, s.Timeout, s.MaxOutputBytes); err != nil {
		return err
	}
	if err := s.validateShellEnvironmentMapping(); err != nil {
		return err
	}
	globalCRI := s.CRI.effective()
	if globalCRI != nil {
		if err := validateShellGlobalCRI(globalCRI); err != nil {
			return err
		}
	}
	environments, err := s.normalizedEnvironments()
	if err != nil {
		return err
	}
	settings := s.commandSettings()
	for _, name := range slices.Sorted(maps.Keys(environments)) {
		prefix := fmt.Sprintf("shell.environments.%s", name)
		if err := validateShellEnvironment(name, prefix, environments[name], settings, globalCRI); err != nil {
			return err
		}
	}
	_, err = s.resolveDefaultEnvironment(environments)
	return err
}

func validateShellGlobalCRI(global *ShellGlobalCRI) error {
	if err := validateShellRuntimeEndpoint("shell.cri.runtimeEndpoint", global.RuntimeEndpoint); err != nil {
		return err
	}
	if global.InstanceName != "" && !shellInstanceLabelValueRE.MatchString(global.InstanceName) {
		return fmt.Errorf(
			"shell.cri.instanceName must be a valid Kubernetes label value: at most 63 characters from [A-Za-z0-9._-], starting and ending alphanumeric, got %q",
			global.InstanceName,
		)
	}
	if global.EmptyDirRoot != "" {
		if err := validateShellEmptyDirRoot("shell.cri.emptyDirRoot", global.EmptyDirRoot); err != nil {
			return err
		}
	}
	return nil
}

func validateShellEnvironment(name, prefix string, env ShellEnvironmentConfig, global shellCommandSettings, globalCRI *ShellGlobalCRI) error {
	if name == "host" && env.Runtime != shellRuntimeHost {
		return fmt.Errorf(
			"%s.runtime must be %q for the environment named host, got %q",
			prefix, shellRuntimeHost, env.Runtime,
		)
	}
	switch env.Runtime {
	case shellRuntimeHost:
	case shellRuntimeCRI:
		if globalCRI == nil {
			return fmt.Errorf(
				"%s.runtime %q requires a shell.cri block",
				prefix, env.Runtime,
			)
		}
	default:
		return fmt.Errorf(
			"%s.runtime must be %q or %q, got %q",
			prefix, shellRuntimeCRI, shellRuntimeHost, env.Runtime,
		)
	}
	settings := env.commandSettings(global)
	if err := validateShellCommandSettings(prefix, settings.shell, settings.timeout, settings.maxOutputBytes); err != nil {
		return err
	}
	if env.Runtime == shellRuntimeHost {
		return env.Host.validate(fmt.Sprintf("%s.host", prefix))
	}
	return validateShellCRIConfig(fmt.Sprintf("%s.cri", prefix), env.CRI, globalCRI)
}

func validateShellCommandSettings(prefix, shellName, timeoutText string, maxOutputBytes int) error {
	switch shellName {
	case shellNameSH, shellNameBash, shellNameZsh:
	default:
		return fmt.Errorf(
			"%s.shell must be %q, %q, or %q, got %q",
			prefix, shellNameSH, shellNameBash, shellNameZsh, shellName,
		)
	}
	timeout, err := time.ParseDuration(timeoutText)
	if err != nil {
		return fmt.Errorf(
			"%s.timeout must be a positive Go duration such as %q, got %q: %v",
			prefix, defaultShellTimeoutText, timeoutText, err,
		)
	}
	if timeout <= 0 {
		return fmt.Errorf(
			"%s.timeout must be a positive Go duration such as %q, got %q",
			prefix, defaultShellTimeoutText, timeoutText,
		)
	}
	if maxOutputBytes <= 0 {
		return fmt.Errorf("%s.max_output_bytes must be a positive integer, got %d", prefix, maxOutputBytes)
	}
	return nil
}

func (h *ShellHostConfig) validate(prefix string) error {
	if h.InheritEnv != nil {
		seen := make(map[string]int, len(*h.InheritEnv))
		for i, name := range *h.InheritEnv {
			key := fmt.Sprintf("%s.inheritEnv[%d]", prefix, i)
			if name == "" {
				return fmt.Errorf("%s must not be empty", key)
			}
			if strings.ContainsRune(name, '=') {
				return fmt.Errorf("%s must not contain '=', got %q", key, name)
			}
			if strings.ContainsRune(name, '\x00') {
				return fmt.Errorf("%s must not contain NUL, got %q", key, name)
			}
			if first, duplicate := seen[name]; duplicate {
				return fmt.Errorf(
					"%s duplicates %s.inheritEnv[%d] (%q); inheritEnv names must be unique",
					key, prefix, first, name,
				)
			}
			seen[name] = i
		}
	}
	if err := validateShellEnvVars(fmt.Sprintf("%s.env", prefix), h.Env); err != nil {
		return err
	}
	if strings.ContainsRune(h.WorkingDir, '\x00') {
		return fmt.Errorf("%s.workingDir must not contain NUL; remove NUL bytes from the configured working directory and retry", prefix)
	}
	return nil
}

func validateShellCRIConfig(prefix string, c ShellCRIConfig, globalCRI *ShellGlobalCRI) error {
	lifetimeText := c.Lifetime
	if lifetimeText == "" {
		lifetimeText = defaultShellCRILifetimeText
	}
	lifetime, err := time.ParseDuration(lifetimeText)
	if err != nil {
		return fmt.Errorf(
			"%s.lifetime must be a non-negative Go duration such as %q or %q, got %q: %v",
			prefix, defaultShellCRILifetimeText, "24h", lifetimeText, err,
		)
	}
	if lifetime < 0 {
		return fmt.Errorf(
			"%s.lifetime must be a non-negative Go duration such as %q or %q, got %q",
			prefix, defaultShellCRILifetimeText, "24h", lifetimeText,
		)
	}
	conflictPolicy := c.ConflictPolicy
	if conflictPolicy == "" {
		conflictPolicy = defaultShellCRIConflict
	}
	switch conflictPolicy {
	case shellConflictPolicyError, shellConflictPolicyRecreate:
	default:
		return fmt.Errorf(
			"%s.conflictPolicy must be %q or %q, got %q",
			prefix, shellConflictPolicyError, shellConflictPolicyRecreate, conflictPolicy,
		)
	}
	if c.Image == "" {
		return fmt.Errorf("%s.image is required when runtime is %q", prefix, shellRuntimeCRI)
	}
	if strings.ContainsRune(c.Image, '\x00') {
		return fmt.Errorf("%s.image must not contain NUL; remove NUL bytes from the configured image and retry", prefix)
	}
	imagePullPolicy := c.ImagePullPolicy
	if imagePullPolicy == "" {
		imagePullPolicy = defaultShellCRIPullPolicy
	}
	switch imagePullPolicy {
	case shellImagePullIfNotPresent, shellImagePullAlways, shellImagePullNever:
	default:
		return fmt.Errorf(
			"%s.imagePullPolicy must be %q, %q, or %q, got %q",
			prefix, shellImagePullIfNotPresent, shellImagePullAlways, shellImagePullNever, imagePullPolicy,
		)
	}
	for i, arg := range c.Command {
		if strings.ContainsRune(arg, '\x00') {
			return fmt.Errorf("%s.command[%d] must not contain NUL; remove NUL bytes from the configured command and retry", prefix, i)
		}
	}
	for i, arg := range c.Args {
		if strings.ContainsRune(arg, '\x00') {
			return fmt.Errorf("%s.args[%d] must not contain NUL; remove NUL bytes from the configured argument and retry", prefix, i)
		}
	}
	if c.WorkingDir != "" {
		if strings.ContainsRune(c.WorkingDir, '\x00') {
			return fmt.Errorf("%s.workingDir must not contain NUL; remove NUL bytes from the configured working directory and retry", prefix)
		}
		if !strings.HasPrefix(c.WorkingDir, "/") {
			return fmt.Errorf(
				"%s.workingDir must be an absolute container path starting with %q, got %q",
				prefix, "/", c.WorkingDir,
			)
		}
	}
	if err := validateShellEnvVars(fmt.Sprintf("%s.env", prefix), c.Env); err != nil {
		return err
	}
	if err := c.Resources.Limits.validate(fmt.Sprintf("%s.resources.limits", prefix)); err != nil {
		return err
	}
	if err := c.SecurityContext.validate(fmt.Sprintf("%s.securityContext", prefix)); err != nil {
		return err
	}
	root := ""
	if globalCRI != nil {
		root = globalCRI.EmptyDirRoot
	}
	for i, volume := range c.Volumes {
		if root == "" && volume.EmptyDir != nil {
			return fmt.Errorf(
				"%s.volumes[%d].emptyDir requires shell.cri.emptyDirRoot",
				prefix, i,
			)
		}
	}
	if root == "" && c.SecurityContext.ReadOnlyRootFilesystem && !hasExplicitTmpMount(c.VolumeMounts) {
		return fmt.Errorf(
			"%s.securityContext.readOnlyRootFilesystem enables the implicit /tmp emptyDir and requires shell.cri.emptyDirRoot",
			prefix,
		)
	}
	return validateShellVolumes(prefix, c.Volumes, c.VolumeMounts)
}

func hasExplicitTmpMount(mounts []ShellVolumeMount) bool {
	for _, mount := range mounts {
		if path.Clean(mount.MountPath) == "/tmp" {
			return true
		}
	}
	return false
}

func (l *ShellResourceLimitsConfig) validate(prefix string) error {
	if l.CPU != nil {
		cpuKey := fmt.Sprintf("%s.cpu", prefix)
		cpu, err := parseValidatedShellQuantity(
			cpuKey, *l.CPU, defaultShellCRICPU, "1m",
			*resource.NewMilliQuantity(1, resource.DecimalSI),
		)
		if err != nil {
			return err
		}
		if _, ok := shellCPUMillis(&cpu); !ok {
			return shellQuantityRangeError(cpuKey, *l.CPU, "milli-CPU units")
		}
	}
	if l.Memory != nil {
		memoryKey := fmt.Sprintf("%s.memory", prefix)
		memory, err := parseValidatedShellQuantity(
			memoryKey, *l.Memory, defaultShellCRIMemory, "1 byte",
			*resource.NewQuantity(1, resource.BinarySI),
		)
		if err != nil {
			return err
		}
		if _, ok := shellMemoryBytes(&memory); !ok {
			return shellQuantityRangeError(memoryKey, *l.Memory, "bytes")
		}
	}
	return nil
}

func (s *ShellSecurityContextConfig) validate(prefix string) error {
	if s.RunAsUser != nil && *s.RunAsUser < 0 {
		return fmt.Errorf(
			"%s.runAsUser must be a non-negative integer, got %d",
			prefix, *s.RunAsUser,
		)
	}
	if s.RunAsGroup != nil {
		groupKey := fmt.Sprintf("%s.runAsGroup", prefix)
		if *s.RunAsGroup < 0 {
			return fmt.Errorf(
				"%s must be a non-negative integer, got %d",
				groupKey, *s.RunAsGroup,
			)
		}
		if s.RunAsUser == nil {
			return fmt.Errorf(
				"%s requires %s.runAsUser to be set; omit both to use the image identity",
				groupKey, prefix,
			)
		}
	}
	profile := ShellSeccompProfile{Type: shellSeccompRuntimeDefault}
	if s.SeccompProfile != nil {
		profile = *s.SeccompProfile
	}
	switch profile.Type {
	case shellSeccompRuntimeDefault, shellSeccompUnconfined:
		if profile.LocalhostProfile != "" {
			return fmt.Errorf(
				"%s.seccompProfile.localhostProfile must be empty unless %s.seccompProfile.type is %q, got %q",
				prefix, prefix, shellSeccompLocalhost, profile.LocalhostProfile,
			)
		}
	case shellSeccompLocalhost:
		if strings.ContainsRune(profile.LocalhostProfile, '\x00') || !path.IsAbs(profile.LocalhostProfile) || path.Clean(profile.LocalhostProfile) != profile.LocalhostProfile {
			return fmt.Errorf(
				"%s.seccompProfile.localhostProfile must be a clean absolute path without NUL, got %q",
				prefix, profile.LocalhostProfile,
			)
		}
	default:
		return fmt.Errorf(
			"%s.seccompProfile.type must be %q, %q, or %q, got %q",
			prefix, shellSeccompRuntimeDefault, shellSeccompLocalhost, shellSeccompUnconfined, profile.Type,
		)
	}
	if s.Capabilities.Drop != nil {
		seen := make(map[string]int, len(*s.Capabilities.Drop))
		for i, name := range *s.Capabilities.Drop {
			key := fmt.Sprintf("%s.capabilities.drop[%d]", prefix, i)
			if name == "" {
				return fmt.Errorf("%s must not be empty", key)
			}
			if strings.ContainsRune(name, '\x00') {
				return fmt.Errorf("%s must not contain NUL, got %q", key, name)
			}
			if first, duplicate := seen[name]; duplicate {
				return fmt.Errorf(
					"%s duplicates %s.capabilities.drop[%d] (%q); capability drops must be unique",
					key, prefix, first, name,
				)
			}
			seen[name] = i
		}
	}
	return nil
}

func validateShellEnvVars(keyPrefix string, vars []ShellEnvVar) error {
	seen := make(map[string]int, len(vars))
	for i, envVar := range vars {
		key := fmt.Sprintf("%s[%d]", keyPrefix, i)
		if envVar.Name == "" {
			return fmt.Errorf("%s.name must not be empty", key)
		}
		if strings.ContainsRune(envVar.Name, '=') {
			return fmt.Errorf("%s.name must not contain '=', got %q", key, envVar.Name)
		}
		if strings.ContainsRune(envVar.Name, '\x00') {
			return fmt.Errorf("%s.name must not contain NUL, got %q", key, envVar.Name)
		}
		if strings.ContainsRune(envVar.Value, '\x00') {
			return fmt.Errorf("%s.value must not contain NUL", key)
		}
		if first, duplicate := seen[envVar.Name]; duplicate {
			return fmt.Errorf(
				"%s.name duplicates %s[%d].name (%q); static env names must be unique",
				key, keyPrefix, first, envVar.Name,
			)
		}
		seen[envVar.Name] = i
	}
	return nil
}

func parseValidatedShellQuantity(key, raw, example, minimumText string, minimum resource.Quantity) (resource.Quantity, error) {
	q, err := resource.ParseQuantity(raw)
	if err != nil {
		return resource.Quantity{}, fmt.Errorf(
			"%s must be a non-negative Kubernetes quantity (for example %q or %q), got %q: %v",
			key, example, "0", raw, err,
		)
	}
	if q.Sign() < 0 {
		return resource.Quantity{}, fmt.Errorf("%s must be non-negative, got %q", key, raw)
	}
	if q.Sign() > 0 && q.Cmp(minimum) < 0 {
		return resource.Quantity{}, fmt.Errorf("%s must be at least %s when positive, got %q", key, minimumText, raw)
	}
	return q, nil
}

func shellCPUMillis(q *resource.Quantity) (int64, bool) {
	return q.AsMilliInt64()
}

func shellMemoryBytes(q *resource.Quantity) (int64, bool) {
	bytes, ok := q.AsScaledInt64(0)
	if !ok {
		return 0, false
	}
	// ParseQuantity caps binary-SI quantities at MaxInt64 instead of
	// reporting overflow; a capped binary quantity exceeded the byte range.
	if q.Format == resource.BinarySI && bytes == math.MaxInt64 {
		return 0, false
	}
	return bytes, true
}

func shellQuantityRangeError(key, raw, unit string) error {
	return fmt.Errorf(
		"%s is out of range: the quantity must fit in a signed 64-bit integer number of %s (maximum %d), got %q; use a smaller quantity or %q to disable the limit",
		key, unit, int64(math.MaxInt64), raw, "0",
	)
}

func validateShellVolumes(prefix string, volumes []ShellVolume, mounts []ShellVolumeMount) error {
	volumeIndex := make(map[string]int, len(volumes))
	for i, volume := range volumes {
		key := fmt.Sprintf("%s.volumes[%d]", prefix, i)
		if volume.Name == "" {
			return fmt.Errorf("%s.name must not be empty", key)
		}
		if strings.ContainsRune(volume.Name, '\x00') {
			return fmt.Errorf("%s.name must not contain NUL, got %q", key, volume.Name)
		}
		if volume.Name == shellReservedImplicitTmpVolumeName {
			return fmt.Errorf(
				"%s.name %q is reserved for the implicit /tmp emptyDir volume; choose another volume name",
				key, volume.Name,
			)
		}
		if first, duplicate := volumeIndex[volume.Name]; duplicate {
			return fmt.Errorf(
				"%s.name duplicates %s.volumes[%d].name (%q); volume names must be unique",
				key, prefix, first, volume.Name,
			)
		}
		volumeIndex[volume.Name] = i
		hasHostPath := volume.HostPath != (ShellHostPath{})
		hasEmptyDir := volume.EmptyDir != nil
		if hasHostPath && hasEmptyDir {
			return fmt.Errorf("%s must configure exactly one volume source: hostPath or emptyDir", key)
		}
		if !hasHostPath && !hasEmptyDir {
			return fmt.Errorf("%s must configure hostPath or emptyDir", key)
		}
		if hasHostPath {
			switch volume.HostPath.Type {
			case shellHostPathDirectory, shellHostPathDirectoryOrCreate:
			default:
				return fmt.Errorf(
					"%s.hostPath.type must be %q or %q, got %q",
					key, shellHostPathDirectory, shellHostPathDirectoryOrCreate, volume.HostPath.Type,
				)
			}
			if !strings.HasPrefix(volume.HostPath.Path, "/") {
				return fmt.Errorf(
					"%s.hostPath.path must be an absolute host path starting with %q, got %q",
					key, "/", volume.HostPath.Path,
				)
			}
			if strings.ContainsRune(volume.HostPath.Path, '\x00') {
				return fmt.Errorf("%s.hostPath.path must not contain NUL, got %q", key, volume.HostPath.Path)
			}
			if path.Clean(volume.HostPath.Path) != volume.HostPath.Path {
				return fmt.Errorf(
					"%s.hostPath.path must be a clean absolute path (no trailing slash or dot segments), got %q",
					key, volume.HostPath.Path,
				)
			}
		}
	}
	mountIndex := make(map[string]int, len(mounts))
	for i, mount := range mounts {
		key := fmt.Sprintf("%s.volumeMounts[%d]", prefix, i)
		if _, ok := volumeIndex[mount.Name]; !ok {
			return fmt.Errorf(
				"%s.name references unknown volume %q; declare it under %s.volumes",
				key, mount.Name, prefix,
			)
		}
		if !strings.HasPrefix(mount.MountPath, "/") {
			return fmt.Errorf(
				"%s.mountPath must be an absolute container path starting with %q, got %q",
				key, "/", mount.MountPath,
			)
		}
		if strings.ContainsRune(mount.MountPath, '\x00') {
			return fmt.Errorf("%s.mountPath must not contain NUL, got %q", key, mount.MountPath)
		}
		if first, duplicate := mountIndex[mount.MountPath]; duplicate {
			return fmt.Errorf(
				"%s.mountPath duplicates %s.volumeMounts[%d].mountPath (%q); mount paths must be unique",
				key, prefix, first, mount.MountPath,
			)
		}
		mountIndex[mount.MountPath] = i
	}
	return nil
}

func validateShellEmptyDirRoot(key, root string) error {
	if strings.ContainsRune(root, '\x00') || !path.IsAbs(root) || path.Clean(root) != root {
		return fmt.Errorf("%s must be a clean absolute path without NUL", key)
	}
	return nil
}

func validateShellRuntimeEndpoint(key, endpoint string) error {
	if !strings.HasPrefix(endpoint, "unix://") {
		return fmt.Errorf(
			"%s must be a unix:// URL with an empty host and an absolute path (for example %q); fix the configured runtime endpoint",
			key, defaultShellCRIEndpoint,
		)
	}
	parsed, err := url.Parse(endpoint)
	if err != nil {
		return fmt.Errorf(
			"%s must be a valid unix:// URL with an empty host and an absolute path (for example %q); fix the configured runtime endpoint",
			key, defaultShellCRIEndpoint,
		)
	}
	if strings.ContainsRune(parsed.Path, '\x00') {
		return fmt.Errorf(
			"%s must not contain NUL or percent-encoded NUL bytes in its path (for example %q); fix the configured runtime endpoint",
			key, defaultShellCRIEndpoint,
		)
	}
	if strings.ContainsAny(endpoint, "?#") ||
		parsed.Scheme != "unix" ||
		parsed.Host != "" ||
		parsed.User != nil ||
		parsed.RawQuery != "" ||
		parsed.ForceQuery ||
		parsed.Fragment != "" ||
		parsed.RawFragment != "" ||
		!strings.HasPrefix(parsed.Path, "/") {
		return fmt.Errorf(
			"%s must be a unix:// URL with an empty host, an absolute path, and no query, fragment, or userinfo (for example %q); fix the configured runtime endpoint",
			key, defaultShellCRIEndpoint,
		)
	}
	return nil
}

func cloneShellSlice[T any](in []T) []T {
	out := make([]T, len(in))
	copy(out, in)
	return out
}

func cloneShellInt64(in *int64) *int64 {
	if in == nil {
		return nil
	}
	return new(*in)
}

func cloneShellVolumes(in []ShellVolume) []ShellVolume {
	out := make([]ShellVolume, len(in))
	for i, volume := range in {
		out[i] = volume
		if volume.EmptyDir != nil {
			out[i].EmptyDir = &ShellEmptyDir{}
		}
	}
	return out
}
