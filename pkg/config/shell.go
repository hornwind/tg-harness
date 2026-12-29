package config

import (
	"fmt"
	"math"
	"net/url"
	"path"
	"regexp"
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
type ShellEmptyDir struct{}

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

// ShellEffective is the normalized shell configuration snapshot consumed by
// the shell tool package.
type ShellEffective struct {
	Runtime        string
	Shell          string
	Timeout        time.Duration
	TimeoutText    string
	MaxOutputBytes int
	Host           ShellHostEffective
	CRI            ShellCRIEffective
}

// ShellConfig holds the nested shell section: the common switches plus the
// host and CRI runtime blocks. Disabled by default.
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
	Enabled        bool            `yaml:"enabled" mapstructure:"enabled"`
	Runtime        string          `yaml:"runtime" mapstructure:"runtime"`
	Shell          string          `yaml:"shell" mapstructure:"shell"`
	Timeout        string          `yaml:"timeout" mapstructure:"timeout"`
	MaxOutputBytes int             `yaml:"max_output_bytes" mapstructure:"max_output_bytes"`
	Host           ShellHostConfig `yaml:"host" mapstructure:"host"`
	CRI            ShellCRIConfig  `yaml:"cri" mapstructure:"cri"`
}

// ShellHostConfig is the raw host-runtime block. A nil InheritEnv uses the
// default five variable names; a non-nil pointer (including an empty slice)
// is an explicit list.
type ShellHostConfig struct {
	InheritEnv *[]string     `yaml:"inheritEnv" mapstructure:"inheritEnv"`
	Env        []ShellEnvVar `yaml:"env" mapstructure:"env"`
	WorkingDir string        `yaml:"workingDir" mapstructure:"workingDir"`
}

// ShellCRIConfig is the raw CRI-runtime block using Kubernetes-style keys.
type ShellCRIConfig struct {
	RuntimeEndpoint string                     `yaml:"runtimeEndpoint" mapstructure:"runtimeEndpoint"`
	InstanceName    string                     `yaml:"instanceName" mapstructure:"instanceName"`
	EmptyDirRoot    string                     `yaml:"emptyDirRoot" mapstructure:"emptyDirRoot"`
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

// DefaultShellConfig returns the raw shell configuration populated with all
// documented defaults, including nil-presence defaults materialized on valid
// pointer targets. Callers can copy it, set fields, and pass it to Effective.
func DefaultShellConfig() ShellConfig {
	inheritEnv := cloneShellSlice(defaultShellInheritEnv)
	cpu := defaultShellCRICPU
	memory := defaultShellCRIMemory
	drop := cloneShellSlice(defaultShellDropCapability)
	seccompProfile := &ShellSeccompProfile{Type: shellSeccompRuntimeDefault}
	return ShellConfig{
		Enabled:        false,
		Runtime:        defaultShellRuntime,
		Shell:          defaultShellName,
		Timeout:        defaultShellTimeoutText,
		MaxOutputBytes: defaultShellMaxOutputBytes,
		Host: ShellHostConfig{
			InheritEnv: &inheritEnv,
			Env:        []ShellEnvVar{},
			WorkingDir: "",
		},
		CRI: ShellCRIConfig{
			RuntimeEndpoint: defaultShellCRIEndpoint,
			InstanceName:    "",
			EmptyDirRoot:    "",
			Lifetime:        defaultShellCRILifetimeText,
			ConflictPolicy:  defaultShellCRIConflict,
			Image:           "",
			ImagePullPolicy: defaultShellCRIPullPolicy,
			Command:         []string{},
			Args:            []string{},
			WorkingDir:      "",
			Env:             []ShellEnvVar{},
			Resources: ShellResourcesConfig{
				Limits: ShellResourceLimitsConfig{
					CPU:    &cpu,
					Memory: &memory,
				},
			},
			SecurityContext: ShellSecurityContextConfig{
				RunAsUser:                nil,
				RunAsGroup:               nil,
				AllowPrivilegeEscalation: false,
				ReadOnlyRootFilesystem:   false,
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

// UnmarshalMapstructure decodes the raw shell section while applying defaults
// and gating by enabled and runtime. Malformed disabled or unselected runtime
// values are ignored so they cannot fail loading; selected values are decoded
// strictly so invalid types and out-of-range integers fail with the exact key.
func (s *ShellConfig) UnmarshalMapstructure(data any) error {
	*s = DefaultShellConfig()
	if data == nil {
		return nil
	}
	raw, err := shellMapValue("shell section", data)
	if err != nil {
		return err
	}
	if enabledRaw, ok := shellLookup(raw, "enabled"); ok && enabledRaw != nil {
		enabled, err := shellDecodeBool("shell.enabled", enabledRaw)
		if err != nil {
			return err
		}
		s.Enabled = enabled
	}
	if !s.Enabled {
		return nil
	}
	if err := shellDecodeStringField(raw, "runtime", "shell.runtime", &s.Runtime); err != nil {
		return err
	}
	if err := shellDecodeStringField(raw, "shell", "shell.shell", &s.Shell); err != nil {
		return err
	}
	if err := shellDecodeStringField(raw, "timeout", "shell.timeout", &s.Timeout); err != nil {
		return err
	}
	if maxRaw, ok := shellLookup(raw, "max_output_bytes"); ok && maxRaw != nil {
		value, err := shellDecodeInt64("shell.max_output_bytes", maxRaw)
		if err != nil {
			return err
		}
		if int64(int(value)) != value {
			return fmt.Errorf("shell.max_output_bytes must be an integer within the platform int range, got a value outside that range")
		}
		s.MaxOutputBytes = int(value)
	}
	switch s.Runtime {
	case shellRuntimeHost:
		if hostRaw, ok := shellLookup(raw, "host"); ok && hostRaw != nil {
			if err := s.Host.unmarshalShell(hostRaw); err != nil {
				return err
			}
		}
	case shellRuntimeCRI:
		if criRaw, ok := shellLookup(raw, "cri"); ok && criRaw != nil {
			if err := s.CRI.unmarshalShell(criRaw); err != nil {
				return err
			}
		}
	}
	return nil
}

func (h *ShellHostConfig) unmarshalShell(data any) error {
	raw, err := shellMapValue("shell.host", data)
	if err != nil {
		return err
	}
	if inheritRaw, ok := shellLookup(raw, "inheritEnv"); ok && inheritRaw != nil {
		names, err := shellDecodeStringList("shell.host.inheritEnv", inheritRaw)
		if err != nil {
			return err
		}
		h.InheritEnv = new(names)
	}
	if envRaw, ok := shellLookup(raw, "env"); ok && envRaw != nil {
		env, err := shellDecodeEnvVars("shell.host.env", envRaw)
		if err != nil {
			return err
		}
		h.Env = env
	}
	return shellDecodeStringField(raw, "workingDir", "shell.host.workingDir", &h.WorkingDir)
}

func (c *ShellCRIConfig) unmarshalShell(data any) error {
	raw, err := shellMapValue("shell.cri", data)
	if err != nil {
		return err
	}
	stringFields := []struct {
		field string
		key   string
		dst   *string
	}{
		{field: "runtimeEndpoint", key: "shell.cri.runtimeEndpoint", dst: &c.RuntimeEndpoint},
		{field: "instanceName", key: "shell.cri.instanceName", dst: &c.InstanceName},
		{field: "emptyDirRoot", key: "shell.cri.emptyDirRoot", dst: &c.EmptyDirRoot},
		{field: "lifetime", key: "shell.cri.lifetime", dst: &c.Lifetime},
		{field: "conflictPolicy", key: "shell.cri.conflictPolicy", dst: &c.ConflictPolicy},
		{field: "image", key: "shell.cri.image", dst: &c.Image},
		{field: "imagePullPolicy", key: "shell.cri.imagePullPolicy", dst: &c.ImagePullPolicy},
		{field: "workingDir", key: "shell.cri.workingDir", dst: &c.WorkingDir},
	}
	for _, f := range stringFields {
		if err := shellDecodeStringField(raw, f.field, f.key, f.dst); err != nil {
			return err
		}
	}
	if commandRaw, ok := shellLookup(raw, "command"); ok && commandRaw != nil {
		command, err := shellDecodeStringList("shell.cri.command", commandRaw)
		if err != nil {
			return err
		}
		c.Command = command
	}
	if argsRaw, ok := shellLookup(raw, "args"); ok && argsRaw != nil {
		args, err := shellDecodeStringList("shell.cri.args", argsRaw)
		if err != nil {
			return err
		}
		c.Args = args
	}
	if envRaw, ok := shellLookup(raw, "env"); ok && envRaw != nil {
		env, err := shellDecodeEnvVars("shell.cri.env", envRaw)
		if err != nil {
			return err
		}
		c.Env = env
	}
	if resourcesRaw, ok := shellLookup(raw, "resources"); ok && resourcesRaw != nil {
		if err := c.Resources.unmarshalShell(resourcesRaw); err != nil {
			return err
		}
	}
	if securityRaw, ok := shellLookup(raw, "securityContext"); ok && securityRaw != nil {
		if err := c.SecurityContext.unmarshalShell(securityRaw); err != nil {
			return err
		}
	}
	if volumesRaw, ok := shellLookup(raw, "volumes"); ok && volumesRaw != nil {
		volumes, err := shellDecodeVolumes("shell.cri.volumes", volumesRaw)
		if err != nil {
			return err
		}
		c.Volumes = volumes
	}
	if mountsRaw, ok := shellLookup(raw, "volumeMounts"); ok && mountsRaw != nil {
		mounts, err := shellDecodeVolumeMounts("shell.cri.volumeMounts", mountsRaw)
		if err != nil {
			return err
		}
		c.VolumeMounts = mounts
	}
	return nil
}

func (r *ShellResourcesConfig) unmarshalShell(data any) error {
	raw, err := shellMapValue("shell.cri.resources", data)
	if err != nil {
		return err
	}
	limitsRaw, ok := shellLookup(raw, "limits")
	if !ok || limitsRaw == nil {
		return nil
	}
	limits, err := shellMapValue("shell.cri.resources.limits", limitsRaw)
	if err != nil {
		return err
	}
	if cpuRaw, ok := shellLookup(limits, "cpu"); ok && cpuRaw != nil {
		text, err := shellDecodeQuantityString("shell.cri.resources.limits.cpu", cpuRaw)
		if err != nil {
			return err
		}
		r.Limits.CPU = new(text)
	}
	if memoryRaw, ok := shellLookup(limits, "memory"); ok && memoryRaw != nil {
		text, err := shellDecodeQuantityString("shell.cri.resources.limits.memory", memoryRaw)
		if err != nil {
			return err
		}
		r.Limits.Memory = new(text)
	}
	return nil
}

func (s *ShellSecurityContextConfig) unmarshalShell(data any) error {
	raw, err := shellMapValue("shell.cri.securityContext", data)
	if err != nil {
		return err
	}
	if userRaw, ok := shellLookup(raw, "runAsUser"); ok && userRaw != nil {
		value, err := shellDecodeInt64("shell.cri.securityContext.runAsUser", userRaw)
		if err != nil {
			return err
		}
		s.RunAsUser = new(value)
	}
	if groupRaw, ok := shellLookup(raw, "runAsGroup"); ok && groupRaw != nil {
		value, err := shellDecodeInt64("shell.cri.securityContext.runAsGroup", groupRaw)
		if err != nil {
			return err
		}
		s.RunAsGroup = new(value)
	}
	if escalateRaw, ok := shellLookup(raw, "allowPrivilegeEscalation"); ok && escalateRaw != nil {
		value, err := shellDecodeBool("shell.cri.securityContext.allowPrivilegeEscalation", escalateRaw)
		if err != nil {
			return err
		}
		s.AllowPrivilegeEscalation = value
	}
	if readOnlyRaw, ok := shellLookup(raw, "readOnlyRootFilesystem"); ok && readOnlyRaw != nil {
		value, err := shellDecodeBool("shell.cri.securityContext.readOnlyRootFilesystem", readOnlyRaw)
		if err != nil {
			return err
		}
		s.ReadOnlyRootFilesystem = value
	}
	if seccompRaw, ok := shellLookup(raw, "seccompProfile"); ok && seccompRaw != nil {
		seccompKey := "shell.cri.securityContext.seccompProfile"
		seccomp, err := shellMapValue(seccompKey, seccompRaw)
		if err != nil {
			return err
		}
		profile := ShellSeccompProfile{Type: shellSeccompRuntimeDefault}
		if s.SeccompProfile != nil {
			profile = *s.SeccompProfile
		}
		if err := shellDecodeStringField(seccomp, "type", fmt.Sprintf("%s.type", seccompKey), &profile.Type); err != nil {
			return err
		}
		if err := shellDecodeStringField(seccomp, "localhostProfile", fmt.Sprintf("%s.localhostProfile", seccompKey), &profile.LocalhostProfile); err != nil {
			return err
		}
		s.SeccompProfile = &profile
	}
	if capabilitiesRaw, ok := shellLookup(raw, "capabilities"); ok && capabilitiesRaw != nil {
		capabilities, err := shellMapValue("shell.cri.securityContext.capabilities", capabilitiesRaw)
		if err != nil {
			return err
		}
		if dropRaw, ok := shellLookup(capabilities, "drop"); ok && dropRaw != nil {
			drop, err := shellDecodeStringList("shell.cri.securityContext.capabilities.drop", dropRaw)
			if err != nil {
				return err
			}
			s.Capabilities.Drop = new(drop)
		}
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

func shellDecodeStringField(raw map[string]any, field, key string, dst *string) error {
	value, ok := shellLookup(raw, field)
	if !ok || value == nil {
		return nil
	}
	text, ok := value.(string)
	if !ok {
		return fmt.Errorf("%s must be a string, got %T", key, value)
	}
	*dst = text
	return nil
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
			entry, err := shellMapValue(entryKey, item)
			if err != nil {
				return nil, err
			}
			var envVar ShellEnvVar
			if err := shellDecodeStringField(entry, "name", fmt.Sprintf("%s.name", entryKey), &envVar.Name); err != nil {
				return nil, err
			}
			if err := shellDecodeStringField(entry, "value", fmt.Sprintf("%s.value", entryKey), &envVar.Value); err != nil {
				return nil, err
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
		return cloneShellSlice(v), nil
	case []any:
		out := make([]ShellVolume, 0, len(v))
		for i, item := range v {
			entryKey := fmt.Sprintf("%s[%d]", key, i)
			entry, err := shellMapValue(entryKey, item)
			if err != nil {
				return nil, err
			}
			var volume ShellVolume
			if err := shellDecodeStringField(entry, "name", fmt.Sprintf("%s.name", entryKey), &volume.Name); err != nil {
				return nil, err
			}
			hostPathRaw, hasHostPath := shellLookup(entry, "hostPath")
			emptyDirRaw, hasEmptyDir := shellLookup(entry, "emptyDir")
			if hasHostPath && hasEmptyDir {
				return nil, fmt.Errorf("%s must configure exactly one volume source: hostPath or emptyDir", entryKey)
			}
			if hasHostPath && hostPathRaw != nil {
				hostPathKey := fmt.Sprintf("%s.hostPath", entryKey)
				hostPath, err := shellMapValue(hostPathKey, hostPathRaw)
				if err != nil {
					return nil, err
				}
				if err := shellDecodeStringField(hostPath, "path", fmt.Sprintf("%s.path", hostPathKey), &volume.HostPath.Path); err != nil {
					return nil, err
				}
				if err := shellDecodeStringField(hostPath, "type", fmt.Sprintf("%s.type", hostPathKey), &volume.HostPath.Type); err != nil {
					return nil, err
				}
			}
			if hasEmptyDir && emptyDirRaw != nil {
				emptyDirKey := fmt.Sprintf("%s.emptyDir", entryKey)
				emptyDir, err := shellMapValue(emptyDirKey, emptyDirRaw)
				if err != nil {
					return nil, err
				}
				if len(emptyDir) != 0 {
					return nil, fmt.Errorf("%s must be an empty mapping {}; emptyDir options such as medium or sizeLimit are unsupported", emptyDirKey)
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
			entry, err := shellMapValue(entryKey, item)
			if err != nil {
				return nil, err
			}
			var mount ShellVolumeMount
			if err := shellDecodeStringField(entry, "name", fmt.Sprintf("%s.name", entryKey), &mount.Name); err != nil {
				return nil, err
			}
			if err := shellDecodeStringField(entry, "mountPath", fmt.Sprintf("%s.mountPath", entryKey), &mount.MountPath); err != nil {
				return nil, err
			}
			if readOnlyRaw, ok := shellLookup(entry, "readOnly"); ok && readOnlyRaw != nil {
				readOnly, err := shellDecodeBool(fmt.Sprintf("%s.readOnly", entryKey), readOnlyRaw)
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

// Effective resolves defaults and presence distinctions into a normalized
// snapshot. It applies documented defaults even when the section is disabled
// so callers can inspect normalized values; tool construction remains gated
// by Enabled on the raw config. Only the selected runtime's duration and
// resource quantities are resolved; malformed unselected runtime values do
// not fail. It returns an error when a configured duration or resource
// quantity cannot be resolved.
func (s *ShellConfig) Effective() (ShellEffective, error) {
	effective := ShellEffective{
		Runtime:        s.Runtime,
		Shell:          s.Shell,
		MaxOutputBytes: s.MaxOutputBytes,
	}
	if effective.Runtime == "" {
		effective.Runtime = defaultShellRuntime
	}
	if effective.Shell == "" {
		effective.Shell = defaultShellName
	}
	if effective.MaxOutputBytes == 0 {
		effective.MaxOutputBytes = defaultShellMaxOutputBytes
	}

	timeoutText := s.Timeout
	if timeoutText == "" {
		timeoutText = defaultShellTimeoutText
	}
	timeout, err := time.ParseDuration(timeoutText)
	if err != nil {
		return ShellEffective{}, fmt.Errorf(
			"shell.timeout must be a valid Go duration such as %q, got %q: %v",
			defaultShellTimeoutText, timeoutText, err,
		)
	}
	effective.Timeout = timeout
	effective.TimeoutText = timeoutText

	effective.Host = ShellHostEffective{
		Env:        cloneShellSlice(s.Host.Env),
		WorkingDir: s.Host.WorkingDir,
	}
	if s.Host.InheritEnv == nil {
		effective.Host.InheritEnv = cloneShellSlice(defaultShellInheritEnv)
	} else {
		effective.Host.InheritEnv = cloneShellSlice(*s.Host.InheritEnv)
	}

	cri := ShellCRIEffective{
		RuntimeEndpoint:          s.CRI.RuntimeEndpoint,
		InstanceName:             s.CRI.InstanceName,
		EmptyDirRoot:             s.CRI.EmptyDirRoot,
		ConflictPolicy:           s.CRI.ConflictPolicy,
		Image:                    s.CRI.Image,
		ImagePullPolicy:          s.CRI.ImagePullPolicy,
		Command:                  cloneShellSlice(s.CRI.Command),
		Args:                     cloneShellSlice(s.CRI.Args),
		WorkingDir:               s.CRI.WorkingDir,
		Env:                      cloneShellSlice(s.CRI.Env),
		AllowPrivilegeEscalation: s.CRI.SecurityContext.AllowPrivilegeEscalation,
		ReadOnlyRootFilesystem:   s.CRI.SecurityContext.ReadOnlyRootFilesystem,
		RunAsUser:                cloneShellInt64(s.CRI.SecurityContext.RunAsUser),
		RunAsGroup:               cloneShellInt64(s.CRI.SecurityContext.RunAsGroup),
		Volumes:                  cloneShellSlice(s.CRI.Volumes),
		VolumeMounts:             cloneShellSlice(s.CRI.VolumeMounts),
	}
	cri.SeccompProfile.Type = shellSeccompRuntimeDefault
	if s.CRI.SecurityContext.SeccompProfile != nil {
		cri.SeccompProfile = *s.CRI.SecurityContext.SeccompProfile
	}
	if cri.RuntimeEndpoint == "" {
		cri.RuntimeEndpoint = defaultShellCRIEndpoint
	}
	if cri.ConflictPolicy == "" {
		cri.ConflictPolicy = defaultShellCRIConflict
	}
	if cri.ImagePullPolicy == "" {
		cri.ImagePullPolicy = defaultShellCRIPullPolicy
	}

	if effective.Runtime == shellRuntimeCRI {
		lifetimeText := s.CRI.Lifetime
		if lifetimeText == "" {
			lifetimeText = defaultShellCRILifetimeText
		}
		lifetime, err := time.ParseDuration(lifetimeText)
		if err != nil {
			return ShellEffective{}, fmt.Errorf(
				"shell.cri.lifetime must be a valid Go duration such as %q, got %q: %v",
				defaultShellCRILifetimeText, lifetimeText, err,
			)
		}
		cri.Lifetime = lifetime
		cri.LifetimeText = lifetimeText

		cpuText := defaultShellCRICPU
		if s.CRI.Resources.Limits.CPU != nil {
			cpuText = *s.CRI.Resources.Limits.CPU
		}
		cpuQuantity, err := resource.ParseQuantity(cpuText)
		if err != nil {
			return ShellEffective{}, fmt.Errorf(
				"shell.cri.resources.limits.cpu must be a valid Kubernetes quantity such as %q or %q, got %q: %v",
				defaultShellCRICPU, "0", cpuText, err,
			)
		}
		cpuMillis, ok := shellCPUMillis(&cpuQuantity)
		if !ok {
			return ShellEffective{}, shellQuantityRangeError("shell.cri.resources.limits.cpu", cpuText, "milli-CPU units")
		}
		cri.CPULimitMillis = cpuMillis

		memoryText := defaultShellCRIMemory
		if s.CRI.Resources.Limits.Memory != nil {
			memoryText = *s.CRI.Resources.Limits.Memory
		}
		memoryQuantity, err := resource.ParseQuantity(memoryText)
		if err != nil {
			return ShellEffective{}, fmt.Errorf(
				"shell.cri.resources.limits.memory must be a valid Kubernetes quantity such as %q or %q, got %q: %v",
				defaultShellCRIMemory, "0", memoryText, err,
			)
		}
		memoryBytes, ok := shellMemoryBytes(&memoryQuantity)
		if !ok {
			return ShellEffective{}, shellQuantityRangeError("shell.cri.resources.limits.memory", memoryText, "bytes")
		}
		cri.MemoryLimitBytes = memoryBytes
	}

	if s.CRI.SecurityContext.Capabilities.Drop == nil {
		cri.DropCapabilities = cloneShellSlice(defaultShellDropCapability)
	} else {
		cri.DropCapabilities = cloneShellSlice(*s.CRI.SecurityContext.Capabilities.Drop)
	}

	effective.CRI = cri
	return effective, nil
}

// validate checks common settings and only the selected runtime block. A
// disabled section returns nil without inspecting any other field.
func (s *ShellConfig) validate() error {
	if !s.Enabled {
		return nil
	}
	switch s.Runtime {
	case shellRuntimeCRI, shellRuntimeHost:
	default:
		return fmt.Errorf(
			"shell.runtime must be %q or %q, got %q",
			shellRuntimeCRI, shellRuntimeHost, s.Runtime,
		)
	}
	switch s.Shell {
	case shellNameSH, shellNameBash, shellNameZsh:
	default:
		return fmt.Errorf(
			"shell.shell must be %q, %q, or %q, got %q",
			shellNameSH, shellNameBash, shellNameZsh, s.Shell,
		)
	}
	timeout, err := time.ParseDuration(s.Timeout)
	if err != nil {
		return fmt.Errorf(
			"shell.timeout must be a positive Go duration such as %q, got %q: %v",
			defaultShellTimeoutText, s.Timeout, err,
		)
	}
	if timeout <= 0 {
		return fmt.Errorf(
			"shell.timeout must be a positive Go duration such as %q, got %q",
			defaultShellTimeoutText, s.Timeout,
		)
	}
	if s.MaxOutputBytes <= 0 {
		return fmt.Errorf("shell.max_output_bytes must be a positive integer, got %d", s.MaxOutputBytes)
	}
	if s.Runtime == shellRuntimeHost {
		return s.Host.validate()
	}
	return s.CRI.validate()
}

func (h *ShellHostConfig) validate() error {
	if h.InheritEnv != nil {
		seen := make(map[string]int, len(*h.InheritEnv))
		for i, name := range *h.InheritEnv {
			key := fmt.Sprintf("shell.host.inheritEnv[%d]", i)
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
					"%s duplicates shell.host.inheritEnv[%d] (%q); inheritEnv names must be unique",
					key, first, name,
				)
			}
			seen[name] = i
		}
	}
	if err := validateShellEnvVars("shell.host.env", h.Env); err != nil {
		return err
	}
	if strings.ContainsRune(h.WorkingDir, '\x00') {
		return fmt.Errorf("shell.host.workingDir must not contain NUL; remove NUL bytes from the configured working directory and retry")
	}
	return nil
}

func (c *ShellCRIConfig) validate() error {
	if err := validateShellRuntimeEndpoint(c.RuntimeEndpoint); err != nil {
		return err
	}
	if c.InstanceName != "" && !shellInstanceLabelValueRE.MatchString(c.InstanceName) {
		return fmt.Errorf(
			"shell.cri.instanceName must be a valid Kubernetes label value: at most 63 characters from [A-Za-z0-9._-], starting and ending alphanumeric, got %q",
			c.InstanceName,
		)
	}
	lifetime, err := time.ParseDuration(c.Lifetime)
	if err != nil {
		return fmt.Errorf(
			"shell.cri.lifetime must be a non-negative Go duration such as %q or %q, got %q: %v",
			defaultShellCRILifetimeText, "24h", c.Lifetime, err,
		)
	}
	if lifetime < 0 {
		return fmt.Errorf(
			"shell.cri.lifetime must be a non-negative Go duration such as %q or %q, got %q",
			defaultShellCRILifetimeText, "24h", c.Lifetime,
		)
	}
	switch c.ConflictPolicy {
	case shellConflictPolicyError, shellConflictPolicyRecreate:
	default:
		return fmt.Errorf(
			"shell.cri.conflictPolicy must be %q or %q, got %q",
			shellConflictPolicyError, shellConflictPolicyRecreate, c.ConflictPolicy,
		)
	}
	if c.Image == "" {
		return fmt.Errorf("shell.cri.image must not be empty when shell is enabled with runtime %q", shellRuntimeCRI)
	}
	if strings.ContainsRune(c.Image, '\x00') {
		return fmt.Errorf("shell.cri.image must not contain NUL; remove NUL bytes from the configured image and retry")
	}
	switch c.ImagePullPolicy {
	case shellImagePullIfNotPresent, shellImagePullAlways, shellImagePullNever:
	default:
		return fmt.Errorf(
			"shell.cri.imagePullPolicy must be %q, %q, or %q, got %q",
			shellImagePullIfNotPresent, shellImagePullAlways, shellImagePullNever, c.ImagePullPolicy,
		)
	}
	for i, arg := range c.Command {
		if strings.ContainsRune(arg, '\x00') {
			return fmt.Errorf("shell.cri.command[%d] must not contain NUL; remove NUL bytes from the configured command and retry", i)
		}
	}
	for i, arg := range c.Args {
		if strings.ContainsRune(arg, '\x00') {
			return fmt.Errorf("shell.cri.args[%d] must not contain NUL; remove NUL bytes from the configured argument and retry", i)
		}
	}
	if c.WorkingDir != "" {
		if strings.ContainsRune(c.WorkingDir, '\x00') {
			return fmt.Errorf("shell.cri.workingDir must not contain NUL; remove NUL bytes from the configured working directory and retry")
		}
		if !strings.HasPrefix(c.WorkingDir, "/") {
			return fmt.Errorf(
				"shell.cri.workingDir must be an absolute container path starting with %q, got %q",
				"/", c.WorkingDir,
			)
		}
	}
	if err := validateShellEnvVars("shell.cri.env", c.Env); err != nil {
		return err
	}
	if err := c.Resources.Limits.validate(); err != nil {
		return err
	}
	if err := c.SecurityContext.validate(); err != nil {
		return err
	}
	if err := validateShellEmptyDirRoot(c.EmptyDirRoot, c.Volumes); err != nil {
		return err
	}
	return validateShellVolumes(c.Volumes, c.VolumeMounts)
}

func (l *ShellResourceLimitsConfig) validate() error {
	if l.CPU != nil {
		cpu, err := parseValidatedShellQuantity(
			"shell.cri.resources.limits.cpu", *l.CPU, defaultShellCRICPU, "1m",
			*resource.NewMilliQuantity(1, resource.DecimalSI),
		)
		if err != nil {
			return err
		}
		if _, ok := shellCPUMillis(&cpu); !ok {
			return shellQuantityRangeError("shell.cri.resources.limits.cpu", *l.CPU, "milli-CPU units")
		}
	}
	if l.Memory != nil {
		memory, err := parseValidatedShellQuantity(
			"shell.cri.resources.limits.memory", *l.Memory, defaultShellCRIMemory, "1 byte",
			*resource.NewQuantity(1, resource.BinarySI),
		)
		if err != nil {
			return err
		}
		if _, ok := shellMemoryBytes(&memory); !ok {
			return shellQuantityRangeError("shell.cri.resources.limits.memory", *l.Memory, "bytes")
		}
	}
	return nil
}

func (s *ShellSecurityContextConfig) validate() error {
	if s.RunAsUser != nil && *s.RunAsUser < 0 {
		return fmt.Errorf(
			"shell.cri.securityContext.runAsUser must be a non-negative integer, got %d",
			*s.RunAsUser,
		)
	}
	if s.RunAsGroup != nil {
		if *s.RunAsGroup < 0 {
			return fmt.Errorf(
				"shell.cri.securityContext.runAsGroup must be a non-negative integer, got %d",
				*s.RunAsGroup,
			)
		}
		if s.RunAsUser == nil {
			return fmt.Errorf(
				"shell.cri.securityContext.runAsGroup requires shell.cri.securityContext.runAsUser to be set; omit both to use the image identity",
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
				"shell.cri.securityContext.seccompProfile.localhostProfile must be empty unless shell.cri.securityContext.seccompProfile.type is %q, got %q",
				shellSeccompLocalhost, profile.LocalhostProfile,
			)
		}
	case shellSeccompLocalhost:
		if strings.ContainsRune(profile.LocalhostProfile, '\x00') || !path.IsAbs(profile.LocalhostProfile) || path.Clean(profile.LocalhostProfile) != profile.LocalhostProfile {
			return fmt.Errorf(
				"shell.cri.securityContext.seccompProfile.localhostProfile must be a clean absolute path without NUL, got %q",
				profile.LocalhostProfile,
			)
		}
	default:
		return fmt.Errorf(
			"shell.cri.securityContext.seccompProfile.type must be %q, %q, or %q, got %q",
			shellSeccompRuntimeDefault, shellSeccompLocalhost, shellSeccompUnconfined, profile.Type,
		)
	}
	if s.Capabilities.Drop != nil {
		seen := make(map[string]int, len(*s.Capabilities.Drop))
		for i, name := range *s.Capabilities.Drop {
			key := fmt.Sprintf("shell.cri.securityContext.capabilities.drop[%d]", i)
			if name == "" {
				return fmt.Errorf("%s must not be empty", key)
			}
			if strings.ContainsRune(name, '\x00') {
				return fmt.Errorf("%s must not contain NUL, got %q", key, name)
			}
			if first, duplicate := seen[name]; duplicate {
				return fmt.Errorf(
					"%s duplicates shell.cri.securityContext.capabilities.drop[%d] (%q); capability drops must be unique",
					key, first, name,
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

func validateShellVolumes(volumes []ShellVolume, mounts []ShellVolumeMount) error {
	volumeIndex := make(map[string]int, len(volumes))
	for i, volume := range volumes {
		key := fmt.Sprintf("shell.cri.volumes[%d]", i)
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
				"%s.name duplicates shell.cri.volumes[%d].name (%q); volume names must be unique",
				key, first, volume.Name,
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
		key := fmt.Sprintf("shell.cri.volumeMounts[%d]", i)
		if _, ok := volumeIndex[mount.Name]; !ok {
			return fmt.Errorf(
				"%s.name references unknown volume %q; declare it under shell.cri.volumes",
				key, mount.Name,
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
				"%s.mountPath duplicates shell.cri.volumeMounts[%d].mountPath (%q); mount paths must be unique",
				key, first, mount.MountPath,
			)
		}
		mountIndex[mount.MountPath] = i
	}
	return nil
}

func validateShellEmptyDirRoot(root string, volumes []ShellVolume) error {
	hasEmptyDir := false
	for _, volume := range volumes {
		hasEmptyDir = hasEmptyDir || volume.EmptyDir != nil
	}
	if root == "" {
		if hasEmptyDir {
			return fmt.Errorf("shell.cri.emptyDirRoot is required when shell.cri.volumes uses emptyDir")
		}
		return nil
	}
	if strings.ContainsRune(root, '\x00') || !path.IsAbs(root) || path.Clean(root) != root {
		return fmt.Errorf("shell.cri.emptyDirRoot must be a clean absolute path without NUL, got %q", root)
	}
	return nil
}

func validateShellRuntimeEndpoint(endpoint string) error {
	if !strings.HasPrefix(endpoint, "unix://") {
		return fmt.Errorf(
			"shell.cri.runtimeEndpoint must be a unix:// URL with an empty host and an absolute path (for example %q); fix the configured runtime endpoint",
			defaultShellCRIEndpoint,
		)
	}
	parsed, err := url.Parse(endpoint)
	if err != nil {
		return fmt.Errorf(
			"shell.cri.runtimeEndpoint must be a valid unix:// URL with an empty host and an absolute path (for example %q); fix the configured runtime endpoint",
			defaultShellCRIEndpoint,
		)
	}
	if strings.ContainsRune(parsed.Path, '\x00') {
		return fmt.Errorf(
			"shell.cri.runtimeEndpoint must not contain NUL or percent-encoded NUL bytes in its path (for example %q); fix the configured runtime endpoint",
			defaultShellCRIEndpoint,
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
			"shell.cri.runtimeEndpoint must be a unix:// URL with an empty host, an absolute path, and no query, fragment, or userinfo (for example %q); fix the configured runtime endpoint",
			defaultShellCRIEndpoint,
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
