package shell

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/hornwind/tg-harness/internal/ai/tools/filesystem"
	"github.com/hornwind/tg-harness/pkg/config"
)

const (
	shellRuntimeHost = "host"
	shellRuntimeCRI  = "cri"
)

type hostInfoDocument struct {
	Runtime        string `json:"runtime"`
	Shell          string `json:"shell"`
	Timeout        string `json:"timeout"`
	MaxOutputBytes int    `json:"max_output_bytes"`
	WorkingDir     string `json:"working_dir"`
}

type criInfoDocument struct {
	Runtime           string              `json:"runtime"`
	Shell             string              `json:"shell"`
	Timeout           string              `json:"timeout"`
	MaxOutputBytes    int                 `json:"max_output_bytes"`
	Image             string              `json:"image"`
	WorkingDir        string              `json:"working_dir"`
	Lifetime          string              `json:"lifetime"`
	ContainerStatus   string              `json:"container_status"`
	RecreationPending bool                `json:"recreation_pending"`
	Mounts            []mountInfoDocument `json:"mounts"`
}

type mountInfoDocument struct {
	Name                 string `json:"name"`
	HostPath             string `json:"hostPath,omitempty"`
	EmptyDir             bool   `json:"emptyDir,omitempty"`
	MountPath            string `json:"mountPath"`
	ReadOnly             bool   `json:"readOnly"`
	FilesystemAccessible bool   `json:"filesystemAccessible"`
}

func buildHostInfoDocument(effective config.ShellEffective) (hostInfoDocument, error) {
	workingDir, err := effectiveHostWorkingDir(effective.Host.WorkingDir)
	if err != nil {
		return hostInfoDocument{}, err
	}
	return hostInfoDocument{
		Runtime:        shellRuntimeHost,
		Shell:          effective.Shell,
		Timeout:        effective.TimeoutText,
		MaxOutputBytes: effective.MaxOutputBytes,
		WorkingDir:     workingDir,
	}, nil
}

func effectiveHostWorkingDir(configured string) (string, error) {
	if configured != "" && filepath.IsAbs(configured) {
		return filepath.Clean(configured), nil
	}
	cwd, err := os.Getwd()
	if err != nil {
		return "", fmt.Errorf(
			"shell_info could not determine the bot process working directory for shell.host.workingDir: %v; ensure the bot process working directory exists and is accessible, then retry",
			err,
		)
	}
	if configured == "" {
		return cwd, nil
	}
	return filepath.Join(cwd, configured), nil
}

func buildCRIInfoDocument(
	effective config.ShellEffective,
	filesystemService *filesystem.Service,
	discovery criDiscovery,
) (criInfoDocument, error) {
	volumes := make(map[string]config.ShellVolume, len(effective.CRI.Volumes))
	for _, volume := range effective.CRI.Volumes {
		volumes[volume.Name] = volume
	}

	mounts := make([]mountInfoDocument, 0, len(effective.CRI.VolumeMounts)+1)
	for i, mount := range effective.CRI.VolumeMounts {
		volume, ok := volumes[mount.Name]
		if !ok {
			return criInfoDocument{}, fmt.Errorf(
				"shell_info could not resolve shell.cri.volumeMounts[%d].name %q to a volume under shell.cri.volumes; fix the shell configuration and restart",
				i, mount.Name,
			)
		}
		if volume.EmptyDir != nil {
			mounts = append(mounts, mountInfoDocument{
				Name:      mount.Name,
				EmptyDir:  true,
				MountPath: mount.MountPath,
				ReadOnly:  mount.ReadOnly,
			})
			continue
		}
		hostPath := volume.HostPath.Path
		accessible := false
		if filesystemService != nil {
			if _, resolveErr := filesystemService.ResolvePath(hostPath, "hostPath"); resolveErr == nil {
				accessible = true
			}
		}
		mounts = append(mounts, mountInfoDocument{
			Name:                 mount.Name,
			HostPath:             hostPath,
			MountPath:            mount.MountPath,
			ReadOnly:             mount.ReadOnly,
			FilesystemAccessible: accessible,
		})
	}
	if implicitEmptyDirTmpEnabled(effective.CRI) {
		mounts = append(mounts, mountInfoDocument{
			Name:      implicitEmptyDirTmpVolumeName,
			EmptyDir:  true,
			MountPath: implicitEmptyDirTmpMountPath,
		})
	}

	return criInfoDocument{
		Runtime:           shellRuntimeCRI,
		Shell:             effective.Shell,
		Timeout:           effective.TimeoutText,
		MaxOutputBytes:    effective.MaxOutputBytes,
		Image:             effective.CRI.Image,
		WorkingDir:        effective.CRI.WorkingDir,
		Lifetime:          effective.CRI.LifetimeText,
		ContainerStatus:   string(discovery.Status),
		RecreationPending: discovery.RecreationPending,
		Mounts:            mounts,
	}, nil
}
