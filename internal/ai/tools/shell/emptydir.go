package shell

import (
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"syscall"

	"github.com/hornwind/tg-harness/pkg/logging"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
)

const emptyDirAnnotationKey = "tg-harness.io/empty-dir"

var generationName = regexp.MustCompile(`^work-[0-9]+$`)

// Only the leaf directories are bind-mounted. Their private parent stays on the host.
func (e *criExecutor) emptyDirParent() string {
	key := sha256.Sum256(fmt.Appendf(nil, "%s\x00%s", e.effective.CRI.RuntimeEndpoint, e.instanceName))
	return filepath.Join(e.model.emptyDirRoot, fmt.Sprintf("tg-harness-%x", key))
}

// Check the operator-provided directory before removing an existing workload.
func (e *criExecutor) checkEmptyDirRoot() error {
	root := e.model.emptyDirRoot
	if root == "" {
		return nil
	}
	if err := e.checkVolumeSeparation(); err != nil {
		return err
	}
	parent := e.emptyDirParent()
	for _, dir := range []string{root, parent} {
		if dir == parent {
			if err := os.Mkdir(dir, 0700); err != nil && !os.IsExist(err) {
				return err
			}
		}
		info, err := os.Lstat(dir)
		if err != nil {
			return err
		}
		if !info.IsDir() || info.Sys().(*syscall.Stat_t).Uid != uint32(os.Geteuid()) || info.Mode().Perm() != 0700 {
			return fmt.Errorf("shell.cri.emptyDirRoot and its managed directory must be private directories owned by the bot user (mode 0700)")
		}
	}
	probe, err := os.MkdirTemp(parent, "check-")
	if err != nil {
		return err
	}
	return os.Remove(probe)
}

// Called only after discovery or successful removal establishes that a new
// container is needed. A server restart that reuses a container never gets here.
func (e *criExecutor) mountEmptyDirs(cfg *runtimeapi.ContainerConfig) error {
	if e.model.emptyDirRoot == "" {
		return nil
	}
	parent := e.emptyDirParent()
	generation, err := os.MkdirTemp(parent, "work-")
	if err != nil {
		return err
	}
	paths := make(map[string]string)
	for i, mount := range cfg.Mounts {
		if mount.HostPath != "" {
			continue
		}
		name := e.model.mounts[i].VolumeName
		path, ok := paths[name]
		if !ok {
			path = filepath.Join(generation, fmt.Sprint(i))
			if err := os.Mkdir(path, 0700); err != nil {
				return err
			}
			// The image UID can differ from the bot user. The 0700 parent protects host access.
			if err := os.Chmod(path, 0777); err != nil {
				return err
			}
			paths[name] = path
		}
		mount.HostPath = path
	}
	cfg.Annotations[emptyDirAnnotationKey] = filepath.Base(generation)
	return nil
}

// Retire only the generation recorded by the removed workload. Failed or
// ambiguous CRI calls must never cause a directory sweep.
func (e *criExecutor) retireEmptyDirs(name string) {
	if e.model.emptyDirRoot == "" || !generationName.MatchString(name) {
		return
	}
	if err := os.RemoveAll(filepath.Join(e.emptyDirParent(), name)); err != nil {
		logging.GetLogger().
			WithString("component", criLifecycleComponent).
			WithString("stage", "emptyDir").
			WithString("outcome", "failed").
			WithError(err).
			Warn("could not completely remove a retired emptyDir; check host permissions")
	}
}

func (e *criExecutor) checkVolumeSeparation() error {
	root := e.model.emptyDirRoot
	resolved, err := filepath.EvalSymlinks(root)
	if err != nil {
		return err
	}
	if resolved != root {
		return fmt.Errorf("shell.cri.emptyDirRoot must use its real path without symlinks")
	}
	for _, v := range e.model.volumes {
		if v.Type == "emptyDir" {
			continue
		}
		// DirectoryOrCreate can have missing parents, so resolve the existing prefix.
		path := v.HostPath
		if filepath.Clean(path) != path {
			return fmt.Errorf("use clean hostPath paths with emptyDir")
		}
		for {
			_, err := os.Lstat(path)
			if !os.IsNotExist(err) {
				if err != nil {
					return err
				}
				break
			}
			path = filepath.Dir(path)
		}
		base, err := filepath.EvalSymlinks(path)
		if err != nil {
			return err
		}
		suffix, err := filepath.Rel(path, v.HostPath)
		if err != nil {
			return err
		}
		host := filepath.Join(base, suffix)
		rootPrefix := fmt.Sprintf("%s/", root)
		hostPrefix := fmt.Sprintf("%s/", host)
		if host == "/" || strings.HasPrefix(rootPrefix, hostPrefix) || strings.HasPrefix(hostPrefix, rootPrefix) {
			return fmt.Errorf("shell.cri.emptyDirRoot and hostPath volumes must not overlap")
		}
	}
	return nil
}
