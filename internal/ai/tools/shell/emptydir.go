package shell

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"regexp"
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

func privateDirInfo(dir string) (os.FileInfo, error) {
	info, err := os.Lstat(dir)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() || info.Sys().(*syscall.Stat_t).Uid != uint32(os.Geteuid()) || info.Mode().Perm() != 0700 {
		return nil, fmt.Errorf("shell.cri.emptyDirRoot and its managed directory must be private directories owned by the bot user (mode 0700)")
	}
	return info, nil
}

func (e *criExecutor) validateEmptyDirRoot() error {
	root := e.model.emptyDirRoot
	if err := checkHostDirectory(root); err != nil {
		return fmt.Errorf("shell.cri.emptyDirRoot must use its real path without symlinks: %w", err)
	}
	_, err := privateDirInfo(root)
	return err
}

// Check the operator-provided directory before removing an existing workload.
func (e *criExecutor) checkEmptyDirRoot() error {
	if !e.model.usesEmptyDir {
		return nil
	}
	if err := e.validateEmptyDirRoot(); err != nil {
		return err
	}
	parent := e.emptyDirParent()
	if err := os.Mkdir(parent, 0700); err != nil && !os.IsExist(err) {
		return err
	}
	if _, err := privateDirInfo(parent); err != nil {
		return err
	}
	probe, err := os.MkdirTemp(parent, "check-")
	if err != nil {
		return err
	}
	return os.Remove(probe)
}

// Pin the validated parent for local operations after potentially slow CRI calls.
func (e *criExecutor) openEmptyDirParent() (*os.Root, error) {
	if err := e.validateEmptyDirRoot(); err != nil {
		return nil, err
	}
	name := e.emptyDirParent()
	info, err := privateDirInfo(name)
	if err != nil {
		return nil, err
	}
	parent, err := os.OpenRoot(name)
	if err != nil {
		return nil, err
	}
	opened, err := parent.Stat(".")
	if err != nil || !os.SameFile(info, opened) {
		_ = parent.Close()
		return nil, fmt.Errorf("managed emptyDir parent changed while opening it; check shell.cri.emptyDirRoot and retry")
	}
	return parent, nil
}

// Called only after discovery or successful removal establishes that a new
// container is needed. A server restart that reuses a container never gets here.
func (e *criExecutor) mountEmptyDirs(cfg *runtimeapi.ContainerConfig) (err error) {
	if !e.model.usesEmptyDir {
		return nil
	}
	parent, err := e.openEmptyDirParent()
	if err != nil {
		return err
	}
	defer func() { _ = parent.Close() }()
	generation := fmt.Sprintf("work-%d", rand.Uint64())
	if err := parent.Mkdir(generation, 0700); err != nil {
		return err
	}
	// A failed local setup has not yet handed this generation to CRI.
	defer func() {
		if err != nil {
			err = errors.Join(err, parent.RemoveAll(generation))
		}
	}()
	paths := make(map[string]string)
	for i, mount := range cfg.Mounts {
		if mount.HostPath != "" {
			continue
		}
		name := e.model.mounts[i].VolumeName
		path, ok := paths[name]
		if !ok {
			path = filepath.Join(generation, fmt.Sprint(i))
			if err := parent.Mkdir(path, 0700); err != nil {
				return err
			}
			// The image UID can differ from the bot user. The 0700 parent protects host access.
			if err := parent.Chmod(path, 0777); err != nil {
				return err
			}
			paths[name] = path
		}
		mount.HostPath = filepath.Join(parent.Name(), path)
	}
	cfg.Annotations[emptyDirAnnotationKey] = generation
	return nil
}

// Retire only the generation recorded by the removed workload. Failed or
// ambiguous CRI calls must never cause a directory sweep.
func (e *criExecutor) retireEmptyDirs(name string) {
	if !e.model.usesEmptyDir || !generationName.MatchString(name) {
		return
	}
	parent, err := e.openEmptyDirParent()
	if err == nil {
		err = parent.RemoveAll(name)
		_ = parent.Close()
	}
	if err != nil {
		logging.GetLogger().
			WithString("component", criLifecycleComponent).
			WithString("stage", "emptyDir").
			WithString("outcome", "failed").
			WithError(err).
			Warn("could not completely remove a retired emptyDir; check host permissions")
	}
}
