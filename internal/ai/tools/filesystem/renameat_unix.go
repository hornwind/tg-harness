//go:build unix

package filesystem

import (
	"fmt"
	"os"
	"path/filepath"

	"golang.org/x/sys/unix"
)

// renameat moves srcRel under srcRoot to dstRel under dstRoot by opening
// both parent directories through their confined roots and invoking a
// descriptor-relative rename. Callers reject root endpoints ("."); the
// non-Unix implementation fails closed with an actionable error.
func renameat(srcRoot, dstRoot *os.Root, srcRel, dstRel string) error {
	if srcRel == "." || dstRel == "." {
		return fmt.Errorf("cannot rename an allowed root directory itself; choose paths inside the allowed directories")
	}

	srcParent := filepath.Dir(srcRel)
	dstParent := filepath.Dir(dstRel)
	srcLeaf := filepath.Base(srcRel)
	dstLeaf := filepath.Base(dstRel)

	srcDir, err := renameatOpenParentDir(srcRoot, srcParent, "source", srcRel)
	if err != nil {
		return err
	}
	defer func() { _ = srcDir.Close() }()

	dstDir, err := renameatOpenParentDir(dstRoot, dstParent, "destination", dstRel)
	if err != nil {
		return err
	}
	defer func() { _ = dstDir.Close() }()

	var dstStat unix.Stat_t
	if err := unix.Fstatat(int(dstDir.Fd()), dstLeaf, &dstStat, unix.AT_SYMLINK_NOFOLLOW); err == nil && dstStat.Mode&unix.S_IFMT == unix.S_IFDIR {
		return fmt.Errorf(
			"destination %q is an existing directory; existing destination files are overwritten, but an existing destination directory cannot be replaced; choose a destination path that does not exist or names an existing file, then retry",
			dstRel,
		)
	}
	if err := unix.Renameat(int(srcDir.Fd()), srcLeaf, int(dstDir.Fd()), dstLeaf); err != nil {
		return fmt.Errorf(
			"descriptor-relative rename failed: %w; check that the source exists, the destination parent directory exists, both paths stay inside the allowed directories, and both allowed roots share a filesystem (a cross-device EXDEV failure means the roots are on different filesystems)",
			err,
		)
	}
	return nil
}

func renameatOpenParentDir(root *os.Root, parent, role, rel string) (*os.File, error) {
	dir, err := openDirectory(root, parent)
	if err != nil {
		return nil, fmt.Errorf(
			"cannot open %s parent directory %q for %q through the confined root: %w; check that the parent directory exists and stays inside the allowed directories",
			role, parent, rel, err,
		)
	}
	return dir, nil
}
