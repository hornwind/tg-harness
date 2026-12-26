//go:build !unix

package filesystem

import (
	"fmt"
	"os"
)

// renameat fails closed on platforms without descriptor-relative rename
// support, preventing any ambient path-based fallback.
func renameat(srcRoot, dstRoot *os.Root, srcRel, dstRel string) error {
	return fmt.Errorf(
		"cannot move %q to %q across allowed roots: descriptor-relative rename is unavailable on this platform; use paths within the same allowed root",
		srcRel, dstRel,
	)
}
