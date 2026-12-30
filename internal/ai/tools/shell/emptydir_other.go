//go:build !linux

package shell

import "os"

func mkdirStorageRoot(path string) error {
	return os.MkdirAll(path, 0o700)
}
