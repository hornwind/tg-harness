//go:build unix

package filesystem

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"syscall"
)

// openRegularRead opens an existing regular file for reading without blocking
// on special files. The caller owns the returned file and must close it.
func openRegularRead(root *os.Root, rel string) (*os.File, error) {
	if err := checkRegularTarget(root, rel); err != nil {
		return nil, err
	}
	file, err := root.OpenFile(rel, os.O_RDONLY|syscall.O_NONBLOCK, 0)
	if err != nil {
		return nil, fmt.Errorf(
			"cannot open %q for reading: %w; check that the file exists and is readable inside the allowed directories, then retry",
			rel, err,
		)
	}
	if err := validateRegularHandle(file, rel); err != nil {
		_ = file.Close()
		return nil, err
	}
	return file, nil
}

// openRegularWrite opens or creates a regular file for writing without
// truncating. The caller must truncate only after this returns a validated
// handle, and must close it.
func openRegularWrite(root *os.Root, rel string) (*os.File, error) {
	if err := checkRegularTarget(root, rel); err != nil {
		return nil, err
	}
	file, err := root.OpenFile(rel, os.O_WRONLY|os.O_CREATE|syscall.O_NONBLOCK, 0o666)
	if err != nil {
		return nil, fmt.Errorf(
			"cannot open %q for writing: %w; check that the parent directory exists and the path stays inside the allowed directories, then retry",
			rel, err,
		)
	}
	if err := validateRegularHandle(file, rel); err != nil {
		_ = file.Close()
		return nil, err
	}
	return file, nil
}

// openExistingRegularWrite opens an existing regular file for writing without
// creating or truncating it. The caller must verify file identity before
// truncating and owns the returned handle.
func openExistingRegularWrite(root *os.Root, rel string) (*os.File, error) {
	info, err := root.Stat(rel)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, fmt.Errorf(
				"cannot open %q for writing: the file does not exist; only an existing regular file can be modified, so check the path, re-read the file if editing, and retry: %w",
				rel, err,
			)
		}
		return nil, fmt.Errorf(
			"cannot inspect %q before opening for writing: %w; check that the file exists and is accessible inside the allowed directories, then retry",
			rel, err,
		)
	}
	if err := validateRegularTargetInfo(rel, info); err != nil {
		return nil, err
	}
	file, err := root.OpenFile(rel, os.O_WRONLY|syscall.O_NONBLOCK, 0)
	if err != nil {
		return nil, fmt.Errorf(
			"cannot open %q for writing: %w; check that the existing file is writable inside the allowed directories, then retry",
			rel, err,
		)
	}
	if err := validateRegularHandle(file, rel); err != nil {
		_ = file.Close()
		return nil, err
	}
	return file, nil
}

// openDirectory opens an existing directory without blocking on special
// files. The caller owns the returned directory handle and must close it.
func openDirectory(root *os.Root, rel string) (*os.File, error) {
	info, err := root.Stat(rel)
	if err != nil {
		return nil, fmt.Errorf(
			"cannot inspect directory %q before opening: %w; check that the directory exists and is accessible inside the allowed directories, then retry",
			rel, err,
		)
	}
	if !info.IsDir() {
		return nil, fmt.Errorf(
			"cannot open %q: the target is not a directory (mode %s); provide a directory path inside the allowed directories",
			rel, info.Mode().String(),
		)
	}
	file, err := root.OpenFile(rel, os.O_RDONLY|syscall.O_DIRECTORY|syscall.O_NONBLOCK, 0)
	if err != nil {
		return nil, fmt.Errorf(
			"cannot open directory %q: %w; check that the directory exists and is readable inside the allowed directories, then retry",
			rel, err,
		)
	}
	openedInfo, err := file.Stat()
	if err != nil {
		_ = file.Close()
		return nil, fmt.Errorf(
			"cannot verify directory %q after opening: %w; the directory was closed without being used, retry with a readable directory",
			rel, err,
		)
	}
	if !openedInfo.IsDir() {
		_ = file.Close()
		return nil, fmt.Errorf(
			"refusing to use %q: the opened target is not a directory (mode %s); choose a directory inside the allowed directories",
			rel, openedInfo.Mode().String(),
		)
	}
	return file, nil
}

func checkRegularTarget(root *os.Root, rel string) error {
	info, err := root.Stat(rel)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil
		}
		return fmt.Errorf(
			"cannot inspect %q before opening: %w; check that the path exists or can be created inside the allowed directories, then retry",
			rel, err,
		)
	}
	return validateRegularTargetInfo(rel, info)
}

func validateRegularTargetInfo(rel string, info fs.FileInfo) error {
	if info.Mode().IsRegular() {
		return nil
	}
	if info.IsDir() {
		return fmt.Errorf(
			"cannot open %q: the target is a directory, not a regular file; provide a path to a regular file inside the allowed directories",
			rel,
		)
	}
	return fmt.Errorf(
		"cannot open %q: the target is not a regular file (mode %s); provide a path to a regular file inside the allowed directories",
		rel, info.Mode().String(),
	)
}

func validateRegularHandle(file *os.File, rel string) error {
	info, err := file.Stat()
	if err != nil {
		return fmt.Errorf(
			"cannot verify %q after opening: %w; the file was closed without being used, retry with a readable regular file",
			rel, err,
		)
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf(
			"refusing to use %q: the opened target is not a regular file (mode %s); choose a regular file inside the allowed directories",
			rel, info.Mode().String(),
		)
	}
	return nil
}
