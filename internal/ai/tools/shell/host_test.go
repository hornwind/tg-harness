package shell

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type hostTestDecodedResult struct {
	Status     *string `json:"status"`
	ExitCode   *int    `json:"exit_code"`
	Stdout     *string `json:"stdout"`
	Stderr     *string `json:"stderr"`
	DurationMS *int64  `json:"duration_ms"`
	Truncated  *bool   `json:"truncated"`
	Message    *string `json:"message"`
	PID        *int    `json:"pid"`
	LogFile    *string `json:"log_file"`
}

// hostTestLateCancelContext publishes wait completion while reporting an
// already-ready cancellation, modeling a cancellation that arrives as the
// dispatcher selects between completion and cancellation.
type hostTestLateCancelContext struct {
	context.Context
	done chan struct{}
	wait *foregroundWait
	once sync.Once
}

func (c *hostTestLateCancelContext) Done() <-chan struct{} {
	c.publishWaitCompletion()
	return c.done
}

func (c *hostTestLateCancelContext) Err() error {
	c.publishWaitCompletion()
	return context.Canceled
}

func (c *hostTestLateCancelContext) publishWaitCompletion() {
	c.once.Do(func() {
		close(c.wait.done)
	})
}

func hostTestEffective(t *testing.T, mutate func(*config.ShellEffective)) config.ShellEffective {
	t.Helper()
	raw := config.DefaultShellConfig()
	raw.Enabled = true
	snapshot, err := raw.Effective()
	require.NoError(t, err)
	effective := snapshot.Environments[snapshot.DefaultEnvironment]
	if mutate != nil {
		mutate(&effective)
	}
	return effective
}

func hostTestRun(t *testing.T, effective config.ShellEffective, req Request) (Result, error) {
	t.Helper()
	return newHostExecutor(effective).Execute(t.Context(), req)
}

func hostTestDecode(t *testing.T, result Result) hostTestDecodedResult {
	t.Helper()
	raw, err := result.JSON()
	require.NoError(t, err)
	var decoded hostTestDecodedResult
	require.NoError(t, json.Unmarshal([]byte(raw), &decoded))
	return decoded
}

func hostTestString(t *testing.T, value *string) string {
	t.Helper()
	require.NotNil(t, value)
	return *value
}

func hostTestWaitForPath(t *testing.T, path string, timeout time.Duration) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(path); err == nil {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("file %q was not created within %s", path, timeout)
}

func hostTestWaitForLog(t *testing.T, path string, wants ...string) string {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	var content string
	for time.Now().Before(deadline) {
		data, err := os.ReadFile(path)
		if err == nil {
			content = string(data)
			allPresent := true
			for _, want := range wants {
				if !strings.Contains(content, want) {
					allPresent = false
					break
				}
			}
			if allPresent {
				return content
			}
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("background log %q did not contain %q within timeout; last content %q", path, wants, content)
	return ""
}

func hostTestCleanupBackground(t *testing.T, pid int, logPath string) {
	t.Cleanup(func() {
		if pid > 0 {
			_ = syscall.Kill(-pid, syscall.SIGKILL)
		}
		if logPath != "" {
			_ = os.Remove(logPath)
		}
	})
}

func hostTestWaitForReap(t *testing.T, pid int, timeout time.Duration) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		err := syscall.Kill(pid, 0)
		if errors.Is(err, syscall.ESRCH) {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("background process %d was not reaped within %s", pid, timeout)
}

func hostTestUnsetenv(t *testing.T, name string) {
	t.Helper()
	old, existed := os.LookupEnv(name)
	require.NoError(t, os.Unsetenv(name))
	t.Cleanup(func() {
		if existed {
			_ = os.Setenv(name, old)
		} else {
			_ = os.Unsetenv(name)
		}
	})
}

func hostTestEnvMap(t *testing.T, output string) map[string][]string {
	t.Helper()
	entries := make(map[string][]string)
	for line := range strings.SplitSeq(output, "\n") {
		if line == "" {
			continue
		}
		name, value, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		entries[name] = append(entries[name], value)
	}
	return entries
}

func TestHostForegroundStdoutStderrAndExitCodes(t *testing.T) {
	effective := hostTestEffective(t, nil)

	t.Run("expected nonzero result", func(t *testing.T) {
		result, err := hostTestRun(t, effective, Request{
			Command: "printf out; printf err >&2; exit 7",
			Shell:   shellNameSH,
			Timeout: 2 * time.Second,
		})
		require.NoError(t, err)
		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusCompleted, *decoded.Status)
		require.NotNil(t, decoded.ExitCode)
		assert.Equal(t, 7, *decoded.ExitCode)
		assert.Equal(t, "out", hostTestString(t, decoded.Stdout))
		assert.Equal(t, "err", hostTestString(t, decoded.Stderr))
		require.NotNil(t, decoded.Truncated)
		assert.False(t, *decoded.Truncated)
		assert.Nil(t, decoded.Message)
		require.NotNil(t, decoded.DurationMS)
		assert.GreaterOrEqual(t, *decoded.DurationMS, int64(0))
	})

	t.Run("zero exit", func(t *testing.T) {
		result, err := hostTestRun(t, effective, Request{
			Command: "printf ok",
			Shell:   shellNameSH,
			Timeout: 2 * time.Second,
		})
		require.NoError(t, err)
		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusCompleted, *decoded.Status)
		require.NotNil(t, decoded.ExitCode)
		assert.Equal(t, 0, *decoded.ExitCode)
		assert.Equal(t, "ok", hostTestString(t, decoded.Stdout))
		assert.Equal(t, "", hostTestString(t, decoded.Stderr))
		require.NotNil(t, decoded.Truncated)
		assert.False(t, *decoded.Truncated)
		assert.Nil(t, decoded.Message)
	})

	t.Run("natural 124 is completed", func(t *testing.T) {
		result, err := hostTestRun(t, effective, Request{
			Command: "printf natural; exit 124",
			Shell:   shellNameSH,
			Timeout: 2 * time.Second,
		})
		require.NoError(t, err)
		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusCompleted, *decoded.Status)
		require.NotNil(t, decoded.ExitCode)
		assert.Equal(t, 124, *decoded.ExitCode)
		assert.Equal(t, "natural", hostTestString(t, decoded.Stdout))
		require.NotNil(t, decoded.Truncated)
		assert.False(t, *decoded.Truncated)
		assert.Nil(t, decoded.Message)
	})

	t.Run("quotes metacharacters and newlines preserved", func(t *testing.T) {
		command := "printf '%s\\n' \"quoted value\" 'single;word' \"$((1 + 2))\"\nprintf '%s' 'line one\nline two'"
		want := "quoted value\nsingle;word\n3\nline one\nline two"
		result, err := hostTestRun(t, effective, Request{
			Command: command,
			Shell:   shellNameSH,
			Timeout: 2 * time.Second,
		})
		require.NoError(t, err)
		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusCompleted, *decoded.Status)
		require.NotNil(t, decoded.ExitCode)
		assert.Equal(t, 0, *decoded.ExitCode)
		assert.Equal(t, want, hostTestString(t, decoded.Stdout))
		assert.Equal(t, "", hostTestString(t, decoded.Stderr))
		assert.Nil(t, decoded.Message)
	})

	t.Run("duration measured from launch", func(t *testing.T) {
		start := time.Now()
		result, err := hostTestRun(t, effective, Request{
			Command: "sleep 0.2",
			Shell:   shellNameSH,
			Timeout: 2 * time.Second,
		})
		require.NoError(t, err)
		elapsed := time.Since(start)
		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusCompleted, *decoded.Status)
		require.NotNil(t, decoded.DurationMS)
		assert.GreaterOrEqual(t, *decoded.DurationMS, int64(150))
		assert.Less(t, *decoded.DurationMS, int64(5000))
		assert.GreaterOrEqual(t, elapsed, 150*time.Millisecond)
	})

	t.Run("bash shell supported", func(t *testing.T) {
		if _, err := exec.LookPath(shellNameBash); err != nil {
			t.Skipf("bash is not available: %v", err)
		}
		result, err := hostTestRun(t, effective, Request{
			Command: "printf bash-ok",
			Shell:   shellNameBash,
			Timeout: 2 * time.Second,
		})
		require.NoError(t, err)
		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusCompleted, *decoded.Status)
		assert.Equal(t, "bash-ok", hostTestString(t, decoded.Stdout))
	})

	t.Run("leading dash command is treated as command name", func(t *testing.T) {
		result, err := hostTestRun(t, effective, Request{
			Command: "--definitely-not-a-command",
			Shell:   shellNameSH,
			Timeout: 2 * time.Second,
		})
		require.NoError(t, err)
		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusCompleted, *decoded.Status)
		require.NotNil(t, decoded.ExitCode)
		assert.Equal(t, 127, *decoded.ExitCode)
		assert.Equal(t, "", hostTestString(t, decoded.Stdout))
		assert.NotEmpty(t, hostTestString(t, decoded.Stderr))
		require.NotNil(t, decoded.Truncated)
		assert.False(t, *decoded.Truncated)
		assert.Nil(t, decoded.Message)
	})

	t.Run("huge max output bytes executes small output without eager allocation", func(t *testing.T) {
		hugeEffective := hostTestEffective(t, func(effective *config.ShellEffective) {
			effective.MaxOutputBytes = int(^uint(0) >> 1)
		})
		result, err := hostTestRun(t, hugeEffective, Request{
			Command: "printf hi",
			Shell:   shellNameSH,
			Timeout: 2 * time.Second,
		})
		require.NoError(t, err)
		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusCompleted, *decoded.Status)
		require.NotNil(t, decoded.ExitCode)
		assert.Equal(t, 0, *decoded.ExitCode)
		assert.Equal(t, "hi", hostTestString(t, decoded.Stdout))
		assert.Equal(t, "", hostTestString(t, decoded.Stderr))
		require.NotNil(t, decoded.Truncated)
		assert.False(t, *decoded.Truncated)
	})
}

func TestHostWorkingDirectoryResolutionAndErrors(t *testing.T) {
	t.Run("configured relative resolved at execution time", func(t *testing.T) {
		base := t.TempDir()
		configured := filepath.Join(base, "configured")
		require.NoError(t, os.Mkdir(configured, 0o755))

		effective := hostTestEffective(t, func(effective *config.ShellEffective) {
			effective.Host.WorkingDir = "configured"
		})
		executor := newHostExecutor(effective)
		t.Chdir(base)

		_, err := executor.Execute(t.Context(), Request{
			Command: "printf relative-ok > written.txt",
			Shell:   shellNameSH,
			Timeout: 2 * time.Second,
		})
		require.NoError(t, err)
		content, err := os.ReadFile(filepath.Join(configured, "written.txt"))
		require.NoError(t, err)
		assert.Equal(t, []byte("relative-ok"), content)
		_, err = os.Stat(filepath.Join(base, "written.txt"))
		require.Error(t, err)
		assert.True(t, errors.Is(err, os.ErrNotExist))
	})

	t.Run("configured absolute working directory", func(t *testing.T) {
		base := t.TempDir()
		configured := filepath.Join(base, "configured-absolute")
		require.NoError(t, os.Mkdir(configured, 0o755))
		t.Chdir(base)

		effective := hostTestEffective(t, func(effective *config.ShellEffective) {
			effective.Host.WorkingDir = configured
		})
		_, err := hostTestRun(t, effective, Request{
			Command: "printf absolute-ok > written.txt",
			Shell:   shellNameSH,
			Timeout: 2 * time.Second,
		})
		require.NoError(t, err)
		content, err := os.ReadFile(filepath.Join(configured, "written.txt"))
		require.NoError(t, err)
		assert.Equal(t, []byte("absolute-ok"), content)
		_, err = os.Stat(filepath.Join(base, "written.txt"))
		require.Error(t, err)
		assert.True(t, errors.Is(err, os.ErrNotExist))
	})

	t.Run("relative override does not persist", func(t *testing.T) {
		base := t.TempDir()
		override := filepath.Join(base, "override")
		require.NoError(t, os.Mkdir(override, 0o755))
		t.Chdir(base)

		effective := hostTestEffective(t, func(effective *config.ShellEffective) {
			effective.Host.WorkingDir = base
		})
		executor := newHostExecutor(effective)

		_, err := executor.Execute(t.Context(), Request{
			Command:    "printf override-ok > override.txt",
			Shell:      shellNameSH,
			WorkingDir: "override",
			Timeout:    2 * time.Second,
		})
		require.NoError(t, err)
		content, err := os.ReadFile(filepath.Join(override, "override.txt"))
		require.NoError(t, err)
		assert.Equal(t, []byte("override-ok"), content)

		_, err = executor.Execute(t.Context(), Request{
			Command: "printf base-ok > base.txt",
			Shell:   shellNameSH,
			Timeout: 2 * time.Second,
		})
		require.NoError(t, err)
		content, err = os.ReadFile(filepath.Join(base, "base.txt"))
		require.NoError(t, err)
		assert.Equal(t, []byte("base-ok"), content)
		_, err = os.Stat(filepath.Join(override, "base.txt"))
		require.Error(t, err)
		assert.True(t, errors.Is(err, os.ErrNotExist))
	})

	t.Run("absolute override", func(t *testing.T) {
		base := t.TempDir()
		override := filepath.Join(base, "absolute-override")
		require.NoError(t, os.Mkdir(override, 0o755))
		t.Chdir(base)

		effective := hostTestEffective(t, func(effective *config.ShellEffective) {
			effective.Host.WorkingDir = base
		})
		_, err := hostTestRun(t, effective, Request{
			Command:    "printf override-abs > written.txt",
			Shell:      shellNameSH,
			WorkingDir: override,
			Timeout:    2 * time.Second,
		})
		require.NoError(t, err)
		content, err := os.ReadFile(filepath.Join(override, "written.txt"))
		require.NoError(t, err)
		assert.Equal(t, []byte("override-abs"), content)
		_, err = os.Stat(filepath.Join(base, "written.txt"))
		require.Error(t, err)
		assert.True(t, errors.Is(err, os.ErrNotExist))
	})

	t.Run("missing directory before process start", func(t *testing.T) {
		base := t.TempDir()
		marker := filepath.Join(base, "must-not-run")
		missing := filepath.Join(base, "missing-dir")
		t.Chdir(base)

		effective := hostTestEffective(t, nil)
		_, err := hostTestRun(t, effective, Request{
			Command:    fmt.Sprintf("printf ran > %q", marker),
			Shell:      shellNameSH,
			WorkingDir: missing,
			Timeout:    2 * time.Second,
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), missing)
		assert.Contains(t, err.Error(), "not accessible")
		assert.Contains(t, err.Error(), "create")
		_, statErr := os.Stat(marker)
		require.Error(t, statErr)
		assert.True(t, errors.Is(statErr, os.ErrNotExist))
	})

	t.Run("non-directory before process start", func(t *testing.T) {
		base := t.TempDir()
		marker := filepath.Join(base, "must-not-run")
		filePath := filepath.Join(base, "plain-file")
		require.NoError(t, os.WriteFile(filePath, []byte("x"), 0o644))
		t.Chdir(base)

		effective := hostTestEffective(t, nil)
		_, err := hostTestRun(t, effective, Request{
			Command:    fmt.Sprintf("printf ran > %q", marker),
			Shell:      shellNameSH,
			WorkingDir: filePath,
			Timeout:    2 * time.Second,
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), filePath)
		assert.Contains(t, err.Error(), "not a directory")
		_, statErr := os.Stat(marker)
		require.Error(t, statErr)
		assert.True(t, errors.Is(statErr, os.ErrNotExist))
	})

	t.Run("inaccessible directory before process start", func(t *testing.T) {
		base := t.TempDir()
		marker := filepath.Join(base, "must-not-run")
		private := filepath.Join(base, "private")
		require.NoError(t, os.Mkdir(private, 0o700))
		require.NoError(t, os.Chmod(private, 0))
		t.Cleanup(func() { _ = os.Chmod(private, 0o700) })
		if err := syscall.Access(private, hostDirExecuteOK); err == nil {
			t.Skip("process can still access mode-000 directories; skipping permission probe")
		}
		t.Chdir(base)

		effective := hostTestEffective(t, nil)
		_, err := hostTestRun(t, effective, Request{
			Command:    fmt.Sprintf("printf ran > %q", marker),
			Shell:      shellNameSH,
			WorkingDir: private,
			Timeout:    2 * time.Second,
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), private)
		assert.Contains(t, err.Error(), "not accessible")
		assert.Contains(t, err.Error(), "permissions")
		_, statErr := os.Stat(marker)
		require.Error(t, statErr)
		assert.True(t, errors.Is(statErr, os.ErrNotExist))
	})
}

func TestHostEnvironmentSelectionAndOverrides(t *testing.T) {
	envPath, err := exec.LookPath("env")
	require.NoError(t, err)

	t.Run("inherit static override empty no expansion and no leak", func(t *testing.T) {
		const sentinel = "bot-sentinel-secret-value"
		t.Setenv("TG_HOST_TEST_INHERITED", "inherited-value")
		t.Setenv("TG_HOST_TEST_OVERRIDDEN", "bot-value")
		t.Setenv("TG_HOST_TEST_SENTINEL", sentinel)
		hostTestUnsetenv(t, "TG_HOST_TEST_MISSING")

		effective := hostTestEffective(t, func(effective *config.ShellEffective) {
			effective.Host.InheritEnv = []string{
				"TG_HOST_TEST_INHERITED",
				"TG_HOST_TEST_MISSING",
				"TG_HOST_TEST_OVERRIDDEN",
			}
			effective.Host.Env = []config.ShellEnvVar{
				{Name: "TG_HOST_TEST_OVERRIDDEN", Value: "static-value"},
				{Name: "TG_HOST_TEST_EMPTY", Value: ""},
				{Name: "TG_HOST_TEST_LITERAL", Value: "$TG_HOST_TEST_SENTINEL"},
				{Name: "TG_HOST_TEST_ADDED", Value: "added-value"},
			}
		})

		result, err := hostTestRun(t, effective, Request{
			Command: envPath,
			Shell:   shellNameSH,
			Timeout: 2 * time.Second,
		})
		require.NoError(t, err)
		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusCompleted, *decoded.Status)
		stdout := hostTestString(t, decoded.Stdout)
		envMap := hostTestEnvMap(t, stdout)

		assert.Equal(t, []string{"inherited-value"}, envMap["TG_HOST_TEST_INHERITED"])
		_, missingPresent := envMap["TG_HOST_TEST_MISSING"]
		assert.False(t, missingPresent)
		assert.Equal(t, []string{"static-value"}, envMap["TG_HOST_TEST_OVERRIDDEN"])
		assert.Equal(t, []string{""}, envMap["TG_HOST_TEST_EMPTY"])
		assert.Equal(t, []string{"$TG_HOST_TEST_SENTINEL"}, envMap["TG_HOST_TEST_LITERAL"])
		assert.Equal(t, []string{"added-value"}, envMap["TG_HOST_TEST_ADDED"])
		_, sentinelPresent := envMap["TG_HOST_TEST_SENTINEL"]
		assert.False(t, sentinelPresent)
		assert.NotContains(t, stdout, sentinel)
		assert.NotContains(t, stdout, "bot-value")
	})

	t.Run("default inherit names present and missing omitted", func(t *testing.T) {
		hostTestUnsetenv(t, "TZ")
		t.Setenv("HOME", "/tmp/host-test-home")
		t.Setenv("LANG", "C.UTF-8")
		t.Setenv("USER", "host-test-user")
		pathValue := os.Getenv("PATH")

		effective := hostTestEffective(t, nil)
		result, err := hostTestRun(t, effective, Request{
			Command: envPath,
			Shell:   shellNameSH,
			Timeout: 2 * time.Second,
		})
		require.NoError(t, err)
		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusCompleted, *decoded.Status)
		envMap := hostTestEnvMap(t, hostTestString(t, decoded.Stdout))

		assert.Equal(t, []string{pathValue}, envMap["PATH"])
		assert.Equal(t, []string{"/tmp/host-test-home"}, envMap["HOME"])
		assert.Equal(t, []string{"C.UTF-8"}, envMap["LANG"])
		assert.Equal(t, []string{"host-test-user"}, envMap["USER"])
		_, tzPresent := envMap["TZ"]
		assert.False(t, tzPresent)
	})

	t.Run("explicit empty inherit list copies nothing except static", func(t *testing.T) {
		const sentinel = "bot-sentinel-empty-inherit"
		t.Setenv("TG_HOST_TEST_INHERITED", "inherited-value")
		t.Setenv("TG_HOST_TEST_SENTINEL", sentinel)

		effective := hostTestEffective(t, func(effective *config.ShellEffective) {
			effective.Host.InheritEnv = []string{}
			effective.Host.Env = []config.ShellEnvVar{
				{Name: "ONLY_STATIC", Value: "yes"},
			}
		})

		result, err := hostTestRun(t, effective, Request{
			Command: envPath,
			Shell:   shellNameSH,
			Timeout: 2 * time.Second,
		})
		require.NoError(t, err)
		decoded := hostTestDecode(t, result)
		stdout := hostTestString(t, decoded.Stdout)
		envMap := hostTestEnvMap(t, stdout)
		assert.Equal(t, []string{"yes"}, envMap["ONLY_STATIC"])
		_, inheritedPresent := envMap["TG_HOST_TEST_INHERITED"]
		assert.False(t, inheritedPresent)
		_, sentinelPresent := envMap["TG_HOST_TEST_SENTINEL"]
		assert.False(t, sentinelPresent)
		assert.NotContains(t, stdout, sentinel)
	})

	t.Run("static PATH affects child commands", func(t *testing.T) {
		base := t.TempDir()
		binDir := filepath.Join(base, "bin")
		require.NoError(t, os.Mkdir(binDir, 0o755))
		scriptPath := filepath.Join(binDir, "host-test-child-command")
		require.NoError(t, os.WriteFile(scriptPath, []byte("#!/bin/sh\nprintf child-path-ok\n"), 0o755))

		effective := hostTestEffective(t, func(effective *config.ShellEffective) {
			effective.Host.InheritEnv = []string{}
			effective.Host.Env = []config.ShellEnvVar{
				{Name: "PATH", Value: binDir},
			}
		})

		result, err := hostTestRun(t, effective, Request{
			Command: "host-test-child-command",
			Shell:   shellNameSH,
			Timeout: 2 * time.Second,
		})
		require.NoError(t, err)
		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusCompleted, *decoded.Status)
		require.NotNil(t, decoded.ExitCode)
		assert.Equal(t, 0, *decoded.ExitCode)
		assert.Equal(t, "child-path-ok", hostTestString(t, decoded.Stdout))
	})

	t.Run("stdin is closed", func(t *testing.T) {
		catPath, err := exec.LookPath("cat")
		require.NoError(t, err)
		effective := hostTestEffective(t, func(effective *config.ShellEffective) {
			effective.Host.InheritEnv = []string{}
		})
		start := time.Now()
		result, err := hostTestRun(t, effective, Request{
			Command: fmt.Sprintf("%s; printf after-eof", catPath),
			Shell:   shellNameSH,
			Timeout: 2 * time.Second,
		})
		require.NoError(t, err)
		elapsed := time.Since(start)
		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusCompleted, *decoded.Status)
		require.NotNil(t, decoded.ExitCode)
		assert.Equal(t, 0, *decoded.ExitCode)
		assert.Equal(t, "after-eof", hostTestString(t, decoded.Stdout))
		assert.Less(t, elapsed, 2*time.Second)
	})
}

func TestHostShellLookupAndLaunchErrors(t *testing.T) {
	t.Run("missing shell", func(t *testing.T) {
		base := t.TempDir()
		marker := filepath.Join(base, "must-not-run")
		t.Chdir(base)

		effective := hostTestEffective(t, nil)
		_, err := hostTestRun(t, effective, Request{
			Command: fmt.Sprintf("printf ran > %q", marker),
			Shell:   "host-test-missing-shell",
			Timeout: 2 * time.Second,
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.shell")
		assert.Contains(t, err.Error(), "host-test-missing-shell")
		assert.Contains(t, err.Error(), "PATH")
		assert.Contains(t, err.Error(), "install")
		_, statErr := os.Stat(marker)
		require.Error(t, statErr)
		assert.True(t, errors.Is(statErr, os.ErrNotExist))
	})

	t.Run("foreground start failure", func(t *testing.T) {
		base := t.TempDir()
		marker := filepath.Join(base, "must-not-run")
		t.Chdir(base)

		effective := hostTestEffective(t, func(effective *config.ShellEffective) {
			effective.Host.Env = []config.ShellEnvVar{
				{Name: "TG_HOST_TEST_BAD", Value: "bad\x00value"},
			}
		})
		_, err := hostTestRun(t, effective, Request{
			Command: fmt.Sprintf("printf ran > %q", marker),
			Shell:   shellNameSH,
			Timeout: 2 * time.Second,
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "could not start host command")
		assert.Contains(t, err.Error(), shellNameSH)
		assert.Contains(t, err.Error(), base)
		_, statErr := os.Stat(marker)
		require.Error(t, statErr)
		assert.True(t, errors.Is(statErr, os.ErrNotExist))
	})
}

func TestHostTimeoutGroupKillAndPartialOutput(t *testing.T) {
	t.Run("kills process group and returns timeout shape", func(t *testing.T) {
		base := t.TempDir()
		marker := filepath.Join(base, "descendant-ran")
		command := fmt.Sprintf("(sleep 0.4; printf descendant > %q) & printf partial; sleep 5", marker)
		effective := hostTestEffective(t, nil)

		start := time.Now()
		result, err := hostTestRun(t, effective, Request{
			Command: command,
			Shell:   shellNameSH,
			Timeout: 200 * time.Millisecond,
		})
		require.NoError(t, err)
		elapsed := time.Since(start)
		assert.Less(t, elapsed, 2500*time.Millisecond)

		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusTimeout, *decoded.Status)
		assert.Nil(t, decoded.ExitCode)
		assert.Equal(t, "partial", hostTestString(t, decoded.Stdout))
		assert.Equal(t, "", hostTestString(t, decoded.Stderr))
		require.NotNil(t, decoded.Truncated)
		assert.False(t, *decoded.Truncated)
		require.NotNil(t, decoded.DurationMS)
		assert.GreaterOrEqual(t, *decoded.DurationMS, int64(150))
		assert.Less(t, *decoded.DurationMS, int64(1500))
		message := hostTestString(t, decoded.Message)
		assert.Contains(t, message, "timeout")
		assert.Contains(t, message, "stopped waiting")
		assert.Contains(t, message, "may still be running")

		raw, err := result.JSON()
		require.NoError(t, err)
		assert.NotContains(t, raw, `"exit_code"`)

		time.Sleep(450 * time.Millisecond)
		_, statErr := os.Stat(marker)
		require.Error(t, statErr)
		assert.True(t, errors.Is(statErr, os.ErrNotExist))
	})

	t.Run("timeout uses shared truncation allocation", func(t *testing.T) {
		effective := hostTestEffective(t, func(effective *config.ShellEffective) {
			effective.MaxOutputBytes = 8
		})
		result, err := hostTestRun(t, effective, Request{
			Command: "printf 0123456789; sleep 5",
			Shell:   shellNameSH,
			Timeout: 150 * time.Millisecond,
		})
		require.NoError(t, err)
		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusTimeout, *decoded.Status)
		assert.Nil(t, decoded.ExitCode)
		require.NotNil(t, decoded.Truncated)
		assert.True(t, *decoded.Truncated)
		stdout := hostTestString(t, decoded.Stdout)
		assert.Contains(t, stdout, "2 bytes omitted by output limit")
		assert.NotEmpty(t, hostTestString(t, decoded.Message))
	})

	t.Run("escaped descendant does not hang beyond WaitDelay", func(t *testing.T) {
		setsidPath, err := exec.LookPath("setsid")
		if err != nil {
			t.Skipf("setsid is not available: %v", err)
		}
		base := t.TempDir()
		pidFile := filepath.Join(base, "escaped.pid")
		command := fmt.Sprintf(
			"%s sh -c 'sleep 5' & escaped=$!; printf '%%s' \"$escaped\" > %q; printf partial; sleep 5",
			setsidPath,
			pidFile,
		)
		effective := hostTestEffective(t, nil)
		start := time.Now()
		result, err := hostTestRun(t, effective, Request{
			Command: command,
			Shell:   shellNameSH,
			Timeout: 300 * time.Millisecond,
		})
		require.NoError(t, err)
		elapsed := time.Since(start)
		assert.Less(t, elapsed, 2500*time.Millisecond)

		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusTimeout, *decoded.Status)
		assert.Nil(t, decoded.ExitCode)
		assert.Equal(t, "partial", hostTestString(t, decoded.Stdout))
		assert.NotEmpty(t, hostTestString(t, decoded.Message))

		pidData, readErr := os.ReadFile(pidFile)
		require.NoError(t, readErr)
		escapedPID, parseErr := strconv.Atoi(strings.TrimSpace(string(pidData)))
		require.NoError(t, parseErr)
		t.Cleanup(func() {
			_ = syscall.Kill(-escapedPID, syscall.SIGKILL)
			_ = syscall.Kill(escapedPID, syscall.SIGKILL)
		})
	})
}

func TestHostWaitDelayCompletedMessage(t *testing.T) {
	t.Run("descendant holding pipes past one second adds message", func(t *testing.T) {
		effective := hostTestEffective(t, nil)
		start := time.Now()
		result, err := hostTestRun(t, effective, Request{
			Command: "sleep 1.3 &",
			Shell:   shellNameSH,
			Timeout: 3 * time.Second,
		})
		require.NoError(t, err)
		elapsed := time.Since(start)
		assert.GreaterOrEqual(t, elapsed, 800*time.Millisecond)
		assert.Less(t, elapsed, 3*time.Second)

		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusCompleted, *decoded.Status)
		require.NotNil(t, decoded.ExitCode)
		assert.Equal(t, 0, *decoded.ExitCode)
		require.NotNil(t, decoded.Truncated)
		assert.False(t, *decoded.Truncated)
		require.NotNil(t, decoded.DurationMS)
		assert.GreaterOrEqual(t, *decoded.DurationMS, int64(800))
		message := hostTestString(t, decoded.Message)
		assert.Contains(t, message, "descendant")
		assert.Contains(t, message, "output may be incomplete")
	})

	t.Run("descendant closing pipes promptly adds no message", func(t *testing.T) {
		effective := hostTestEffective(t, nil)
		result, err := hostTestRun(t, effective, Request{
			Command: "sleep 0.1 &",
			Shell:   shellNameSH,
			Timeout: 2 * time.Second,
		})
		require.NoError(t, err)
		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusCompleted, *decoded.Status)
		require.NotNil(t, decoded.ExitCode)
		assert.Equal(t, 0, *decoded.ExitCode)
		require.NotNil(t, decoded.Truncated)
		assert.False(t, *decoded.Truncated)
		assert.Nil(t, decoded.Message)
	})

	t.Run("nonzero exit with held pipes keeps exit code and message", func(t *testing.T) {
		effective := hostTestEffective(t, nil)
		result, err := hostTestRun(t, effective, Request{
			Command: "sleep 1.3 & exit 7",
			Shell:   shellNameSH,
			Timeout: 3 * time.Second,
		})
		require.NoError(t, err)
		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusCompleted, *decoded.Status)
		require.NotNil(t, decoded.ExitCode)
		assert.Equal(t, 7, *decoded.ExitCode)
		require.NotNil(t, decoded.Truncated)
		assert.False(t, *decoded.Truncated)
		assert.NotEmpty(t, hostTestString(t, decoded.Message))
	})
}

func TestHostCancellationKillsProcessGroup(t *testing.T) {
	t.Run("pre-canceled context starts nothing", func(t *testing.T) {
		base := t.TempDir()
		marker := filepath.Join(base, "must-not-run")
		t.Chdir(base)
		effective := hostTestEffective(t, nil)
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		_, err := newHostExecutor(effective).Execute(ctx, Request{
			Command: fmt.Sprintf("printf ran > %q", marker),
			Shell:   shellNameSH,
			Timeout: 2 * time.Second,
		})
		require.Error(t, err)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Contains(t, err.Error(), "canceled")
		_, statErr := os.Stat(marker)
		require.Error(t, statErr)
		assert.True(t, errors.Is(statErr, os.ErrNotExist))
	})

	t.Run("cancellation during command terminates group", func(t *testing.T) {
		base := t.TempDir()
		startedPath := filepath.Join(base, "started")
		afterPath := filepath.Join(base, "after")
		effective := hostTestEffective(t, nil)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()

		type outcome struct {
			result Result
			err    error
		}
		done := make(chan outcome, 1)
		go func() {
			result, err := newHostExecutor(effective).Execute(ctx, Request{
				Command: fmt.Sprintf("printf started > %q; sleep 0.3; printf after > %q", startedPath, afterPath),
				Shell:   shellNameSH,
				Timeout: 3 * time.Second,
			})
			done <- outcome{result: result, err: err}
		}()

		hostTestWaitForPath(t, startedPath, 2*time.Second)
		cancel()

		var got outcome
		select {
		case got = <-done:
		case <-time.After(2 * time.Second):
			t.Fatal("Execute did not return promptly after cancellation")
		}
		require.Error(t, got.err)
		assert.ErrorIs(t, got.err, context.Canceled)
		assert.Contains(t, got.err.Error(), "canceled")
		assert.Contains(t, got.err.Error(), "SIGKILL")

		time.Sleep(400 * time.Millisecond)
		_, statErr := os.Stat(afterPath)
		require.Error(t, statErr)
		assert.True(t, errors.Is(statErr, os.ErrNotExist))
	})
}

func TestResolveForegroundOutcome(t *testing.T) {
	deadline := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	cases := []struct {
		name          string
		ctxErr        error
		waitCompleted bool
		hasDeadline   bool
		completedAt   time.Time
		want          foregroundResolution
	}{
		{
			name:          "completion before deadline wins with both channels ready",
			waitCompleted: true,
			hasDeadline:   true,
			completedAt:   deadline.Add(-time.Nanosecond),
			want:          foregroundCompleted,
		},
		{
			name:          "completion at deadline is timeout",
			waitCompleted: true,
			hasDeadline:   true,
			completedAt:   deadline,
			want:          foregroundTimedOut,
		},
		{
			name:          "completion after deadline is timeout",
			waitCompleted: true,
			hasDeadline:   true,
			completedAt:   deadline.Add(time.Nanosecond),
			want:          foregroundTimedOut,
		},
		{
			name:          "timeout branch with pending wait is timeout",
			waitCompleted: false,
			hasDeadline:   true,
			want:          foregroundTimedOut,
		},
		{
			name:          "cancellation observed at completion wins over completed wait",
			ctxErr:        context.Canceled,
			waitCompleted: true,
			hasDeadline:   true,
			completedAt:   deadline.Add(-time.Second),
			want:          foregroundCanceled,
		},
		{
			name:          "cancellation wins with pending wait",
			ctxErr:        context.Canceled,
			waitCompleted: false,
			hasDeadline:   true,
			want:          foregroundCanceled,
		},
		{
			name:          "no deadline completes",
			waitCompleted: true,
			completedAt:   deadline.Add(time.Hour),
			want:          foregroundCompleted,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(
				t,
				tc.want,
				resolveForegroundOutcome(tc.ctxErr, tc.waitCompleted, tc.hasDeadline, tc.completedAt, deadline),
			)
		})
	}
}

func TestHostForegroundCancellationOrdering(t *testing.T) {
	shellPath, err := exec.LookPath(shellNameSH)
	require.NoError(t, err)

	t.Run("completed before cancellation preserves result and descendant", func(t *testing.T) {
		base := t.TempDir()
		marker := filepath.Join(base, "descendant-ran")
		command := fmt.Sprintf(
			"(sleep 0.4; printf descendant > %q) >/dev/null 2>&1 & sleep 0.05",
			marker,
		)

		cmd := exec.Command(shellPath, "-c", "--", command)
		cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
		require.NoError(t, cmd.Start())
		require.NoError(t, cmd.Wait())

		wait := &foregroundWait{done: make(chan struct{}), completedAt: time.Now()}
		close(wait.done)

		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		capture := NewOutputCapture(64)
		stdoutWriter := &hostCaptureWriter{dst: capture.Stdout()}
		stderrWriter := &hostCaptureWriter{dst: capture.Stderr()}
		executor := newHostExecutor(hostTestEffective(t, nil))
		result, err := executor.awaitForeground(
			ctx,
			cmd,
			wait,
			capture,
			stdoutWriter,
			stderrWriter,
			time.Now(),
			2*time.Second,
		)
		require.NoError(t, err)
		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusCompleted, *decoded.Status)
		require.NotNil(t, decoded.ExitCode)
		assert.Equal(t, 0, *decoded.ExitCode)

		time.Sleep(550 * time.Millisecond)
		content, readErr := os.ReadFile(marker)
		require.NoError(t, readErr)
		assert.Equal(t, "descendant", string(content))
	})

	t.Run("cancellation ready while completed wait publishes preserves result", func(t *testing.T) {
		base := t.TempDir()
		marker := filepath.Join(base, "descendant-ran")
		command := fmt.Sprintf(
			"(sleep 0.4; printf descendant > %q) >/dev/null 2>&1 & sleep 0.05",
			marker,
		)

		cmd := exec.Command(shellPath, "-c", "--", command)
		cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
		require.NoError(t, cmd.Start())
		require.NoError(t, cmd.Wait())

		wait := &foregroundWait{done: make(chan struct{}), completedAt: time.Now()}
		canceled := make(chan struct{})
		close(canceled)
		ctx := &hostTestLateCancelContext{
			Context: t.Context(),
			done:    canceled,
			wait:    wait,
		}

		capture := NewOutputCapture(64)
		stdoutWriter := &hostCaptureWriter{dst: capture.Stdout()}
		stderrWriter := &hostCaptureWriter{dst: capture.Stderr()}
		executor := newHostExecutor(hostTestEffective(t, nil))
		result, err := executor.awaitForeground(
			ctx,
			cmd,
			wait,
			capture,
			stdoutWriter,
			stderrWriter,
			time.Now(),
			2*time.Second,
		)
		require.NoError(t, err)
		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusCompleted, *decoded.Status)
		require.NotNil(t, decoded.ExitCode)
		assert.Equal(t, 0, *decoded.ExitCode)

		time.Sleep(550 * time.Millisecond)
		content, readErr := os.ReadFile(marker)
		require.NoError(t, readErr)
		assert.Equal(t, "descendant", string(content))
	})

	t.Run("cancellation before completion kills group", func(t *testing.T) {
		base := t.TempDir()
		startedPath := filepath.Join(base, "started")
		marker := filepath.Join(base, "descendant-ran")
		command := fmt.Sprintf(
			"(sleep 0.4; printf descendant > %q) >/dev/null 2>&1 & printf started > %q; sleep 5",
			marker,
			startedPath,
		)

		capture := NewOutputCapture(64)
		stdoutWriter := &hostCaptureWriter{dst: capture.Stdout()}
		stderrWriter := &hostCaptureWriter{dst: capture.Stderr()}
		cmd := exec.Command(shellPath, "-c", "--", command)
		cmd.Stdout = stdoutWriter
		cmd.Stderr = stderrWriter
		cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
		require.NoError(t, cmd.Start())

		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		wait := startForegroundWait(ctx, cmd)
		hostTestWaitForPath(t, startedPath, 2*time.Second)
		cancel()

		executor := newHostExecutor(hostTestEffective(t, nil))
		result, err := executor.awaitForeground(
			ctx,
			cmd,
			wait,
			capture,
			stdoutWriter,
			stderrWriter,
			time.Now(),
			3*time.Second,
		)
		require.Error(t, err)
		assert.Equal(t, Result{}, result)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Contains(t, err.Error(), "SIGKILL")

		time.Sleep(550 * time.Millisecond)
		_, statErr := os.Stat(marker)
		require.Error(t, statErr)
		assert.True(t, errors.Is(statErr, os.ErrNotExist))
	})
}

func TestHostBackgroundExecution(t *testing.T) {
	t.Run("returns started with combined owner-only log", func(t *testing.T) {
		tempDir := t.TempDir()
		t.Setenv("TMPDIR", tempDir)

		effective := hostTestEffective(t, nil)
		start := time.Now()
		result, err := hostTestRun(t, effective, Request{
			Command:    "printf out; printf err >&2",
			Shell:      shellNameSH,
			Background: true,
		})
		require.NoError(t, err)
		elapsed := time.Since(start)
		assert.Less(t, elapsed, 2*time.Second)

		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusStarted, *decoded.Status)
		require.NotNil(t, decoded.PID)
		assert.Greater(t, *decoded.PID, 0)
		require.NotNil(t, decoded.LogFile)
		logPath := *decoded.LogFile
		assert.True(t, filepath.IsAbs(logPath))
		assert.Equal(t, tempDir, filepath.Dir(logPath))
		assert.Nil(t, decoded.ExitCode)
		assert.Nil(t, decoded.Stdout)
		assert.Nil(t, decoded.Stderr)
		assert.Nil(t, decoded.DurationMS)
		assert.Nil(t, decoded.Truncated)
		assert.Nil(t, decoded.Message)

		info, err := os.Stat(logPath)
		require.NoError(t, err)
		assert.Equal(t, os.FileMode(0o600), info.Mode().Perm())
		content := hostTestWaitForLog(t, logPath, "out", "err")
		assert.Contains(t, content, "out")
		assert.Contains(t, content, "err")
		hostTestCleanupBackground(t, *decoded.PID, logPath)
	})

	t.Run("ignores foreground timeout and runs to completion", func(t *testing.T) {
		tempDir := t.TempDir()
		t.Setenv("TMPDIR", tempDir)

		effective := hostTestEffective(t, nil)
		result, err := hostTestRun(t, effective, Request{
			Command:    "sleep 0.2; printf done",
			Shell:      shellNameSH,
			Background: true,
			Timeout:    20 * time.Millisecond,
		})
		require.NoError(t, err)
		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusStarted, *decoded.Status)
		require.NotNil(t, decoded.PID)
		require.NotNil(t, decoded.LogFile)
		content := hostTestWaitForLog(t, *decoded.LogFile, "done")
		assert.Contains(t, content, "done")
		hostTestCleanupBackground(t, *decoded.PID, *decoded.LogFile)
	})

	t.Run("unique absolute logs even with relative TMPDIR", func(t *testing.T) {
		base := t.TempDir()
		t.Chdir(base)
		t.Setenv("TMPDIR", ".")

		effective := hostTestEffective(t, nil)
		firstResult, err := hostTestRun(t, effective, Request{
			Command:    "printf one",
			Shell:      shellNameSH,
			Background: true,
		})
		require.NoError(t, err)
		firstDecoded := hostTestDecode(t, firstResult)
		require.NotNil(t, firstDecoded.PID)
		require.NotNil(t, firstDecoded.LogFile)
		firstPath := *firstDecoded.LogFile
		assert.True(t, filepath.IsAbs(firstPath))
		assert.Equal(t, base, filepath.Dir(firstPath))
		hostTestCleanupBackground(t, *firstDecoded.PID, firstPath)

		secondResult, err := hostTestRun(t, effective, Request{
			Command:    "printf two",
			Shell:      shellNameSH,
			Background: true,
		})
		require.NoError(t, err)
		secondDecoded := hostTestDecode(t, secondResult)
		require.NotNil(t, secondDecoded.PID)
		require.NotNil(t, secondDecoded.LogFile)
		secondPath := *secondDecoded.LogFile
		assert.True(t, filepath.IsAbs(secondPath))
		assert.Equal(t, base, filepath.Dir(secondPath))
		assert.NotEqual(t, firstPath, secondPath)
		hostTestCleanupBackground(t, *secondDecoded.PID, secondPath)
	})

	t.Run("process survives call and is reaped asynchronously", func(t *testing.T) {
		tempDir := t.TempDir()
		t.Setenv("TMPDIR", tempDir)
		effective := hostTestEffective(t, nil)

		surviveResult, err := hostTestRun(t, effective, Request{
			Command:    "sleep 5",
			Shell:      shellNameSH,
			Background: true,
		})
		require.NoError(t, err)
		surviveDecoded := hostTestDecode(t, surviveResult)
		require.NotNil(t, surviveDecoded.PID)
		require.NotNil(t, surviveDecoded.LogFile)
		survivePID := *surviveDecoded.PID
		hostTestCleanupBackground(t, survivePID, *surviveDecoded.LogFile)
		assert.NoError(t, syscall.Kill(survivePID, 0))

		reapResult, err := hostTestRun(t, effective, Request{
			Command:    "sleep 0.15",
			Shell:      shellNameSH,
			Background: true,
		})
		require.NoError(t, err)
		reapDecoded := hostTestDecode(t, reapResult)
		require.NotNil(t, reapDecoded.PID)
		require.NotNil(t, reapDecoded.LogFile)
		reapPID := *reapDecoded.PID
		hostTestCleanupBackground(t, reapPID, *reapDecoded.LogFile)
		hostTestWaitForReap(t, reapPID, 3*time.Second)
	})

	t.Run("spawned children do not block started return", func(t *testing.T) {
		tempDir := t.TempDir()
		t.Setenv("TMPDIR", tempDir)
		effective := hostTestEffective(t, nil)

		start := time.Now()
		result, err := hostTestRun(t, effective, Request{
			Command:    "sleep 5 & exit 0",
			Shell:      shellNameSH,
			Background: true,
		})
		require.NoError(t, err)
		elapsed := time.Since(start)
		assert.Less(t, elapsed, 2*time.Second)
		decoded := hostTestDecode(t, result)
		require.NotNil(t, decoded.Status)
		assert.Equal(t, resultStatusStarted, *decoded.Status)
		require.NotNil(t, decoded.PID)
		require.NotNil(t, decoded.LogFile)
		hostTestCleanupBackground(t, *decoded.PID, *decoded.LogFile)
	})

	t.Run("pre-canceled context creates no log or process", func(t *testing.T) {
		tempDir := t.TempDir()
		markerBase := t.TempDir()
		marker := filepath.Join(markerBase, "must-not-run")
		t.Setenv("TMPDIR", tempDir)

		effective := hostTestEffective(t, nil)
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		_, err := newHostExecutor(effective).Execute(ctx, Request{
			Command:    fmt.Sprintf("printf ran > %q", marker),
			Shell:      shellNameSH,
			Background: true,
		})
		require.Error(t, err)
		assert.ErrorIs(t, err, context.Canceled)
		entries, readErr := os.ReadDir(tempDir)
		require.NoError(t, readErr)
		assert.Empty(t, entries)
		_, statErr := os.Stat(marker)
		require.Error(t, statErr)
		assert.True(t, errors.Is(statErr, os.ErrNotExist))
	})

	t.Run("launch failures before log creation leave no log", func(t *testing.T) {
		t.Run("missing shell", func(t *testing.T) {
			tempDir := t.TempDir()
			markerBase := t.TempDir()
			marker := filepath.Join(markerBase, "must-not-run")
			t.Setenv("TMPDIR", tempDir)

			effective := hostTestEffective(t, nil)
			_, err := hostTestRun(t, effective, Request{
				Command:    fmt.Sprintf("printf ran > %q", marker),
				Shell:      "host-test-missing-shell",
				Background: true,
			})
			require.Error(t, err)
			assert.Contains(t, err.Error(), "shell.shell")
			entries, readErr := os.ReadDir(tempDir)
			require.NoError(t, readErr)
			assert.Empty(t, entries)
			_, statErr := os.Stat(marker)
			require.Error(t, statErr)
			assert.True(t, errors.Is(statErr, os.ErrNotExist))
		})

		t.Run("missing directory", func(t *testing.T) {
			tempDir := t.TempDir()
			workBase := t.TempDir()
			marker := filepath.Join(workBase, "must-not-run")
			missingDir := filepath.Join(workBase, "missing")
			t.Setenv("TMPDIR", tempDir)

			effective := hostTestEffective(t, nil)
			_, err := hostTestRun(t, effective, Request{
				Command:    fmt.Sprintf("printf ran > %q", marker),
				Shell:      shellNameSH,
				WorkingDir: missingDir,
				Background: true,
			})
			require.Error(t, err)
			assert.Contains(t, err.Error(), missingDir)
			entries, readErr := os.ReadDir(tempDir)
			require.NoError(t, readErr)
			assert.Empty(t, entries)
			_, statErr := os.Stat(marker)
			require.Error(t, statErr)
			assert.True(t, errors.Is(statErr, os.ErrNotExist))
		})

		t.Run("log creation failure", func(t *testing.T) {
			root := t.TempDir()
			badTempDir := filepath.Join(root, "not-a-directory")
			require.NoError(t, os.WriteFile(badTempDir, []byte("x"), 0o644))
			markerBase := t.TempDir()
			marker := filepath.Join(markerBase, "must-not-run")
			t.Setenv("TMPDIR", badTempDir)

			effective := hostTestEffective(t, nil)
			_, err := hostTestRun(t, effective, Request{
				Command:    fmt.Sprintf("printf ran > %q", marker),
				Shell:      shellNameSH,
				Background: true,
			})
			require.Error(t, err)
			assert.Contains(t, err.Error(), "background log file")
			assert.Contains(t, err.Error(), badTempDir)
			_, statErr := os.Stat(marker)
			require.Error(t, statErr)
			assert.True(t, errors.Is(statErr, os.ErrNotExist))
		})
	})

	t.Run("start failure after log creation removes log", func(t *testing.T) {
		tempDir := t.TempDir()
		workDir := t.TempDir()
		markerBase := t.TempDir()
		marker := filepath.Join(markerBase, "must-not-run")
		t.Setenv("TMPDIR", tempDir)

		effective := hostTestEffective(t, func(effective *config.ShellEffective) {
			effective.Host.WorkingDir = workDir
			effective.Host.Env = []config.ShellEnvVar{
				{Name: "TG_HOST_TEST_BAD", Value: "bad\x00value"},
			}
		})
		_, err := hostTestRun(t, effective, Request{
			Command:    fmt.Sprintf("printf ran > %q", marker),
			Shell:      shellNameSH,
			Background: true,
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "could not start background host command")
		assert.Contains(t, err.Error(), shellNameSH)
		assert.Contains(t, err.Error(), workDir)
		assert.Contains(t, err.Error(), "NUL")

		entries, readErr := os.ReadDir(tempDir)
		require.NoError(t, readErr)
		assert.Empty(t, entries)
		_, statErr := os.Stat(marker)
		require.Error(t, statErr)
		assert.True(t, errors.Is(statErr, os.ErrNotExist))
	})
}

func TestHostWorkingDirectoryErrorNamesEnvironmentPath(t *testing.T) {
	file := filepath.Join(t.TempDir(), "not-a-directory")
	require.NoError(t, os.WriteFile(file, []byte("x"), 0o600))
	effective := hostTestEffective(t, func(effective *config.ShellEffective) {
		effective.Name = "warm"
		effective.Host.WorkingDir = file
	})
	_, err := hostTestRun(t, effective, Request{
		Command: "true",
		Shell:   effective.Shell,
		Timeout: effective.Timeout,
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not a directory")
	assert.Contains(t, err.Error(), "shell.environments.warm.host.workingDir")
}
