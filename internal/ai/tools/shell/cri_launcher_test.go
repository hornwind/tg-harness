package shell

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCRILauncherTokenAndLogPath(t *testing.T) {
	t.Run("nil reader is rejected with actionable error", func(t *testing.T) {
		token, err := newLauncherToken(nil)
		require.Error(t, err)
		assert.Empty(t, token)
		assert.Contains(t, err.Error(), "128-bit random token")
		assert.Contains(t, err.Error(), "random source is not available")
		assert.Contains(t, err.Error(), "no command was started and the call was not replayed")
		assert.Contains(t, err.Error(), "retry")
	})

	t.Run("short read fails without partial token", func(t *testing.T) {
		token, err := newLauncherToken(bytes.NewReader([]byte{1, 2, 3}))
		require.Error(t, err)
		assert.Empty(t, token)
		assert.ErrorIs(t, err, io.ErrUnexpectedEOF)
		assert.Contains(t, err.Error(), "128-bit random token")
		assert.Contains(t, err.Error(), "no command was started and the call was not replayed")
	})

	t.Run("exact 16 bytes become 32 lowercase hex characters", func(t *testing.T) {
		token, err := newLauncherToken(bytes.NewReader([]byte{
			0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
			0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
		}))
		require.NoError(t, err)
		assert.Equal(t, "000102030405060708090a0b0c0d0e0f", token)
		assert.Len(t, token, 2*launcherTokenBytes)
		assert.Equal(t, "/tmp/tg-harness-shell-000102030405060708090a0b0c0d0e0f.log", launcherLogPathForToken(token))
	})

	t.Run("extra reader bytes are not consumed into token", func(t *testing.T) {
		reader := bytes.NewReader([]byte{
			0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
			0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
			0xaa, 0xbb,
		})
		token, err := newLauncherToken(reader)
		require.NoError(t, err)
		assert.Equal(t, strings.Repeat("ff", launcherTokenBytes), token)
		remaining, err := io.ReadAll(reader)
		require.NoError(t, err)
		assert.Equal(t, []byte{0xaa, 0xbb}, remaining)
	})
}

func TestCRILauncherArgvPositionalSeparation(t *testing.T) {
	shellName := "/usr/bin/sh"
	directory := "-c; rm -rf / $(id)"
	command := "echo 'quoted \"value\"'\nprintf '%s\\n' \"$HOME\" $(echo imported)"
	marker := "0123456789abcdef0123456789abcdef"
	logPath := "/tmp/tg-harness-shell-0123456789abcdef0123456789abcdef.log"

	foreground := newForegroundLauncherArgv(shellName, directory, command, marker)
	assert.Equal(t, []string{
		shellName,
		"-c",
		foregroundLauncherScript,
		launcherProcessName,
		directory,
		shellName,
		command,
		marker,
	}, foreground)
	assert.NotContains(t, foregroundLauncherScript, command)
	assert.NotContains(t, foregroundLauncherScript, directory)
	assert.NotContains(t, foregroundLauncherScript, marker)
	assert.Contains(t, foregroundLauncherScript, `exec "$2" -c -- "$3" </dev/null`)
	assert.Contains(t, foregroundLauncherScript, `launch_dir=$1`)
	assert.Contains(t, foregroundLauncherScript, `*) launch_dir="./$launch_dir" ;;`)
	assert.Contains(t, foregroundLauncherScript, `CDPATH= cd -- "$launch_dir"`)

	background := newBackgroundLauncherArgv(shellName, directory, command, logPath, marker)
	assert.Equal(t, []string{
		shellName,
		"-c",
		backgroundLauncherScript,
		launcherProcessName,
		directory,
		shellName,
		command,
		logPath,
		marker,
	}, background)
	assert.NotContains(t, backgroundLauncherScript, command)
	assert.NotContains(t, backgroundLauncherScript, directory)
	assert.NotContains(t, backgroundLauncherScript, logPath)
	assert.NotContains(t, backgroundLauncherScript, marker)
	assert.Contains(t, backgroundLauncherScript, "set -C")
	assert.Contains(t, backgroundLauncherScript, `[ -L "$4" ] || [ -e "$4" ]`)
	assert.Contains(t, backgroundLauncherScript, `exec 3>> "$4"`)
	assert.Contains(t, backgroundLauncherScript, `"$2" -c -- "$3" </dev/null >&3 2>&3 3>&- &`)
	assert.Contains(t, backgroundLauncherScript, `exec 3>&-`)
	assert.Contains(t, backgroundLauncherScript, `"$5"`)
	assert.Equal(t, directory, foreground[4])
	assert.Equal(t, logPath, background[7])
	assert.Equal(t, marker, background[8])
}

func TestCRILauncherMarkerScanner(t *testing.T) {
	const marker = "abc123"
	dirLine := fmt.Sprintf("%s%s", launcherDirErrorPrefix, marker)
	logLine := fmt.Sprintf("%s%s", launcherLogErrorPrefix, marker)

	t.Run("no marker returns none", func(t *testing.T) {
		scanner := newLauncherMarkerScanner(marker)
		scanner.Observe([]byte("ordinary output\n"))
		assert.Equal(t, launcherMarkerNone, scanner.Stage())
		scanner.Finish()
		assert.Equal(t, launcherMarkerNone, scanner.Stage())
	})

	t.Run("dir line detected across one-byte writes", func(t *testing.T) {
		scanner := newLauncherMarkerScanner(marker)
		line := fmt.Sprintf("%s\n", dirLine)
		for i := range len(line) {
			scanner.Observe([]byte(line[i : i+1]))
		}
		assert.Equal(t, launcherMarkerDirError, scanner.Stage())
		scanner.Finish()
		assert.Equal(t, launcherMarkerDirError, scanner.Stage())
	})

	t.Run("log line with CRLF detected", func(t *testing.T) {
		scanner := newLauncherMarkerScanner(marker)
		scanner.Observe([]byte(fmt.Sprintf("%s\r\n", logLine)))
		assert.Equal(t, launcherMarkerLogError, scanner.Stage())
	})

	t.Run("line without newline is only recognized on Finish", func(t *testing.T) {
		scanner := newLauncherMarkerScanner(marker)
		scanner.Observe([]byte(dirLine))
		assert.Equal(t, launcherMarkerNone, scanner.Stage())
		scanner.Finish()
		assert.Equal(t, launcherMarkerDirError, scanner.Stage())
	})

	t.Run("embedded longer line is not a marker", func(t *testing.T) {
		scanner := newLauncherMarkerScanner(marker)
		scanner.Observe([]byte(fmt.Sprintf("prefix %s suffix\n", dirLine)))
		scanner.Observe([]byte(fmt.Sprintf("%s extra\n", logLine)))
		scanner.Finish()
		assert.Equal(t, launcherMarkerNone, scanner.Stage())
	})

	t.Run("wrong marker is ignored", func(t *testing.T) {
		scanner := newLauncherMarkerScanner("different")
		scanner.Observe([]byte(fmt.Sprintf("%s\n", dirLine)))
		scanner.Observe([]byte(fmt.Sprintf("%s\n", logLine)))
		scanner.Finish()
		assert.Equal(t, launcherMarkerNone, scanner.Stage())
	})

	t.Run("dir stage wins over log stage", func(t *testing.T) {
		scanner := newLauncherMarkerScanner(marker)
		scanner.Observe([]byte(fmt.Sprintf("%s\n", logLine)))
		scanner.Observe([]byte(fmt.Sprintf("%s\n", dirLine)))
		assert.Equal(t, launcherMarkerDirError, scanner.Stage())
	})

	t.Run("oversized line is bounded and next marker still detected", func(t *testing.T) {
		scanner := newLauncherMarkerScanner(marker)
		huge := strings.Repeat("x", launcherMarkerMaxLineBytes+64)
		scanner.Observe([]byte(huge))
		scanner.Observe([]byte(fmt.Sprintf("suffix %s\n", dirLine)))
		assert.Equal(t, launcherMarkerNone, scanner.Stage())
		scanner.Observe([]byte(fmt.Sprintf("%s\n", dirLine)))
		assert.Equal(t, launcherMarkerDirError, scanner.Stage())
	})

	t.Run("observations after Finish are ignored", func(t *testing.T) {
		scanner := newLauncherMarkerScanner(marker)
		scanner.Finish()
		scanner.Observe([]byte(fmt.Sprintf("%s\n", dirLine)))
		assert.Equal(t, launcherMarkerNone, scanner.Stage())
	})

	t.Run("nil scanner methods are safe", func(t *testing.T) {
		var scanner *launcherMarkerScanner
		scanner.Observe([]byte("anything\n"))
		scanner.Finish()
		assert.Equal(t, launcherMarkerNone, scanner.Stage())
	})

	t.Run("scan writer forwards bytes and scans", func(t *testing.T) {
		scanner := newLauncherMarkerScanner(marker)
		var dst bytes.Buffer
		writer := &launcherScanWriter{dst: &dst, scanner: scanner}
		line := fmt.Sprintf("%s\n", dirLine)
		written, err := writer.Write([]byte(line[:4]))
		require.NoError(t, err)
		assert.Equal(t, 4, written)
		written, err = writer.Write([]byte(line[4:]))
		require.NoError(t, err)
		assert.Equal(t, len(line)-4, written)
		assert.Equal(t, line, dst.String())
		assert.Equal(t, launcherMarkerDirError, scanner.Stage())

		nilWriter := &launcherScanWriter{}
		written, err = nilWriter.Write([]byte("abc"))
		require.NoError(t, err)
		assert.Equal(t, 3, written)
	})
}

func TestCRILauncherBackgroundControlOutput(t *testing.T) {
	const marker = "abc123"

	t.Run("valid PID forms are parsed", func(t *testing.T) {
		for _, tc := range []struct {
			input string
			pid   int
		}{
			{input: "1\n", pid: 1},
			{input: "42\n", pid: 42},
			{input: "42", pid: 42},
			{input: "42\r\n", pid: 42},
		} {
			control := newCRIBackgroundControlOutput(marker)
			n, err := control.stdoutWriter().Write([]byte(tc.input))
			require.NoError(t, err)
			assert.Equal(t, len(tc.input), n)
			control.finish()
			pid, ok := control.pid()
			assert.True(t, ok, "input %q", tc.input)
			assert.Equal(t, tc.pid, pid)
			assert.Equal(t, launcherMarkerNone, control.stage())
		}
	})

	t.Run("invalid PID forms are rejected", func(t *testing.T) {
		for _, input := range []string{
			"",
			"\n",
			"abc\n",
			"0\n",
			"-1\n",
			" 42\n",
			"42 \n",
			"12\n34\n",
			"999999999999999999999999999999\n",
			fmt.Sprintf("%s0\n", strings.Repeat("1", launcherBackgroundBufferSize)),
		} {
			control := newCRIBackgroundControlOutput(marker)
			_, err := control.stdoutWriter().Write([]byte(input))
			require.NoError(t, err)
			control.finish()
			_, ok := control.pid()
			assert.False(t, ok, "input %q", input)
		}
	})

	t.Run("stdout chunks accumulate and overflow invalidates PID", func(t *testing.T) {
		control := newCRIBackgroundControlOutput(marker)
		_, _ = control.stdoutWriter().Write([]byte("1"))
		_, _ = control.stdoutWriter().Write([]byte("23"))
		_, _ = control.stdoutWriter().Write([]byte("\n"))
		pid, ok := control.pid()
		assert.True(t, ok)
		assert.Equal(t, 123, pid)

		overflow := newCRIBackgroundControlOutput(marker)
		_, _ = overflow.stdoutWriter().Write([]byte("123\n"))
		_, _ = overflow.stdoutWriter().Write([]byte(strings.Repeat("x", launcherBackgroundBufferSize+1)))
		_, ok = overflow.pid()
		assert.False(t, ok)
	})

	t.Run("stderr marker is scanned while stdout marker text is not", func(t *testing.T) {
		control := newCRIBackgroundControlOutput(marker)
		_, _ = fmt.Fprintf(control.stdoutWriter(), "%s%s\n", launcherDirErrorPrefix, marker)
		_, _ = control.stderrWriter().Write([]byte("noise\n"))
		control.finish()
		assert.Equal(t, launcherMarkerNone, control.stage())

		dirControl := newCRIBackgroundControlOutput(marker)
		dirLine := fmt.Sprintf("%s%s\n", launcherDirErrorPrefix, marker)
		_, _ = dirControl.stderrWriter().Write([]byte(dirLine[:5]))
		_, _ = dirControl.stderrWriter().Write([]byte(dirLine[5:]))
		dirControl.finish()
		assert.Equal(t, launcherMarkerDirError, dirControl.stage())

		logControl := newCRIBackgroundControlOutput(marker)
		_, _ = fmt.Fprintf(logControl.stderrWriter(), "%s%s\n", launcherLogErrorPrefix, marker)
		logControl.finish()
		assert.Equal(t, launcherMarkerLogError, logControl.stage())
	})

	t.Run("marker stage still detected when stdout overflows", func(t *testing.T) {
		control := newCRIBackgroundControlOutput(marker)
		_, _ = control.stdoutWriter().Write([]byte(strings.Repeat("z", launcherBackgroundBufferSize+1)))
		_, _ = fmt.Fprintf(control.stderrWriter(), "%s%s\n", launcherLogErrorPrefix, marker)
		control.finish()
		assert.Equal(t, launcherMarkerLogError, control.stage())
		_, ok := control.pid()
		assert.False(t, ok)
	})

	t.Run("nil control methods are safe", func(t *testing.T) {
		var control *criBackgroundControlOutput
		n, err := control.stdoutWriter().Write([]byte("123\n"))
		require.NoError(t, err)
		assert.Equal(t, 4, n)
		control.finish()
		assert.Equal(t, launcherMarkerNone, control.stage())
		_, ok := control.pid()
		assert.False(t, ok)
	})
}

func TestCRILauncherMarkerErrors(t *testing.T) {
	dirErr := newLauncherMarkerError(launcherMarkerDirError, false, "/missing dir", "", "cri")
	assert.Contains(t, dirErr.Error(), "directory stage")
	assert.Contains(t, dirErr.Error(), "/missing dir")
	assert.Contains(t, dirErr.Error(), "foreground command was not started")
	assert.Contains(t, dirErr.Error(), "not replayed")
	assert.NotContains(t, dirErr.Error(), "background command")
	assert.Contains(t, dirErr.Error(), "shell.environments.cri.cri.workingDir")
	warmDirErr := newLauncherMarkerError(launcherMarkerDirError, false, "/missing warm", "", "warm")
	assert.Contains(t, warmDirErr.Error(), "shell.environments.warm.cri.workingDir")
	assert.Contains(t, warmDirErr.Error(), "/missing warm")

	bgDirErr := newLauncherMarkerError(launcherMarkerDirError, true, "/missing bg", "", "cri")
	assert.Contains(t, bgDirErr.Error(), "directory stage")
	assert.Contains(t, bgDirErr.Error(), "/missing bg")
	assert.Contains(t, bgDirErr.Error(), "background command was not started")
	assert.Contains(t, bgDirErr.Error(), "not replayed")

	logErr := newLauncherMarkerError(launcherMarkerLogError, true, "", "/tmp/tg-harness-shell-test.log", "cri")
	assert.Contains(t, logErr.Error(), "log stage")
	assert.Contains(t, logErr.Error(), "/tmp/tg-harness-shell-test.log")
	assert.Contains(t, logErr.Error(), "background launch failed")
	assert.Contains(t, logErr.Error(), "was not started and was not replayed")
	assert.Contains(t, logErr.Error(), "writable /tmp")
	assert.Contains(t, logErr.Error(), "read-only root filesystem")

	fgLogErr := newLauncherMarkerError(launcherMarkerLogError, false, "", "", "cri")
	assert.Contains(t, fgLogErr.Error(), "log stage")
	assert.Contains(t, fgLogErr.Error(), "foreground command")
	assert.Contains(t, fgLogErr.Error(), "not started and was not replayed")

	unknownErr := newLauncherMarkerError(launcherMarkerNone, false, "", "", "cri")
	assert.Contains(t, unknownErr.Error(), "did not report a recognizable error")
	assert.Contains(t, unknownErr.Error(), "command was not replayed")
	assert.Contains(t, unknownErr.Error(), "inspect the shared workload")
}

type launcherTestRunOptions struct {
	dir      string
	stdin    io.Reader
	extraEnv []string
	umask    string
}

func launcherTestRunArgv(t *testing.T, argv []string, opts launcherTestRunOptions) (string, string, int) {
	t.Helper()
	require.NotEmpty(t, argv)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	var cmd *exec.Cmd
	if opts.umask != "" {
		wrapperArgs := []string{
			"-c",
			fmt.Sprintf("umask %s; exec \"$@\"", opts.umask),
			"launcher-umask-wrapper",
		}
		wrapperArgs = append(wrapperArgs, argv...)
		cmd = exec.CommandContext(ctx, "/bin/sh", wrapperArgs...)
	} else {
		cmd = exec.CommandContext(ctx, argv[0], argv[1:]...)
	}
	if opts.dir != "" {
		cmd.Dir = opts.dir
	}
	if opts.stdin != nil {
		cmd.Stdin = opts.stdin
	}
	if len(opts.extraEnv) > 0 {
		cmd.Env = append(os.Environ(), opts.extraEnv...)
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	if ctx.Err() != nil {
		t.Fatalf("launcher timed out: %v; stdout=%q stderr=%q", ctx.Err(), stdout.String(), stderr.String())
	}
	if err == nil {
		return stdout.String(), stderr.String(), 0
	}
	exitErr, matched := errors.AsType[*exec.ExitError](err)
	if !matched {
		t.Fatalf("launcher failed to run: %v; stdout=%q stderr=%q", err, stdout.String(), stderr.String())
	}
	return stdout.String(), stderr.String(), exitErr.ExitCode()
}

func launcherTestWaitFileContains(t *testing.T, path, substr string) string {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	var last string
	for time.Now().Before(deadline) {
		data, err := os.ReadFile(path)
		if err == nil {
			last = string(data)
			if strings.Contains(last, substr) {
				return last
			}
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("log %q did not contain %q; last content %q", path, substr, last)
	return ""
}

func launcherTestParseSinglePID(t *testing.T, stdout string) int {
	t.Helper()
	require.True(t, strings.HasSuffix(stdout, "\n"), "stdout=%q", stdout)
	trimmed := strings.TrimSuffix(stdout, "\n")
	assert.NotContains(t, trimmed, "\n")
	pid, err := strconv.Atoi(trimmed)
	require.NoError(t, err, "stdout=%q", stdout)
	assert.Positive(t, pid)
	assert.Equal(t, fmt.Sprintf("%d\n", pid), stdout)
	return pid
}

func launcherTestShells(t *testing.T) []string {
	t.Helper()
	candidates := []string{"/usr/bin/sh", "/usr/bin/dash", "/usr/bin/bash", "/usr/bin/zsh"}
	available := make([]string, 0, len(candidates))
	for _, candidate := range candidates {
		info, err := os.Stat(candidate)
		if err != nil || info.IsDir() {
			t.Logf("skipping unavailable shell %s: %v", candidate, err)
			continue
		}
		available = append(available, candidate)
	}
	if len(available) == 0 {
		t.Skip("no POSIX shells available for launcher real-shell tests")
	}
	return available
}

func launcherTestShellQuote(value string) string {
	return fmt.Sprintf("'%s'", strings.ReplaceAll(value, "'", "'\\''"))
}

func TestLauncherForegroundShells(t *testing.T) {
	for _, shellPath := range launcherTestShells(t) {
		t.Run(filepath.Base(shellPath), func(t *testing.T) {
			const marker = "0123456789abcdef0123456789abcdef"

			t.Run("metacharacters quotes newlines and dash directory", func(t *testing.T) {
				base := t.TempDir()
				dirName := "-dashdir with spaces"
				require.NoError(t, os.Mkdir(filepath.Join(base, dirName), 0o755))
				command := `printf '%s\n' "hello world" "single'quote" 'double"quote'
printf 'cwd=%s\n' "${PWD##*/}"
printf '%s\n' 'line-2 ; & | ( ) $HOME $(echo no)'`
				argv := newForegroundLauncherArgv(shellPath, dirName, command, marker)
				stdout, stderr, code := launcherTestRunArgv(t, argv, launcherTestRunOptions{dir: base})
				assert.Equal(t, 0, code, "stderr=%q", stderr)
				assert.Empty(t, stderr)
				assert.Equal(t, `hello world
single'quote
double"quote
cwd=-dashdir with spaces
line-2 ; & | ( ) $HOME $(echo no)
`, stdout)
			})

			t.Run("empty directory uses inherited working directory", func(t *testing.T) {
				base := t.TempDir()
				command := `printf 'dir=%s\n' "${PWD##*/}"`
				argv := newForegroundLauncherArgv(shellPath, "", command, marker)
				stdout, stderr, code := launcherTestRunArgv(t, argv, launcherTestRunOptions{dir: base})
				assert.Equal(t, 0, code, "stderr=%q", stderr)
				assert.Empty(t, stderr)
				assert.Equal(t, fmt.Sprintf("dir=%s\n", filepath.Base(base)), stdout)
			})

			t.Run("stdin is redirected from dev null", func(t *testing.T) {
				command := `if read -r line; then printf 'unexpected:%s\n' "$line"; else printf 'empty-stdin\n'; fi`
				argv := newForegroundLauncherArgv(shellPath, "", command, marker)
				stdout, stderr, code := launcherTestRunArgv(t, argv, launcherTestRunOptions{
					stdin: strings.NewReader("piped-input\n"),
				})
				assert.Equal(t, 0, code, "stderr=%q", stderr)
				assert.Empty(t, stderr)
				assert.Equal(t, "empty-stdin\n", stdout)
			})

			t.Run("natural exit statuses and output streams preserved", func(t *testing.T) {
				cases := []struct {
					name       string
					command    string
					wantCode   int
					wantStdout string
					wantStderr string
				}{
					{
						name:       "zero",
						command:    "exit 0",
						wantCode:   0,
						wantStdout: "",
						wantStderr: "",
					},
					{
						name:       "nonzero with output",
						command:    "printf 'out\\n'; printf 'err\\n' >&2; exit 7",
						wantCode:   7,
						wantStdout: "out\n",
						wantStderr: "err\n",
					},
					{
						name:       "natural 125 without marker",
						command:    "exit 125",
						wantCode:   125,
						wantStdout: "",
						wantStderr: "",
					},
					{
						name:       "unknown command 127",
						command:    "definitely-not-a-command-launcher-test",
						wantCode:   127,
						wantStdout: "",
						wantStderr: "",
					},
				}
				for _, tc := range cases {
					t.Run(tc.name, func(t *testing.T) {
						argv := newForegroundLauncherArgv(shellPath, "", tc.command, marker)
						stdout, stderr, code := launcherTestRunArgv(t, argv, launcherTestRunOptions{})
						assert.Equal(t, tc.wantCode, code)
						assert.Equal(t, tc.wantStdout, stdout)
						if tc.name == "unknown command 127" {
							assert.NotEmpty(t, stderr)
							assert.NotContains(t, stderr, launcherDirErrorPrefix)
							assert.NotContains(t, stderr, launcherLogErrorPrefix)
						} else {
							assert.Equal(t, tc.wantStderr, stderr)
						}
					})
				}
			})

			t.Run("missing directory prints exact marker and exits 125 without running command", func(t *testing.T) {
				base := t.TempDir()
				missing := filepath.Join(base, "missing-dir")
				argv := newForegroundLauncherArgv(shellPath, missing, "printf 'must-not-run\\n'", marker)
				stdout, stderr, code := launcherTestRunArgv(t, argv, launcherTestRunOptions{})
				assert.Equal(t, 125, code)
				assert.Empty(t, stdout)
				assert.Equal(t, fmt.Sprintf("%s%s\n", launcherDirErrorPrefix, marker), stderr)
			})

			t.Run("regular file as directory prints marker and exits 125", func(t *testing.T) {
				base := t.TempDir()
				filePath := filepath.Join(base, "not-a-directory")
				require.NoError(t, os.WriteFile(filePath, []byte("data"), 0o600))
				argv := newForegroundLauncherArgv(shellPath, filePath, "printf 'must-not-run\\n'", marker)
				stdout, stderr, code := launcherTestRunArgv(t, argv, launcherTestRunOptions{})
				assert.Equal(t, 125, code)
				assert.Empty(t, stdout)
				assert.Equal(t, fmt.Sprintf("%s%s\n", launcherDirErrorPrefix, marker), stderr)
			})

			t.Run("literal dash directory ignores OLDPWD", func(t *testing.T) {
				oldpwd := t.TempDir()
				base := t.TempDir()
				require.NoError(t, os.Mkdir(filepath.Join(base, "-"), 0o755))
				command := `printf 'cwd=%s\n' "${PWD##*/}"`
				argv := newForegroundLauncherArgv(shellPath, "-", command, marker)
				stdout, stderr, code := launcherTestRunArgv(t, argv, launcherTestRunOptions{
					dir:      base,
					extraEnv: []string{fmt.Sprintf("OLDPWD=%s", oldpwd)},
				})
				assert.Equal(t, 0, code, "stderr=%q", stderr)
				assert.Empty(t, stderr)
				assert.Equal(t, "cwd=-\n", stdout)

				missingBase := t.TempDir()
				absentArgv := newForegroundLauncherArgv(shellPath, "-", "printf 'must-not-run\\n'", marker)
				stdout, stderr, code = launcherTestRunArgv(t, absentArgv, launcherTestRunOptions{
					dir:      missingBase,
					extraEnv: []string{fmt.Sprintf("OLDPWD=%s", oldpwd)},
				})
				assert.Equal(t, 125, code)
				assert.Empty(t, stdout)
				assert.Equal(t, fmt.Sprintf("%s%s\n", launcherDirErrorPrefix, marker), stderr)
			})

			t.Run("dot and dotdot relative directories remain literal", func(t *testing.T) {
				base := t.TempDir()
				sub := filepath.Join(base, "sub")
				require.NoError(t, os.Mkdir(sub, 0o755))
				command := `printf 'cwd=%s\n' "${PWD##*/}"`
				baseName := filepath.Base(base)
				argv := newForegroundLauncherArgv(shellPath, ".", command, marker)
				stdout, stderr, code := launcherTestRunArgv(t, argv, launcherTestRunOptions{dir: base})
				assert.Equal(t, 0, code, "stderr=%q", stderr)
				assert.Empty(t, stderr)
				assert.Equal(t, fmt.Sprintf("cwd=%s\n", baseName), stdout)

				argv = newForegroundLauncherArgv(shellPath, "..", command, marker)
				stdout, stderr, code = launcherTestRunArgv(t, argv, launcherTestRunOptions{dir: sub})
				assert.Equal(t, 0, code, "stderr=%q", stderr)
				assert.Empty(t, stderr)
				assert.Equal(t, fmt.Sprintf("cwd=%s\n", baseName), stdout)
			})

			t.Run("commands beginning with dash and plus run as command text", func(t *testing.T) {
				for _, prefix := range []string{"-", "+"} {
					t.Run(prefix, func(t *testing.T) {
						command := fmt.Sprintf("%s\nprintf 'prefix-%s-ran\\n'", prefix, prefix)
						argv := newForegroundLauncherArgv(shellPath, "", command, marker)
						stdout, stderr, code := launcherTestRunArgv(t, argv, launcherTestRunOptions{})
						assert.Equal(t, 0, code, "stderr=%q", stderr)
						assert.Equal(t, fmt.Sprintf("prefix-%s-ran\n", prefix), stdout)
						lowerStderr := strings.ToLower(stderr)
						assert.NotContains(t, lowerStderr, "invalid option")
						assert.NotContains(t, lowerStderr, "illegal option")
						assert.NotContains(t, lowerStderr, "bad option")
						assert.NotContains(t, lowerStderr, "usage:")

						missingArgv := newForegroundLauncherArgv(
							shellPath,
							"",
							fmt.Sprintf("%s-definitely-not-a-command", prefix),
							marker,
						)
						stdout, stderr, code = launcherTestRunArgv(t, missingArgv, launcherTestRunOptions{})
						assert.Equal(t, 127, code, "stderr=%q", stderr)
						assert.Empty(t, stdout)
						lowerStderr = strings.ToLower(stderr)
						assert.NotEmpty(t, stderr)
						assert.NotContains(t, lowerStderr, "invalid option")
						assert.NotContains(t, lowerStderr, "illegal option")
						assert.NotContains(t, lowerStderr, "bad option")
						assert.NotContains(t, lowerStderr, "usage:")
					})
				}
			})
		})
	}
}

func TestLauncherBackgroundShells(t *testing.T) {
	for _, shellPath := range launcherTestShells(t) {
		t.Run(filepath.Base(shellPath), func(t *testing.T) {
			const marker = "fedcba9876543210fedcba9876543210"

			t.Run("prompt pid return combined log and detached stdin", func(t *testing.T) {
				logPath := filepath.Join(t.TempDir(), "background.log")
				command := `printf 'bg-out\n'
printf 'bg-err\n' >&2
if read -r line; then printf 'stdin-unexpected:%s\n' "$line"; else printf 'stdin-empty\n'; fi
exec sleep 3`
				argv := newBackgroundLauncherArgv(shellPath, "", command, logPath, marker)
				started := time.Now()
				stdout, stderr, code := launcherTestRunArgv(t, argv, launcherTestRunOptions{
					stdin: strings.NewReader("injected-input\n"),
				})
				elapsed := time.Since(started)
				assert.Equal(t, 0, code, "stderr=%q", stderr)
				assert.Empty(t, stderr)
				assert.Less(t, elapsed, 2*time.Second)
				pid, err := strconv.Atoi(strings.TrimSuffix(stdout, "\n"))
				require.NoError(t, err, "stdout=%q", stdout)
				assert.Positive(t, pid)
				assert.Equal(t, fmt.Sprintf("%d\n", pid), stdout)
				defer func() {
					_ = syscall.Kill(pid, syscall.SIGKILL)
				}()
				content := launcherTestWaitFileContains(t, logPath, "stdin-empty")
				assert.Equal(t, "bg-out\nbg-err\nstdin-empty\n", content)
			})

			t.Run("quick child exit still returns started PID and log", func(t *testing.T) {
				logPath := filepath.Join(t.TempDir(), "quick.log")
				argv := newBackgroundLauncherArgv(shellPath, "", "printf 'quick-done\\n'", logPath, marker)
				stdout, stderr, code := launcherTestRunArgv(t, argv, launcherTestRunOptions{})
				assert.Equal(t, 0, code, "stderr=%q", stderr)
				assert.Empty(t, stderr)
				pid, err := strconv.Atoi(strings.TrimSuffix(stdout, "\n"))
				require.NoError(t, err, "stdout=%q", stdout)
				assert.Positive(t, pid)
				assert.Equal(t, fmt.Sprintf("%d\n", pid), stdout)
				content := launcherTestWaitFileContains(t, logPath, "quick-done")
				assert.Equal(t, "quick-done\n", content)
			})

			t.Run("literal dash background directory ignores OLDPWD and prints single PID line", func(t *testing.T) {
				oldpwd := t.TempDir()
				base := t.TempDir()
				require.NoError(t, os.Mkdir(filepath.Join(base, "-"), 0o755))
				logPath := filepath.Join(t.TempDir(), "dash.log")
				command := `printf 'cwd=%s\n' "${PWD##*/}"`
				argv := newBackgroundLauncherArgv(shellPath, "-", command, logPath, marker)
				stdout, stderr, code := launcherTestRunArgv(t, argv, launcherTestRunOptions{
					dir:      base,
					extraEnv: []string{fmt.Sprintf("OLDPWD=%s", oldpwd)},
				})
				assert.Equal(t, 0, code, "stderr=%q", stderr)
				assert.Empty(t, stderr)
				_ = launcherTestParseSinglePID(t, stdout)
				content := launcherTestWaitFileContains(t, logPath, "cwd=-")
				assert.Equal(t, "cwd=-\n", content)

				missingBase := t.TempDir()
				missingLog := filepath.Join(t.TempDir(), "missing-dash.log")
				absentArgv := newBackgroundLauncherArgv(shellPath, "-", "printf 'must-not-run\\n'", missingLog, marker)
				stdout, stderr, code = launcherTestRunArgv(t, absentArgv, launcherTestRunOptions{
					dir:      missingBase,
					extraEnv: []string{fmt.Sprintf("OLDPWD=%s", oldpwd)},
				})
				assert.Equal(t, 125, code)
				assert.Empty(t, stdout)
				assert.Equal(t, fmt.Sprintf("%s%s\n", launcherDirErrorPrefix, marker), stderr)
				_, statErr := os.Stat(missingLog)
				assert.ErrorIs(t, statErr, os.ErrNotExist)
			})

			t.Run("background commands beginning with dash and plus run as command text", func(t *testing.T) {
				for _, prefix := range []string{"-", "+"} {
					t.Run(prefix, func(t *testing.T) {
						logPath := filepath.Join(t.TempDir(), "prefix.log")
						command := fmt.Sprintf("%s\nprintf 'bg-prefix-%s-ran\\n'", prefix, prefix)
						argv := newBackgroundLauncherArgv(shellPath, "", command, logPath, marker)
						stdout, stderr, code := launcherTestRunArgv(t, argv, launcherTestRunOptions{})
						assert.Equal(t, 0, code, "stderr=%q", stderr)
						assert.Empty(t, stderr)
						_ = launcherTestParseSinglePID(t, stdout)
						content := launcherTestWaitFileContains(
							t,
							logPath,
							fmt.Sprintf("bg-prefix-%s-ran", prefix),
						)
						assert.Contains(t, content, fmt.Sprintf("bg-prefix-%s-ran\n", prefix))
					})
				}
			})

			t.Run("append open failure after creation prints log marker", func(t *testing.T) {
				if os.Geteuid() == 0 {
					t.Skip("append open failure via file permissions requires a non-root user")
				}
				base := t.TempDir()
				logPath := filepath.Join(t.TempDir(), "append-fail.log")
				sentinel := filepath.Join(base, "sentinel")
				command := fmt.Sprintf("printf 'ran' > %s", launcherTestShellQuote(sentinel))
				argv := newBackgroundLauncherArgv(shellPath, "", command, logPath, marker)
				stdout, stderr, code := launcherTestRunArgv(t, argv, launcherTestRunOptions{umask: "0222"})
				assert.Equal(t, 125, code)
				assert.Empty(t, stdout)
				assert.Equal(t, fmt.Sprintf("%s%s\n", launcherLogErrorPrefix, marker), stderr)
				info, statErr := os.Stat(logPath)
				require.NoError(t, statErr)
				assert.Zero(t, info.Size())
				_, sentinelErr := os.Stat(sentinel)
				assert.ErrorIs(t, sentinelErr, os.ErrNotExist)
			})

			t.Run("missing directory prints dir marker and does not create log", func(t *testing.T) {
				base := t.TempDir()
				logPath := filepath.Join(t.TempDir(), "background.log")
				sentinel := filepath.Join(base, "sentinel")
				command := fmt.Sprintf("printf 'ran' > %s", launcherTestShellQuote(sentinel))
				argv := newBackgroundLauncherArgv(shellPath, filepath.Join(base, "missing"), command, logPath, marker)
				stdout, stderr, code := launcherTestRunArgv(t, argv, launcherTestRunOptions{})
				assert.Equal(t, 125, code)
				assert.Empty(t, stdout)
				assert.Equal(t, fmt.Sprintf("%s%s\n", launcherDirErrorPrefix, marker), stderr)
				_, statErr := os.Stat(logPath)
				assert.ErrorIs(t, statErr, os.ErrNotExist)
				_, sentinelErr := os.Stat(sentinel)
				assert.ErrorIs(t, sentinelErr, os.ErrNotExist)
			})

			t.Run("existing file symlink directory and missing parent reject log", func(t *testing.T) {
				cases := []struct {
					name     string
					buildLog func(t *testing.T, base string) (logPath string, verify func(t *testing.T))
				}{
					{
						name: "existing file",
						buildLog: func(t *testing.T, base string) (string, func(*testing.T)) {
							logPath := filepath.Join(base, "existing.log")
							require.NoError(t, os.WriteFile(logPath, []byte("original\n"), 0o600))
							return logPath, func(t *testing.T) {
								content, err := os.ReadFile(logPath)
								require.NoError(t, err)
								assert.Equal(t, "original\n", string(content))
							}
						},
					},
					{
						name: "existing symlink target",
						buildLog: func(t *testing.T, base string) (string, func(*testing.T)) {
							target := filepath.Join(base, "target.log")
							require.NoError(t, os.WriteFile(target, []byte("target-original\n"), 0o600))
							logPath := filepath.Join(base, "link.log")
							require.NoError(t, os.Symlink(target, logPath))
							return logPath, func(t *testing.T) {
								content, err := os.ReadFile(target)
								require.NoError(t, err)
								assert.Equal(t, "target-original\n", string(content))
								info, err := os.Lstat(logPath)
								require.NoError(t, err)
								assert.NotZero(t, info.Mode()&os.ModeSymlink)
							}
						},
					},
					{
						name: "symlink to dev null",
						buildLog: func(t *testing.T, base string) (string, func(*testing.T)) {
							logPath := filepath.Join(base, "devnull-link.log")
							require.NoError(t, os.Symlink("/dev/null", logPath))
							return logPath, func(t *testing.T) {
								info, err := os.Lstat(logPath)
								require.NoError(t, err)
								assert.NotZero(t, info.Mode()&os.ModeSymlink)
								target, err := os.Stat("/dev/null")
								require.NoError(t, err)
								assert.NotZero(t, target.Mode()&os.ModeCharDevice)
							}
						},
					},
					{
						name: "dangling symlink",
						buildLog: func(t *testing.T, base string) (string, func(*testing.T)) {
							target := filepath.Join(base, "missing-target")
							logPath := filepath.Join(base, "dangling-link.log")
							require.NoError(t, os.Symlink(target, logPath))
							return logPath, func(t *testing.T) {
								info, err := os.Lstat(logPath)
								require.NoError(t, err)
								assert.NotZero(t, info.Mode()&os.ModeSymlink)
								_, targetErr := os.Stat(target)
								assert.ErrorIs(t, targetErr, os.ErrNotExist)
							}
						},
					},
					{
						name: "existing directory",
						buildLog: func(t *testing.T, base string) (string, func(*testing.T)) {
							logPath := filepath.Join(base, "directory.log")
							require.NoError(t, os.Mkdir(logPath, 0o755))
							return logPath, func(t *testing.T) {
								info, err := os.Stat(logPath)
								require.NoError(t, err)
								assert.True(t, info.IsDir())
							}
						},
					},
					{
						name: "missing parent directory",
						buildLog: func(t *testing.T, base string) (string, func(*testing.T)) {
							logPath := filepath.Join(base, "missing-parent", "log")
							return logPath, func(t *testing.T) {
								_, err := os.Stat(filepath.Dir(logPath))
								assert.ErrorIs(t, err, os.ErrNotExist)
							}
						},
					},
				}
				for _, tc := range cases {
					t.Run(tc.name, func(t *testing.T) {
						base := t.TempDir()
						logPath, verify := tc.buildLog(t, base)
						sentinel := filepath.Join(base, "sentinel")
						command := fmt.Sprintf("printf 'ran' > %s", launcherTestShellQuote(sentinel))
						argv := newBackgroundLauncherArgv(shellPath, "", command, logPath, marker)
						stdout, stderr, code := launcherTestRunArgv(t, argv, launcherTestRunOptions{})
						assert.Equal(t, 125, code)
						assert.Empty(t, stdout)
						assert.Equal(t, fmt.Sprintf("%s%s\n", launcherLogErrorPrefix, marker), stderr)
						verify(t)
						_, sentinelErr := os.Stat(sentinel)
						assert.ErrorIs(t, sentinelErr, os.ErrNotExist)
					})
				}
			})
		})
	}
}
