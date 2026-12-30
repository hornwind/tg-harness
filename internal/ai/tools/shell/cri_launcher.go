package shell

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"
	"sync"
)

const (
	launcherDirErrorPrefix = "tg-harness-shell:dir-error:"
	launcherLogErrorPrefix = "tg-harness-shell:log-error:"

	launcherProcessName          = "tg-harness-shell"
	launcherTokenBytes           = 16
	launcherMarkerMaxLineBytes   = 4096
	launcherLogPathTemplate      = "/tmp/tg-harness-shell-%s.log"
	launcherBackgroundBufferSize = 4096

	foregroundLauncherScript = `if [ -n "$1" ]; then
	launch_dir=$1
	case "$launch_dir" in
		/*) ;;
		*) launch_dir="./$launch_dir" ;;
	esac
	CDPATH= cd -- "$launch_dir" 2>/dev/null || {
		printf '%s%s\n' 'tg-harness-shell:dir-error:' "$4" >&2
		exit 125
	}
fi
exec "$2" -c -- "$3" </dev/null`

	backgroundLauncherScript = `if [ -n "$1" ]; then
	launch_dir=$1
	case "$launch_dir" in
		/*) ;;
		*) launch_dir="./$launch_dir" ;;
	esac
	CDPATH= cd -- "$launch_dir" 2>/dev/null || {
		printf '%s%s\n' 'tg-harness-shell:dir-error:' "$5" >&2
		exit 125
	}
fi
if ! (
	set -C
	if [ -L "$4" ] || [ -e "$4" ]; then
		exit 1
	fi
	: > "$4"
) 2>/dev/null; then
	printf '%s%s\n' 'tg-harness-shell:log-error:' "$5" >&2
	exit 125
fi
if ! (
	exec 3>> "$4" 2>/dev/null || exit 1
	"$2" -c -- "$3" </dev/null >&3 2>&3 3>&- &
	pid=$!
	exec 3>&-
	printf '%s\n' "$pid"
	exit 0
) 2>/dev/null; then
	printf '%s%s\n' 'tg-harness-shell:log-error:' "$5" >&2
	exit 125
fi
exit 0`
)

func newLauncherToken(reader io.Reader) (string, error) {
	if reader == nil {
		return "", errors.New(
			"CRI launch could not generate a per-call 128-bit random token: the random source is not available; no command was started and the call was not replayed; retry when the system random source is available",
		)
	}
	var raw [launcherTokenBytes]byte
	if _, err := io.ReadFull(reader, raw[:]); err != nil {
		return "", fmt.Errorf(
			"CRI launch could not generate a per-call 128-bit random token: %w; no command was started and the call was not replayed; retry when the system random source is available",
			err,
		)
	}
	return fmt.Sprintf("%x", raw[:]), nil
}

func launcherLogPathForToken(token string) string {
	return fmt.Sprintf(launcherLogPathTemplate, token)
}

func newForegroundLauncherArgv(shellName, directoryArg, command, marker string) []string {
	return []string{
		shellName,
		"-c",
		foregroundLauncherScript,
		launcherProcessName,
		directoryArg,
		shellName,
		command,
		marker,
	}
}

func newBackgroundLauncherArgv(shellName, directoryArg, command, logPath, marker string) []string {
	return []string{
		shellName,
		"-c",
		backgroundLauncherScript,
		launcherProcessName,
		directoryArg,
		shellName,
		command,
		logPath,
		marker,
	}
}

type launcherMarkerStage int

const (
	launcherMarkerNone launcherMarkerStage = iota
	launcherMarkerDirError
	launcherMarkerLogError
)

type launcherMarkerScanner struct {
	mu sync.Mutex

	dirLine []byte
	logLine []byte

	partial  []byte
	overflow bool
	finished bool
	dirSeen  bool
	logSeen  bool
}

func newLauncherMarkerScanner(marker string) *launcherMarkerScanner {
	return &launcherMarkerScanner{
		dirLine: []byte(fmt.Sprintf("%s%s", launcherDirErrorPrefix, marker)),
		logLine: []byte(fmt.Sprintf("%s%s", launcherLogErrorPrefix, marker)),
	}
}

func (s *launcherMarkerScanner) Observe(p []byte) {
	if s == nil || len(p) == 0 {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.finished {
		return
	}

	for len(p) > 0 {
		index := bytes.IndexByte(p, '\n')
		fragment := p
		hasNewline := index >= 0
		if hasNewline {
			fragment = p[:index]
			p = p[index+1:]
		} else {
			p = nil
		}

		s.appendFragmentLocked(fragment)
		if hasNewline {
			if !s.overflow {
				s.matchPartialLocked()
			}
			s.partial = s.partial[:0]
			s.overflow = false
		}
	}
}

func (s *launcherMarkerScanner) appendFragmentLocked(fragment []byte) {
	if s.overflow {
		return
	}
	if len(s.partial)+len(fragment) > launcherMarkerMaxLineBytes {
		s.overflow = true
		s.partial = s.partial[:0]
		return
	}
	s.partial = append(s.partial, fragment...)
}

func (s *launcherMarkerScanner) matchPartialLocked() {
	line := s.partial
	if len(line) > 0 && line[len(line)-1] == '\r' {
		line = line[:len(line)-1]
	}
	if bytes.Equal(line, s.dirLine) {
		s.dirSeen = true
	}
	if bytes.Equal(line, s.logLine) {
		s.logSeen = true
	}
}

func (s *launcherMarkerScanner) Finish() {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.finished {
		return
	}
	if !s.overflow {
		s.matchPartialLocked()
	}
	s.partial = s.partial[:0]
	s.overflow = false
	s.finished = true
}

func (s *launcherMarkerScanner) Stage() launcherMarkerStage {
	if s == nil {
		return launcherMarkerNone
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	switch {
	case s.dirSeen:
		return launcherMarkerDirError
	case s.logSeen:
		return launcherMarkerLogError
	default:
		return launcherMarkerNone
	}
}

type launcherScanWriter struct {
	dst     io.Writer
	scanner *launcherMarkerScanner
}

func (w *launcherScanWriter) Write(p []byte) (int, error) {
	if w.scanner != nil {
		w.scanner.Observe(p)
	}
	if w.dst == nil {
		return len(p), nil
	}
	return w.dst.Write(p)
}

type criBackgroundControlOutput struct {
	mu sync.Mutex

	buffer   []byte
	overflow bool
	limit    int
	marker   *launcherMarkerScanner
}

func newCRIBackgroundControlOutput(marker string) *criBackgroundControlOutput {
	return &criBackgroundControlOutput{
		buffer: make([]byte, 0, min(launcherBackgroundBufferSize, 128)),
		limit:  launcherBackgroundBufferSize,
		marker: newLauncherMarkerScanner(marker),
	}
}

type criBackgroundControlWriter struct {
	output *criBackgroundControlOutput
	stdout bool
}

func (w *criBackgroundControlWriter) Write(p []byte) (int, error) {
	if w.output == nil {
		return len(p), nil
	}
	if w.stdout {
		w.output.writeStdout(p)
	} else if w.output.marker != nil {
		w.output.marker.Observe(p)
	}
	return len(p), nil
}

func (o *criBackgroundControlOutput) stdoutWriter() io.Writer {
	return &criBackgroundControlWriter{output: o, stdout: true}
}

func (o *criBackgroundControlOutput) stderrWriter() io.Writer {
	return &criBackgroundControlWriter{output: o}
}

func (o *criBackgroundControlOutput) writeStdout(p []byte) {
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.overflow {
		return
	}
	if len(o.buffer)+len(p) > o.limit {
		o.overflow = true
		o.buffer = o.buffer[:0]
		return
	}
	o.buffer = append(o.buffer, p...)
}

func (o *criBackgroundControlOutput) finish() {
	if o == nil {
		return
	}
	if o.marker != nil {
		o.marker.Finish()
	}
}

func (o *criBackgroundControlOutput) stage() launcherMarkerStage {
	if o == nil || o.marker == nil {
		return launcherMarkerNone
	}
	return o.marker.Stage()
}

func (o *criBackgroundControlOutput) pid() (int, bool) {
	if o == nil {
		return 0, false
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.overflow {
		return 0, false
	}
	text := strings.TrimSuffix(string(o.buffer), "\n")
	text = strings.TrimSuffix(text, "\r")
	if text == "" {
		return 0, false
	}
	for i := range len(text) {
		if text[i] < '0' || text[i] > '9' {
			return 0, false
		}
	}
	value, err := strconv.Atoi(text)
	if err != nil || value <= 0 {
		return 0, false
	}
	return value, true
}

func newLauncherMarkerError(stage launcherMarkerStage, background bool, directoryArg, logPath, environment string) error {
	switch stage {
	case launcherMarkerDirError:
		scope := "foreground command"
		if background {
			scope = "background command"
		}
		message := fmt.Sprintf(
			"CRI command launch failed in the directory stage: the configured working directory %q is not accessible inside the shared workload container, so the %s was not started and was not replayed; verify the directory exists and is accessible to the workload user, correct the execute_command directory argument or shell.environments.%s.cri.workingDir, and then retry",
			directoryArg, scope, environment,
		)
		return errors.New(message)
	case launcherMarkerLogError:
		if background {
			message := fmt.Sprintf(
				"CRI background launch failed in the log stage: could not create the background log file %q inside the shared workload container, so the background command was not started and was not replayed; ensure the configured workload user can write to /tmp (for example a read-only root filesystem needs a writable /tmp), then retry",
				logPath,
			)
			return errors.New(message)
		}
		return errors.New(
			"CRI command launch failed in the log stage: the launcher reported a log creation failure during a foreground command, so the command was not started and was not replayed; verify the workload filesystem allows the launcher to operate and then retry",
		)
	default:
		return errors.New(
			"CRI command launch failed because the launcher did not report a recognizable error: the command was not replayed; inspect the shared workload and retry",
		)
	}
}
