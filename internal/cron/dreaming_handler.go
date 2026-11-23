package cron

import (
	"context"
	"fmt"
	"strconv"
	"strings"

	"github.com/hornwind/tg-harness/internal/models"
)

// dreamingJobPrefix is the Run.JobName discriminator for dreaming dispatch.
// Registration composes job names as the prefix followed by the canonical
// decimal chat ID, mirroring the config-layer DreamingJobName helper.
const dreamingJobPrefix = "dreaming:"

// DreamingHandler executes one dreaming pass for a chat and reports the
// terminal Run status the controller must persist. The implementation owns
// the run lifecycle (per-chat ownership, run deadline, buffer work) and
// returns only when the run has reached a terminal outcome. The controller
// calls it synchronously inside the existing per-run goroutine.
type DreamingHandler interface {
	// RunDreaming executes one dreaming run for the chat whose canonical ID
	// is encoded in jobName and returns the terminal status to persist:
	// completed for success, skip, and no-input outcomes; failed for
	// errors and admission rejections.
	RunDreaming(ctx context.Context, chatID int64, jobName string) models.RunStatus
}

// parseDreamingChatID extracts the canonical chat ID from a dreaming job
// name. Any non-decimal remainder is an error; the caller fails the run
// rather than routing it anywhere else.
func parseDreamingChatID(jobName string) (int64, error) {
	rest, ok := strings.CutPrefix(jobName, dreamingJobPrefix)
	if !ok {
		return 0, fmt.Errorf("job name %q lacks the %q prefix", jobName, dreamingJobPrefix)
	}
	chatID, err := strconv.ParseInt(rest, 10, 64)
	if err != nil {
		return 0, fmt.Errorf("dreaming job name %q does not carry a decimal chat ID: %w", jobName, err)
	}
	return chatID, nil
}
