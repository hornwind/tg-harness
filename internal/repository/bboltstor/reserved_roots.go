package bboltstor

import (
	"slices"

	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
)

// reservedApplicationRoots lists top-level bucket names owned by
// application subsystems rather than by chats. Chat-scoped scans must
// never initialize context state inside them.
var reservedApplicationRoots = []string{
	toolsearch.ToolSummariesBucket,
	stickerCaptionsBucket,
	JournalTargetBucketName,
}

// IsReservedApplicationRoot reports whether the top-level bucket name
// belongs to an application subsystem instead of a chat root.
func IsReservedApplicationRoot(name string) bool {
	return slices.Contains(reservedApplicationRoots, name)
}
