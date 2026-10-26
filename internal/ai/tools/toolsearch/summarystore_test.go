package toolsearch

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

// The bucket name is a durable storage contract: renaming it would orphan
// every cached record in existing databases, so it is pinned to its exact
// literal value.
func TestToolSummariesBucketName(t *testing.T) {
	assert.Equal(t, "tool_summaries", ToolSummariesBucket)
}
