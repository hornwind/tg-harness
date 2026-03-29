package imagegeneration

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
)

// TestSchemaName tests the Name() method with table-driven scenarios.
func TestSchemaName(t *testing.T) {
	tool := NewImageGenerationTool("http://test", "./test-images")
	defer tool.Close()

	tests := []struct {
		name         string
		expectedName string
		description  string
	}{
		{
            name:         "exact tool name",
            expectedName: "image_generation",
            description:  "Name() should return 'image_generation' exactly",
        },
        {
            name:         "consistent across calls",
            expectedName: "image_generation",
            description:  "Name() should return consistent value across multiple calls",
        },
    }

    for _, tt := range tests {
        t.Run(tt.name, func(t *testing.T) {
            got := tool.Name()
            assert.Equal(t, tt.expectedName, got, tt.description)
        })
    }
}

// TestSchemaDescription tests the Description() method with table-driven scenarios.
func TestSchemaDescription(t *testing.T) {
    tool := NewImageGenerationTool("http://test", "./test-images")
    defer tool.Close()

    tests := []struct {
        name           string
        validationFunc func(string) bool
        description    string
    }{

        {
            name: "non-empty description",
            validationFunc: func(desc string) bool {
                return desc != ""
            },
            description: "Description() should return non-empty string",
        },
        {
            name: "contains Z-Image model name",
            validationFunc: func(desc string) bool {
                return strings.Contains(desc, "Z-Image")
            },
            description: "Description() should mention Z-Image model",
        },
        {
            name: "contains asynchronous delivery",
            validationFunc: func(desc string) bool {
                return strings.Contains(desc, "asynchronously") || strings.Contains(desc, "async")
            },
            description: "Description() should explain async delivery mechanism",
        },
        {
            name: "contains aspect ratio documentation",
            validationFunc: func(desc string) bool {
                return strings.Contains(desc, "aspect ratio") || strings.Contains(desc, "aspectRatio")
            },
            description: "Description() should document aspect ratios",
        },
        {
            name: "has reasonable length",
            validationFunc: func(desc string) bool {
                return len(desc) >= 50
            },
            description: "Description() should have sufficient detail (>= 50 chars)",
        },
        {
            name: "documents prompt parameter",
            validationFunc: func(desc string) bool {
                return strings.Contains(desc, "prompt")
            },
            description: "Description() should explain prompt parameter",
        },
        {
            name: "not just whitespace",
            validationFunc: func(desc string) bool {
                return strings.TrimSpace(desc) != ""
            },
            description: "Description() should contain actual content",
        },
    }

    for _, tt := range tests {
        t.Run(tt.name, func(t *testing.T) {
            got := tool.Description()
            assert.True(t, tt.validationFunc(got), tt.description)
        })
    }
}