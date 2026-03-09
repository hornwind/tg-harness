package requeststate

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestGetChatIDFromRequestID(t *testing.T) {
	tests := []struct {
		name      string
		requestID string
		wantChatID int64
		wantOK    bool
	}{
		{
			name:      "valid request ID",
			requestID: "req_1234567890_1706918400000000000",
			wantChatID: 1234567890,
			wantOK:    true,
		},
		{
			name:      "missing prefix",
			requestID: "1234567890_1706918400000000000",
			wantChatID: 0,
			wantOK:    false,
		},
		{
			name:      "missing timestamp",
			requestID: "req_1234567890",
			wantChatID: 0,
			wantOK:    false,
		},
		{
			name:      "empty string",
			requestID: "",
			wantChatID: 0,
			wantOK:    false,
		},
		{
			name:      "invalid chatID format",
			requestID: "req_abc_1706918400000000000",
			wantChatID: 0,
			wantOK:    false,
		},
		{
			name:      "negative chatID",
			requestID: "req_-123_1706918400000000000",
			wantChatID: -123,
			wantOK:    true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			chatID, ok := GetChatIDFromRequestID(tt.requestID)
			assert.Equal(t, tt.wantChatID, chatID)
			assert.Equal(t, tt.wantOK, ok)
		})
	}
}

func TestGetChatIDFromContext(t *testing.T) {
	ctx := context.Background()

	// Test: no requestID in context
	chatID, exists := GetChatIDFromContext(ctx)
	assert.False(t, exists)
	assert.Equal(t, int64(0), chatID)

	// Test: requestID in context
	testRequestID := "req_9998887777_1706918400000000000"
	ctx = SetRequestIDInContext(ctx, testRequestID)
	chatID, exists = GetChatIDFromContext(ctx)
	assert.True(t, exists)
	assert.Equal(t, int64(9998887777), chatID)
}

func TestGetChatIDFromRequestID_RoundTrip(t *testing.T) {
	// Verify round-trip: GenerateRequestID -> GetChatIDFromRequestID
	testChatID := int64(5556667777)
	requestID := GenerateRequestID(testChatID)

	extractedChatID, ok := GetChatIDFromRequestID(requestID)
	assert.True(t, ok)
	assert.Equal(t, testChatID, extractedChatID)
}