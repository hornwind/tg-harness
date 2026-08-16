package imagegeneration

import (
	"testing"
)

// TestExtractChatID_ValidFormat tests successful extraction of chatID from valid requestID formats
func TestExtractChatID_ValidFormat(t *testing.T) {
	tests := []struct {
		name      string
		requestID string
		expected  int64
	}{
		{
			name:      "standard valid format",
			requestID: "req_123456_1234567890",
			expected:  123456,
		},
		{
			name:      "large chatID",
			requestID: "req_9223372036854775807_1234567890",
			expected:  9223372036854775807, // max int64
		},
		{
			name:      "zero chatID",
			requestID: "req_0_1234567890",
			expected:  0,
		},
		{
			name:      "negative chatID",
			requestID: "req_-1_1234567890",
			expected:  -1,
		},
		{
			name:      "small negative chatID",
			requestID: "req_-100_1234567890",
			expected:  -100,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result, err := extractChatID(tt.requestID)
			if err != nil {
				t.Errorf("extractChatID(%q) returned unexpected error: %v", tt.requestID, err)
				return
			}
			if result != tt.expected {
				t.Errorf("extractChatID(%q) = %d, want %d", tt.requestID, result, tt.expected)
			}
		})
	}
}

// TestExtractChatID_MissingPrefix tests error handling when 'req' prefix is missing
func TestExtractChatID_MissingPrefix(t *testing.T) {
	tests := []struct {
		name      string
		requestID string
	}{
		{
			name:      "missing prefix with underscores",
			requestID: "_123456_1234567890",
		},
		{
			name:      "wrong prefix abc",
			requestID: "abc_123_456",
		},
		{
			name:      "wrong prefix xyz",
			requestID: "xyz_123456_123",
		},
		{
			name:      "missing prefix entirely",
			requestID: "123456_1234567890",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := extractChatID(tt.requestID)
			if err == nil {
				t.Errorf("extractChatID(%q) expected error, got nil", tt.requestID)
				return
			}
			// Verify error message contains useful information
			expectedErrMsg := "invalid requestID format"
			if !contains(err.Error(), expectedErrMsg) {
				t.Errorf("extractChatID(%q) error message = %q, want to contain %q", tt.requestID, err.Error(), expectedErrMsg)
			}
		})
	}
}

// TestExtractChatID_InvalidChatID tests error handling when chatID is not a valid integer
func TestExtractChatID_InvalidChatID(t *testing.T) {
	tests := []struct {
		name      string
		requestID string
	}{
		{
			name:      "non-numeric chatID",
			requestID: "req_abc_123",
		},
		{
			name:      "alphanumeric chatID",
			requestID: "req_123abc_456",
		},
		{
			name:      "special characters in chatID",
			requestID: "req_12!@#_456",
		},
		{
			name:      "float-like chatID",
			requestID: "req_12.34_567",
		},
		{
			name:      "chatID with leading zeros that cause overflow",
			requestID: "req_99999999999999999999_123", // exceeds int64
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := extractChatID(tt.requestID)
			if err == nil {
				t.Errorf("extractChatID(%q) expected error, got nil", tt.requestID)
				return
			}
			// Verify error message mentions chatID parsing failure
			expectedErrMsg := "invalid chatID"
			if !contains(err.Error(), expectedErrMsg) {
				t.Errorf("extractChatID(%q) error message = %q, want to contain %q", tt.requestID, err.Error(), expectedErrMsg)
			}
		})
	}
}

// TestExtractChatID_MissingParts tests error handling when requestID doesn't have all three parts
func TestExtractChatID_MissingParts(t *testing.T) {
	tests := []struct {
		name      string
		requestID string
	}{
		{
			name:      "only two parts",
			requestID: "req_123",
		},
		{
			name:      "only prefix",
			requestID: "req",
		},
		{
			name:      "empty string",
			requestID: "",
		},
		{
			name:      "single underscore",
			requestID: "req_",
		},
		{
			name:      "four parts instead of three",
			requestID: "req_123_456_789",
		},
		{
			name:      "many parts",
			requestID: "req_123_456_789_012",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := extractChatID(tt.requestID)
			if err == nil {
				t.Errorf("extractChatID(%q) expected error, got nil", tt.requestID)
				return
			}
			// Verify error message contains format information
			expectedErrMsg := "invalid requestID format"
			if !contains(err.Error(), expectedErrMsg) {
				t.Errorf("extractChatID(%q) error message = %q, want to contain %q", tt.requestID, err.Error(), expectedErrMsg)
			}
		})
	}
}

// TestExtractChatID_EdgeCases tests various edge cases
func TestExtractChatID_EdgeCases(t *testing.T) {
	tests := []struct {
		name      string
		requestID string
		expected  int64
		wantErr   bool
	}{
		{
			name:      "minimum int64 value",
			requestID: "req_-9223372036854775808_1234567890",
			expected:  -9223372036854775808,
			wantErr:   false,
		},
		{
			name:      "empty timestamp part",
			requestID: "req_123_",
			expected:  123, // empty timestamp is valid for our purposes
			wantErr:   false,
		},
		{
			name:      "timestamp with special chars",
			requestID: "req_123_abc!@#",
			expected:  123,
			wantErr:   false, // timestamp validation is not our concern
		},
		{
			name:      "extra leading zeros in chatID",
			requestID: "req_00000123_456",
			expected:  123,
			wantErr:   false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result, err := extractChatID(tt.requestID)
			if (err != nil) != tt.wantErr {
				t.Errorf("extractChatID(%q) error = %v, wantErr %v", tt.requestID, err, tt.wantErr)
				return
			}
			if !tt.wantErr && result != tt.expected {
				t.Errorf("extractChatID(%q) = %d, want %d", tt.requestID, result, tt.expected)
			}
		})
	}
}

// TestExtractChatID_FormatVariations tests various format variations that should fail
func TestExtractChatID_FormatVariations(t *testing.T) {
	tests := []struct {
		name      string
		requestID string
	}{
		{
			name:      "uppercase REQ prefix",
			requestID: "REQ_123_456",
		},
		{
			name:      "mixed case prefix",
			requestID: "Req_123_456",
		},
		{
			name:      "wrong separator - dash",
			requestID: "req-123-456",
		},
		{
			name:      "wrong separator - dot",
			requestID: "req.123.456",
		},
		{
			name:      "double underscore prefix",
			requestID: "req__123_456",
		},
		{
			name:      "double underscore middle",
			requestID: "req_123__456",
		},
		{
			name:      "trailing underscore",
			requestID: "req_123_456_",
		},
		{
			name:      "leading underscore",
			requestID: "_req_123_456",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := extractChatID(tt.requestID)
			if err == nil {
				t.Errorf("extractChatID(%q) expected error, got nil", tt.requestID)
			}
		})
	}
}

// Helper function to check if a string contains a substring
func contains(s, substr string) bool {
	return len(s) >= len(substr) && (s == substr || len(s) > len(substr) && (s[:len(substr)] == substr || contains(s[1:], substr)))
}
