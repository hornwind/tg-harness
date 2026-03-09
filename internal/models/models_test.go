package models

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestNewMessage(t *testing.T) {
	tests := []struct {
		name         string
		username     string
		role         string
		text         string
		instructions string
		relatedMsg   string
		want         *Message
	}{
		{
			name:         "complete message",
			username:     "testuser",
			role:         "user",
			text:         "test text",
			instructions: "test instructions",
			relatedMsg:   "related123",
			want: &Message{
				Username:     "testuser",
				Role:         "user",
				Text:         "test text",
				Instructions: "test instructions",
				RelatedMsg:   "related123",
			},
		},
		{
			name:         "minimal message",
			username:     "",
			role:         "",
			text:         "just text",
			instructions: "",
			relatedMsg:   "",
			want: &Message{
				Username:     "",
				Role:         "",
				Text:         "just text",
				Instructions: "",
				RelatedMsg:   "",
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := NewMessage(false, 0, tt.username, tt.role, tt.text, tt.instructions, tt.relatedMsg); !reflect.DeepEqual(got, tt.want) {
				t.Errorf("NewMessage() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestMessage_MarshalJSON(t *testing.T) {
	tests := []struct {
		name    string
		m       Message
		want    []byte
		wantErr bool
	}{
		{
			name: "complete message",
			m: Message{
				Username:     "testuser",
				Role:         "user",
				Text:         "test text",
				Instructions: "test instructions",
				RelatedMsg:   "related123",
			},
			want:    []byte(`{"username":"testuser","role":"user","text":"test text","instructions":"test instructions","related_message":"related123"}`),
			wantErr: false,
		},
		{
			name: "minimal message",
			m: Message{
				Username:     "",
				Role:         "",
				Text:         "just text",
				Instructions: "",
				RelatedMsg:   "",
			},
			want:    []byte(`{"username":"","role":"","text":"just text","instructions":"","related_message":""}`),
			wantErr: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.m.MarshalJSON()
			if (err != nil) != tt.wantErr {
				t.Errorf("Message.MarshalJSON() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("Message.MarshalJSON() = %v, want %v", string(got), string(tt.want))
			}
		})
	}
}

func TestMessage_UnmarshalJSON(t *testing.T) {
	tests := []struct {
		name    string
		data    []byte
		want    Message
		wantErr bool
	}{
		{
			name:    "complete message",
			data:    []byte(`{"username":"testuser","role":"user","text":"test text","instructions":"test instructions","related_message":"related123"}`),
			want:    Message{Username: "testuser", Role: "user", Text: "test text", Instructions: "test instructions", RelatedMsg: "related123"},
			wantErr: false,
		},
		{
			name:    "minimal message",
			data:    []byte(`{"username":"","role":"","text":"just text","instructions":"","related_message":""}`),
			want:    Message{Username: "", Role: "", Text: "just text", Instructions: "", RelatedMsg: ""},
			wantErr: false,
		},
		{
			name:    "invalid json",
			data:    []byte(`{"username":"testuser", "role":"user", "text":"test text", "instructions":"test instructions", "related_message":"related123"`),
			want:    Message{},
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := &Message{}
			if err := m.UnmarshalJSON(tt.data); (err != nil) != tt.wantErr {
				t.Errorf("Message.UnmarshalJSON() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if !reflect.DeepEqual(m, &tt.want) {
				t.Errorf("Message.UnmarshalJSON() = %v, want %v", m, tt.want)
			}
		})
	}
}

// func TestMessage_String(t *testing.T) {
// 	tests := []struct {
// 		name string
// 		m    Message
// 		want string
// 	}{
// 		{
// 			name: "complete message",
// 			m: Message{
// 				Username:     "testuser",
// 				Role:         "user",
// 				Text:         "test text",
// 				Instructions: "test instructions",
// 				RelatedMsg:   "related123",
// 			},
// 			want: "<username>testuser</username>\n<related_message>related123</related_message>\n<instructions>test instructions</instructions>\ntest text",
// 		},
// 		{
// 			name: "minimal message",
// 			m: Message{
// 				Username:     "",
// 				Role:         "",
// 				Text:         "just text",
// 				Instructions: "",
// 				RelatedMsg:   "",
// 			},
// 			want: "just text",
// 		},
// 		{
// 			name: "message with only text",
// 			m: Message{
// 				Username:     "",
// 				Role:         "",
// 				Text:         "just text",
// 				Instructions: "some instructions",
// 				RelatedMsg:   "",
// 			},
// 			want: "<instructions>some instructions</instructions>\njust text",
// 		},
// 	}

// 	for _, tt := range tests {
// 		t.Run(tt.name, func(t *testing.T) {
// 			if got := tt.m.String(); got != tt.want {
// 				t.Errorf("Message.String() = %q, want %q", got, tt.want)
// 			}
// 		})
// 	}
// }

func TestMessage_StringWithoutInstructions(t *testing.T) {
	tests := []struct {
		name string
		m    *Message
		want string
	}{
		{
			name: "complete message",
			m: &Message{
				Username:     "testuser",
				Role:         "user",
				Text:         "test text",
				Instructions: "test instructions",
				RelatedMsg:   "related123",
			},
			want: "<username>testuser</username>\n<related_message>related123</related_message>\ntest text",
		},
		{
			name: "minimal message",
			m: &Message{
				Username:     "",
				Role:         "",
				Text:         "just text",
				Instructions: "",
				RelatedMsg:   "",
			},
			want: "just text",
		},
		{
			name: "message with only text and instructions",
			m: &Message{
				Username:     "",
				Role:         "",
				Text:         "just text",
				Instructions: "some instructions",
				RelatedMsg:   "",
			},
			want: "just text",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.m.StringWithoutInstructions(); got != tt.want {
				t.Errorf("Message.StringWithoutInstructions() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestMessage_JSONRoundTrip(t *testing.T) {
	original := &Message{
		Username:     "testuser",
		Role:         "user",
		Text:         "test text",
		Instructions: "test instructions",
		RelatedMsg:   "related123",
	}

	// Marshal to JSON
	data, err := json.Marshal(original)
	if err != nil {
		t.Fatalf("Failed to marshal: %v", err)
	}

	// Unmarshal back to struct
	var roundTrip Message
	if err := json.Unmarshal(data, &roundTrip); err != nil {
		t.Fatalf("Failed to unmarshal: %v", err)
	}

	// Compare original and round-trip
	if !reflect.DeepEqual(original, &roundTrip) {
		t.Errorf("Round-trip mismatch: original=%v, roundTrip=%v", original, roundTrip)
	}
}
