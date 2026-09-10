// ============================================================================
// WARNING: MODELS PACKAGE - STRICTLY PROHIBITED TO MODIFY
// ============================================================================
//
// This package contains core data structures and interfaces that are critical
// to the entire application architecture. Any modifications to this package
// can cause breaking changes across multiple components including:
//
// - AI backends and neural processing systems
// - Queue pool message transport mechanisms
// - Repository storage and context management
// - Telegram router message handling
// - Configuration and serialization logic
//
// MODIFICATIONS TO THIS PACKAGE ARE STRICTLY PROHIBITED WITHOUT:
// 1. Full architectural review and approval
// 2. Comprehensive impact analysis across all dependent systems
// 3. Updated test coverage for all affected components
//
// VIOLATIONS MAY RESULT IN:
// - Data corruption or loss
// - System instability and crashes
// - Breaking changes in API contracts
// - Conversation context loss
// - Message processing failures
// ============================================================================

package models

import (
	"encoding/json"
	"fmt"
	"strings"
	"time"
)

type Repository interface {
	CreateBucket(bucketName string) error
	DeleteBucket(bucketName string) error
	InitContextBucket(ctxBucketName string) error
	GetCtxBucket(ctxBucketName string) (ContextBucket, error)
	// GetRunBucket returns a RunBucket for the given context bucket name.
	// This is used by the cron system to access run storage.
	GetRunBucket(ctxBucketName string) (RunBucket, error)
	// Returns all bucket names
	GetBuckets() ([]string, error)
	// Returns all tg bucket names
	GetTgBuckets() ([]string, error)
	Close()
	// GetDB()
	// DeleteMessage(bucketName string, message *Message) error
}

// ContextBucket provides message storage operations for a specific chat.
// This interface follows Interface Segregation Principle - it contains only
// message-related operations. Run operations are in RunBucket.
type ContextBucket interface {
	// Nested bucket management
	CreateNestedBucket(bucketName string) error
	StoreMessages(prefix string, messages []Message) error
	GetCurrentContext(prefix string) ([]*Message, error)
	StoreAndSwitchContext(prefix string, ctxMsgs []*Message) error
	GetLastMessage(prefix string) (*Message, error)
	ShrinkTo(prefix string, keepLastN int) error
	Set(key string, value []byte) error
	Get(key string) ([]byte, error)
}

// RunBucket provides scheduled run storage operations.
// This interface is separated from ContextBucket following Interface Segregation Principle.
// Filtering of runs (pending, archivable) is done in memory after fetching all runs.
type RunBucket interface {
	CreateRun(run *Run) error
	GetRun(runID string) (*Run, error)
	UpdateRun(run *Run) error
	DeleteRun(runID string) error
	// ListAllRuns returns all runs in the bucket regardless of status.
	// Used for recovery and filtering in memory.
	ListAllRuns() ([]*Run, error)
}

// Avoid recursion
type aliasMessage Message

type Message struct {
	ID               int             `json:"id,omitempty"`
	Username         string          `json:"username"`
	Role             string          `json:"role"`
	Text             string          `json:"text"`
	Instructions     string          `json:"instructions"`
	RelatedMsg       string          `json:"related_message"`
	Timestamp        string          `json:"timestamp,omitempty"`
	ToolCalls        json.RawMessage `json:"tool_calls,omitempty"`
	ReasoningContent string          `json:"reasoning_content,omitempty"`
}

// container for message with additional information
type Carriage struct {
	ChatID    int64
	ReplyTo   int
	Msg       *Message
	MsgType   MsgType
	Recipient string
	Images    []string
	// Files carries validated local file paths to attach to the outgoing
	// response, delivered by the router in the same cycle as the text.
	Files []string
}

func NewMessage(addTimestamp bool, id int, username, role, text, instructions, relatedMsg string) *Message {
	if !addTimestamp {
		return &Message{
			ID:           id,
			Username:     username,
			Role:         role,
			Text:         strings.TrimSpace(text),
			Instructions: instructions,
			RelatedMsg:   relatedMsg,
		}
	}
	return &Message{
		ID:           id,
		Username:     username,
		Role:         role,
		Text:         strings.TrimSpace(text),
		Instructions: instructions,
		RelatedMsg:   relatedMsg,
		Timestamp:    time.Now().Format(time.RFC1123Z),
	}
}

func (m *Message) MarshalJSON() ([]byte, error) {
	return json.Marshal(aliasMessage(*m))
}

// unmarshal Message
func (m *Message) UnmarshalJSON(data []byte) error {
	var msg aliasMessage
	if err := json.Unmarshal(data, &msg); err != nil {
		return err
	}
	*m = Message(msg)
	return nil
}

// String returns a string representation of the Message
func (m *Message) String() string {
	var builder strings.Builder
	// if m.RelatedMsg != "" {
	// 	builder.WriteString(fmt.Sprintf("<related_message>\n%s\n</related_message>\n", m.RelatedMsg))
	// 	builder.WriteString("\n---\n")
	// }
	// if m.Instructions != "" {
	// 	builder.WriteString(fmt.Sprintf("<instructions>%s</instructions>\n", m.Instructions))
	// }
	// if m.Timestamp != "" {
	// 	builder.WriteString(fmt.Sprintf("<timestamp>%s</timestamp>\n", m.Timestamp))
	// }
	// if m.Username != "" {
	// 	builder.WriteString(fmt.Sprintf("<username>%s</username>\n", m.Username))
	// }
	if m.Text != "" {
		builder.WriteString(m.Text)
	}
	return builder.String()
}

// ToLangChainMsgString returns a string representation of the Message
// with related_message, instructions, and timestamp
// func (m *Message) ToLangChainMsgString() string {
// 	var builder strings.Builder
// 	if m.RelatedMsg != "" {
// 		builder.WriteString(fmt.Sprintf("<related_message>\n%s\n</related_message>\n", m.RelatedMsg))
// 		builder.WriteString("\n---\n")
// 	}
// 	if m.Instructions != "" {
// 		builder.WriteString(fmt.Sprintf("<instructions>%s</instructions>\n", m.Instructions))
// 	}
// 	if m.Timestamp != "" {
// 		builder.WriteString(fmt.Sprintf("<timestamp>%s</timestamp>\n", m.Timestamp))
// 	}
// 	if m.Username != "" {
// 		builder.WriteString(fmt.Sprintf("<username>%s</username>\n", m.Username))
// 	}
// 	if m.Text != "" {
// 		builder.WriteString(m.Text)
// 	}
// 	return builder.String()
// }

// String without instructions
func (m *Message) StringWithoutInstructions() string {
	result := ""
	if m.Username != "" {
		result += fmt.Sprintf("<username>%s</username>\n", m.Username)
	}
	if m.RelatedMsg != "" {
		result += fmt.Sprintf("<related_message>%s</related_message>\n", m.RelatedMsg)
	}
	result += m.Text
	return result
}

func (m *Message) StringForSummarization() string {
	var builder strings.Builder
	if m.Timestamp != "" {
		builder.WriteString(fmt.Sprintf("<timestamp>%s</timestamp>\n", m.Timestamp))
	}
	if m.Username != "" {
		builder.WriteString(fmt.Sprintf("<username>%s</username>\n", m.Username))
	}
	if m.Text != "" {
		builder.WriteString(m.Text)
	}
	builder.WriteString("\n---\n")
	return builder.String()
}

// ModelPurpose defines the purpose of the model api backend
type ModelPurpose string

const (
	ModelPurposeChat          ModelPurpose = "chat"
	ModelPurposeAgent         ModelPurpose = "agent"
	ModelPurposeVision        ModelPurpose = "vision"
	ModelPurposeDefault       ModelPurpose = "default"
	ModelPurposeSummarization ModelPurpose = "summarization"
)

type MsgType string

const (
	// Input types (from Telegram)
	MsgTypePrivate        MsgType = "private"
	MsgTypeGroup          MsgType = "group"
	MsgTypeSupergroup     MsgType = "supergroup"
	MsgTypeChannel        MsgType = "channel"
	MsgTypePrivateChannel MsgType = "privatechannel"
	MsgTypeMention        MsgType = "mention"
	MsgTypeReply          MsgType = "reply"

	// Input types (system)
	MsgTypeCron             MsgType = "system_cron"
	MsgTypeInputImages      MsgType = "input_images"
	MsgTypeInternalThinking MsgType = "internal_thinking"

	// Response types (from AI processing)
	MsgTypeResponse         MsgType = "response"
	MsgTypeReplyResponse    MsgType = "reply_response"
	MsgTypeIntervalResponse MsgType = "interval_response" // Can we use "response" instead?
	MsgTypeSummary          MsgType = "summary"
	MsgTypeOutputImages     MsgType = "output_images"

	// System types
	MsgTypeNotifier MsgType = "notifier"
	MsgTypeCommand  MsgType = "command"
	MsgTypeImage    MsgType = "image" // TODO: cleanup it
	MsgTypeText     MsgType = "text"  // TODO: cleanup it

	// Test types (internal only)
	MsgTypeTest  MsgType = "test"
	MsgTypeEmpty MsgType = "empty"
)
