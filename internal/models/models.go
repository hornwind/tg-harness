package models

import (
	"encoding/json"
	"fmt"
)

type Repository interface {
	CreateBucket(bucketName string) error
	DeleteBucket(bucketName string) error
	InitContextBucket(ctxBucketName string) error
	GetCtxBucket(ctxBucketName string) (ContextBucket, error)
	// Returns all bucket names
	GetBuckets() ([]string, error)
	// Returns all tg bucket names
	GetTgBuckets() ([]string, error)
	Close()
	// GetDB()
	// DeleteMessage(bucketName string, message *Message) error
}

type ContextBucket interface {
	StoreMessages(messages []Message) error
	GetCurrentContext() ([]*Message, error)
	StoreAndSwitchContext([]*Message) error
	GetLastMessage() (*Message, error)
	ShrinkTo(keepLastN int) error
	Set(key string, value []byte) error
	Get(key string) ([]byte, error)
}

// Avoid recursion
type aliasMessage Message

type Message struct {
	Username     string `json:"username"`
	Role         string `json:"role"`
	Text         string `json:"text"`
	Instructions string `json:"instructions"`
	RelatedMsg   string `json:"related_message"`
}

// container for message with additional information
type Carriage struct {
	MsgType   string
	Recipient string
	ChatID    int64
	Msg       *Message
}

func NewMessage(username, role, text, instructions, relatedMsg string) *Message {
	return &Message{
		Username:     username,
		Role:         role,
		Text:         text,
		Instructions: instructions,
		RelatedMsg:   relatedMsg,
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
func (m Message) String() string {
	result := ""
	if m.Username != "" {
		result += fmt.Sprintf("<username>%s</username>\n", m.Username)
	}
	if m.RelatedMsg != "" {
		result += fmt.Sprintf("<related_message>%s</related_message>\n", m.RelatedMsg)
	}
	if m.Instructions != "" {
		result += fmt.Sprintf("<instructions>%s</instructions>\n", m.Instructions)
	}
	if m.Text != "" {
		result += m.Text
	}
	return result
}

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
