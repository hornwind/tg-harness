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
	Close()
	// GetDB()
	// DeleteMessage(bucketName string, message *Message) error
}

type ContextBucket interface {
	StoreMessage(message Message) error
	GetCurrentContext() ([]*Message, error)
	StoreAndSwitchContext([]*Message) error
	GetLastMessage() (*Message, error)
}

type Message struct {
	Username     string `json:"username"`
	Role         string `json:"role"`
	Text         string `json:"text"`
	Instructions string `json:"instructions"`
}

// container for message with additional information
type Carriage struct {
	MsgType   string
	Recipient string
	ChatID    int64
	Msg       *Message
}

func NewMessage(username, role, text, instructions string) *Message {
	return &Message{
		Username:     username,
		Role:         role,
		Text:         text,
		Instructions: instructions,
	}
}

func (m *Message) MarshalJSON() ([]byte, error) {
	// return json.Marshal(struct {
	// 	Username     string `json:"username"`
	// 	Role         string `json:"role"`
	// 	Text         string `json:"text"`
	// 	Instructions string `json:"instructions"`
	// }{
	// 	Username:     m.Username,
	// 	Role:         m.Role,
	// 	Text:         m.Text,
	// 	Instructions: m.Instructions,
	// })

	// not work
	return json.Marshal(&Message{
		Username:     m.Username,
		Role:         m.Role,
		Text:         m.Text,
		Instructions: m.Instructions,
	})
}

// unmarshal Message
func (m *Message) UnmarshalJSON(data []byte) error {
	var msg Message
	if err := json.Unmarshal(data, &msg); err != nil {
		return err
	}
	m.Username = msg.Username
	m.Role = msg.Role
	m.Text = msg.Text
	m.Instructions = msg.Instructions
	return nil
}

// String returns a string representation of the Message
func (m *Message) String() string {
	result := ""
	if m.Username != "" {
		result += fmt.Sprintf("<username>%s</username>\n", m.Username)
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
	result += m.Text
	return result
}
