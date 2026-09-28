package utils

import (
	"fmt"
	"os"
	"reflect"
	"regexp"
	"strings"
	"unicode/utf16"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
)

func CleanupThinking(msg string) string {
	st := regexp.MustCompile(`<think>`)
	end := regexp.MustCompile(`</think>`)
	if st.MatchString(msg) && end.MatchString(msg) {
		return stringCleaner(msg, "<think>", "</think>")
	}
	return msg
}

func OldCleanupUsername(msg string) string {
	r := regexp.MustCompile(`<username>.*</username>`)
	if r.MatchString(msg) {
		return stringCleaner(msg, "<username>", "</username>")
	}

	return msg
}

func CleanupUsername(msg string) string {
	st := regexp.MustCompile(`<username>`)
	end := regexp.MustCompile(`</username>`)
	if st.MatchString(msg) && end.MatchString(msg) {
		return stringCleaner(msg, "<username>", "</username>")
	}
	return msg
}

func CleanupInstructions(msg string) string {
	st := regexp.MustCompile(`<instructions>`)
	end := regexp.MustCompile(`</instructions>`)
	if st.MatchString(msg) && end.MatchString(msg) {
		return stringCleaner(msg, "<instructions>", "</instructions>")
	}
	return msg
}

func CleanupTimestamp(msg string) string {
	st := regexp.MustCompile(`<timestamp>`)
	end := regexp.MustCompile(`</timestamp>`)
	if st.MatchString(msg) && end.MatchString(msg) {
		return stringCleaner(msg, "<timestamp>", "</timestamp>")
	}
	return msg
}

func CleanupMessage(msg string) string {
	msg = CleanupThinking(msg)
	msg = CleanupUsername(msg)
	msg = CleanupInstructions(msg)
	msg = CleanupTimestamp(msg)
	return msg
}

func stringCleaner(msg, start, stop string) string {
	startIndex := strings.Index(msg, start)
	stopIndex := strings.Index(msg, stop) + len(stop)
	res := msg[:startIndex] + msg[stopIndex:]
	res = strings.ReplaceAll(res, "\n\n", "")
	return strings.TrimPrefix(res, "\n")
}

func CleanupTag(msg, starttag, endtag string) string {
	st := regexp.MustCompile(starttag)
	end := regexp.MustCompile(endtag)
	if st.MatchString(msg) && end.MatchString(msg) {
		startIndex := strings.Index(msg, starttag)
		stopIndex := strings.Index(msg, endtag) + len(endtag)
		res := msg[:startIndex] + msg[stopIndex:]
		res = strings.ReplaceAll(res, "\n\n", "")
		return strings.TrimPrefix(res, "\n")
	}
	return msg
}

func GetTagContent(msg, starttag, endtag string) string {
	st := regexp.MustCompile(starttag)
	end := regexp.MustCompile(endtag)
	if st.MatchString(msg) && end.MatchString(msg) {
		startIndex := strings.Index(msg, starttag)
		stopIndex := strings.Index(msg, endtag) + len(endtag)
		res := msg[startIndex:stopIndex]
		res = strings.ReplaceAll(res, "\n\n", " ")
		return strings.TrimPrefix(res, "\n")
	}
	return msg
}

// GetMention returns the mention of the user in the text, found by the
// position and length reported by Telegram. Those values count UTF-16 code
// units (Telegram's wire format), not Go runes: an astral emoji before the
// mention occupies two units, so the text must be sliced in UTF-16 space and
// converted back.
func GetMention(text string, position, length int) string {
	if position < 0 || length < 0 {
		return ""
	}
	units := utf16.Encode([]rune(text))
	// Bounds are checked with subtraction only: a position+length sum can
	// overflow int and wrap negative, slipping past a naive end check and
	// slicing out of bounds.
	if position > len(units) || length > len(units)-position {
		return ""
	}
	return string(utf16.Decode(units[position : position+length]))
}

func ListToMap[T comparable](list []T) map[T]struct{} {
	m := make(map[T]struct{})
	for _, item := range list {
		m[item] = struct{}{}
	}
	return m
}

// ReadFile reads the contents of a file and returns both the content as a string
// and any error that occurred during the operation.
func ReadFile(filePath string) (string, error) {
	content, err := os.ReadFile(filePath)
	if err != nil {
		return "", err
	}
	return string(content), nil
}

func Reverse(s interface{}) {
	n := reflect.ValueOf(s).Len()
	swap := reflect.Swapper(s)
	for i, j := 0, n-1; i < j; i, j = i+1, j-1 {
		swap(i, j)
	}
}

// type MsgConverter interface {
// 	MarshalJSON() ([]byte, error)
// 	String() string
// 	StringForSummarization() string
// 	StringWithoutInstructions() string
// 	ToLangChainMsgString() string
// 	UnmarshalJSON(data []byte) error
// }

// var _ MsgConverter = (*models.Message)(nil)

func MessageToStringWithMeta(message models.Message) string {
	var builder strings.Builder
	if message.Role != "assistant" && message.RelatedMsg != "" {
		builder.WriteString(fmt.Sprintf("<related_message>\n%s\n</related_message>\n", message.RelatedMsg))
		builder.WriteString("\n---\n")
	}
	if message.Role != "assistant" && strings.TrimSpace(message.Instructions) != "" {
		builder.WriteString(fmt.Sprintf("<instructions>%s</instructions>\n", message.Instructions))
	}
	if message.Role != "assistant" && message.Timestamp != "" {
		builder.WriteString(fmt.Sprintf("<timestamp>%s</timestamp>\n", message.Timestamp))
	}
	if message.Role != "assistant" && message.Username != "" && config.GetConfig().CharacterName != message.Username {
		builder.WriteString(fmt.Sprintf("<username>%s</username>\n", message.Username))
	}
	if message.Text != "" {
		builder.WriteString(message.Text)
	}
	return builder.String()
}
