package utils

import (
	"os"
	"reflect"
	"regexp"
	"strings"
)

func CleanupThinking(msg string) string {
	st := regexp.MustCompile(`<think>`)
	end := regexp.MustCompile(`</think>`)
	if st.MatchString(msg) && end.MatchString(msg) {
		return stringCleaner(msg, "<think>", "</think>")
	}
	return msg
}

func CleanupUsername(msg string) string {
	r := regexp.MustCompile(`<username>.*</username>`)
	if r.MatchString(msg) {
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

// GetMention returns the mention of the user in the text
// finds it by the position and length of the mention
func GetMention(text string, position, length int) string {
	runes := []rune(text)
	if position < 0 || length < 0 {
		return ""
	}
	if position+length > len(runes) {
		return ""
	}
	return string(runes[position : position+length])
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
