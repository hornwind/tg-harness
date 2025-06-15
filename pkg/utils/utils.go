package utils

import (
	"regexp"
	"strings"
)

func CleanupThinking(msg string) string {
	start := "<think>"
	stop := "</think>"
	startIndex := strings.Index(msg, start)
	stopIndex := strings.Index(msg, stop) + len(stop)
	res := msg[:startIndex] + msg[stopIndex:]
	cleanString := strings.ReplaceAll(res, "\n\n", "")

	return strings.TrimPrefix(cleanString, "\n")
}

func CleanupUsername(msg string) string {
	r := regexp.MustCompile(`<username>.*</username>`)
	if r.MatchString(msg) {
		start := "<username>"
		stop := "</username>"
		startIndex := strings.Index(msg, start)
		stopIndex := strings.Index(msg, stop) + len(stop)
		res := msg[:startIndex] + msg[stopIndex:]
		res = strings.ReplaceAll(res, "\n\n", "")
		return strings.TrimPrefix(res, "\n")
	}

	return msg
}

func CleanupInstructions(msg string) string {
	st := regexp.MustCompile(`<instructions>`)
	end := regexp.MustCompile(`</instructions>`)
	if st.MatchString(msg) && end.MatchString(msg) {
		start := "<instructions>"
		stop := "</instructions>"
		startIndex := strings.Index(msg, start)
		stopIndex := strings.Index(msg, stop) + len(stop)
		res := msg[:startIndex] + msg[stopIndex:]
		res = strings.ReplaceAll(res, "\n\n", "")
		return strings.TrimPrefix(res, "\n")
	}
	return msg
}
