package tgrouter

import (
	"html"
	"strings"
	"time"

	tele "gopkg.in/telebot.v4"
)

type forwardTag string

func forwardedTag(msg *tele.Message) forwardTag {
	if msg == nil || (msg.Origin == nil && !msg.AutomaticForward) {
		return ""
	}
	tag := "<forwarded_message"
	if origin := msg.Origin; origin != nil {
		tag += ` origin="` + html.EscapeString(origin.Type) + `"`
		var source string
		switch origin.Type {
		case "user":
			if user := origin.Sender; user != nil {
				source = strings.TrimSpace(user.FirstName + " " + user.LastName)
				if user.Username != "" {
					source = "@" + user.Username
				}
			}
		case "chat":
			if origin.SenderChat != nil {
				source = origin.SenderChat.Title
			}
		case "channel":
			if origin.Chat != nil {
				source = origin.Chat.Title
			}
		}
		if source != "" {
			tag += ` source="` + html.EscapeString(source) + `"`
		}
		if origin.DateUnixtime > 0 {
			tag += ` date="` + time.Unix(origin.DateUnixtime, 0).UTC().Format(time.RFC3339) + `"`
		}
	}
	if msg.AutomaticForward {
		tag += ` automatic="true"`
	}
	return forwardTag(tag + ">")
}

func (tag forwardTag) wrap(content string) string {
	if tag == "" {
		return content
	}
	return string(tag) + content + "</forwarded_message>"
}
