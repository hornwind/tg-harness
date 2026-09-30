package worker

// workerID identifies a worker by KIND, not by a bare number: Telegram
// group chat IDs are negative, so any numeric namespace for generic
// workers would collide with real chats. The two constructors are the only
// sanctioned entry points; the kind tag makes cross-kind confusion
// structurally impossible in manager event handling.
type workerID struct {
	kind workerKind
	chat int64 // valid when kind == workerDedicated
	slot int64 // valid when kind == workerGeneric
}

type workerKind int

const (
	workerDedicated workerKind = iota
	workerGeneric
)

func dedicatedID(chatID int64) workerID { return workerID{kind: workerDedicated, chat: chatID} }
func genericID(slot int64) workerID     { return workerID{kind: workerGeneric, slot: slot} }

// logFields describes the identity for log lines; the kind decides which
// member is meaningful.
func (id workerID) logFields() (string, int64) {
	if id.kind == workerGeneric {
		return "slot", id.slot
	}
	return "chatID", id.chat
}
