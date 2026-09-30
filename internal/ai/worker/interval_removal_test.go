package worker

import (
	"reflect"
	"testing"

	"github.com/stretchr/testify/assert"
)

// The command reply path still carries the interval-response message type.
// consumer_command_test.go pins the Offer shape end to end (the reply
// carriage is MsgTypeIntervalResponse with assistant-role Msg and the
// command's text); those two pins are the live-path proof and are not
// duplicated here. This file adds only the structural absence pin.

// The scheduling machinery is gone from the configuration surface: the
// interval field must not exist. Unrelated configuration fields are
// allowed, so this pin does not freeze an exact field set.
func TestConsumerConfig_HasNoResponseInterval(t *testing.T) {
	cfgType := reflect.TypeFor[ConsumerConfig]()
	_, found := cfgType.FieldByName("ResponseInterval")
	assert.False(t, found,
		"the interval-scheduling field must stay deleted from the consumer configuration")
}
