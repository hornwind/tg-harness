package config

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestSteeringModeEnabledViperDecode(t *testing.T) {
	for _, tc := range []struct {
		name string
		yaml string
		want bool
	}{
		{name: "absent defaults to enabled", yaml: "tgToken: test\n", want: true},
		{name: "explicit enabled", yaml: "steeringModeEnabled: true\n", want: true},
		{name: "explicit disabled", yaml: "steeringModeEnabled: false\n", want: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := decodeViaInitConfigSequence(t, tc.yaml)
			assert.Equal(t, tc.want, cfg.SteeringModeEnabled)
		})
	}
}
