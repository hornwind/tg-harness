package tgrouter

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestGraphMemoryPublishesUserContextAfterSuccessfulStartup(t *testing.T) {
	for _, tc := range []struct {
		name        string
		enabled     bool
		buildErr    error
		startErr    error
		registerErr error
		wantPublish bool
	}{
		{name: "disabled"},
		{name: "build failure", enabled: true, buildErr: errors.New("build failed")},
		{name: "start failure", enabled: true, startErr: errors.New("start failed")},
		{name: "register failure", enabled: true, registerErr: errors.New("register failed")},
		{name: "ready", enabled: true, wantPublish: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			log := &eventLog{}
			fake := &recordingDeps{
				enabled: tc.enabled, buildErr: tc.buildErr, startErr: tc.startErr,
				registerErr: tc.registerErr, log: log, handle: &recordingHandle{log: log},
			}
			deps := fake.deps()
			published := false
			deps.publishUserContext = func() {
				published = true
				require.Equal(t, []string{"build", "start", "register"}, log.snapshot())
			}
			h, err := wireGraphMemoryWith(t.Context(), newLifecycleExecutor(t), nil, deps)
			require.Equal(t, tc.wantPublish, published)
			if tc.buildErr != nil || tc.startErr != nil || tc.registerErr != nil {
				require.Error(t, err)
				require.Nil(t, h)
			} else {
				require.NoError(t, err)
			}
		})
	}
}
