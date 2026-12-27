package tools

import (
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// isolateBotIDProvider clears the package-global provider for the test and
// restores whatever was registered before on cleanup.
func isolateBotIDProvider(t *testing.T) {
	t.Helper()
	botIDProviderMu.RLock()
	previous := botIDProvider
	botIDProviderMu.RUnlock()
	SetBotIDProvider(nil)
	t.Cleanup(func() {
		SetBotIDProvider(previous)
	})
}

func TestBotIDDefaultUnavailable(t *testing.T) {
	isolateBotIDProvider(t)

	assert.Zero(t, GetBotID())
}

func TestBotIDProviderLookupAndNormalization(t *testing.T) {
	for _, tc := range []struct {
		name     string
		provider func() int64
		want     int64
	}{
		{
			name:     "positive",
			provider: func() int64 { return 123 },
			want:     123,
		},
		{
			name:     "zero",
			provider: func() int64 { return 0 },
			want:     0,
		},
		{
			name:     "negative",
			provider: func() int64 { return -1 },
			want:     0,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			isolateBotIDProvider(t)
			SetBotIDProvider(tc.provider)
			assert.Equal(t, tc.want, GetBotID())
		})
	}
}

func TestBotIDProviderDynamicLookup(t *testing.T) {
	isolateBotIDProvider(t)

	var current atomic.Int64
	current.Store(123)
	SetBotIDProvider(current.Load)

	assert.Equal(t, int64(123), GetBotID())

	current.Store(456)
	assert.Equal(t, int64(456), GetBotID())

	current.Store(0)
	assert.Zero(t, GetBotID())

	current.Store(-7)
	assert.Zero(t, GetBotID())
}

func TestBotIDProviderOverrideAndClear(t *testing.T) {
	isolateBotIDProvider(t)

	SetBotIDProvider(func() int64 { return 111 })
	require.Equal(t, int64(111), GetBotID())

	SetBotIDProvider(func() int64 { return 222 })
	assert.Equal(t, int64(222), GetBotID())

	SetBotIDProvider(nil)
	assert.Zero(t, GetBotID())
}

func TestBotIDProviderCallbackOutsideLock(t *testing.T) {
	isolateBotIDProvider(t)

	entered := make(chan struct{})
	release := make(chan struct{})
	SetBotIDProvider(func() int64 {
		close(entered)
		<-release
		return 7
	})

	result := make(chan int64, 1)
	go func() { result <- GetBotID() }()

	select {
	case <-entered:
	case <-time.After(2 * time.Second):
		close(release)
		t.Fatal("GetBotID did not invoke the provider")
	}

	replaced := make(chan struct{})
	go func() {
		SetBotIDProvider(func() int64 { return 9 })
		close(replaced)
	}()

	select {
	case <-replaced:
	case <-time.After(2 * time.Second):
		close(release)
		<-replaced
		t.Fatal("SetBotIDProvider blocked while the provider callback was running")
	}

	close(release)

	select {
	case got := <-result:
		assert.Equal(t, int64(7), got)
	case <-time.After(2 * time.Second):
		t.Fatal("GetBotID did not finish after the provider returned")
	}
}

func TestBotIDProviderConcurrentAccess(t *testing.T) {
	isolateBotIDProvider(t)

	var current atomic.Int64
	current.Store(100)
	SetBotIDProvider(current.Load)

	var wg sync.WaitGroup
	for i := range 8 {
		wg.Go(func() {
			for j := range 200 {
				if i%2 == 0 {
					current.Store(int64(100 + j))
					SetBotIDProvider(current.Load)
					continue
				}
				_ = GetBotID()
			}
		})
	}
	wg.Wait()
}

func TestBotIDProviderIsolationCleanup(t *testing.T) {
	isolateBotIDProvider(t)
	require.Zero(t, GetBotID())

	t.Run("register", func(t *testing.T) {
		isolateBotIDProvider(t)
		SetBotIDProvider(func() int64 { return 321 })
		require.Equal(t, int64(321), GetBotID())
	})

	assert.Zero(t, GetBotID(), "provider registration in a subtest must not leak")
}
