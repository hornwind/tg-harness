package imagegeneration

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// controllableImageGenClient blocks generation until the test releases it so
// gate ownership can be observed deterministically.
type controllableImageGenClient struct {
	mu      sync.Mutex
	result  GenerationResult
	err     error
	calls   int
	started chan struct{}
	release chan struct{}
}

func newControllableImageGenClient(result GenerationResult, err error) *controllableImageGenClient {
	return &controllableImageGenClient{
		result:  result,
		err:     err,
		started: make(chan struct{}, 1),
		release: make(chan struct{}),
	}
}

func (c *controllableImageGenClient) Generate(ctx context.Context, _ GenerationRequest) (GenerationResult, error) {
	c.mu.Lock()
	c.calls++
	result, genErr := c.result, c.err
	c.mu.Unlock()

	select {
	case c.started <- struct{}{}:
	default:
	}
	select {
	case <-c.release:
		return result, genErr
	case <-ctx.Done():
		return GenerationResult{}, ctx.Err()
	}
}

func (c *controllableImageGenClient) Close() {}

func (c *controllableImageGenClient) callCount() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.calls
}

func (c *controllableImageGenClient) waitStarted(t *testing.T) {
	t.Helper()
	select {
	case <-c.started:
	case <-time.After(3 * time.Second):
		t.Fatal("generation did not start")
	}
}

func newGateTestTool(t *testing.T, client ImageGenClientInterface) (*ImageGenerationTool, *testQueueSource) {
	t.Helper()
	tool := NewImageGenerationTool(testProviderConfig(), t.TempDir())
	t.Cleanup(tool.Close)
	tool.client = client
	source := newTestQueueSource(8)
	tool.queues = source
	return tool, source
}

func TestGateLease_AcquireBusyAndTokenCheckedRelease(t *testing.T) {
	tool, _ := newAsyncTestTool(t, &mockImageGenClient{})
	chatID := int64(201)

	first, err := tool.AcquireGateLease(chatID)
	require.NoError(t, err)
	require.NotNil(t, first)
	assert.True(t, tool.gateHeld(chatID))

	_, err = tool.AcquireGateLease(chatID)
	require.Error(t, err)
	assert.ErrorIs(t, err, ErrGenerationInProgress)
	assert.Equal(t, "generation already in progress: wait for the current image generation in this chat to finish, then retry", err.Error())

	tool.ReleaseGateLease(first)
	assert.False(t, tool.gateHeld(chatID))
	assert.Equal(t, 0, tool.gateEntryCount())

	second, err := tool.AcquireGateLease(chatID)
	require.NoError(t, err)
	assert.NotEqual(t, first.token, second.token)

	tool.ReleaseGateLease(first)
	assert.True(t, tool.gateHeld(chatID), "stale release must not free the newer lease")
	token, held := tool.gateToken(chatID)
	require.True(t, held)
	assert.Equal(t, second.token, token)

	tool.ReleaseGateLease(second)
	assert.False(t, tool.gateHeld(chatID))
	assert.Equal(t, 0, tool.gateEntryCount())

	tool.ReleaseGateLease(second)
	tool.ReleaseGateLease(&GateLease{})
	tool.ReleaseGateLease(nil)
	assert.Equal(t, 0, tool.gateEntryCount())
}

func TestGateLease_CrossChatIndependent(t *testing.T) {
	tool, _ := newAsyncTestTool(t, &mockImageGenClient{})

	leaseA, err := tool.AcquireGateLease(210)
	require.NoError(t, err)
	leaseB, err := tool.AcquireGateLease(211)
	require.NoError(t, err)

	tool.ReleaseGateLease(leaseA)
	assert.False(t, tool.gateHeld(210))
	assert.True(t, tool.gateHeld(211))
	token, held := tool.gateToken(211)
	require.True(t, held)
	assert.Equal(t, leaseB.token, token)

	tool.ReleaseGateLease(leaseB)
	assert.Equal(t, 0, tool.gateEntryCount())
}

func TestAcquireGateLease_ConcurrentRaceAdmitsOne(t *testing.T) {
	tool, _ := newAsyncTestTool(t, &mockImageGenClient{})
	chatID := int64(212)
	const contenders = 16

	start := make(chan struct{})
	leases := make(chan *GateLease, contenders)
	errs := make(chan error, contenders)
	var wg sync.WaitGroup
	for range contenders {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			lease, err := tool.AcquireGateLease(chatID)
			if err != nil {
				errs <- err
				return
			}
			leases <- lease
		}()
	}
	close(start)
	wg.Wait()
	close(leases)
	close(errs)

	require.Len(t, leases, 1)
	winner := <-leases
	inProgress := 0
	for err := range errs {
		if assert.ErrorIs(t, err, ErrGenerationInProgress) {
			inProgress++
		}
	}
	assert.Equal(t, contenders-1, inProgress)

	token, held := tool.gateToken(chatID)
	require.True(t, held)
	assert.Equal(t, winner.token, token)

	tool.ReleaseGateLease(winner)
	assert.Equal(t, 0, tool.gateEntryCount())
}

func TestCallWithGateLease_AtomicTransferAndCallbackOrder(t *testing.T) {
	client := newControllableImageGenClient(testGenerationResult(1), nil)
	tool, _ := newGateTestTool(t, client)
	ctx, chatID := testRequestContext(203)
	runLease, err := tool.AcquireGateLease(chatID)
	require.NoError(t, err)

	var callbackCalled bool
	var callbackSawRotatedOwner bool
	var callbackSawGenerationUnstarted bool
	message, err := tool.CallWithGateLease(ctx, runLease, mustJSON(t, map[string]any{"prompt": "atomic"}), func() {
		callbackCalled = true
		// The gate lock is held here and the generation goroutine has not
		// started, so reading the map without the lock is safe.
		current, held := tool.gate.held[chatID]
		callbackSawRotatedOwner = held && current != runLease.token
		callbackSawGenerationUnstarted = client.callCount() == 0
	})
	require.NoError(t, err)
	assert.Equal(t, acceptanceMessage, message)
	assert.True(t, callbackCalled)
	assert.True(t, callbackSawRotatedOwner, "owner token must rotate before acceptance is recorded")
	assert.True(t, callbackSawGenerationUnstarted, "acceptance must be recorded before generation starts")

	client.waitStarted(t)
	assert.Equal(t, 1, client.callCount())
	assert.True(t, tool.gateHeld(chatID), "generation must hold the rotated lease while active")
	rotated, held := tool.gateToken(chatID)
	require.True(t, held)
	assert.NotEqual(t, runLease.token, rotated)

	tool.ReleaseGateLease(runLease)
	assert.True(t, tool.gateHeld(chatID), "supervisor release after transfer must be a no-op")

	close(client.release)
	waitForGateFree(t, tool, chatID)
	assert.Equal(t, 0, tool.gateEntryCount())
}

func TestCallWithGateLease_ConcurrentCallsTransferOnce(t *testing.T) {
	client := newControllableImageGenClient(testGenerationResult(1), nil)
	tool, _ := newGateTestTool(t, client)
	ctx, chatID := testRequestContext(208)
	runLease, err := tool.AcquireGateLease(chatID)
	require.NoError(t, err)
	args := mustJSON(t, map[string]any{"prompt": "once"})

	const contenders = 8
	start := make(chan struct{})
	results := make(chan error, contenders)
	var wg sync.WaitGroup
	for range contenders {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			_, callErr := tool.CallWithGateLease(ctx, runLease, args, nil)
			results <- callErr
		}()
	}
	close(start)
	wg.Wait()
	close(results)

	successes := 0
	for callErr := range results {
		if callErr == nil {
			successes++
			continue
		}
		assert.Contains(t, callErr.Error(), "no longer owns")
	}
	assert.Equal(t, 1, successes, "only one call may transfer the lease")

	client.waitStarted(t)
	assert.Equal(t, 1, client.callCount())
	close(client.release)
	waitForGateFree(t, tool, chatID)
	assert.Equal(t, 0, tool.gateEntryCount())
}

func TestCallWithGateLease_ArgumentAndContextErrorsLeaveLeaseOwned(t *testing.T) {
	chatID := int64(204)
	validContext, _ := testRequestContext(chatID)
	validArgs := mustJSON(t, map[string]any{"prompt": "valid"})

	tests := []struct {
		name         string
		ctx          context.Context
		input        string
		wantContains []string
	}{
		{
			name:         "malformed JSON",
			ctx:          validContext,
			input:        "not-json",
			wantContains: []string{"JSON", "prompt"},
		},
		{
			name:         "missing prompt",
			ctx:          validContext,
			input:        mustJSON(t, map[string]any{"aspect_ratio": "1:1"}),
			wantContains: []string{"prompt field is required"},
		},
		{
			name:         "empty prompt",
			ctx:          validContext,
			input:        mustJSON(t, map[string]any{"prompt": ""}),
			wantContains: []string{"prompt field must not be empty"},
		},
		{
			name:         "unsupported aspect ratio",
			ctx:          validContext,
			input:        mustJSON(t, map[string]any{"prompt": "valid", "aspect_ratio": "5:1"}),
			wantContains: []string{"aspect_ratio", "not supported"},
		},
		{
			name:         "invalid count",
			ctx:          validContext,
			input:        mustJSON(t, map[string]any{"prompt": "valid", "n": 9}),
			wantContains: []string{"n must be"},
		},
		{
			name:         "missing request ID",
			ctx:          context.Background(),
			input:        validArgs,
			wantContains: []string{"request context", "request identifier", "normal chat turn"},
		},
		{
			name:         "malformed request ID",
			ctx:          requeststateWithRequestID("req_abc_123"),
			input:        validArgs,
			wantContains: []string{"chat identifier", "normal chat turn"},
		},
		{
			name:         "chat mismatch",
			ctx:          requeststateWithRequestID("req_999_123"),
			input:        validArgs,
			wantContains: []string{"does not match", "999", "204"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mock := &mockImageGenClient{}
			tool, _ := newAsyncTestTool(t, mock)
			lease, err := tool.AcquireGateLease(chatID)
			require.NoError(t, err)

			accepted := false
			_, err = tool.CallWithGateLease(tt.ctx, lease, tt.input, func() { accepted = true })
			require.Error(t, err)
			for _, want := range tt.wantContains {
				assert.Contains(t, err.Error(), want)
			}
			assert.False(t, accepted)
			assert.Equal(t, 0, mock.callCount())
			assert.True(t, tool.gateHeld(chatID), "error must leave the caller's lease owned")
			token, held := tool.gateToken(chatID)
			require.True(t, held)
			assert.Equal(t, lease.token, token)

			tool.ReleaseGateLease(lease)
			assert.Equal(t, 0, tool.gateEntryCount())
		})
	}
}

func TestCallWithGateLease_CanceledContextLeavesLeaseOwned(t *testing.T) {
	client := newControllableImageGenClient(testGenerationResult(1), nil)
	tool, _ := newGateTestTool(t, client)
	parent, chatID := testRequestContext(204)
	lease, err := tool.AcquireGateLease(chatID)
	require.NoError(t, err)
	t.Cleanup(func() {
		close(client.release)
		tool.ReleaseGateLease(lease)
		waitForGateFree(t, tool, chatID)
	})
	ctx, cancel := context.WithCancel(parent)
	cancel()

	accepted := false
	message, err := tool.CallWithGateLease(ctx, lease, mustJSON(t, map[string]any{"prompt": "valid"}), func() {
		accepted = true
	})
	require.ErrorIs(t, err, context.Canceled)
	assert.Contains(t, err.Error(), "retry")
	assert.Empty(t, message)
	assert.False(t, accepted)
	assert.True(t, tool.gate.owns(lease))
	assert.Zero(t, client.callCount())
}

func TestCallWithGateLease_NilAndNonOwnedLeaseRejected(t *testing.T) {
	ctx, chatID := testRequestContext(205)
	args := mustJSON(t, map[string]any{"prompt": "valid"})

	t.Run("nil lease", func(t *testing.T) {
		mock := &mockImageGenClient{}
		tool, _ := newAsyncTestTool(t, mock)
		accepted := false

		_, err := tool.CallWithGateLease(ctx, nil, args, func() { accepted = true })
		require.Error(t, err)
		assert.Contains(t, err.Error(), "no chat generation lease")
		assert.False(t, accepted)
		assert.Equal(t, 0, mock.callCount())
		assert.Equal(t, 0, tool.gateEntryCount())
	})

	t.Run("released lease", func(t *testing.T) {
		mock := &mockImageGenClient{}
		tool, _ := newAsyncTestTool(t, mock)
		lease, err := tool.AcquireGateLease(chatID)
		require.NoError(t, err)
		tool.ReleaseGateLease(lease)
		accepted := false

		_, err = tool.CallWithGateLease(ctx, lease, args, func() { accepted = true })
		require.Error(t, err)
		assert.Contains(t, err.Error(), "no longer owns")
		assert.Contains(t, err.Error(), "wait")
		assert.False(t, accepted)
		assert.Equal(t, 0, mock.callCount())
		assert.Equal(t, 0, tool.gateEntryCount())
	})

	t.Run("zero-value lease", func(t *testing.T) {
		mock := &mockImageGenClient{}
		tool, _ := newAsyncTestTool(t, mock)
		_, err := tool.CallWithGateLease(ctx, &GateLease{}, args, nil)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "no longer owns")
		assert.Equal(t, 0, mock.callCount())
		assert.Equal(t, 0, tool.gateEntryCount())
	})

	t.Run("transferred lease", func(t *testing.T) {
		client := newControllableImageGenClient(testGenerationResult(1), nil)
		tool, _ := newGateTestTool(t, client)
		runLease, err := tool.AcquireGateLease(chatID)
		require.NoError(t, err)

		_, err = tool.CallWithGateLease(ctx, runLease, args, nil)
		require.NoError(t, err)
		client.waitStarted(t)

		accepted := false
		_, err = tool.CallWithGateLease(ctx, runLease, args, func() { accepted = true })
		require.Error(t, err)
		assert.Contains(t, err.Error(), "no longer owns")
		assert.False(t, accepted)
		assert.Equal(t, 1, client.callCount())
		assert.True(t, tool.gateHeld(chatID))

		close(client.release)
		waitForGateFree(t, tool, chatID)
		assert.Equal(t, 0, tool.gateEntryCount())
	})
}

func TestCallWithGateLease_GenerationReleasesRotatedToken(t *testing.T) {
	tests := []struct {
		name             string
		result           GenerationResult
		genErr           error
		wantOutputs      int
		wantInputNotices int
	}{
		{
			name:        "success",
			result:      testGenerationResult(1),
			wantOutputs: 1,
		},
		{
			name:             "provider failure",
			genErr:           &ProviderError{Outcome: OutcomeRejected, StatusCode: 400, Message: "rejected"},
			wantInputNotices: 1,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			client := newControllableImageGenClient(tt.result, tt.genErr)
			tool, source := newGateTestTool(t, client)
			ctx, chatID := testRequestContext(206)
			runLease, err := tool.AcquireGateLease(chatID)
			require.NoError(t, err)

			message, err := tool.CallWithGateLease(ctx, runLease, mustJSON(t, map[string]any{"prompt": "releases"}), nil)
			require.NoError(t, err)
			assert.Equal(t, acceptanceMessage, message)
			client.waitStarted(t)
			rotated, held := tool.gateToken(chatID)
			require.True(t, held)
			assert.NotEqual(t, runLease.token, rotated)

			close(client.release)
			waitForGateFree(t, tool, chatID)
			assert.Equal(t, 0, tool.gateEntryCount())

			chatQueue := source.GetChatQueue(chatID)
			assert.Equal(t, tt.wantOutputs, chatQueue.Outputs.Size())
			if tt.wantInputNotices > 0 {
				waitForQueueSize(t, chatQueue.Inputs, tt.wantInputNotices)
				notices := drainQueue(t, chatQueue.Inputs)
				require.Len(t, notices, 1)
				assert.Equal(t, models.MsgTypeToolNotice, notices[0].MsgType)
				assert.Contains(t, notices[0].Msg.Text, string(OutcomeRejected))
			}
		})
	}
}

func TestCall_ValidationPrecedesBusyCheck(t *testing.T) {
	tool, _ := newAsyncTestTool(t, &mockImageGenClient{})
	ctx, chatID := testRequestContext(207)
	heldLease, err := tool.AcquireGateLease(chatID)
	require.NoError(t, err)
	tokenBefore, held := tool.gateToken(chatID)
	require.True(t, held)

	_, err = tool.Call(ctx, "not-json")
	require.Error(t, err)
	assert.NotErrorIs(t, err, ErrGenerationInProgress)
	assert.Contains(t, err.Error(), "JSON")

	_, err = tool.Call(ctx, mustJSON(t, map[string]any{"prompt": ""}))
	require.Error(t, err)
	assert.ErrorIs(t, err, ErrInvalidPrompt)
	assert.NotErrorIs(t, err, ErrGenerationInProgress)

	tokenAfter, held := tool.gateToken(chatID)
	require.True(t, held)
	assert.Equal(t, tokenBefore, tokenAfter, "validation errors must not touch the held gate")
	assert.Equal(t, heldLease.token, tokenAfter)

	tool.ReleaseGateLease(heldLease)
	assert.Equal(t, 0, tool.gateEntryCount())
}
