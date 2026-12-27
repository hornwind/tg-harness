package shell

import (
	"context"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"reflect"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
)

type criTestRPCRecord struct {
	Deadline    time.Time
	HasDeadline bool
	Request     any
}

type criTestRecorder struct {
	mu        sync.Mutex
	records   map[string]criTestRPCRecord
	counts    map[string]int
	rpcErrors map[string]error
	blocked   map[string]bool

	imageStatusResponse    *runtimeapi.ImageStatusResponse
	pullImageResponse      *runtimeapi.PullImageResponse
	runPodSandboxResponse  *runtimeapi.RunPodSandboxResponse
	sandboxStatusResponse  *runtimeapi.PodSandboxStatusResponse
	listSandboxResponse    *runtimeapi.ListPodSandboxResponse
	createContainerResp    *runtimeapi.CreateContainerResponse
	listContainersResponse *runtimeapi.ListContainersResponse
	containerStatusResp    *runtimeapi.ContainerStatusResponse
	execResponse           *runtimeapi.ExecResponse
}

func newCRITestRecorder() *criTestRecorder {
	return &criTestRecorder{
		records:   make(map[string]criTestRPCRecord),
		counts:    make(map[string]int),
		rpcErrors: make(map[string]error),
		blocked:   make(map[string]bool),
	}
}

func (r *criTestRecorder) record(ctx context.Context, method string, request any) error {
	deadline, hasDeadline := ctx.Deadline()
	r.mu.Lock()
	r.counts[method]++
	r.records[method] = criTestRPCRecord{
		Deadline:    deadline,
		HasDeadline: hasDeadline,
		Request:     request,
	}
	blocked := r.blocked[method]
	rpcErr := r.rpcErrors[method]
	r.mu.Unlock()
	if blocked {
		<-ctx.Done()
		return status.FromContextError(ctx.Err()).Err()
	}
	return rpcErr
}

func (r *criTestRecorder) setResponse(method string, response any) {
	r.mu.Lock()
	defer r.mu.Unlock()
	switch method {
	case "ImageStatus":
		r.imageStatusResponse = response.(*runtimeapi.ImageStatusResponse)
	case "PullImage":
		r.pullImageResponse = response.(*runtimeapi.PullImageResponse)
	case "RunPodSandbox":
		r.runPodSandboxResponse = response.(*runtimeapi.RunPodSandboxResponse)
	case "PodSandboxStatus":
		r.sandboxStatusResponse = response.(*runtimeapi.PodSandboxStatusResponse)
	case "ListPodSandbox":
		r.listSandboxResponse = response.(*runtimeapi.ListPodSandboxResponse)
	case "CreateContainer":
		r.createContainerResp = response.(*runtimeapi.CreateContainerResponse)
	case "ListContainers":
		r.listContainersResponse = response.(*runtimeapi.ListContainersResponse)
	case "ContainerStatus":
		r.containerStatusResp = response.(*runtimeapi.ContainerStatusResponse)
	case "Exec":
		r.execResponse = response.(*runtimeapi.ExecResponse)
	}
}

func (r *criTestRecorder) setError(method string, err error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.rpcErrors[method] = err
}

func (r *criTestRecorder) setImageStatusBlocked(blocked bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.blocked["ImageStatus"] = blocked
}

func (r *criTestRecorder) imageStatusCount() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.counts["ImageStatus"]
}

func (r *criTestRecorder) recordFor(t *testing.T, method string) criTestRPCRecord {
	t.Helper()
	r.mu.Lock()
	defer r.mu.Unlock()
	record, exists := r.records[method]
	require.True(t, exists, "missing record for %s", method)
	return record
}

func (r *criTestRecorder) imageStatus() *runtimeapi.ImageStatusResponse {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.imageStatusResponse == nil {
		return &runtimeapi.ImageStatusResponse{}
	}
	return r.imageStatusResponse
}

func (r *criTestRecorder) pullImage() *runtimeapi.PullImageResponse {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.pullImageResponse == nil {
		return &runtimeapi.PullImageResponse{}
	}
	return r.pullImageResponse
}

func (r *criTestRecorder) runPodSandbox() *runtimeapi.RunPodSandboxResponse {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.runPodSandboxResponse == nil {
		return &runtimeapi.RunPodSandboxResponse{}
	}
	return r.runPodSandboxResponse
}

func (r *criTestRecorder) sandboxStatus() *runtimeapi.PodSandboxStatusResponse {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.sandboxStatusResponse == nil {
		return &runtimeapi.PodSandboxStatusResponse{}
	}
	return r.sandboxStatusResponse
}

func (r *criTestRecorder) listSandbox() *runtimeapi.ListPodSandboxResponse {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.listSandboxResponse == nil {
		return &runtimeapi.ListPodSandboxResponse{}
	}
	return r.listSandboxResponse
}

func (r *criTestRecorder) createContainer() *runtimeapi.CreateContainerResponse {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.createContainerResp == nil {
		return &runtimeapi.CreateContainerResponse{}
	}
	return r.createContainerResp
}

func (r *criTestRecorder) listContainers() *runtimeapi.ListContainersResponse {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.listContainersResponse == nil {
		return &runtimeapi.ListContainersResponse{}
	}
	return r.listContainersResponse
}

func (r *criTestRecorder) containerStatus() *runtimeapi.ContainerStatusResponse {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.containerStatusResp == nil {
		return &runtimeapi.ContainerStatusResponse{}
	}
	return r.containerStatusResp
}

func (r *criTestRecorder) exec() *runtimeapi.ExecResponse {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.execResponse == nil {
		return &runtimeapi.ExecResponse{}
	}
	return r.execResponse
}

type criTestRuntimeServer struct {
	runtimeapi.UnimplementedRuntimeServiceServer
	recorder *criTestRecorder
}

func (s *criTestRuntimeServer) RunPodSandbox(ctx context.Context, req *runtimeapi.RunPodSandboxRequest) (*runtimeapi.RunPodSandboxResponse, error) {
	if err := s.recorder.record(ctx, "RunPodSandbox", req); err != nil {
		return nil, err
	}
	return s.recorder.runPodSandbox(), nil
}

func (s *criTestRuntimeServer) RemovePodSandbox(ctx context.Context, req *runtimeapi.RemovePodSandboxRequest) (*runtimeapi.RemovePodSandboxResponse, error) {
	if err := s.recorder.record(ctx, "RemovePodSandbox", req); err != nil {
		return nil, err
	}
	return &runtimeapi.RemovePodSandboxResponse{}, nil
}

func (s *criTestRuntimeServer) PodSandboxStatus(ctx context.Context, req *runtimeapi.PodSandboxStatusRequest) (*runtimeapi.PodSandboxStatusResponse, error) {
	if err := s.recorder.record(ctx, "PodSandboxStatus", req); err != nil {
		return nil, err
	}
	return s.recorder.sandboxStatus(), nil
}

func (s *criTestRuntimeServer) ListPodSandbox(ctx context.Context, req *runtimeapi.ListPodSandboxRequest) (*runtimeapi.ListPodSandboxResponse, error) {
	if err := s.recorder.record(ctx, "ListPodSandbox", req); err != nil {
		return nil, err
	}
	return s.recorder.listSandbox(), nil
}

func (s *criTestRuntimeServer) CreateContainer(ctx context.Context, req *runtimeapi.CreateContainerRequest) (*runtimeapi.CreateContainerResponse, error) {
	if err := s.recorder.record(ctx, "CreateContainer", req); err != nil {
		return nil, err
	}
	return s.recorder.createContainer(), nil
}

func (s *criTestRuntimeServer) StartContainer(ctx context.Context, req *runtimeapi.StartContainerRequest) (*runtimeapi.StartContainerResponse, error) {
	if err := s.recorder.record(ctx, "StartContainer", req); err != nil {
		return nil, err
	}
	return &runtimeapi.StartContainerResponse{}, nil
}

func (s *criTestRuntimeServer) RemoveContainer(ctx context.Context, req *runtimeapi.RemoveContainerRequest) (*runtimeapi.RemoveContainerResponse, error) {
	if err := s.recorder.record(ctx, "RemoveContainer", req); err != nil {
		return nil, err
	}
	return &runtimeapi.RemoveContainerResponse{}, nil
}

func (s *criTestRuntimeServer) ListContainers(ctx context.Context, req *runtimeapi.ListContainersRequest) (*runtimeapi.ListContainersResponse, error) {
	if err := s.recorder.record(ctx, "ListContainers", req); err != nil {
		return nil, err
	}
	return s.recorder.listContainers(), nil
}

func (s *criTestRuntimeServer) ContainerStatus(ctx context.Context, req *runtimeapi.ContainerStatusRequest) (*runtimeapi.ContainerStatusResponse, error) {
	if err := s.recorder.record(ctx, "ContainerStatus", req); err != nil {
		return nil, err
	}
	return s.recorder.containerStatus(), nil
}

func (s *criTestRuntimeServer) Exec(ctx context.Context, req *runtimeapi.ExecRequest) (*runtimeapi.ExecResponse, error) {
	if err := s.recorder.record(ctx, "Exec", req); err != nil {
		return nil, err
	}
	return s.recorder.exec(), nil
}

type criTestImageServer struct {
	runtimeapi.UnimplementedImageServiceServer
	recorder *criTestRecorder
}

func (s *criTestImageServer) ImageStatus(ctx context.Context, req *runtimeapi.ImageStatusRequest) (*runtimeapi.ImageStatusResponse, error) {
	if err := s.recorder.record(ctx, "ImageStatus", req); err != nil {
		return nil, err
	}
	return s.recorder.imageStatus(), nil
}

func (s *criTestImageServer) PullImage(ctx context.Context, req *runtimeapi.PullImageRequest) (*runtimeapi.PullImageResponse, error) {
	if err := s.recorder.record(ctx, "PullImage", req); err != nil {
		return nil, err
	}
	return s.recorder.pullImage(), nil
}

func startCRITestServer(t *testing.T) (string, *criTestRecorder) {
	t.Helper()
	dir, err := os.MkdirTemp("", "cri-client-test-*")
	require.NoError(t, err)
	t.Cleanup(func() {
		_ = os.RemoveAll(dir)
	})
	socketPath := filepath.Join(dir, "runtime.sock")
	listener, err := net.Listen("unix", socketPath)
	require.NoError(t, err)
	recorder := newCRITestRecorder()
	server := grpc.NewServer()
	runtimeapi.RegisterRuntimeServiceServer(server, &criTestRuntimeServer{recorder: recorder})
	runtimeapi.RegisterImageServiceServer(server, &criTestImageServer{recorder: recorder})
	serveDone := make(chan error, 1)
	go func() {
		serveDone <- server.Serve(listener)
	}()
	t.Cleanup(func() {
		server.Stop()
		_ = listener.Close()
		select {
		case serveErr := <-serveDone:
			if serveErr != nil && !errors.Is(serveErr, grpc.ErrServerStopped) {
				t.Errorf("CRI test gRPC server stopped with error: %v", serveErr)
			}
		case <-time.After(2 * time.Second):
			t.Errorf("CRI test gRPC server did not stop")
		}
	})
	return fmt.Sprintf("unix://%s", socketPath), recorder
}

func TestCRIClientEndpointValidation(t *testing.T) {
	invalidEndpoints := []string{
		"",
		"tcp://127.0.0.1:1234",
		"unix://relative",
		"unix://localhost/run/cri.sock",
		"unix:/run/cri.sock",
		"unix://user@/run/cri.sock",
		"unix:///run/cri.sock?token=sentinel",
		"unix:///run/cri.sock#fragment",
		"unix://",
		"unix:///run/cri\x00.sock",
		"unix:///run/cri%00.sock",
	}
	for _, endpoint := range invalidEndpoints {
		t.Run(fmt.Sprintf("rejects %q", endpoint), func(t *testing.T) {
			client, err := newCRIClient(endpoint)
			require.Error(t, err)
			assert.Nil(t, client)
			assert.Contains(t, err.Error(), "shell.cri.runtimeEndpoint")
			assert.Contains(t, err.Error(), "unix:///")
			if endpoint != "" && endpoint != "unix://" {
				assert.NotContains(t, err.Error(), endpoint)
			}
		})
	}

	t.Run("accepts lazy client and closes idempotently", func(t *testing.T) {
		client, err := newCRIClient("unix:///nonexistent/cri-runtime.sock")
		require.NoError(t, err)
		require.NotNil(t, client)
		require.NoError(t, client.Close())
		require.NoError(t, client.Close())
	})
}

func TestCRIClientRPCMapping(t *testing.T) {
	endpoint, recorder := startCRITestServer(t)
	client, err := newCRIClient(endpoint)
	require.NoError(t, err)
	t.Cleanup(func() {
		_ = client.Close()
	})
	ctx := t.Context()

	recorder.setResponse("ImageStatus", &runtimeapi.ImageStatusResponse{
		Image: &runtimeapi.Image{Id: "image-id"},
	})
	image, err := client.ImageStatus(ctx, "repo/image:tag")
	require.NoError(t, err)
	require.NotNil(t, image)
	assert.Equal(t, "image-id", image.Id)
	imageStatusRequest := recorder.recordFor(t, "ImageStatus").Request.(*runtimeapi.ImageStatusRequest)
	assert.Equal(t, "repo/image:tag", imageStatusRequest.GetImage().GetImage())

	recorder.setResponse("ImageStatus", &runtimeapi.ImageStatusResponse{})
	absentImage, err := client.ImageStatus(ctx, "repo/missing:tag")
	require.NoError(t, err)
	assert.Nil(t, absentImage)

	recorder.setResponse("PullImage", &runtimeapi.PullImageResponse{ImageRef: "sha256:abc"})
	imageRef, err := client.PullImage(ctx, "repo/image:tag")
	require.NoError(t, err)
	assert.Equal(t, "sha256:abc", imageRef)
	pullRequest := recorder.recordFor(t, "PullImage").Request.(*runtimeapi.PullImageRequest)
	assert.Equal(t, "repo/image:tag", pullRequest.GetImage().GetImage())
	assert.Nil(t, pullRequest.Auth)

	sandboxConfig := &runtimeapi.PodSandboxConfig{
		Metadata: &runtimeapi.PodSandboxMetadata{Name: "sandbox-name", Namespace: "tg-harness", Attempt: 1},
		Labels:   map[string]string{"app.kubernetes.io/instance": "bot-1"},
	}
	recorder.setResponse("RunPodSandbox", &runtimeapi.RunPodSandboxResponse{PodSandboxId: "sandbox-1"})
	sandboxID, err := client.RunPodSandbox(ctx, sandboxConfig)
	require.NoError(t, err)
	assert.Equal(t, "sandbox-1", sandboxID)
	runRequest := recorder.recordFor(t, "RunPodSandbox").Request.(*runtimeapi.RunPodSandboxRequest)
	assert.Equal(t, "sandbox-name", runRequest.GetConfig().GetMetadata().GetName())
	assert.Equal(t, "bot-1", runRequest.GetConfig().GetLabels()["app.kubernetes.io/instance"])

	require.NoError(t, client.RemovePodSandbox(ctx, "sandbox-1"))
	removeSandboxRequest := recorder.recordFor(t, "RemovePodSandbox").Request.(*runtimeapi.RemovePodSandboxRequest)
	assert.Equal(t, "sandbox-1", removeSandboxRequest.PodSandboxId)

	recorder.setResponse("PodSandboxStatus", &runtimeapi.PodSandboxStatusResponse{
		Status: &runtimeapi.PodSandboxStatus{Id: "sandbox-1"},
	})
	sandboxStatus, err := client.PodSandboxStatus(ctx, "sandbox-1")
	require.NoError(t, err)
	require.NotNil(t, sandboxStatus)
	assert.Equal(t, "sandbox-1", sandboxStatus.Id)
	sandboxStatusRequest := recorder.recordFor(t, "PodSandboxStatus").Request.(*runtimeapi.PodSandboxStatusRequest)
	assert.Equal(t, "sandbox-1", sandboxStatusRequest.PodSandboxId)

	selector := map[string]string{
		"app.kubernetes.io/managed-by": "tg-harness",
		"app.kubernetes.io/instance":   "bot-1",
	}
	recorder.setResponse("ListPodSandbox", &runtimeapi.ListPodSandboxResponse{
		Items: []*runtimeapi.PodSandbox{{Id: "sandbox-1"}},
	})
	sandboxes, err := client.ListPodSandboxes(ctx, selector)
	require.NoError(t, err)
	require.Len(t, sandboxes, 1)
	assert.Equal(t, "sandbox-1", sandboxes[0].Id)
	listSandboxRequest := recorder.recordFor(t, "ListPodSandbox").Request.(*runtimeapi.ListPodSandboxRequest)
	require.NotNil(t, listSandboxRequest.Filter)
	assert.Equal(t, selector, listSandboxRequest.Filter.LabelSelector)
	assert.Nil(t, listSandboxRequest.Filter.State)
	assert.Empty(t, listSandboxRequest.Filter.Id)

	containerConfig := &runtimeapi.ContainerConfig{
		Metadata: &runtimeapi.ContainerMetadata{Name: "shell", Attempt: 1},
		Image:    &runtimeapi.ImageSpec{Image: "repo/image:tag"},
	}
	recorder.setResponse("CreateContainer", &runtimeapi.CreateContainerResponse{ContainerId: "container-1"})
	containerID, err := client.CreateContainer(ctx, "sandbox-1", containerConfig, sandboxConfig)
	require.NoError(t, err)
	assert.Equal(t, "container-1", containerID)
	createRequest := recorder.recordFor(t, "CreateContainer").Request.(*runtimeapi.CreateContainerRequest)
	assert.Equal(t, "sandbox-1", createRequest.PodSandboxId)
	assert.Equal(t, "shell", createRequest.GetConfig().GetMetadata().GetName())
	assert.Equal(t, "repo/image:tag", createRequest.GetConfig().GetImage().GetImage())
	assert.Equal(t, "sandbox-name", createRequest.GetSandboxConfig().GetMetadata().GetName())

	require.NoError(t, client.StartContainer(ctx, "container-1"))
	startRequest := recorder.recordFor(t, "StartContainer").Request.(*runtimeapi.StartContainerRequest)
	assert.Equal(t, "container-1", startRequest.ContainerId)

	require.NoError(t, client.RemoveContainer(ctx, "container-1"))
	removeContainerRequest := recorder.recordFor(t, "RemoveContainer").Request.(*runtimeapi.RemoveContainerRequest)
	assert.Equal(t, "container-1", removeContainerRequest.ContainerId)

	recorder.setResponse("ListContainers", &runtimeapi.ListContainersResponse{
		Containers: []*runtimeapi.Container{{Id: "container-1"}},
	})
	containers, err := client.ListContainers(ctx, "sandbox-1")
	require.NoError(t, err)
	require.Len(t, containers, 1)
	assert.Equal(t, "container-1", containers[0].Id)
	listContainersRequest := recorder.recordFor(t, "ListContainers").Request.(*runtimeapi.ListContainersRequest)
	require.NotNil(t, listContainersRequest.Filter)
	assert.Equal(t, "sandbox-1", listContainersRequest.Filter.PodSandboxId)
	assert.Nil(t, listContainersRequest.Filter.State)
	assert.Empty(t, listContainersRequest.Filter.Id)
	assert.Empty(t, listContainersRequest.Filter.LabelSelector)

	recorder.setResponse("ContainerStatus", &runtimeapi.ContainerStatusResponse{
		Status: &runtimeapi.ContainerStatus{Id: "container-1"},
	})
	containerStatus, err := client.ContainerStatus(ctx, "container-1")
	require.NoError(t, err)
	require.NotNil(t, containerStatus)
	assert.Equal(t, "container-1", containerStatus.Id)
	containerStatusRequest := recorder.recordFor(t, "ContainerStatus").Request.(*runtimeapi.ContainerStatusRequest)
	assert.Equal(t, "container-1", containerStatusRequest.ContainerId)

	recorder.setResponse("Exec", &runtimeapi.ExecResponse{Url: "http://127.0.0.1:43210/exec/abc"})
	execURL, err := client.Exec(ctx, "container-1", []string{"bash", "-c", "printf hi"})
	require.NoError(t, err)
	assert.Equal(t, "http://127.0.0.1:43210/exec/abc", execURL)
	execRequest := recorder.recordFor(t, "Exec").Request.(*runtimeapi.ExecRequest)
	assert.Equal(t, "container-1", execRequest.ContainerId)
	assert.Equal(t, []string{"bash", "-c", "printf hi"}, execRequest.Cmd)
	assert.False(t, execRequest.Tty)
	assert.False(t, execRequest.Stdin)
	assert.True(t, execRequest.Stdout)
	assert.True(t, execRequest.Stderr)
}

func TestCRIClientNoExecSync(t *testing.T) {
	interfaceType := reflect.TypeFor[criClient]()
	_, hasExecSync := interfaceType.MethodByName("ExecSync")
	assert.False(t, hasExecSync)
	clientType := reflect.TypeFor[*criGRPCClient]()
	_, concreteHasExecSync := clientType.MethodByName("ExecSync")
	assert.False(t, concreteHasExecSync)
}

func TestCRIClientRPCErrorSanitization(t *testing.T) {
	endpoint, recorder := startCRITestServer(t)
	client, err := newCRIClient(endpoint)
	require.NoError(t, err)
	t.Cleanup(func() {
		_ = client.Close()
	})
	recorder.setError("ImageStatus", status.Error(codes.Unavailable, fmt.Sprintf("runtime socket %s failed", endpoint)))
	_, err = client.ImageStatus(t.Context(), "repo/image:tag")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "image status lookup")
	assert.Contains(t, err.Error(), "unavailable")
	assert.Contains(t, err.Error(), "shell.cri.runtimeEndpoint")
	assert.NotContains(t, err.Error(), endpoint)
	assert.NotContains(t, err.Error(), "runtime.sock")
}

func TestCRIClientRPCDeadlinesAndCallerContext(t *testing.T) {
	endpoint, recorder := startCRITestServer(t)
	client, err := newCRIClient(endpoint)
	require.NoError(t, err)
	t.Cleanup(func() {
		_ = client.Close()
	})
	ctx := t.Context()

	require.NotNil(t, ctx)
	_, err = client.ImageStatus(ctx, "image")
	require.NoError(t, err)
	_, err = client.PullImage(ctx, "image")
	require.NoError(t, err)
	_, err = client.RunPodSandbox(ctx, &runtimeapi.PodSandboxConfig{})
	require.NoError(t, err)
	require.NoError(t, client.RemovePodSandbox(ctx, "sandbox"))
	_, err = client.PodSandboxStatus(ctx, "sandbox")
	require.NoError(t, err)
	_, err = client.ListPodSandboxes(ctx, map[string]string{"a": "b"})
	require.NoError(t, err)
	_, err = client.CreateContainer(ctx, "sandbox", &runtimeapi.ContainerConfig{}, &runtimeapi.PodSandboxConfig{})
	require.NoError(t, err)
	require.NoError(t, client.StartContainer(ctx, "container"))
	require.NoError(t, client.RemoveContainer(ctx, "container"))
	_, err = client.ListContainers(ctx, "sandbox")
	require.NoError(t, err)
	_, err = client.ContainerStatus(ctx, "container")
	require.NoError(t, err)
	_, err = client.Exec(ctx, "container", []string{"true"})
	require.NoError(t, err)

	for _, method := range []string{
		"ImageStatus",
		"RunPodSandbox",
		"RemovePodSandbox",
		"PodSandboxStatus",
		"ListPodSandbox",
		"CreateContainer",
		"StartContainer",
		"RemoveContainer",
		"ListContainers",
		"ContainerStatus",
		"Exec",
	} {
		record := recorder.recordFor(t, method)
		require.True(t, record.HasDeadline, "%s did not receive a deadline", method)
		remaining := time.Until(record.Deadline)
		assert.Greater(t, remaining, 20*time.Second, "%s deadline too short", method)
		assert.LessOrEqual(t, remaining, criManagementRPCTimeout+2*time.Second, "%s deadline too long", method)
	}
	pullRecord := recorder.recordFor(t, "PullImage")
	require.True(t, pullRecord.HasDeadline)
	pullRemaining := time.Until(pullRecord.Deadline)
	assert.Greater(t, pullRemaining, 4*time.Minute)
	assert.LessOrEqual(t, pullRemaining, criImagePullTimeout+2*time.Second)

	t.Run("shorter caller deadline is preserved", func(t *testing.T) {
		recorder.setImageStatusBlocked(true)
		defer recorder.setImageStatusBlocked(false)
		shortCtx, cancel := context.WithTimeout(t.Context(), 120*time.Millisecond)
		defer cancel()
		start := time.Now()
		_, deadlineErr := client.ImageStatus(shortCtx, "blocked-image")
		elapsed := time.Since(start)
		require.Error(t, deadlineErr)
		assert.Less(t, elapsed, 2*time.Second)
		assert.ErrorIs(t, deadlineErr, context.DeadlineExceeded)
		record := recorder.recordFor(t, "ImageStatus")
		require.True(t, record.HasDeadline)
		deadlineOffset := record.Deadline.Sub(start)
		assert.LessOrEqual(t, deadlineOffset, 500*time.Millisecond)
		assert.Greater(t, deadlineOffset, 0*time.Second)
	})

	t.Run("cancellation during RPC is preserved", func(t *testing.T) {
		recorder.setImageStatusBlocked(true)
		defer recorder.setImageStatusBlocked(false)
		before := recorder.imageStatusCount()
		cancelCtx, cancel := context.WithCancel(t.Context())
		type callResult struct {
			err error
		}
		done := make(chan callResult, 1)
		go func() {
			_, err := client.ImageStatus(cancelCtx, "canceled-image")
			done <- callResult{err: err}
		}()
		deadline := time.Now().Add(2 * time.Second)
		for recorder.imageStatusCount() <= before && time.Now().Before(deadline) {
			time.Sleep(5 * time.Millisecond)
		}
		require.Greater(t, recorder.imageStatusCount(), before, "RPC did not reach server before cancellation")
		cancel()
		var result callResult
		select {
		case result = <-done:
		case <-time.After(2 * time.Second):
			t.Fatal("ImageStatus did not return after cancellation")
		}
		require.Error(t, result.err)
		assert.ErrorIs(t, result.err, context.Canceled)
	})

	t.Run("pre-canceled context does not call RPC", func(t *testing.T) {
		before := recorder.imageStatusCount()
		canceledCtx, cancel := context.WithCancel(t.Context())
		cancel()
		_, cancelErr := client.ImageStatus(canceledCtx, "image")
		require.Error(t, cancelErr)
		assert.ErrorIs(t, cancelErr, context.Canceled)
		assert.Equal(t, before, recorder.imageStatusCount())
	})
}

type criTestDeadlineOnlyContext struct {
	deadline time.Time
}

func (c criTestDeadlineOnlyContext) Deadline() (time.Time, bool) { return c.deadline, true }
func (criTestDeadlineOnlyContext) Done() <-chan struct{}         { return nil }
func (criTestDeadlineOnlyContext) Err() error                    { return nil }
func (criTestDeadlineOnlyContext) Value(any) any                 { return nil }

func TestCRICallerContextError(t *testing.T) {
	now := time.Now()
	deadlineRPCErr := status.Error(codes.DeadlineExceeded, "stream terminated by RST_STREAM with error code: CANCEL")
	canceledCtx, cancelCanceled := context.WithCancel(t.Context())
	cancelCanceled()
	expiredCtx, cancelExpired := context.WithDeadline(t.Context(), now.Add(-time.Second))
	defer cancelExpired()
	<-expiredCtx.Done()

	cases := []struct {
		name         string
		ctx          context.Context
		callDeadline time.Time
		err          error
		want         error
	}{
		{
			name:         "racing caller deadline with nil context error",
			ctx:          criTestDeadlineOnlyContext{deadline: now.Add(-time.Second)},
			callDeadline: now.Add(-time.Second),
			err:          deadlineRPCErr,
			want:         context.DeadlineExceeded,
		},
		{
			name:         "caller deadline already visible",
			ctx:          expiredCtx,
			callDeadline: now.Add(-time.Second),
			err:          deadlineRPCErr,
			want:         context.DeadlineExceeded,
		},
		{
			name:         "internal RPC timeout with no caller deadline",
			ctx:          context.Background(),
			callDeadline: now.Add(criManagementRPCTimeout),
			err:          deadlineRPCErr,
			want:         nil,
		},
		{
			name:         "internal RPC timeout before later caller deadline",
			ctx:          criTestDeadlineOnlyContext{deadline: now.Add(time.Hour)},
			callDeadline: now.Add(criManagementRPCTimeout),
			err:          deadlineRPCErr,
			want:         nil,
		},
		{
			name:         "caller deadline has not passed yet",
			ctx:          criTestDeadlineOnlyContext{deadline: now.Add(time.Second)},
			callDeadline: now.Add(time.Second),
			err:          deadlineRPCErr,
			want:         nil,
		},
		{
			name:         "non deadline status with passed caller deadline",
			ctx:          criTestDeadlineOnlyContext{deadline: now.Add(-time.Second)},
			callDeadline: now.Add(-time.Second),
			err:          status.Error(codes.Unavailable, "unavailable"),
			want:         nil,
		},
		{
			name:         "canceled caller context",
			ctx:          canceledCtx,
			callDeadline: time.Time{},
			err:          status.Error(codes.Canceled, "canceled"),
			want:         context.Canceled,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := criCallerContextError(tc.ctx, tc.callDeadline, tc.err)
			if tc.want == nil {
				require.NoError(t, got)
				return
			}
			require.ErrorIs(t, got, tc.want)
		})
	}
}

func TestCRICallResolvesRacingCallerDeadline(t *testing.T) {
	t.Run("passed caller deadline is reported as caller deadline", func(t *testing.T) {
		parent := criTestDeadlineOnlyContext{deadline: time.Now().Add(-time.Second)}
		_, err := criCall[struct{}](
			parent,
			criManagementRPCTimeout,
			"image status lookup",
			newSensitiveRedactor(),
			func(context.Context) (struct{}, error) {
				return struct{}{}, status.Error(codes.DeadlineExceeded, "stream terminated by RST_STREAM with error code: CANCEL")
			},
		)
		require.Error(t, err)
		assert.ErrorIs(t, err, context.DeadlineExceeded)
		assert.Contains(t, err.Error(), "did not complete before the caller deadline")
	})

	t.Run("internal RPC timeout is not reported as caller deadline", func(t *testing.T) {
		parent := criTestDeadlineOnlyContext{deadline: time.Now().Add(time.Hour)}
		_, err := criCall[struct{}](
			parent,
			criManagementRPCTimeout,
			"image status lookup",
			newSensitiveRedactor(),
			func(context.Context) (struct{}, error) {
				return struct{}{}, status.Error(codes.DeadlineExceeded, "deadline exceeded")
			},
		)
		require.Error(t, err)
		assert.NotErrorIs(t, err, context.DeadlineExceeded)
		assert.Contains(t, err.Error(), "exceeded the 30s RPC deadline")
	})
}

func TestCRIClientConnectionFailureTranslated(t *testing.T) {
	dir, err := os.MkdirTemp("", "cri-client-missing-*")
	require.NoError(t, err)
	t.Cleanup(func() {
		_ = os.RemoveAll(dir)
	})
	socketPath := filepath.Join(dir, "missing.sock")
	endpoint := fmt.Sprintf("unix://%s", socketPath)
	client, err := newCRIClient(endpoint)
	require.NoError(t, err)
	t.Cleanup(func() {
		_ = client.Close()
	})
	ctx, cancel := context.WithTimeout(t.Context(), 300*time.Millisecond)
	defer cancel()
	start := time.Now()
	_, err = client.ImageStatus(ctx, "image")
	elapsed := time.Since(start)
	require.Error(t, err)
	assert.Less(t, elapsed, 2*time.Second)
	assert.Contains(t, err.Error(), "CRI image status lookup")
	assert.NotContains(t, err.Error(), endpoint)
	assert.NotContains(t, err.Error(), "missing.sock")
}

func TestCRIDeadlineConstantValues(t *testing.T) {
	assert.Equal(t, 30*time.Second, criManagementRPCTimeout)
	assert.Equal(t, 5*time.Minute, criImagePullTimeout)
	assert.Equal(t, 15*time.Second, criStreamEstablishTimeout)
	assert.Equal(t, 60*time.Second, criProbeAttemptTimeout)
	assert.Equal(t, 60*time.Second, criStartupAttemptTimeout)
	assert.Equal(t, 30*time.Second, criBackgroundControlTimeout)
}
