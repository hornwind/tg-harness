package shell

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
)

const (
	criManagementRPCTimeout     = 30 * time.Second
	criImagePullTimeout         = 5 * time.Minute
	criStreamEstablishTimeout   = 15 * time.Second
	criProbeAttemptTimeout      = 60 * time.Second
	criStartupAttemptTimeout    = 60 * time.Second
	criBackgroundControlTimeout = 30 * time.Second
)

type criClient interface {
	ImageStatus(ctx context.Context, image string) (*runtimeapi.Image, error)
	PullImage(ctx context.Context, image string) (string, error)
	RunPodSandbox(ctx context.Context, cfg *runtimeapi.PodSandboxConfig) (string, error)
	RemovePodSandbox(ctx context.Context, id string) error
	PodSandboxStatus(ctx context.Context, id string) (*runtimeapi.PodSandboxStatus, error)
	ListPodSandboxes(ctx context.Context, labelSelector map[string]string) ([]*runtimeapi.PodSandbox, error)
	CreateContainer(ctx context.Context, sandboxID string, cfg *runtimeapi.ContainerConfig, sandboxCfg *runtimeapi.PodSandboxConfig) (string, error)
	StartContainer(ctx context.Context, id string) error
	RemoveContainer(ctx context.Context, id string) error
	ListContainers(ctx context.Context, sandboxID string) ([]*runtimeapi.Container, error)
	ContainerStatus(ctx context.Context, id string) (*runtimeapi.ContainerStatus, error)
	Exec(ctx context.Context, containerID string, argv []string) (string, error)
	Close() error
}

var _ criClient = (*criGRPCClient)(nil)

func newCRIClient(endpoint string) (criClient, error) {
	if err := validateCRIEndpoint(endpoint); err != nil {
		return nil, err
	}
	parsed, err := url.Parse(endpoint)
	if err != nil {
		return nil, newCRIEndpointConfigError()
	}
	redactor := newEndpointRedactor(endpoint, parsed)
	conn, err := grpc.NewClient(endpoint, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		return nil, fmt.Errorf(
			"could not initialize the CRI gRPC client: %s; verify shell.cri.runtimeEndpoint points to a valid Unix socket and retry",
			redactor.Redact(err.Error()),
		)
	}
	return &criGRPCClient{
		conn:     conn,
		runtime:  runtimeapi.NewRuntimeServiceClient(conn),
		image:    runtimeapi.NewImageServiceClient(conn),
		redactor: redactor,
	}, nil
}

func validateCRIEndpoint(endpoint string) error {
	if strings.ContainsRune(endpoint, 0) || !strings.HasPrefix(endpoint, "unix://") {
		return newCRIEndpointConfigError()
	}
	parsed, err := url.Parse(endpoint)
	if err != nil {
		return newCRIEndpointConfigError()
	}
	if parsed.Scheme != "unix" ||
		parsed.Host != "" ||
		parsed.User != nil ||
		parsed.Opaque != "" ||
		parsed.RawQuery != "" ||
		parsed.Fragment != "" ||
		strings.ContainsRune(parsed.Path, 0) ||
		parsed.Path == "" ||
		!filepath.IsAbs(parsed.Path) {
		return newCRIEndpointConfigError()
	}
	return nil
}

func newCRIEndpointConfigError() error {
	return errors.New(
		"shell.cri.runtimeEndpoint must be a unix socket URL of the form unix:///absolute/path/to/runtime.sock with an absolute path and an empty host; set shell.cri.runtimeEndpoint to the CRI adapter Unix socket path and retry",
	)
}

type criGRPCClient struct {
	conn     *grpc.ClientConn
	runtime  runtimeapi.RuntimeServiceClient
	image    runtimeapi.ImageServiceClient
	redactor *sensitiveRedactor

	closeOnce sync.Once
	closeErr  error
}

func (c *criGRPCClient) Close() error {
	c.closeOnce.Do(func() {
		if err := c.conn.Close(); err != nil {
			c.closeErr = fmt.Errorf(
				"CRI client close failed: %s; the runtime connection may already be closed",
				c.redactor.Redact(err.Error()),
			)
		}
	})
	return c.closeErr
}

func (c *criGRPCClient) ImageStatus(ctx context.Context, image string) (*runtimeapi.Image, error) {
	resp, err := criCall(
		ctx,
		criManagementRPCTimeout,
		"image status lookup",
		c.redactor,
		func(callCtx context.Context) (*runtimeapi.ImageStatusResponse, error) {
			return c.image.ImageStatus(callCtx, &runtimeapi.ImageStatusRequest{
				Image: &runtimeapi.ImageSpec{Image: image},
			})
		},
	)
	if err != nil {
		return nil, err
	}
	return resp.Image, nil
}

func (c *criGRPCClient) PullImage(ctx context.Context, image string) (string, error) {
	resp, err := criCall(
		ctx,
		criImagePullTimeout,
		"image pull",
		c.redactor,
		func(callCtx context.Context) (*runtimeapi.PullImageResponse, error) {
			return c.image.PullImage(callCtx, &runtimeapi.PullImageRequest{
				Image: &runtimeapi.ImageSpec{Image: image},
			})
		},
	)
	if err != nil {
		return "", err
	}
	return resp.ImageRef, nil
}

func (c *criGRPCClient) RunPodSandbox(ctx context.Context, cfg *runtimeapi.PodSandboxConfig) (string, error) {
	resp, err := criCall(
		ctx,
		criManagementRPCTimeout,
		"pod sandbox creation",
		c.redactor,
		func(callCtx context.Context) (*runtimeapi.RunPodSandboxResponse, error) {
			return c.runtime.RunPodSandbox(callCtx, &runtimeapi.RunPodSandboxRequest{Config: cfg})
		},
	)
	if err != nil {
		return "", err
	}
	return resp.PodSandboxId, nil
}

func (c *criGRPCClient) RemovePodSandbox(ctx context.Context, id string) error {
	return criCallNoResult(
		ctx,
		criManagementRPCTimeout,
		"pod sandbox removal",
		c.redactor,
		func(callCtx context.Context) error {
			_, err := c.runtime.RemovePodSandbox(callCtx, &runtimeapi.RemovePodSandboxRequest{PodSandboxId: id})
			return err
		},
	)
}

func (c *criGRPCClient) PodSandboxStatus(ctx context.Context, id string) (*runtimeapi.PodSandboxStatus, error) {
	resp, err := criCall(
		ctx,
		criManagementRPCTimeout,
		"pod sandbox status lookup",
		c.redactor,
		func(callCtx context.Context) (*runtimeapi.PodSandboxStatusResponse, error) {
			return c.runtime.PodSandboxStatus(callCtx, &runtimeapi.PodSandboxStatusRequest{PodSandboxId: id})
		},
	)
	if err != nil {
		return nil, err
	}
	return resp.Status, nil
}

func (c *criGRPCClient) ListPodSandboxes(ctx context.Context, labelSelector map[string]string) ([]*runtimeapi.PodSandbox, error) {
	resp, err := criCall(
		ctx,
		criManagementRPCTimeout,
		"pod sandbox listing",
		c.redactor,
		func(callCtx context.Context) (*runtimeapi.ListPodSandboxResponse, error) {
			return c.runtime.ListPodSandbox(callCtx, &runtimeapi.ListPodSandboxRequest{
				Filter: &runtimeapi.PodSandboxFilter{LabelSelector: labelSelector},
			})
		},
	)
	if err != nil {
		return nil, err
	}
	return resp.Items, nil
}

func (c *criGRPCClient) CreateContainer(
	ctx context.Context,
	sandboxID string,
	cfg *runtimeapi.ContainerConfig,
	sandboxCfg *runtimeapi.PodSandboxConfig,
) (string, error) {
	resp, err := criCall(
		ctx,
		criManagementRPCTimeout,
		"container creation",
		c.redactor,
		func(callCtx context.Context) (*runtimeapi.CreateContainerResponse, error) {
			return c.runtime.CreateContainer(callCtx, &runtimeapi.CreateContainerRequest{
				PodSandboxId:  sandboxID,
				Config:        cfg,
				SandboxConfig: sandboxCfg,
			})
		},
	)
	if err != nil {
		return "", err
	}
	return resp.ContainerId, nil
}

func (c *criGRPCClient) StartContainer(ctx context.Context, id string) error {
	return criCallNoResult(
		ctx,
		criManagementRPCTimeout,
		"container start",
		c.redactor,
		func(callCtx context.Context) error {
			_, err := c.runtime.StartContainer(callCtx, &runtimeapi.StartContainerRequest{ContainerId: id})
			return err
		},
	)
}

func (c *criGRPCClient) RemoveContainer(ctx context.Context, id string) error {
	// CRI defines removal of a running container as forced removal.
	return criCallNoResult(
		ctx,
		criManagementRPCTimeout,
		"container removal",
		c.redactor,
		func(callCtx context.Context) error {
			_, err := c.runtime.RemoveContainer(callCtx, &runtimeapi.RemoveContainerRequest{ContainerId: id})
			return err
		},
	)
}

func (c *criGRPCClient) ListContainers(ctx context.Context, sandboxID string) ([]*runtimeapi.Container, error) {
	resp, err := criCall(
		ctx,
		criManagementRPCTimeout,
		"container listing",
		c.redactor,
		func(callCtx context.Context) (*runtimeapi.ListContainersResponse, error) {
			return c.runtime.ListContainers(callCtx, &runtimeapi.ListContainersRequest{
				Filter: &runtimeapi.ContainerFilter{PodSandboxId: sandboxID},
			})
		},
	)
	if err != nil {
		return nil, err
	}
	return resp.Containers, nil
}

func (c *criGRPCClient) ContainerStatus(ctx context.Context, id string) (*runtimeapi.ContainerStatus, error) {
	resp, err := criCall(
		ctx,
		criManagementRPCTimeout,
		"container status lookup",
		c.redactor,
		func(callCtx context.Context) (*runtimeapi.ContainerStatusResponse, error) {
			return c.runtime.ContainerStatus(callCtx, &runtimeapi.ContainerStatusRequest{ContainerId: id})
		},
	)
	if err != nil {
		return nil, err
	}
	return resp.Status, nil
}

func (c *criGRPCClient) Exec(ctx context.Context, containerID string, argv []string) (string, error) {
	resp, err := criCall(
		ctx,
		criManagementRPCTimeout,
		"exec session negotiation",
		c.redactor,
		func(callCtx context.Context) (*runtimeapi.ExecResponse, error) {
			return c.runtime.Exec(callCtx, &runtimeapi.ExecRequest{
				ContainerId: containerID,
				Cmd:         argv,
				Tty:         false,
				Stdin:       false,
				Stdout:      true,
				Stderr:      true,
			})
		},
	)
	if err != nil {
		return "", err
	}
	return resp.Url, nil
}

func criCall[T any](
	ctx context.Context,
	timeout time.Duration,
	operation string,
	redactor *sensitiveRedactor,
	call func(context.Context) (T, error),
) (T, error) {
	var zero T
	if parentErr := ctx.Err(); parentErr != nil {
		return zero, newCRIRPCError(operation, timeout, parentErr, nil, redactor)
	}
	callCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	callDeadline, _ := callCtx.Deadline()
	result, err := call(callCtx)
	if err != nil {
		parentErr := criCallerContextError(ctx, callDeadline, err)
		return zero, newCRIRPCError(operation, timeout, parentErr, err, redactor)
	}
	return result, nil
}

func criCallerContextError(ctx context.Context, callDeadline time.Time, err error) error {
	if parentErr := ctx.Err(); parentErr != nil {
		return parentErr
	}
	code := status.Code(err)
	if code == codes.Canceled {
		select {
		case <-ctx.Done():
			if parentErr := ctx.Err(); parentErr != nil {
				return parentErr
			}
		default:
		}
		return nil
	}
	if code != codes.DeadlineExceeded {
		return nil
	}
	parentDeadline, hasParentDeadline := ctx.Deadline()
	if !hasParentDeadline {
		return nil
	}
	if !callDeadline.IsZero() && parentDeadline.After(callDeadline) {
		return nil
	}
	if time.Now().Before(parentDeadline) {
		return nil
	}
	return context.DeadlineExceeded
}

func criCallNoResult(
	ctx context.Context,
	timeout time.Duration,
	operation string,
	redactor *sensitiveRedactor,
	call func(context.Context) error,
) error {
	_, err := criCall(
		ctx,
		timeout,
		operation,
		redactor,
		func(callCtx context.Context) (struct{}, error) {
			return struct{}{}, call(callCtx)
		},
	)
	return err
}

func newCRIRPCError(
	operation string,
	timeout time.Duration,
	parentErr error,
	err error,
	redactor *sensitiveRedactor,
) error {
	if parentErr != nil {
		if errors.Is(parentErr, context.DeadlineExceeded) {
			message := fmt.Sprintf(
				"CRI %s did not complete before the caller deadline; check CRI runtime responsiveness and retry",
				operation,
			)
			return sanitizedCauseError(message, parentErr, redactor, err)
		}
		message := fmt.Sprintf(
			"CRI %s was canceled by the caller before completion; retry when cancellation is no longer requested",
			operation,
		)
		return sanitizedCauseError(message, parentErr, redactor, err)
	}

	detail := "the CRI runtime returned an unknown error"
	if err != nil {
		detail = redactor.Redact(err.Error())
		if detail == "" {
			detail = "the CRI runtime returned an unknown error"
		}
	}

	var message string
	switch status.Code(err) {
	case codes.Unavailable:
		message = fmt.Sprintf(
			"CRI %s failed because the runtime is unavailable: %s; verify the CRI adapter is running, reachable through shell.cri.runtimeEndpoint, and its Unix socket is accessible to the bot, then retry",
			operation,
			detail,
		)
	case codes.DeadlineExceeded:
		message = fmt.Sprintf(
			"CRI %s exceeded the %s RPC deadline: %s; check CRI runtime responsiveness and retry",
			operation,
			timeout,
			detail,
		)
	case codes.Canceled:
		message = fmt.Sprintf(
			"CRI %s was canceled during the RPC: %s; retry when cancellation is no longer requested",
			operation,
			detail,
		)
	case codes.NotFound:
		message = fmt.Sprintf(
			"CRI %s failed because the runtime resource was not found: %s; refresh the runtime state and retry",
			operation,
			detail,
		)
	default:
		message = fmt.Sprintf(
			"CRI %s failed: %s; check the CRI runtime state and shell.cri.runtimeEndpoint configuration, then retry",
			operation,
			detail,
		)
	}
	return sanitizedCauseError(message, err, redactor, err)
}
