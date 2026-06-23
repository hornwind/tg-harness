package mcpintegration

import (
	"testing"
	"time"

	"gopkg.in/yaml.v3"
)

func TestMCPConfigYAMLUnmarshal(t *testing.T) {
	yamlText := `enabled: true
servers:
  test-server:
    command: /bin/echo
    args:
      - "hello"
      - "world"
    env:
      KEY1: value1
      KEY2: value2
    timeout: 45s
  another-server:
    command: /usr/bin/python3
    args: ["-m", "mcp_server"]
    env:
      API_KEY: secret123
`

	var config MCPConfig
	if err := yaml.Unmarshal([]byte(yamlText), &config); err != nil {
		t.Fatalf("Failed to unmarshal YAML: %v", err)
	}

	if !config.Enabled {
		t.Errorf("Expected enabled=true, got %v", config.Enabled)
	}

	if len(config.Servers) != 2 {
		t.Fatalf("Expected 2 servers, got %d", len(config.Servers))
	}

	// Check first server
	server1 := config.Servers["test-server"]
	if server1 == nil {
		t.Fatal("Expected server 'test-server' to exist")
	}
	if server1.Command != "/bin/echo" {
		t.Errorf("Expected command '/bin/echo', got '%s'", server1.Command)
	}
	if len(server1.Args) != 2 || server1.Args[0] != "hello" || server1.Args[1] != "world" {
		t.Errorf("Unexpected args: %v", server1.Args)
	}
	if len(server1.Env) != 2 || server1.Env["KEY1"] != "value1" {
		t.Errorf("Unexpected env: %v", server1.Env)
	}
	// if len(server1.AllowedDirectories) != 2 {
	// 	t.Errorf("Expected 2 allowed directories, got %d", len(server1.AllowedDirectories))
	// }

	// Check second server
	server2 := config.Servers["another-server"]
	if server2 == nil {
		t.Fatal("Expected server 'another-server' to exist")
	}
	if server2.Command != "/usr/bin/python3" {
		t.Errorf("Expected command '/usr/bin/python3', got '%s'", server2.Command)
	}

	// Test validation
	if err := server1.Validate(); err != nil {
		t.Errorf("Validation failed for valid server: %v", err)
	}
}

func TestMCPServerConfigValidate(t *testing.T) {
	tests := []struct {
		name    string
		config  MCPServerConfig
		wantErr bool
	}{
		{
			name: "valid config",
			config: MCPServerConfig{
				Command: "/bin/test",
			},
			wantErr: false,
		},
		{
			name: "empty command",
			config: MCPServerConfig{
				Command: "",
			},
			wantErr: true,
		},
		{
			name: "valid with max_failures set",
			config: MCPServerConfig{
				Command:     "/bin/test",
				MaxFailures: 5,
			},
			wantErr: false,
		},
		{
			name: "max_failures zero allowed",
			config: MCPServerConfig{
				Command:     "/bin/test",
				MaxFailures: 0,
			},
			wantErr: false,
		},
		{
			name: "max_failures negative rejected",
			config: MCPServerConfig{
				Command:     "/bin/test",
				MaxFailures: -1,
			},
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.config.Validate()
			if (err != nil) != tt.wantErr {
				t.Errorf("Validate() error = %v, wantErr %v", err, tt.wantErr)
			}
		})
	}
}

func TestMCPServerConfig_EnvField(t *testing.T) {
	config := MCPServerConfig{
		Env: map[string]string{
			"KEY": "value",
		},
	}

	if config.Env["KEY"] != "value" {
		t.Errorf("Expected env KEY=value, got %v", config.Env)
	}

	// Test nil env - direct access should handle nil safely
	config.Env = nil
	if config.Env != nil {
		t.Errorf("Expected nil env, got %v", config.Env)
	}
}

func TestMCPServerConfig_ArgsField(t *testing.T) {
	config := MCPServerConfig{
		Args: []string{"arg1", "arg2"},
	}

	if len(config.Args) != 2 || config.Args[0] != "arg1" || config.Args[1] != "arg2" {
		t.Errorf("Unexpected args: %v", config.Args)
	}

	// Test nil args - direct access should handle nil safely
	config.Args = nil
	if config.Args != nil {
		t.Errorf("Expected nil args, got %v", config.Args)
	}
}

func TestMCPServerConfigGetTimeout(t *testing.T) {
	tests := []struct {
		name     string
		config   MCPServerConfig
		expected time.Duration
	}{
		{
			name: "explicit timeout",
			config: MCPServerConfig{
				Timeout: 45 * time.Second,
			},
			expected: 45 * time.Second,
		},
		{
			name:     "zero timeout defaults to 30 seconds",
			config:   MCPServerConfig{},
			expected: 30 * time.Second,
		},
		{
			name: "custom timeout",
			config: MCPServerConfig{
				Timeout: 10 * time.Second,
			},
			expected: 10 * time.Second,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := tt.config.GetTimeout()
			if result != tt.expected {
				t.Errorf("GetTimeout() = %v, want %v", result, tt.expected)
			}
		})
	}
}

func TestMCPServerConfigGetMaxFailures(t *testing.T) {
	tests := []struct {
		name     string
		config   MCPServerConfig
		expected int
	}{
		{
			name: "explicit positive value",
			config: MCPServerConfig{
				MaxFailures: 5,
			},
			expected: 5,
		},
		{
			name:     "zero defaults to 3",
			config:   MCPServerConfig{},
			expected: 3,
		},
		{
			name: "negative defaults to 3",
			config: MCPServerConfig{
				MaxFailures: -2,
			},
			expected: 3,
		},
		{
			name: "explicit value of 1",
			config: MCPServerConfig{
				MaxFailures: 1,
			},
			expected: 1,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := tt.config.GetMaxFailures()
			if result != tt.expected {
				t.Errorf("GetMaxFailures() = %d, want %d", result, tt.expected)
			}
		})
	}
}

func TestDefaultMCPConfig(t *testing.T) {
	config := DefaultMCPConfig()

	if config.Enabled {
		t.Errorf("Expected enabled=false, got %v", config.Enabled)
	}

	if config.Servers == nil {
		t.Fatal("Expected servers map to be initialized")
	}

	if len(config.Servers) != 0 {
		t.Errorf("Expected empty servers map, got %d entries", len(config.Servers))
	}
}
