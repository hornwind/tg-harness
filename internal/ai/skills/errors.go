package skills

import "fmt"

// Tool errors
var (
	// ErrMissingSkillName is returned when skill_name parameter is missing
	ErrMissingSkillName = fmt.Errorf("missing required parameter: skill_name")
	// ErrInvalidSkillName is returned when skill name format is invalid
	ErrInvalidSkillName = fmt.Errorf("invalid skill name format")
)

// ToolExecutionError wraps tool execution errors with tool name.
type ToolExecutionError struct {
	ToolName string
	Err      error
}

func (e *ToolExecutionError) Error() string {
	return fmt.Sprintf("tool '%s' execution failed: %v", e.ToolName, e.Err)
}

func (e *ToolExecutionError) Unwrap() error {
	return e.Err
}
