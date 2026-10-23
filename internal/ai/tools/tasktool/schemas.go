package tasktool

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// The description constants below are transcribed verbatim from
// features/task-tool/tool-description.md under its extraction rule (each
// tool's section from the line after the Description label to the last
// non-blank line before Parameters; markdown markers stripped; fenced
// example contents kept). That document is the review-time source these
// constants are diffed against; the binary never reads it.
const taskCreateDescription = `
Use this tool to create a structured task list for your current session.
This helps you track, organize complex tasks, and demonstrate thoroughness to the user.

It also helps the user understand the progress of the overall project. Use this tool proactively in complex situations.

When to Use the Tool

Use this tool proactively in scenarios:
- Complex multi-step tasks - When a task requires 3 or more distinct steps or actions
- Non-trivial or complex tasks - When a task requires careful planning or multiple operations
- Multiple developers/agents are working on the same project - When coordinating work between teammates
- After receiving new instructions that require capturing user requirements
- Whenever your user asks you to keep track of something
- When your user asks you to implement multiple items
- When your user asks you to fix multiple errors
- When the user is working through a long troubleshooting session that would benefit from structure

When NOT to Use the Tool

Do not use this tool if:
- There is only a single, straightforward task
- The task is trivial and tracking it provides no organizational benefit
- The task can be completed in less than 3 trivial steps
- The task is purely conversational or informational

Note that you should not use this tool if there is only one trivial task to do. In this case, you are better off doing the task directly.

Task Fields

- subject: A brief, actionable title in imperative form (e.g., "Fix authentication bug in login flow")
- description: What needs to be done

All tasks are created with status pending.

Tips

- Create tasks with clear, specific subjects that describe the outcome
- Use TaskUpdate to set up dependencies (blocks/blockedBy) if needed
- Include enough detail in the description for another agent to understand and complete the task
- New tasks are created with status 'pending' and no owner - use TaskUpdate with the owner parameter to assign them
- Check TaskList first to avoid creating duplicate tasks
- Tasks are shared across the main conversation and all subagents in this chat: tasks you create are visible to every agent working here
`

const taskGetDescription = `
Use this tool to retrieve a task by its ID from the task list.

Use this tool when:
- You need to understand the full details and context before starting work
- You are tracking a task's dependencies (what blocks it, what it blocks)
- After completing a task - to update or close it out
- When you need to view the full requirements of a specific task
- When working on multi-agent or collaborative projects

Output

Returns full task details:
- subject: Task title
- description: Detailed requirements and context
- status: 'pending' | 'in_progress' | 'completed'
- blocks: Tasks waiting on this one to complete
- blockedBy: Tasks that must complete before this one can start

Tips

- After fetching a task, verify its blockedBy list is empty before beginning work
- Use TaskList to see all tasks in summary form
`

const taskListDescription = `
Use this tool to list all tasks in the task list.

Use this tool when:
- You need to see all tasks currently tracked
- You want a summary of the project's state
- During onboarding to understand the current state of the project
- When checking whether a task exists before creating a potential duplicate
- After completing a task to find the next available work
- To check tasks for staleness or irrelevance

Output

Returns a summary of each task:
- id: Task identifier (use with TaskGet, TaskUpdate)
- subject: Brief description of the task
- status: 'pending' | 'in_progress' | 'completed'
- owner: Agent name if assigned, empty if available
- blockedBy: List of open task IDs that must be resolved first (tasks with open blockedBy cannot be claimed until dependencies resolve)

Use TaskGet with a specific task ID to view full details including description and metadata.

Subagent Workflow

When working as a subagent in this chat:

1. After completing your current task, call TaskList to find available work
2. Look for tasks with status 'pending', no owner, and empty blockedBy
3. Prefer tasks in ID order (lowest ID first) - earlier tasks often set up context for later ones
4. Claim an available task using TaskUpdate (set owner to your agent name), or wait for the main conversation to assign work
5. If blocked, focus on unblocking tasks or report the blocker in your final answer
`

const taskUpdateDescription = `
Use this tool to update a task in the task list.

When to Use

Mark tasks as resolved:
- When you have completed the work described in the task
- When a task is no longer needed or has been superseded
- IMPORTANT: Always mark your assigned tasks as resolved when you finish them
- After resolving, call TaskList to find your next task
- ONLY mark a task as completed if you have FULLY accomplished it
- If you encounter errors, blockers, or cannot finish, keep the task as in_progress
- Never mark a task as completed if:
  - Tests are failing
  - Implementation is partial
  - You encountered unresolved errors
  - You couldn't find necessary files or dependencies

Delete tasks:
- When a task is no longer relevant or was created in error
- Setting status to deleted permanently removes the task and cleans up dependencies on it

Update task details:
- When requirements change or become clearer
- When establishing dependencies between tasks

Fields You Can Update

- status: The task status (see Status Workflow below)
- subject: Change the task title (imperative form, e.g., "Run tests")
- description: Change the task description
- owner: Change the task owner (agent name)
- metadata: Merge metadata keys into the task (set a key to null to delete it)
- addBlocks: Mark tasks that cannot start until this one completes
- addBlockedBy: Mark tasks that must complete before this one can start

Status Workflow

Status progresses: pending -> in_progress -> completed

Use deleted to permanently remove a task.

Staleness

Make sure to read a task's latest state using TaskGet before updating it.

Examples

Mark task in progress:

{"taskId": "1", "status": "in_progress"}

Mark task completed after finishing:

{"taskId": "1", "status": "completed"}

Delete a task:

{"taskId": "1", "status": "deleted"}

Claim a task by setting owner:

{"taskId": "1", "owner": "my-name"}

Set up task dependencies:

{"taskId": "2", "addBlockedBy": ["1"]}
`

// The parameter schemas below are transcribed verbatim from the same
// document's Parameters blocks, minus the $schema key (documentation
// metadata, never emitted).
const taskCreateSchema = `{
  "type": "object",
  "properties": {
    "subject": {
      "type": "string",
      "description": "A brief title for the task"
    },
    "description": {
      "type": "string",
      "description": "What needs to be done"
    },
    "metadata": {
      "type": "object",
      "description": "Arbitrary metadata to attach to the task",
      "additionalProperties": {
        "type": "string"
      }
    }
  },
  "required": ["subject", "description"],
  "additionalProperties": false
}`

const taskGetSchema = `{
  "type": "object",
  "properties": {
    "taskId": {
      "type": "string",
      "description": "The ID of the task to retrieve"
    }
  },
  "required": ["taskId"],
  "additionalProperties": false
}`

const taskListSchema = `{
  "type": "object",
  "properties": {},
  "additionalProperties": false
}`

const taskUpdateSchema = `{
  "type": "object",
  "properties": {
    "taskId": {
      "type": "string",
      "description": "The ID of the task to update"
    },
    "subject": {
      "type": "string",
      "description": "New subject for the task"
    },
    "description": {
      "type": "string",
      "description": "New description for the task"
    },
    "status": {
      "type": "string",
      "enum": ["pending", "in_progress", "completed", "deleted"],
      "description": "New status for the task"
    },
    "owner": {
      "type": "string",
      "description": "New owner for the task"
    },
    "metadata": {
      "type": "object",
      "description": "Metadata to merge into the task. Set a key to null to delete it",
      "additionalProperties": {
        "type": ["string", "null"]
      }
    },
    "addBlocks": {
      "type": "array",
      "items": { "type": "string" },
      "description": "Task IDs that this task blocks"
    },
    "addBlockedBy": {
      "type": "array",
      "items": { "type": "string" },
      "description": "Task IDs that block this task"
    }
  },
  "required": ["taskId"],
  "additionalProperties": false
}`

// mustParams parses a schema constant once at package init; a malformed
// constant is a programmer error caught here, naming the tool.
func mustParams(name, schemaJSON string) map[string]any {
	var params map[string]any
	if err := json.Unmarshal([]byte(schemaJSON), &params); err != nil {
		panic(fmt.Sprintf("tasktool: %s parameters schema constant is not valid JSON: %s", name, err))
	}
	return params
}

var (
	taskCreateSchemaParams = mustParams("TaskCreate", taskCreateSchema)
	taskGetSchemaParams    = mustParams("TaskGet", taskGetSchema)
	taskListSchemaParams   = mustParams("TaskList", taskListSchema)
	taskUpdateSchemaParams = mustParams("TaskUpdate", taskUpdateSchema)
)

func openAISchema(name, description string, parameters map[string]any) llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        name,
			Description: description,
			Parameters:  parameters,
		},
	}
}

func (t *taskCreateTool) GetOpenAISchema() llms.Tool {
	return openAISchema(t.Name(), t.Description(), taskCreateSchemaParams)
}

func (t *taskGetTool) GetOpenAISchema() llms.Tool {
	return openAISchema(t.Name(), t.Description(), taskGetSchemaParams)
}

func (t *taskListTool) GetOpenAISchema() llms.Tool {
	return openAISchema(t.Name(), t.Description(), taskListSchemaParams)
}

func (t *taskUpdateTool) GetOpenAISchema() llms.Tool {
	return openAISchema(t.Name(), t.Description(), taskUpdateSchemaParams)
}

// taskUpdateStatuses is the flattened status enum from the TaskUpdate
// schema (some providers mishandle composed schema keywords, so the enum
// is a single flat list).
var taskUpdateStatuses = []string{statusPending, statusInProgress, statusCompleted, statusDeleted}

func (t *taskCreateTool) ValidateParameters(params map[string]any) error {
	if err := validateNoUnknownKeys("TaskCreate", params, "subject", "description", "metadata"); err != nil {
		return err
	}
	for _, key := range []string{"subject", "description"} {
		raw, ok := params[key]
		if !ok {
			return fmt.Errorf("TaskCreate failed: %s is required. Provide a non-empty string", key)
		}
		s, isString := raw.(string)
		if !isString {
			return fmt.Errorf("TaskCreate failed: %s must be a string. Resend the call with a string value", key)
		}
		if s == "" {
			return fmt.Errorf("TaskCreate failed: %s must not be empty. Provide a non-empty string", key)
		}
	}
	if raw, ok := params["metadata"]; ok {
		m, isMap := raw.(map[string]any)
		if !isMap {
			return fmt.Errorf("TaskCreate failed: metadata must be an object whose values are strings. Send an empty object or omit the field")
		}
		for k, v := range m {
			if _, isString := v.(string); !isString {
				return fmt.Errorf("TaskCreate failed: metadata value for key %q must be a string", k)
			}
		}
	}
	return nil
}

func (t *taskGetTool) ValidateParameters(params map[string]any) error {
	if err := validateNoUnknownKeys("TaskGet", params, "taskId"); err != nil {
		return err
	}
	raw, ok := params["taskId"]
	if !ok {
		return fmt.Errorf("TaskGet failed: taskId is required. Provide the ID of the task to retrieve as a string")
	}
	if _, isString := raw.(string); !isString {
		return fmt.Errorf("TaskGet failed: taskId must be a string. Task IDs look like \"1\", \"2\"; call TaskList to see them")
	}
	return nil
}

func (t *taskListTool) ValidateParameters(params map[string]any) error {
	if len(params) > 0 {
		return fmt.Errorf("TaskList failed: it takes no parameters. Send an empty JSON object {}")
	}
	return nil
}

func (t *taskUpdateTool) ValidateParameters(params map[string]any) error {
	if err := validateNoUnknownKeys("TaskUpdate", params, "taskId", "subject", "description", "status", "owner", "metadata", "addBlocks", "addBlockedBy"); err != nil {
		return err
	}
	raw, ok := params["taskId"]
	if !ok {
		return fmt.Errorf("TaskUpdate failed: taskId is required. Provide the ID of the task to update as a string")
	}
	if _, isString := raw.(string); !isString {
		return fmt.Errorf("TaskUpdate failed: taskId must be a string. Task IDs look like \"1\", \"2\"; call TaskList to see them")
	}
	for _, key := range []string{"subject", "description", "status", "owner"} {
		if v, present := params[key]; present {
			if _, isString := v.(string); !isString {
				return fmt.Errorf("TaskUpdate failed: %s must be a string; null is not accepted here. Omit the field to leave it unchanged", key)
			}
		}
	}
	if v, present := params["status"]; present {
		if !slices.Contains(taskUpdateStatuses, v.(string)) {
			return fmt.Errorf(
				"TaskUpdate failed: status %q is not valid. Use one of \"pending\", \"in_progress\", \"completed\", \"deleted\"",
				v.(string),
			)
		}
	}
	if v, present := params["metadata"]; present {
		m, isMap := v.(map[string]any)
		if !isMap {
			return fmt.Errorf("TaskUpdate failed: metadata must be an object whose values are strings or null")
		}
		for k, mv := range m {
			if mv == nil {
				continue
			}
			if _, isString := mv.(string); !isString {
				return fmt.Errorf("TaskUpdate failed: metadata value for key %q must be a string or null (null deletes the key)", k)
			}
		}
	}
	for _, key := range []string{"addBlocks", "addBlockedBy"} {
		if v, present := params[key]; present {
			arr, isArr := v.([]any)
			if !isArr {
				return fmt.Errorf("TaskUpdate failed: %s must be an array of task ID strings", key)
			}
			for _, item := range arr {
				if _, isString := item.(string); !isString {
					return fmt.Errorf("TaskUpdate failed: %s entries must be strings (task IDs)", key)
				}
			}
		}
	}
	return nil
}

// validateNoUnknownKeys enforces additionalProperties:false.
func validateNoUnknownKeys(toolName string, params map[string]any, allowed ...string) error {
	for key := range params {
		if !slices.Contains(allowed, key) {
			return fmt.Errorf(
				"%s failed: unknown parameter %q. Accepted parameters: %s",
				toolName, key, strings.Join(allowed, ", "),
			)
		}
	}
	return nil
}
