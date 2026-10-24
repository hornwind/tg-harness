// Package tasktool implements the shared per-chat task list tools.
package tasktool

import (
	"cmp"
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Repository is the narrow storage seam; only GetCtxBucket is needed,
// which keeps tests to a single-method dependency (skills-tool precedent).
type Repository interface {
	GetCtxBucket(ctxBucketName string) (models.ContextBucket, error)
}

// Store persists one shared task list per chat as a versioned JSON
// envelope. It holds no task state between operations: every call loads,
// mutates, and persists under a per-chat mutex, so state survives process
// restarts by construction.
type Store struct {
	repo  Repository
	coord sync.Mutex
	locks map[int64]*sync.Mutex
}

// Task is one entry of the shared per-chat list.
// JSON tags serve both tool output and persistence - one encoding
// everywhere.
type Task struct {
	ID          string            `json:"id"`
	Subject     string            `json:"subject"`
	Description string            `json:"description"`
	Status      string            `json:"status"` // pending | in_progress | completed
	Owner       string            `json:"owner,omitempty"`
	Metadata    map[string]string `json:"metadata,omitempty"`
	Blocks      []string          `json:"blocks,omitempty"` // derived at read, never persisted
	BlockedBy   []string          `json:"blockedBy,omitempty"`
}

// tasksEnvelope is the persisted payload under key "tasks".
// Versioned, fail-closed decode like the merkle envelope.
type tasksEnvelope struct {
	V      int     `json:"v"`
	NextID int64   `json:"next_id"`
	Tasks  []*Task `json:"tasks"`
}

// Status constants; "deleted" exists only as the removal command and is
// never persisted.
const (
	statusPending    = "pending"
	statusInProgress = "in_progress"
	statusCompleted  = "completed"
	statusDeleted    = "deleted"
)

// maxTasksPerChat caps live tasks per chat; deleted tasks free capacity.
const maxTasksPerChat = 100

// UpdateInput carries a partial update. Pointer fields distinguish
// key-present (set, even to empty string) from omitted (untouched).
// Metadata uses *string so a JSON null entry (the only schema-legal
// null) means "delete this key" while a string means "set it".
type UpdateInput struct {
	Subject      *string
	Description  *string
	Status       *string // one of the four status constants
	Owner        *string
	Metadata     map[string]*string
	AddBlocks    []string
	AddBlockedBy []string
}

// NewStore creates a Store persisting to repo.
func NewStore(repo Repository) *Store {
	return &Store{
		repo:  repo,
		locks: make(map[int64]*sync.Mutex),
	}
}

// lockFor returns the per-chat mutex, creating it lazily under the
// coordinator mutex (queuepool pattern).
func (s *Store) lockFor(chatID int64) *sync.Mutex {
	s.coord.Lock()
	defer s.coord.Unlock()
	mu, ok := s.locks[chatID]
	if !ok {
		mu = &sync.Mutex{}
		s.locks[chatID] = mu
	}
	return mu
}

// logger returns the base log context every store operation carries.
func logger(chatID int64, actor string) *logging.Logger {
	return logging.GetLogger().
		WithString("component", "tasktool").
		WithInt64("chat_id", chatID).
		WithString("actor", actor)
}

// withChat runs fn while holding the chat's lock and holding the decoded
// envelope. Every operation goes through this shape so that
// load-mutate-persist is atomic per chat.
//
// The raw bytes returned by ContextBucket.Get are a bbolt mmap slice valid
// only inside its View transaction: decode happens immediately here,
// never deferred past the lock.
func (s *Store) withChat(chatID int64, actor string, fn func(bucket models.ContextBucket, env *tasksEnvelope) error) error {
	bucket, err := s.repo.GetCtxBucket(fmt.Sprintf("%d", chatID))
	if err != nil {
		return fmt.Errorf(
			"failed to open the storage bucket for chat %d (cause: %s). The task list cannot be accessed; retry the operation or check the database",
			chatID, err,
		)
	}
	mu := s.lockFor(chatID)
	mu.Lock()
	defer mu.Unlock()

	raw, err := bucket.Get(ctxbuild.KeyTasks)
	if err != nil {
		logger(chatID, actor).WithError(err).Error("failed to read the task list from storage")
		return fmt.Errorf(
			"failed to read the task list from storage (cause: %s). The task list was not modified; retry the operation or check the database",
			err,
		)
	}
	env := &tasksEnvelope{V: 1, NextID: 1, Tasks: []*Task{}}
	if len(raw) > 0 {
		env, err = decodeEnvelope(raw, chatID)
		if err != nil {
			logger(chatID, actor).WithError(err).Error("task state unreadable")
			return err
		}
	}
	return fn(bucket, env)
}

// decodeEnvelope parses the persisted JSON. Fail-closed: unsupported
// versions and corrupt data return actionable errors instead of silently
// resetting task state.
func decodeEnvelope(data []byte, chatID int64) (*tasksEnvelope, error) {
	var env tasksEnvelope
	if err := json.Unmarshal(data, &env); err != nil {
		return nil, fmt.Errorf(
			"task state for chat %d is corrupt: the stored value is not valid JSON (cause: %s). The stored list must be migrated or the key '%s' removed manually",
			chatID, err, ctxbuild.KeyTasks,
		)
	}
	if env.V != 1 {
		return nil, fmt.Errorf(
			"task state for chat %d has unsupported version %d; expected 1. The stored list must be migrated or the key '%s' removed manually",
			chatID, env.V, ctxbuild.KeyTasks,
		)
	}
	return &env, nil
}

// persist marshals and stores the envelope under ctxbuild.KeyTasks.
func (s *Store) persist(bucket models.ContextBucket, chatID int64, actor string, env *tasksEnvelope) error {
	data, err := json.Marshal(env)
	if err != nil {
		return fmt.Errorf(
			"failed to encode the task list (cause: %s). Nothing was saved; retry the operation",
			err,
		)
	}
	if err := bucket.Set(ctxbuild.KeyTasks, data); err != nil {
		logger(chatID, actor).WithError(err).Error("failed to save the task list")
		return fmt.Errorf(
			"failed to save the task list under key '%s' (cause: %s). The change was not persisted; retry the operation or check the database",
			ctxbuild.KeyTasks, err,
		)
	}
	return nil
}

// Create appends a pending, unowned task and returns it.
func (s *Store) Create(chatID int64, actor, subject, description string, metadata map[string]string) (*Task, error) {
	if subject == "" {
		return nil, fmt.Errorf("task creation failed: subject must not be empty. Provide a short summary of what needs to be done")
	}
	if description == "" {
		return nil, fmt.Errorf("task creation failed: description must not be empty. Describe the work the task involves")
	}
	var created *Task
	err := s.withChat(chatID, actor, func(bucket models.ContextBucket, env *tasksEnvelope) error {
		if len(env.Tasks) >= maxTasksPerChat {
			logger(chatID, actor).Debug("task creation rejected: live-task cap reached")
			return fmt.Errorf(
				"task creation failed: this chat already has the maximum of %d live tasks. Delete completed or irrelevant tasks first via TaskUpdate with status \"deleted\", then retry",
				maxTasksPerChat,
			)
		}
		id := strconv.FormatInt(env.NextID, 10)
		env.NextID++
		created = &Task{
			ID:          id,
			Subject:     subject,
			Description: description,
			Status:      statusPending,
			Metadata:    metadata,
		}
		env.Tasks = append(env.Tasks, created)
		if err := s.persist(bucket, chatID, actor, env); err != nil {
			created = nil
			return err
		}
		logger(chatID, actor).
			WithString("task_id", created.ID).
			WithString("subject", created.Subject).
			Info("task created")
		return nil
	})
	if err != nil {
		return nil, err
	}
	return created, nil
}

// Get returns the full record: blockedBy as stored, blocks derived
// (every task whose blockedBy contains this ID).
func (s *Store) Get(chatID int64, actor, id string) (*Task, error) {
	var result *Task
	err := s.withChat(chatID, actor, func(bucket models.ContextBucket, env *tasksEnvelope) error {
		task := findTask(env, id)
		if task == nil {
			logger(chatID, actor).WithString("task_id", id).Debug("task not found")
			return fmt.Errorf("task %q not found in this chat. Call TaskList to see current task IDs", id)
		}
		cp := *task
		cp.Blocks = deriveBlocks(env, id)
		result = &cp
		logger(chatID, actor).WithString("task_id", id).Debug("task fetched")
		return nil
	})
	if err != nil {
		return nil, err
	}
	return result, nil
}

// List returns tasks sorted by numeric ID ascending with blockedBy
// replaced by its open subset (entries whose task exists and is not
// completed). Raw stored edges are untouched.
func (s *Store) List(chatID int64, actor string) ([]*Task, error) {
	var result []*Task
	err := s.withChat(chatID, actor, func(bucket models.ContextBucket, env *tasksEnvelope) error {
		statusByID := make(map[string]string, len(env.Tasks))
		for _, t := range env.Tasks {
			statusByID[t.ID] = t.Status
		}
		result = make([]*Task, len(env.Tasks))
		for i, t := range env.Tasks {
			cp := *t
			cp.BlockedBy = openBlockedBy(t.BlockedBy, statusByID)
			result[i] = &cp
		}
		slices.SortFunc(result, func(a, b *Task) int {
			return cmp.Compare(numericID(a.ID), numericID(b.ID))
		})
		logger(chatID, actor).WithInt("count", len(result)).Debug("tasks listed")
		return nil
	})
	if err != nil {
		return nil, err
	}
	return result, nil
}

// Update applies a partial update or a deletion.
// Returns the updated task; (nil, nil) means the task was deleted and the
// caller renders a confirmation.
func (s *Store) Update(chatID int64, actor, id string, in UpdateInput) (*Task, error) {
	var result *Task
	deleted := false
	err := s.withChat(chatID, actor, func(bucket models.ContextBucket, env *tasksEnvelope) error {
		idx := slices.IndexFunc(env.Tasks, func(t *Task) bool { return t.ID == id })
		if idx < 0 {
			logger(chatID, actor).WithString("task_id", id).Debug("task not found")
			return fmt.Errorf("task %q not found in this chat. Call TaskList to see current task IDs", id)
		}

		if in.Status != nil && *in.Status == statusDeleted {
			removed := env.Tasks[idx]
			env.Tasks = slices.Delete(env.Tasks, idx, idx+1)
			stripBlockedBy(env, removed.ID)
			if err := s.persist(bucket, chatID, actor, env); err != nil {
				return err
			}
			logger(chatID, actor).WithString("task_id", removed.ID).Info("task deleted")
			deleted = true
			return nil
		}

		task := env.Tasks[idx]
		if in.Status != nil && !slices.Contains([]string{statusPending, statusInProgress, statusCompleted}, *in.Status) {
			return fmt.Errorf(
				"cannot update task %q: %q is not a valid task status. Use \"pending\", \"in_progress\", \"completed\", or \"deleted\" to remove the task",
				id, *in.Status,
			)
		}

		var changed []string
		statusChanged := false
		ownerChanged := false
		if in.Subject != nil {
			task.Subject = *in.Subject
			changed = append(changed, "subject")
		}
		if in.Description != nil {
			task.Description = *in.Description
			changed = append(changed, "description")
		}
		if in.Owner != nil {
			task.Owner = *in.Owner
			changed = append(changed, "owner")
			ownerChanged = true
		}
		if in.Status != nil {
			task.Status = *in.Status
			changed = append(changed, "status")
			statusChanged = true
		}
		if len(in.Metadata) > 0 {
			if task.Metadata == nil {
				task.Metadata = make(map[string]string, len(in.Metadata))
			}
			for k, v := range in.Metadata {
				if v == nil {
					delete(task.Metadata, k)
				} else {
					task.Metadata[k] = *v
				}
			}
			changed = append(changed, "metadata")
		}
		if len(in.AddBlocks) > 0 || len(in.AddBlockedBy) > 0 {
			applied, err := s.applyDependencies(chatID, actor, env, task, in.AddBlocks, in.AddBlockedBy)
			if err != nil {
				return err
			}
			if applied > 0 {
				if len(in.AddBlockedBy) > 0 {
					changed = append(changed, "addBlockedBy")
				}
				if len(in.AddBlocks) > 0 {
					changed = append(changed, "addBlocks")
				}
			}
		}

		if err := s.persist(bucket, chatID, actor, env); err != nil {
			return err
		}
		entry := logger(chatID, actor).WithString("task_id", task.ID)
		if len(changed) > 0 {
			entry = entry.WithString("changed", strings.Join(changed, ","))
		}
		if statusChanged {
			entry = entry.WithString("status", task.Status)
		}
		if ownerChanged {
			entry = entry.WithString("owner", task.Owner)
		}
		entry.Info("task updated")
		result = task
		return nil
	})
	if err != nil {
		return nil, err
	}
	if deleted {
		return nil, nil //nolint:nilnil // a deleted task reads as absent: nil task with a nil error
	}
	return result, nil
}

// depEdge is one proposed blockedBy addition: blocker is appended to
// blocked.BlockedBy.
type depEdge struct {
	blocked *Task
	blocker string
}

// applyDependencies validates and applies addBlocks/addBlockedBy onto the
// single stored edge representation (the blocked task's blockedBy):
// addBlockedBy X on task T stores T.blockedBy += X, addBlocks X on task T
// stores X.blockedBy += T. It returns the number of edges stored; on
// error nothing was applied and the caller must not persist.
func (s *Store) applyDependencies(chatID int64, actor string, env *tasksEnvelope, task *Task, addBlocks, addBlockedBy []string) (int, error) {
	log := logger(chatID, actor).WithString("task_id", task.ID)

	byID := make(map[string]*Task, len(env.Tasks))
	for _, t := range env.Tasks {
		byID[t.ID] = t
	}

	blockers, dupBlockers := dedupeIDs(addBlockedBy)
	blockees, dupBlockees := dedupeIDs(addBlocks)
	if dupBlockers || dupBlockees {
		log.Debug("duplicate dependency ids in request deduplicated")
	}

	var unknown []string
	for _, id := range blockers {
		if _, ok := byID[id]; !ok {
			unknown = append(unknown, id)
		}
	}
	for _, id := range blockees {
		if _, ok := byID[id]; !ok {
			unknown = append(unknown, id)
		}
	}
	if len(unknown) > 0 {
		log.WithString("unknown_ids", strings.Join(unknown, ",")).Debug("dependency references unknown task ids")
		return 0, fmt.Errorf(
			"cannot update dependencies for task %q: task ids %s do not exist in this chat. Call TaskList to see current task IDs",
			task.ID, quoteIDs(unknown),
		)
	}

	if slices.Contains(blockers, task.ID) || slices.Contains(blockees, task.ID) {
		log.Debug("dependency self-reference rejected")
		return 0, fmt.Errorf(
			"cannot update dependencies for task %q: a task cannot block itself. Remove %q from addBlocks and addBlockedBy and retry",
			task.ID, task.ID,
		)
	}

	var proposed []depEdge
	for _, id := range blockers {
		proposed = append(proposed, depEdge{blocked: task, blocker: id})
	}
	for _, id := range blockees {
		proposed = append(proposed, depEdge{blocked: byID[id], blocker: task.ID})
	}
	// Deduplicate against existing edges and within the request itself
	// (addBlockedBy X plus addBlocks X in one update is the same edge).
	seen := make(map[[2]string]bool)
	var fresh []depEdge
	for _, e := range proposed {
		key := [2]string{e.blocked.ID, e.blocker}
		if seen[key] || slices.Contains(e.blocked.BlockedBy, e.blocker) {
			continue
		}
		seen[key] = true
		fresh = append(fresh, e)
	}

	if len(fresh) > 0 {
		if from, to, cyclic := findCycle(env, fresh, task.ID); cyclic {
			log.Warn("dependency cycle rejected")
			return 0, fmt.Errorf(
				"cannot update dependencies for task %q: the change would create a cycle (the edge from task %q to task %q closes it; cycles may span three or more tasks). Reconsider which task should block which",
				task.ID, from, to,
			)
		}
		for _, e := range fresh {
			if byID[e.blocker].Status == statusCompleted {
				log.WithString("blocker_id", e.blocker).Debug("dependency edge onto completed task accepted")
			}
		}
	}

	for _, e := range fresh {
		e.blocked.BlockedBy = append(e.blocked.BlockedBy, e.blocker)
	}
	return len(fresh), nil
}

// findCycle reports whether adding fresh edges to the stored blockedBy
// graph creates a cycle reachable from start. The stored graph is acyclic
// by invariant (every edge insertion passes this check), so any new cycle
// must pass through the task gaining edges. from/to name the endpoints of
// the closing edge.
func findCycle(env *tasksEnvelope, fresh []depEdge, start string) (from, to string, ok bool) {
	adj := make(map[string]map[string]bool, len(env.Tasks))
	for _, t := range env.Tasks {
		adj[t.ID] = make(map[string]bool)
	}
	for _, t := range env.Tasks {
		for _, b := range t.BlockedBy {
			if _, exists := adj[b]; exists {
				adj[t.ID][b] = true
			}
		}
	}
	for _, e := range fresh {
		adj[e.blocked.ID][e.blocker] = true
	}

	onPath := map[string]bool{start: true}
	var dfs func(node string) bool
	dfs = func(node string) bool {
		for next := range adj[node] {
			if onPath[next] {
				from, to = node, next
				return true
			}
			onPath[next] = true
			if dfs(next) {
				return true
			}
			delete(onPath, next)
		}
		return false
	}
	if dfs(start) {
		return from, to, true
	}
	return "", "", false
}

// findTask returns the task with the given ID, or nil.
func findTask(env *tasksEnvelope, id string) *Task {
	for _, t := range env.Tasks {
		if t.ID == id {
			return t
		}
	}
	return nil
}

// deriveBlocks returns the IDs of every task whose blockedBy contains id.
func deriveBlocks(env *tasksEnvelope, id string) []string {
	var blocks []string
	for _, t := range env.Tasks {
		if slices.Contains(t.BlockedBy, id) {
			blocks = append(blocks, t.ID)
		}
	}
	return blocks
}

// stripBlockedBy removes id from every remaining task's blockedBy (delete
// cascade; blocks is derived, so nothing else needs cleanup).
func stripBlockedBy(env *tasksEnvelope, id string) {
	for _, t := range env.Tasks {
		t.BlockedBy = slices.DeleteFunc(t.BlockedBy, func(b string) bool { return b == id })
	}
}

// openBlockedBy keeps blockedBy entries whose task exists and is not
// completed.
func openBlockedBy(ids []string, statusByID map[string]string) []string {
	open := make([]string, 0, len(ids))
	for _, id := range ids {
		if st, ok := statusByID[id]; ok && st != statusCompleted {
			open = append(open, id)
		}
	}
	return open
}

// numericID parses a decimal task ID; unparseable IDs sort as zero.
func numericID(id string) int64 {
	n, _ := strconv.ParseInt(id, 10, 64)
	return n
}

// dedupeIDs returns ids without duplicates and reports whether any were
// dropped.
func dedupeIDs(ids []string) ([]string, bool) {
	seen := make(map[string]bool, len(ids))
	out := make([]string, 0, len(ids))
	for _, id := range ids {
		if seen[id] {
			continue
		}
		seen[id] = true
		out = append(out, id)
	}
	return out, len(out) < len(ids)
}

// quoteIDs renders each id quoted, comma-separated.
func quoteIDs(ids []string) string {
	quoted := make([]string, len(ids))
	for i, id := range ids {
		quoted[i] = strconv.Quote(id)
	}
	return strings.Join(quoted, ", ")
}
