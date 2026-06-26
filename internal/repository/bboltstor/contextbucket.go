package bboltstor

import (
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"go.bryk.io/pkg/ulid"
	"go.etcd.io/bbolt"
)

type ContextBucket struct {
	CtxBucketName string
	DB            *bbolt.DB
}

// check interfaces - ContextBucket implements both ContextBucket and RunBucket
var (
	_ models.ContextBucket = (*ContextBucket)(nil)
	_ models.RunBucket     = (*ContextBucket)(nil)
)

func GetContextBucket(repo models.Repository, ctxBucketName string) (*ContextBucket, error) {
	r, ok := repo.(*Repository)
	if !ok {
		return nil, fmt.Errorf("invalid repository type")
	}
	if ctxBucketName == "" {
		return nil, fmt.Errorf("context bucket name is empty")
	}
	if err := r.InitContextBucket(ctxBucketName); err != nil {
		return nil, err
	}
	log.Infof("Context bucket %s initialized", ctxBucketName)

	return &ContextBucket{
		CtxBucketName: ctxBucketName,
		DB:            r.DB,
	}, nil
}

// store message into current context
func (c *ContextBucket) StoreMessages(prefix string, messages []models.Message) error {
	return c.DB.Batch(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(c.CtxBucketName))
		if contexts == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		curStr := prepareKey(prefix, "current")
		currentContext := contexts.Get([]byte(curStr))
		if currentContext == nil {
			return fmt.Errorf("current %s not found", curStr)
		}
		curCtxBkt := contexts.Bucket(currentContext)
		if curCtxBkt == nil {
			return fmt.Errorf("current %s bucket not found", curStr)
		}
		for _, m := range messages {
			data, err := m.MarshalJSON()
			if err != nil {
				return err
			}
			key, err := curCtxBkt.NextSequence()
			if err != nil {
				return err
			}
			if err := curCtxBkt.Put(u64tob(key), data); err != nil {
				return err
			}
		}
		return nil
	})
}

// get messages
func (c *ContextBucket) GetMessages(prefix, bucketName string) ([]*models.Message, error) {
	var messages []*models.Message
	err := c.DB.View(func(tx *bbolt.Tx) error {
		rootBucket := tx.Bucket([]byte(c.CtxBucketName))
		if rootBucket == nil {
			return fmt.Errorf("root bucket not found")
		}
		// get subbucket
		bucketName = prepareKey(prefix, bucketName)
		bucket := rootBucket.Bucket([]byte(bucketName))
		if bucket == nil {
			return fmt.Errorf("bucket %s not found", bucketName)
		}
		return bucket.ForEach(func(k, v []byte) error {
			msg := &models.Message{}
			if err := msg.UnmarshalJSON(v); err != nil {
				return err
			}
			messages = append(messages, msg)
			return nil
		})
	})
	return messages, err
}

// GetLastMessage retrieves the last message from the current context bucket.
// It returns a pointer to the Message and an error if any occurs.
// If no messages exist in the current context, it returns an error.
func (c *ContextBucket) GetLastMessage(prefix string) (*models.Message, error) {
	var lastMsg *models.Message
	err := c.DB.View(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(c.CtxBucketName))
		if contexts == nil {
			log.Error("Root bucket not found")
			return fmt.Errorf("bucket \"%s\" not found", c.CtxBucketName)
		}
		ctxName := prepareKey(prefix, "current")
		currentContext := contexts.Get([]byte(ctxName))
		if currentContext == nil {
			return fmt.Errorf("%s context not found", ctxName)
		}
		curCtxBkt := contexts.Bucket(currentContext)
		if curCtxBkt == nil {
			return fmt.Errorf("%s context bucket not found", ctxName)
		}
		_, v := curCtxBkt.Cursor().Last()
		if v == nil {
			log.WithString("context", ctxName).Debug("no messages found")
			return nil
		}
		msg := &models.Message{}
		if err := msg.UnmarshalJSON(v); err != nil {
			return err
		}
		lastMsg = msg
		return nil
	})
	return lastMsg, err
}

// GetCurrentContext retrieves all messages from the currently active context bucket.
// It returns a slice of Message pointers and an error if any occurs.
// The messages are returned in the order they were stored.
func (c *ContextBucket) GetCurrentContext(prefix string) ([]*models.Message, error) {
	var messages []*models.Message
	err := c.DB.View(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(c.CtxBucketName))
		if contexts == nil {
			return fmt.Errorf("bucket \"%s\" not found", c.CtxBucketName)
		}
		ctxName := prepareKey(prefix, "current")
		currentContext := contexts.Get([]byte(ctxName))
		if currentContext == nil {
			return fmt.Errorf("context %s not found in bucket \"%s\"", c.CtxBucketName, ctxName)
		}
		ctxBkt := contexts.Bucket(currentContext)
		if ctxBkt == nil {
			return fmt.Errorf("%s context bucket not found in bucket \"%s\"", currentContext, ctxName)
		}

		return ctxBkt.ForEach(func(k, v []byte) error {
			msg := &models.Message{}
			if err := msg.UnmarshalJSON(v); err != nil {
				return err
			}
			messages = append(messages, msg)
			return nil
		})
	})
	log.Debugf("Successfully retrieved %d messages from current context in bucket %s", len(messages), c.CtxBucketName)
	return messages, err
}

// Store new context and switch current context
func (c *ContextBucket) StoreAndSwitchContext(prefix string, ctxMsgs []*models.Message) error {
	return c.DB.Update(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(c.CtxBucketName))
		if contexts == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		curStr := prepareKey(prefix, "current")
		currentContext := contexts.Get([]byte(curStr))
		if currentContext == nil {
			return fmt.Errorf("current context not found")
		}
		ctxa := prepareKey(prefix, "ctxA")
		nextContext := []byte(ctxa)
		if string(currentContext) == ctxa {
			nextContext = []byte(prepareKey(prefix, "ctxB"))
		}
		// cleanup next context
		if err := contexts.DeleteBucket(nextContext); err != nil {
			return err
		}
		// create next context
		nextCtxBkt, err := contexts.CreateBucketIfNotExists(nextContext)
		if err != nil {
			return err
		}

		if len(ctxMsgs) > 0 {
			// insert messages
			for _, msg := range ctxMsgs {
				key, err := nextCtxBkt.NextSequence()
				if err != nil {
					return err
				}
				data, err := msg.MarshalJSON()
				if err != nil {
					return err
				}
				if err := nextCtxBkt.Put(u64tob(key), data); err != nil {
					return err
				}
			}
		}

		// switch current context
		return contexts.Put([]byte(curStr), nextContext)
	})
}

// Shrink context
func (c *ContextBucket) ShrinkTo(prefix string, keepLastN int) error {
	return c.DB.Update(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(c.CtxBucketName))
		if contexts == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		curStr := prepareKey(prefix, "current")
		currentContext := contexts.Get([]byte(curStr))
		if currentContext == nil {
			return fmt.Errorf("%s context not found", curStr)
		}
		ctxa := prepareKey(prefix, "ctxA")
		nextContext := []byte(ctxa)
		if string(currentContext) == ctxa {
			nextContext = []byte(prepareKey(prefix, "ctxB"))
		}
		// cleanup next context
		if err := contexts.DeleteBucket(nextContext); err != nil {
			return err
		}
		// create next context
		nextCtxBkt, err := contexts.CreateBucketIfNotExists(nextContext)
		if err != nil {
			return err
		}

		msgs := make([][]byte, 0, keepLastN)

		// collect messages
		curCtxBkt := contexts.Bucket(currentContext)
		if curCtxBkt == nil {
			return fmt.Errorf("current context bucket not found")
		}
		cur := curCtxBkt.Cursor()
		counter := 0
		for k, v := cur.Last(); (k != nil) && (counter < keepLastN); k, v = cur.Prev() {
			msgs = append(msgs, v)
			counter++
		}
		if len(msgs) == 0 {
			return fmt.Errorf("no messages found, 0 msgs collected from %s context", curStr)
		}

		// insert messages
		for i := len(msgs) - 1; i >= 0; i-- {
			key, err := nextCtxBkt.NextSequence()
			if err != nil {
				return err
			}
			if err := nextCtxBkt.Put(u64tob(key), msgs[i]); err != nil {
				return err
			}
		}

		// switch current context
		log.Infoln("Context bucket", c.CtxBucketName, "shrunk to", keepLastN, "messages")
		return contexts.Put([]byte(curStr), nextContext)
	})
}

// set key in bucket
func (c *ContextBucket) Set(key string, value []byte) error {
	if key == "" {
		return fmt.Errorf("bucket key cannot be empty")
	}
	return c.DB.Batch(func(tx *bbolt.Tx) error {
		bucket := tx.Bucket([]byte(c.CtxBucketName))
		if bucket == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		return bucket.Put([]byte(key), value)
	})
}

// get key from bucket
func (c *ContextBucket) Get(key string) ([]byte, error) {
	var value []byte
	err := c.DB.View(func(tx *bbolt.Tx) error {
		bucket := tx.Bucket([]byte(c.CtxBucketName))
		if bucket == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		value = bucket.Get([]byte(key))
		return nil
	})
	return value, err
}

// prepare string with or without prefix
func prepareKey(prefix string, key string) string {
	if prefix == "" {
		return key
	}
	return strings.Join([]string{prefix, key}, "_")
}

// CreateNestedBucket creates a nested bucket if it doesn't exist.
// This method is idempotent - it returns nil if the bucket already exists.
func (c *ContextBucket) CreateNestedBucket(bucketName string) error {
	return c.DB.Update(func(tx *bbolt.Tx) error {
		root := tx.Bucket([]byte(c.CtxBucketName))
		if root == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		_, err := root.CreateBucketIfNotExists([]byte(bucketName))
		return err
	})
}

// CreateRun stores a new run in the nested "runs" bucket.
// It generates a ULID for the run if ID is empty, sets CreatedAt,
// and ensures the runs bucket exists before storing.
func (c *ContextBucket) CreateRun(run *models.Run) error {
	// Ensure runs bucket exists
	if err := c.CreateNestedBucket("runs"); err != nil {
		return fmt.Errorf("create runs bucket: %w", err)
	}

	// Generate ULID if not provided
	if run.ID == "" {
		id, err := ulid.New()
		if err != nil {
			return fmt.Errorf("generate run ID: %w", err)
		}
		run.ID = id.String()
	}

	// Set creation time
	if run.CreatedAt.IsZero() {
		run.CreatedAt = time.Now()
	}

	// Set ChatID from bucket name (extracted from context bucket name)
	// The bucket name format is typically the chat identifier

	return c.DB.Update(func(tx *bbolt.Tx) error {
		root := tx.Bucket([]byte(c.CtxBucketName))
		if root == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		runsBucket := root.Bucket([]byte("runs"))
		if runsBucket == nil {
			return models.ErrBucketNotFound
		}

		data, err := json.Marshal(run)
		if err != nil {
			return fmt.Errorf("marshal run: %w", err)
		}

		return runsBucket.Put([]byte(run.ID), data)
	})
}

// GetRun retrieves a run by ID from the nested "runs" bucket.
// Returns ErrRunNotFound if the run doesn't exist.
func (c *ContextBucket) GetRun(runID string) (*models.Run, error) {
	var run *models.Run

	err := c.DB.View(func(tx *bbolt.Tx) error {
		root := tx.Bucket([]byte(c.CtxBucketName))
		if root == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		runsBucket := root.Bucket([]byte("runs"))
		if runsBucket == nil {
			return models.ErrBucketNotFound
		}

		data := runsBucket.Get([]byte(runID))
		if data == nil {
			return models.ErrRunNotFound
		}

		var r models.Run
		if err := json.Unmarshal(data, &r); err != nil {
			return fmt.Errorf("unmarshal run: %w", err)
		}
		run = &r
		return nil
	})

	return run, err
}

// UpdateRun updates an existing run in the nested "runs" bucket.
// Returns ErrRunNotFound if the run doesn't exist.
func (c *ContextBucket) UpdateRun(run *models.Run) error {
	// Ensure runs bucket exists
	if err := c.CreateNestedBucket("runs"); err != nil {
		return fmt.Errorf("create runs bucket: %w", err)
	}

	return c.DB.Update(func(tx *bbolt.Tx) error {
		root := tx.Bucket([]byte(c.CtxBucketName))
		if root == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		runsBucket := root.Bucket([]byte("runs"))
		if runsBucket == nil {
			return models.ErrBucketNotFound
		}

		// Verify run exists
		existing := runsBucket.Get([]byte(run.ID))
		if existing == nil {
			return models.ErrRunNotFound
		}

		data, err := json.Marshal(run)
		if err != nil {
			return fmt.Errorf("marshal run: %w", err)
		}

		return runsBucket.Put([]byte(run.ID), data)
	})
}

// DeleteRun removes a run by ID from the nested "runs" bucket.
// Returns ErrRunNotFound if the run doesn't exist.
func (c *ContextBucket) DeleteRun(runID string) error {
	return c.DB.Update(func(tx *bbolt.Tx) error {
		root := tx.Bucket([]byte(c.CtxBucketName))
		if root == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		runsBucket := root.Bucket([]byte("runs"))
		if runsBucket == nil {
			return models.ErrBucketNotFound
		}

		// Verify run exists
		existing := runsBucket.Get([]byte(runID))
		if existing == nil {
			return models.ErrRunNotFound
		}

		return runsBucket.Delete([]byte(runID))
	})
}

// ListPendingRuns returns all pending runs scheduled at or before the threshold time.
// Returns an empty slice if no runs match (not an error).
func (c *ContextBucket) ListPendingRuns(threshold time.Time) ([]*models.Run, error) {
	var runs []*models.Run

	err := c.DB.View(func(tx *bbolt.Tx) error {
		root := tx.Bucket([]byte(c.CtxBucketName))
		if root == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		runsBucket := root.Bucket([]byte("runs"))
		if runsBucket == nil {
			// No runs bucket means no pending runs - return empty slice
			return nil
		}

		return runsBucket.ForEach(func(k, v []byte) error {
			var run models.Run
			if err := json.Unmarshal(v, &run); err != nil {
				// Log warning and skip corrupted entry
				log.Warnf("failed to unmarshal run %s: %v", string(k), err)
				return nil
			}

			// Filter: status == pending AND ScheduledFor <= threshold
			if run.Status == models.StatusPending && !run.ScheduledFor.After(threshold) {
				runs = append(runs, &run)
			}
			return nil
		})
	})

	return runs, err
}

// ListArchivableRuns returns all completed/failed runs with CompletedAt before the threshold.
// Returns an empty slice if no runs match (not an error).
func (c *ContextBucket) ListArchivableRuns(threshold time.Time) ([]*models.Run, error) {
	var runs []*models.Run

	err := c.DB.View(func(tx *bbolt.Tx) error {
		root := tx.Bucket([]byte(c.CtxBucketName))
		if root == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		runsBucket := root.Bucket([]byte("runs"))
		if runsBucket == nil {
			// No runs bucket means no archivable runs - return empty slice
			return nil
		}

		return runsBucket.ForEach(func(k, v []byte) error {
			var run models.Run
			if err := json.Unmarshal(v, &run); err != nil {
				// Log warning and skip corrupted entry
				log.Warnf("failed to unmarshal run %s: %v", string(k), err)
				return nil
			}

			// Filter: status.Terminal() AND CompletedAt < threshold
			if run.Status.Terminal() && run.CompletedAt != nil && run.CompletedAt.Before(threshold) {
				runs = append(runs, &run)
			}
			return nil
		})
	})

	return runs, err
}

// ListAllRuns returns all runs in the bucket regardless of status.
// Used by controller recovery pass to find zombie runs.
func (c *ContextBucket) ListAllRuns() ([]*models.Run, error) {
	var runs []*models.Run

	err := c.DB.View(func(tx *bbolt.Tx) error {
		root := tx.Bucket([]byte(c.CtxBucketName))
		if root == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		runsBucket := root.Bucket([]byte("runs"))
		if runsBucket == nil {
			return nil // No runs bucket = no runs
		}

		return runsBucket.ForEach(func(k, v []byte) error {
			var run models.Run
			if err := json.Unmarshal(v, &run); err != nil {
				log.Warnf("failed to unmarshal run %s: %v", string(k), err)
				return nil
			}
			runs = append(runs, &run)
			return nil
		})
	})

	return runs, err
}
