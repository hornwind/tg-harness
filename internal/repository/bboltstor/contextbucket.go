package bboltstor

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/messagestorage"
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

func decodeStoredMessage(raw []byte) (*models.Message, error) {
	msg, err := messagestorage.Decode(raw)
	if err != nil {
		return nil, fmt.Errorf("decode stored message: %w", err)
	}
	return &msg, nil
}

func forEachMessageRow(bucket *bbolt.Bucket, fn func(k, v []byte) error) error {
	return bucket.ForEach(func(k, v []byte) error {
		if len(k) != 8 {
			// Reserved non-record keys never surface as messages.
			return nil
		}
		return fn(k, v)
	})
}

func appendRowsTx(contexts *bbolt.Bucket, prefix string, rows [][]byte) error {
	curStr := prepareKey(prefix, "current")
	currentContext := contexts.Get([]byte(curStr))
	if currentContext == nil {
		return fmt.Errorf("current %s not found", curStr)
	}
	curCtxBkt := contexts.Bucket(currentContext)
	if curCtxBkt == nil {
		return fmt.Errorf("current %s bucket not found", curStr)
	}
	for _, row := range rows {
		key, err := curCtxBkt.NextSequence()
		if err != nil {
			return err
		}
		if err := curCtxBkt.Put(u64tob(key), row); err != nil {
			return err
		}
	}
	return nil
}

func switchContextTx(contexts *bbolt.Bucket, prefix string, rows [][]byte) error {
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
	for _, row := range rows {
		key, err := nextCtxBkt.NextSequence()
		if err != nil {
			return err
		}
		if err := nextCtxBkt.Put(u64tob(key), row); err != nil {
			return err
		}
	}
	// switch current context
	if err := rotateIncarnation(contexts, prefix); err != nil {
		return err
	}
	return contexts.Put([]byte(curStr), nextContext)
}

func encodeRows(messages []models.Message) ([][]byte, error) {
	rows := make([][]byte, 0, len(messages))
	for _, msg := range messages {
		raw, err := messagestorage.Encode(msg)
		if err != nil {
			return nil, err
		}
		rows = append(rows, raw)
	}
	return rows, nil
}

// store message into current context
func (c *ContextBucket) StoreMessages(prefix string, messages []models.Message) error {
	rows, err := encodeRows(messages)
	if err != nil {
		return err
	}
	return c.DB.Batch(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(c.CtxBucketName))
		if contexts == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		return appendRowsTx(contexts, prefix, rows)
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
		return forEachMessageRow(bucket, func(k, v []byte) error {
			msg, err := decodeStoredMessage(v)
			if err != nil {
				return err
			}
			messages = append(messages, msg)
			return nil
		})
	})
	if err != nil {
		return nil, err
	}
	return messages, nil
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
		cur := curCtxBkt.Cursor()
		for k, v := cur.Last(); k != nil; k, v = cur.Prev() {
			if len(k) != 8 {
				continue
			}
			msg, err := decodeStoredMessage(v)
			if err != nil {
				return err
			}
			lastMsg = msg
			return nil
		}
		log.WithString("context", ctxName).Debug("no messages found")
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

		return forEachMessageRow(ctxBkt, func(k, v []byte) error {
			msg, err := decodeStoredMessage(v)
			if err != nil {
				return err
			}
			messages = append(messages, msg)
			return nil
		})
	})
	// log.Debugf("Successfully retrieved %d messages from current context in bucket %s", len(messages), c.CtxBucketName)
	if err != nil {
		return nil, err
	}
	return messages, nil
}

// Store new context and switch current context
func (c *ContextBucket) StoreAndSwitchContext(prefix string, ctxMsgs []*models.Message) error {
	rows := make([][]byte, 0, len(ctxMsgs))
	for _, msg := range ctxMsgs {
		if msg == nil {
			return fmt.Errorf("message cannot be nil")
		}
		raw, err := messagestorage.Encode(*msg)
		if err != nil {
			return err
		}
		rows = append(rows, raw)
	}
	return c.DB.Update(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(c.CtxBucketName))
		if contexts == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		return switchContextTx(contexts, prefix, rows)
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
		curCtxBkt := contexts.Bucket(currentContext)
		if curCtxBkt == nil {
			return fmt.Errorf("current context bucket not found")
		}
		if keepLastN <= 0 {
			return fmt.Errorf("no messages found, 0 msgs collected from %s context", curStr)
		}

		var rawRows [][]byte
		var messages []models.Message
		if err := forEachMessageRow(curCtxBkt, func(k, v []byte) error {
			msg, err := messagestorage.Decode(v)
			if err != nil {
				return err
			}
			rawRows = append(rawRows, bytes.Clone(v))
			messages = append(messages, msg)
			return nil
		}); err != nil {
			return err
		}
		if len(rawRows) == 0 {
			return fmt.Errorf("no messages found, 0 msgs collected from %s context", curStr)
		}

		split := max(len(rawRows)-keepLastN, 0)
		adjusted, err := messagestorage.ValidateAndAdjustSplit(messages, split)
		if err != nil {
			return fmt.Errorf("invalid shrink cut: %w", err)
		}

		log.Infoln("Context bucket", c.CtxBucketName, "shrunk to", keepLastN, "messages")
		return switchContextTx(contexts, prefix, rawRows[adjusted:])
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
		value = bytes.Clone(bucket.Get([]byte(key)))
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

// -------------------- Record identities for two-phase acknowledgment --------------------

// RecordIdentity identifies one record inside the active nested context
// bucket: the bucket's durable incarnation token plus the record's local
// sequence key. The sequence alone is not a restart-safe identity because
// recreating a nested bucket resets its sequence counter; the incarnation
// rotates on every recreation, so a stale identity can never name a record
// of a newer bucket that reused the same local sequence.
type RecordIdentity struct {
	Incarnation string `json:"incarnation"`
	Sequence    uint64 `json:"sequence"`
}

// KeyedMessage pairs one stored record with its identity.
type KeyedMessage struct {
	Identity RecordIdentity
	Msg      *models.Message
}

// incarnationKeyName returns the root-bucket key holding the active nested
// bucket's incarnation token for a prefix. A root key (beside tasks or
// compacted_context) keeps nested message iteration untouched.
func incarnationKeyName(prefix string) string {
	return prepareKey(prefix, "incarnation")
}

// ensureIncarnation returns the active nested bucket's incarnation token,
// atomically assigning a fresh durable token to a legacy bucket that never
// had one. Read-or-create inside the caller's transaction makes concurrent
// first reads converge on a single token.
func ensureIncarnation(root *bbolt.Bucket, prefix string) (string, error) {
	key := []byte(incarnationKeyName(prefix))
	if v := root.Get(key); v != nil {
		return string(v), nil
	}
	id, err := ulid.New()
	if err != nil {
		return "", fmt.Errorf("generate incarnation token: %w", err)
	}
	if err := root.Put(key, []byte(id.String())); err != nil {
		return "", err
	}
	return id.String(), nil
}

// rotateIncarnation replaces the incarnation token. Called only when the
// nested bucket is recreated (the A/B switch or a shrink), so identities
// issued for the previous bucket instance can never match fresh records.
func rotateIncarnation(root *bbolt.Bucket, prefix string) error {
	id, err := ulid.New()
	if err != nil {
		return fmt.Errorf("generate incarnation token: %w", err)
	}
	return root.Put([]byte(incarnationKeyName(prefix)), []byte(id.String()))
}

// activeAccumulationBkt resolves the active nested bucket for a prefix
// inside the caller's transaction.
func activeAccumulationBkt(contexts *bbolt.Bucket, prefix string) (*bbolt.Bucket, error) {
	curStr := prepareKey(prefix, "current")
	currentContext := contexts.Get([]byte(curStr))
	if currentContext == nil {
		return nil, fmt.Errorf("context %s not found", curStr)
	}
	curCtxBkt := contexts.Bucket(currentContext)
	if curCtxBkt == nil {
		return nil, fmt.Errorf("%s context bucket not found", currentContext)
	}
	return curCtxBkt, nil
}

// GetCurrentContextWithKeys returns the records of the active nested
// context bucket together with per-record identities. A legacy bucket
// without an incarnation token gets one atomically on this first
// identity-bearing read; the records themselves are never touched.
func (c *ContextBucket) GetCurrentContextWithKeys(prefix string) ([]KeyedMessage, error) {
	var keyed []KeyedMessage
	err := c.DB.Update(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(c.CtxBucketName))
		if contexts == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		curCtxBkt, err := activeAccumulationBkt(contexts, prefix)
		if err != nil {
			return err
		}
		incarnation, err := ensureIncarnation(contexts, prefix)
		if err != nil {
			return err
		}
		return forEachMessageRow(curCtxBkt, func(k, v []byte) error {
			msg, err := decodeStoredMessage(v)
			if err != nil {
				return err
			}
			keyed = append(keyed, KeyedMessage{
				Identity: RecordIdentity{
					Incarnation: incarnation,
					Sequence:    binary.BigEndian.Uint64(k),
				},
				Msg: msg,
			})
			return nil
		})
	})
	if err != nil {
		return nil, err
	}
	return keyed, nil
}

// GetCurrentContextWithNormalizedTimestamps returns the active nested
// context's records with durable arrival timestamps: a record stored
// without a timestamp (the timestamp-less message branch, or legacy data)
// receives the arrival time exactly once, persisted in this same
// transaction at the same key. Identity, sequence, text, and the
// active-context pointer are untouched; any failure rolls the whole
// transaction back, so normalization is all-or-nothing and a persisted
// timestamp survives repository close and reopen.
func (c *ContextBucket) GetCurrentContextWithNormalizedTimestamps(prefix string, arrival time.Time) ([]KeyedMessage, error) {
	stamp := arrival.Format(time.RFC1123Z)
	var keyed []KeyedMessage
	err := c.DB.Update(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(c.CtxBucketName))
		if contexts == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		curCtxBkt, err := activeAccumulationBkt(contexts, prefix)
		if err != nil {
			return err
		}
		incarnation, err := ensureIncarnation(contexts, prefix)
		if err != nil {
			return err
		}
		return forEachMessageRow(curCtxBkt, func(k, v []byte) error {
			msg, err := decodeStoredMessage(v)
			if err != nil {
				return err
			}
			if msg.Timestamp == "" {
				normalizedRaw, err := messagestorage.SetTimestamp(v, stamp)
				if err != nil {
					return err
				}
				normalizedMsg, err := decodeStoredMessage(normalizedRaw)
				if err != nil {
					return err
				}
				if err := curCtxBkt.Put(k, normalizedMsg.StorageRecord); err != nil {
					return err
				}
				msg = normalizedMsg
			}
			keyed = append(keyed, KeyedMessage{
				Identity: RecordIdentity{
					Incarnation: incarnation,
					Sequence:    binary.BigEndian.Uint64(k),
				},
				Msg: msg,
			})
			return nil
		})
	})
	if err != nil {
		return nil, err
	}
	return keyed, nil
}

// RemoveRecordsByIdentities deletes exactly the records named by ids from
// the active nested context bucket in one transaction. Identities whose
// incarnation does not match the active bucket's current token are stale
// (the bucket was recreated since they were read) and are skipped: a stale
// identity must never delete a fresh record whose local sequence repeats.
// Missing and duplicate identities are no-ops. The active-context pointer
// is never modified.
func (c *ContextBucket) RemoveRecordsByIdentities(prefix string, ids []RecordIdentity) error {
	return c.DB.Update(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(c.CtxBucketName))
		if contexts == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		curCtxBkt, err := activeAccumulationBkt(contexts, prefix)
		if err != nil {
			return err
		}
		incarnation, err := ensureIncarnation(contexts, prefix)
		if err != nil {
			return err
		}
		for _, id := range ids {
			if id.Incarnation != incarnation {
				continue
			}
			if err := curCtxBkt.Delete(u64tob(id.Sequence)); err != nil {
				return err
			}
		}
		return nil
	})
}

type compactionRevision struct {
	Context     string  `json:"context"`
	Bucket      string  `json:"bucket"`
	Incarnation *string `json:"incarnation"`
}

func makeCompactionRevision(contextName string, currentContext, incarnation []byte) (string, error) {
	rev := compactionRevision{
		Context: contextName,
		Bucket:  string(currentContext),
	}
	if incarnation != nil {
		token := string(incarnation)
		rev.Incarnation = &token
	}
	raw, err := json.Marshal(rev)
	if err != nil {
		return "", err
	}
	return string(raw), nil
}

func sameStoredBytes(a, b []byte) bool {
	if (a == nil) != (b == nil) {
		return false
	}
	return bytes.Equal(a, b)
}

// ReadCompactionState reads the main history, requested root keys and a
// revision naming the active bucket instance in one read transaction. Legacy
// buckets are not mutated; expected message StorageRecord bytes are the
// exact raw rows committed later.
func (c *ContextBucket) ReadCompactionState(keys []string) ([]*models.Message, map[string][]byte, string, error) {
	var history []*models.Message
	var values map[string][]byte
	var revision string
	err := c.DB.View(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(c.CtxBucketName))
		if contexts == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		curStr := prepareKey("", "current")
		currentContext := contexts.Get([]byte(curStr))
		if currentContext == nil {
			return fmt.Errorf("%s context not found", curStr)
		}
		ctxBkt := contexts.Bucket(currentContext)
		if ctxBkt == nil {
			return fmt.Errorf("%s context bucket not found", currentContext)
		}
		rev, err := makeCompactionRevision(c.CtxBucketName, currentContext, contexts.Get([]byte(incarnationKeyName(""))))
		if err != nil {
			return err
		}

		var messages []*models.Message
		if err := forEachMessageRow(ctxBkt, func(k, v []byte) error {
			msg, err := decodeStoredMessage(v)
			if err != nil {
				return err
			}
			messages = append(messages, msg)
			return nil
		}); err != nil {
			return err
		}
		flat := make([]models.Message, len(messages))
		for i, msg := range messages {
			if msg == nil {
				return fmt.Errorf("decoded message %d is nil", i)
			}
			flat[i] = *msg
		}
		if _, err := messagestorage.ValidateAndAdjustSplit(flat, 0); err != nil {
			return fmt.Errorf("invalid active history: %w", err)
		}

		requested := make(map[string][]byte, len(keys))
		for _, key := range keys {
			requested[key] = bytes.Clone(contexts.Get([]byte(key)))
		}
		history = messages
		values = requested
		revision = rev
		return nil
	})
	if err != nil {
		return nil, nil, "", err
	}
	return history, values, revision, nil
}

// CommitCompactionState atomically verifies the expected main-history snapshot
// and root key values, writes the tail and updates, and switches the active
// bucket. expected messages must carry StorageRecord bytes from the snapshot.
func (c *ContextBucket) CommitCompactionState(expected []*models.Message, expectedValues map[string][]byte, revision string, tail []*models.Message, updates map[string][]byte) error {
	if revision == "" {
		return fmt.Errorf("compaction revision is empty")
	}
	expectedRaw := make([][]byte, len(expected))
	flatExpected := make([]models.Message, len(expected))
	for i, msg := range expected {
		if msg == nil {
			return fmt.Errorf("expected message %d is nil", i)
		}
		if len(msg.StorageRecord) == 0 {
			return fmt.Errorf("expected message %d has no stored record", i)
		}
		expectedRaw[i] = bytes.Clone(msg.StorageRecord)
		flatExpected[i] = *msg
	}
	if _, err := messagestorage.ValidateAndAdjustSplit(flatExpected, 0); err != nil {
		return fmt.Errorf("invalid expected history: %w", err)
	}

	tailRows := make([][]byte, len(tail))
	flatTail := make([]models.Message, len(tail))
	for i, msg := range tail {
		if msg == nil {
			return fmt.Errorf("tail message %d is nil", i)
		}
		raw, err := messagestorage.Encode(*msg)
		if err != nil {
			return fmt.Errorf("encode tail message %d: %w", i, err)
		}
		tailRows[i] = raw
		flatTail[i] = *msg
	}
	if _, err := messagestorage.ValidateAndAdjustSplit(flatTail, 0); err != nil {
		return fmt.Errorf("invalid compaction tail: %w", err)
	}

	return c.DB.Update(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(c.CtxBucketName))
		if contexts == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		curStr := prepareKey("", "current")
		currentContext := contexts.Get([]byte(curStr))
		if currentContext == nil {
			return fmt.Errorf("%s context not found", curStr)
		}
		ctxBkt := contexts.Bucket(currentContext)
		if ctxBkt == nil {
			return fmt.Errorf("%s context bucket not found", currentContext)
		}
		currentRevision, err := makeCompactionRevision(c.CtxBucketName, currentContext, contexts.Get([]byte(incarnationKeyName(""))))
		if err != nil {
			return err
		}
		if currentRevision != revision {
			return fmt.Errorf("compaction state is stale: active bucket revision changed")
		}

		var count int
		if err := forEachMessageRow(ctxBkt, func(k, v []byte) error {
			if count >= len(expectedRaw) {
				return fmt.Errorf("compaction state is stale: unexpected appended record")
			}
			if !bytes.Equal(v, expectedRaw[count]) {
				return fmt.Errorf("compaction state is stale: record %d changed", count)
			}
			count++
			return nil
		}); err != nil {
			return err
		}
		if count != len(expectedRaw) {
			return fmt.Errorf("compaction state is stale: expected %d records, found %d", len(expectedRaw), count)
		}
		for key, want := range expectedValues {
			if !sameStoredBytes(contexts.Get([]byte(key)), want) {
				return fmt.Errorf("compaction state is stale: root key %q changed", key)
			}
		}

		if err := switchContextTx(contexts, "", tailRows); err != nil {
			return err
		}
		for key, value := range updates {
			if err := contexts.Put([]byte(key), value); err != nil {
				return err
			}
		}
		return nil
	})
}

// CommitAccumulationTurn appends the main history records and advances the
// acknowledgment intent root key in one transaction when the current intent
// still matches expected.
func (c *ContextBucket) CommitAccumulationTurn(messages []models.Message, key string, expected, committed []byte) error {
	if key == "" {
		return fmt.Errorf("accumulation turn key is empty")
	}
	if len(expected) == 0 {
		return fmt.Errorf("expected accumulation intent is empty")
	}
	rows, err := encodeRows(messages)
	if err != nil {
		return err
	}
	return c.DB.Update(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(c.CtxBucketName))
		if contexts == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		if !bytes.Equal(contexts.Get([]byte(key)), expected) {
			return fmt.Errorf("accumulation intent %s is stale or missing", key)
		}
		if err := appendRowsTx(contexts, "", rows); err != nil {
			return err
		}
		return contexts.Put([]byte(key), committed)
	})
}
