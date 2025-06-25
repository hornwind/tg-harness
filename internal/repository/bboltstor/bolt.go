package bboltstor

import (
	"encoding/binary"
	"fmt"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/logging"
	"go.etcd.io/bbolt"
)

var (
	log = logging.GetLogger()
)

type Repository struct {
	// CtxBucketName string
	db *bbolt.DB
}

type ContextBucket struct {
	CtxBucketName string
	db            *bbolt.DB
}

// check interfaces
var _ models.Repository = (*Repository)(nil)
var _ models.ContextBucket = (*ContextBucket)(nil)

// func NewRepository(db *bbolt.DB) *Repository {
// 	return &Repository{db: db}
// }

func OpenOrCreateRepository(path, ctxBucketName string) (*Repository, error) {
	if ctxBucketName == "" {
		ctxBucketName = "contexts"
	}
	db, err := bbolt.Open(path, 0600, nil)
	if err != nil {
		log.Fatal(err)
	}

	s := &Repository{
		db: db,
	}

	// if err := s.InitContextBucket(ctxBucketName); err != nil {
	// 	log.Fatal(err)
	// }
	// s.CtxBucketName = ctxBucketName

	return s, err
}

func (r *Repository) GetContextBucket(ctxBucketName string) (models.ContextBucket, error) {
	if err := r.InitContextBucket(ctxBucketName); err != nil {
		return nil, err
	}
	return &ContextBucket{
		CtxBucketName: ctxBucketName,
		db:            r.db,
	}, nil
}

func (r *Repository) Close() {
	r.db.Close()
}

// itob returns an 8-byte big endian representation of v.
func itob(v int) []byte {
	b := make([]byte, 8)
	binary.BigEndian.PutUint64(b, uint64(v))
	return b
}

// create bucket
func (r *Repository) CreateBucket(bucketName string) error {
	return r.db.Update(func(tx *bbolt.Tx) error {
		_, err := tx.CreateBucketIfNotExists([]byte(bucketName))
		return err
	})
}

// init context bucket rootBucketName, inner buckets: ctxA, ctxB and "current" key
func (r *Repository) InitContextBucket(ctxBucketName string) error {
	return r.db.Update(func(tx *bbolt.Tx) error {
		root, err := tx.CreateBucketIfNotExists([]byte(ctxBucketName))
		if err != nil {
			return err
		}
		_, err = root.CreateBucketIfNotExists([]byte("ctxA"))
		if err != nil {
			return err
		}
		_, err = root.CreateBucketIfNotExists([]byte("ctxB"))
		if err != nil {
			return err
		}
		if root.Get([]byte("current")) == nil {
			if err := root.Put([]byte("current"), []byte("ctxA")); err != nil {
				return err
			}
		}
		log.Infoln("Context bucket initialized. Current context: ", string(root.Get([]byte("current"))))
		return err
	})
}

// delete bucket
func (r *Repository) DeleteBucket(bucketName string) error {
	return r.db.Update(func(tx *bbolt.Tx) error {
		return tx.DeleteBucket([]byte(bucketName))
	})
}

// store message into current context
func (c *ContextBucket) StoreMessage(message models.Message) error {
	return c.db.Batch(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(c.CtxBucketName))
		if contexts == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}

		currentContext := contexts.Get([]byte("current"))
		if currentContext == nil {
			return fmt.Errorf("current context not found")
		}

		curCtxBkt := contexts.Bucket(currentContext)
		if curCtxBkt == nil {
			return fmt.Errorf("current context bucket not found")
		}

		data, err := message.MarshalJSON()
		if err != nil {
			return err
		}
		key, err := curCtxBkt.NextSequence()
		if err != nil {
			return err
		}
		return curCtxBkt.Put([]byte(itob(int(key))), data)
	})
}

// get messages
func (c *ContextBucket) GetMessages(bucketName string) ([]*models.Message, error) {
	var messages []*models.Message
	err := c.db.View(func(tx *bbolt.Tx) error {
		bucket := tx.Bucket([]byte(bucketName))
		if bucket == nil {
			return nil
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

// get last message from current context
func (c *ContextBucket) GetLastMessage() (*models.Message, error) {
	var lastMsg *models.Message
	err := c.db.View(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(c.CtxBucketName))
		if contexts == nil {
			log.Error("Root bucket not found")
			return nil
		}
		currentContext := contexts.Get([]byte("current"))
		if currentContext == nil {
			return fmt.Errorf("current context not found")
		}
		curCtxBkt := contexts.Bucket(currentContext)
		if curCtxBkt == nil {
			return fmt.Errorf("current context bucket not found")
		}
		_, v := curCtxBkt.Cursor().Last()
		if v == nil {
			return fmt.Errorf("last message not found")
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

// get current context
func (c *ContextBucket) GetCurrentContext() ([]*models.Message, error) {
	var messages []*models.Message
	err := c.db.View(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(c.CtxBucketName))
		if contexts == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		currentContext := contexts.Get([]byte("current"))
		if currentContext == nil {
			return fmt.Errorf("current context not found")
		}
		ctxBkt := contexts.Bucket(currentContext)
		if ctxBkt == nil {
			return fmt.Errorf("current context bucket not found")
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
	return messages, err
}

// Store new context and switch curernt context
func (c *ContextBucket) StoreAndSwitchContext(ctxMsgs []*models.Message) error {
	return c.db.Update(func(tx *bbolt.Tx) error {
		contexts := tx.Bucket([]byte(c.CtxBucketName))
		if contexts == nil {
			return fmt.Errorf("bucket %s not found", c.CtxBucketName)
		}
		currentContext := contexts.Get([]byte("current"))
		if currentContext == nil {
			return fmt.Errorf("current context not found")
		}
		nextContext := []byte("ctxA")
		if string(currentContext) == "ctxA" {
			nextContext = []byte("ctxB")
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
			if err := nextCtxBkt.Put([]byte(itob(int(key))), data); err != nil {
				return err
			}
		}

		return contexts.Put([]byte("current"), nextContext)
	})
}

// delete message
func (r *Repository) DeleteMessage(bucketName string, id int) error {
	return r.db.Update(func(tx *bbolt.Tx) error {
		bucket := tx.Bucket([]byte(bucketName))
		if bucket == nil {
			return nil
		}
		return bucket.Delete([]byte(itob(id)))
	})
}
