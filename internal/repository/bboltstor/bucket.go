package bboltstor

import (
	"encoding/binary"
	"fmt"
	"slices"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/logging"
	"go.etcd.io/bbolt"
)

var (
	log         = logging.GetLogger()
	tgChatTypes = []string{"group", "supergroup", "private"}
)

type Repository struct {
	DB *bbolt.DB
}

// NewRepository wraps an already-open database handle. Use it when the
// process holds the bbolt DB itself; OpenOrCreateRepository remains the
// file-opening path.
func NewRepository(db *bbolt.DB) *Repository {
	return &Repository{DB: db}
}

// check interface
var _ models.Repository = (*Repository)(nil)

func (r *Repository) GetDB() *bbolt.DB {
	return r.DB
}

func OpenOrCreateRepository(path, ctxBucketName string) (*Repository, error) {
	if ctxBucketName == "" {
		ctxBucketName = "contexts"
	}
	_ = ctxBucketName // Suppress ineffassign warning until code is uncommented
	db, err := bbolt.Open(path, 0600, nil)
	if err != nil {
		log.Error(err)
		return nil, err
	}

	s := &Repository{
		DB: db,
	}

	// if err := s.InitContextBucket(ctxBucketName); err != nil {
	// 	log.Fatal(err)
	// }
	// s.CtxBucketName = ctxBucketName

	return s, nil
}

func (r *Repository) GetCtxBucket(bucketName string) (models.ContextBucket, error) {
	if bucketName == "" {
		return nil, fmt.Errorf("bucket name is empty")
	}
	if err := r.InitContextBucket(bucketName); err != nil {
		return nil, err
	}
	// log.Infof("Context bucket %s initialized", bucketName)

	return &ContextBucket{
		CtxBucketName: bucketName,
		DB:            r.DB,
	}, nil
}

// GetRunBucket returns a RunBucket for the given context bucket name.
// The ContextBucket type implements both ContextBucket and RunBucket interfaces.
func (r *Repository) GetRunBucket(bucketName string) (models.RunBucket, error) {
	if bucketName == "" {
		return nil, fmt.Errorf("bucket name is empty")
	}
	if err := r.InitContextBucket(bucketName); err != nil {
		return nil, err
	}

	return &ContextBucket{
		CtxBucketName: bucketName,
		DB:            r.DB,
	}, nil
}

func (r *Repository) Close() {
	if err := r.DB.Close(); err != nil {
		log.Errorf("Failed to close database: %v", err)
	}
}

// itob returns an 8-byte big endian representation of v.
func itob(v int) []byte {
	b := make([]byte, 8)
	binary.BigEndian.PutUint64(b, uint64(v))
	return b
}

// u64tob returns an 8-byte big endian representation of v.
func u64tob(v uint64) []byte {
	b := make([]byte, 8)
	binary.BigEndian.PutUint64(b, v)
	return b
}

// create bucket
func (r *Repository) CreateBucket(bucketName string) error {
	return r.DB.Update(func(tx *bbolt.Tx) error {
		_, err := tx.CreateBucketIfNotExists([]byte(bucketName))
		return err
	})
}

// init context bucket rootBucketName, inner buckets: ctxA, ctxB and "current" key
func (r *Repository) InitContextBucket(ctxBucketName string) error {
	if ctxBucketName == "" {
		return fmt.Errorf("context bucket name is empty")
	}
	ctxBuckets := []string{"ctxA", "ctxB", "accumulation_ctxA", "accumulation_ctxB", "runs"}

	return r.DB.Update(func(tx *bbolt.Tx) error {
		root, err := tx.CreateBucketIfNotExists([]byte(ctxBucketName))
		if err != nil {
			return err
		}
		for _, bucketName := range ctxBuckets {
			_, err = root.CreateBucketIfNotExists([]byte(bucketName))
			if err != nil {
				return err
			}
		}
		if root.Get([]byte("current")) == nil {
			if err := root.Put([]byte("current"), []byte("ctxA")); err != nil {
				return err
			}
		}
		if root.Get([]byte("accumulation_current")) == nil {
			if err := root.Put([]byte("accumulation_current"), []byte("accumulation_ctxA")); err != nil {
				return err
			}
		}
		// log.Infoln("Context bucket initialized. Current context: ", string(root.Get([]byte("current"))))
		return nil
	})
}

// delete bucket
func (r *Repository) DeleteBucket(bucketName string) error {
	if bucketName == "" {
		return fmt.Errorf("bucket name is empty")
	}
	return r.DB.Update(func(tx *bbolt.Tx) error {
		return tx.DeleteBucket([]byte(bucketName))
	})
}

// delete message
func (r *Repository) DeleteMessage(bucketName string, id int) error {
	if bucketName == "" {
		return fmt.Errorf("bucket name is empty")
	}
	return r.DB.Update(func(tx *bbolt.Tx) error {
		bucket := tx.Bucket([]byte(bucketName))
		if bucket == nil {
			return fmt.Errorf("bucket \"%s\" not found", bucketName)
		}
		return bucket.Delete(itob(id))
	})
}

// get buckets
func (r *Repository) GetBuckets() ([]string, error) {
	var buckets []string
	err := r.DB.View(func(tx *bbolt.Tx) error {
		c := tx.Cursor()
		for k, _ := c.First(); k != nil; k, _ = c.Next() {
			buckets = append(buckets, string(k))
		}
		return nil
	})
	return buckets, err
}

// GetGroupBuckets
func (r *Repository) GetTgBuckets() ([]string, error) {
	buckets := make([]string, 0, 8)
	allBuckets, err := r.GetBuckets()
	if err != nil {
		return nil, err
	}

	err = r.DB.View(func(tx *bbolt.Tx) error {
		for _, bucketName := range allBuckets {
			bucket := tx.Bucket([]byte(bucketName))
			if bucket == nil {
				continue
			}
			ct := bucket.Get([]byte("chatType"))
			if len(ct) > 0 {
				if slices.Contains(tgChatTypes, string(ct)) {
					buckets = append(buckets, bucketName)
				}
			}
		}
		return nil
	})

	return buckets, err
}
