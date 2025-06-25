package bboltstor

import (
	"encoding/binary"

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

// check interface
var _ models.Repository = (*Repository)(nil)

func (r *Repository) GetContextBucket(ctxBucketName string) (models.ContextBucket, error) {
	if err := r.InitContextBucket(ctxBucketName); err != nil {
		return nil, err
	}
	log.Infof("Context bucket %s initialized", ctxBucketName)
	return &ContextBucket{
		CtxBucketName: ctxBucketName,
		DB:            r.db,
	}, nil
}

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
