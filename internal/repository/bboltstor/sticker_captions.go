package bboltstor

import (
	"fmt"
	"strings"
	"unicode/utf8"

	"go.etcd.io/bbolt"
)

const stickerCaptionsBucket = "sticker_captions"

// StickerCaptionStore shares sticker descriptions across all chats.
type StickerCaptionStore struct {
	repo *Repository
}

func NewStickerCaptionStore(repo *Repository) *StickerCaptionStore {
	return &StickerCaptionStore{repo: repo}
}

// Get copies the caption inside the read transaction. Invalid records are
// treated as missing so they can be regenerated.
func (s *StickerCaptionStore) Get(uniqueID string) (string, bool, error) {
	var caption string
	err := s.repo.DB.View(func(tx *bbolt.Tx) error {
		bucket := tx.Bucket([]byte(stickerCaptionsBucket))
		if bucket == nil {
			return nil
		}
		raw := bucket.Get([]byte(uniqueID))
		if utf8.Valid(raw) {
			caption = strings.TrimSpace(string(raw))
		}
		return nil
	})
	if err != nil {
		return "", false, fmt.Errorf("read cached caption for sticker %q: %w", uniqueID, err)
	}
	return caption, caption != "", nil
}

// Put creates a plain application root on first write, without chat buckets.
func (s *StickerCaptionStore) Put(uniqueID, caption string) error {
	if strings.TrimSpace(uniqueID) == "" {
		return fmt.Errorf("cannot cache sticker caption: unique ID is blank")
	}
	caption = strings.TrimSpace(caption)
	if caption == "" || !utf8.ValidString(caption) {
		return fmt.Errorf("cannot cache caption for sticker %q: caption must be nonblank UTF-8 text", uniqueID)
	}
	err := s.repo.DB.Update(func(tx *bbolt.Tx) error {
		bucket, err := tx.CreateBucketIfNotExists([]byte(stickerCaptionsBucket))
		if err != nil {
			return err
		}
		return bucket.Put([]byte(uniqueID), []byte(caption))
	})
	if err != nil {
		return fmt.Errorf("store cached caption for sticker %q: %w", uniqueID, err)
	}
	return nil
}
