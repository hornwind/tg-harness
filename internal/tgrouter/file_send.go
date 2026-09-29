package tgrouter

import (
	"context"
	"fmt"
	"path/filepath"
	"slices"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/logging"

	tele "gopkg.in/telebot.v4"
)

// interSendPause is the pacing between consecutive sends to one chat,
// keeping multi-part deliveries clear of Telegram's flood limits.
const interSendPause = 100 * time.Millisecond

type attachmentMode int

const (
	attachmentNone attachmentMode = iota
	attachmentPhotoAlbum
	attachmentDocuments
)

// attachmentPlan is the send decision for one carriage's attachments.
type attachmentPlan struct {
	mode      attachmentMode
	documents []string // documents mode: Files entries then Images entries
	photos    []string // photo-album mode: Images entries
}

// planAttachments applies the delivery matrix: only Images means a photo
// album; any Files means every item (Files plus Images) is sent as a
// document, image files included - no automatic photo conversion.
func planAttachments(c *models.Carriage) attachmentPlan {
	if len(c.Files) > 0 {
		documents := make([]string, 0, len(c.Files)+len(c.Images))
		documents = append(documents, c.Files...)
		documents = append(documents, c.Images...)
		return attachmentPlan{mode: attachmentDocuments, documents: documents}
	}
	if len(c.Images) > 0 {
		return attachmentPlan{mode: attachmentPhotoAlbum, photos: slices.Clone(c.Images)}
	}
	return attachmentPlan{mode: attachmentNone}
}

// groupSendSizes splits n attachment sends into consecutive groups: full
// tens, then the remainder. A remainder of one stays a size-1 group on
// purpose: Telegram rejects one-item albums, and the sender dispatches a
// size-1 group as a plain single send instead of an album.
// 1->[1] 2..10->[n] 11->[10,1] 12->[10,2] 20->[10,10] 21->[10,10,1] 25->[10,10,5]
func groupSendSizes(n int) []int {
	if n <= 0 {
		return nil
	}
	if n <= 10 {
		return []int{n}
	}
	groups := make([]int, 0, n/10+1)
	for n > 10 {
		groups = append(groups, 10)
		n -= 10
	}
	return append(groups, n)
}

// attachmentSendOptions returns reply-linked send options when replyTo is
// set, else nil (plain send).
func attachmentSendOptions(replyTo int) *tele.SendOptions {
	if replyTo == 0 {
		return nil
	}
	return &tele.SendOptions{ReplyTo: &tele.Message{ID: replyTo}}
}

// attachmentTeleContext builds the send context for a carriage's
// attachments. It mirrors the minimal update shape the shared preamble
// assembles for text sends; only the chat recipient matters here.
func (o *routerOptions) attachmentTeleContext(carriage *models.Carriage) tele.Context {
	return o.Bot.NewContext(tele.Update{
		Message: &tele.Message{
			Chat: &tele.Chat{
				ID: carriage.ChatID,
			},
		},
	})
}

// sendDocuments sends each planned group: a size-1 group as a single
// document send, larger groups as a document album (no captions). A failed
// group logs and the remaining groups still send - a file deleted between
// validation and send fails here and is accepted residual risk. ctx makes
// the pacing shutdown-aware: a done context stops the remaining groups
// without ever duplicating a send, with one abandonment log per sequence.
func (o *routerOptions) sendDocuments(ctx context.Context, carriage *models.Carriage, paths []string) {
	opts := attachmentSendOptions(carriage.ReplyTo)
	if opts == nil {
		// A typed-nil *SendOptions passed as a send option panics inside
		// telebot's option copy, so a plain send passes the zero value.
		opts = &tele.SendOptions{}
	}
	teleCtx := o.attachmentTeleContext(carriage)
	log := logging.GetLogger().
		WithString("component", "tgrouter").
		WithInt64("chatID", carriage.ChatID)

	sizes := groupSendSizes(len(paths))
	offset := 0
	for gi, size := range sizes {
		group := paths[offset : offset+size]
		offset += size
		part := fmt.Sprintf("document group %d of %d", gi+1, len(sizes))

		if size == 1 {
			// The media pipeline overwrites FromDisk's on-disk name default
			// with the exported FileName field, so it must be set explicitly
			// or Telegram receives a nameless document.
			doc := &tele.Document{File: tele.FromDisk(group[0]), FileName: filepath.Base(group[0])}
			log.Debugf("Sending %s document to chat %d", carriage.MsgType, carriage.ChatID)
			if err := sendWithRetry(ctx, part, func() error { return teleCtx.Send(doc, opts) }); err != nil {
				log.WithError(err).
					WithString("part", part).
					WithString("path", group[0]).
					Error("Error sending document")
			}
		} else {
			album := make(tele.Album, 0, len(group))
			for _, path := range group {
				album = append(album, &tele.Document{File: tele.FromDisk(path), FileName: filepath.Base(path)})
			}
			log.Debugf("Sending %s document album of %d files to chat %d", carriage.MsgType, len(group), carriage.ChatID)
			if err := sendWithRetry(ctx, part, func() error { return teleCtx.SendAlbum(album, opts) }); err != nil {
				log.WithError(err).
					WithString("part", part).
					Error("Error sending document album")
			}
		}

		// Pace only between groups: after the last group no send follows,
		// so a pause would only delay the caller.
		if gi < len(sizes)-1 && paceOrAbort(ctx, log, gi+1, len(sizes), part) {
			return
		}
	}
}

// sendPhotos delivers an images-only carriage. Photos are grouped so every
// request Telegram sees is valid: a group of one goes out as a plain photo
// send (media groups need at least two items), a group of 2-10 as one
// sendMediaGroup, and more than ten photos as consecutive full groups plus
// the remainder. Only the first group carries the caption. A failed group
// logs and the remaining groups still send, mirroring sendDocuments. ctx
// makes the pacing shutdown-aware (see paceOrAbort).
func (o *routerOptions) sendPhotos(ctx context.Context, carriage *models.Carriage, photos []string, caption transportChunk) {
	opts := attachmentSendOptions(carriage.ReplyTo)
	if opts == nil {
		// A typed-nil *SendOptions passed as a send option panics inside
		// telebot's option copy, so a plain send passes the zero value.
		opts = &tele.SendOptions{}
	}
	// A passed *SendOptions replaces the bot-level parse mode wholesale
	// (telebot's extractOptions), so the mode must be set again here. It
	// comes from the caption's own transport chunk: a rendered caption
	// carries the configured mode, a degraded one goes out plain so
	// Telegram renders its raw markup as text instead of rejecting the
	// caption. Bare media passes a zero chunk and the mode is inert.
	opts.ParseMode = caption.Mode
	teleCtx := o.attachmentTeleContext(carriage)
	log := logging.GetLogger().
		WithString("component", "tgrouter").
		WithInt64("chatID", carriage.ChatID)

	sizes := groupSendSizes(len(photos))
	offset := 0
	for gi, size := range sizes {
		group := photos[offset : offset+size]
		offset += size
		var groupCaption transportChunk
		if gi == 0 {
			groupCaption = caption
		}
		part := fmt.Sprintf("photo group %d of %d", gi+1, len(sizes))
		done := false // group delivered; captions may still be pending

		if size == 1 {
			photo := &tele.Photo{File: tele.FromDisk(group[0]), Caption: groupCaption.Text}
			log.Debug("Sending photo")
			err := sendWithRetry(ctx, part, func() error { return teleCtx.Send(photo, opts) })
			if err == nil {
				done = true
			} else if groupCaption.Text == "" {
				log.WithString("path", group[0]).WithError(err).Error("Failed to send photo")
				done = true
			} else if !definiteRejection(err) {
				// Without a definite rejection Telegram may already have
				// accepted the upload: a bare re-send could duplicate the
				// photo, so the group is dropped instead.
				log.WithString("path", group[0]).WithError(err).Error(
					"Captioned photo send failed without a definite rejection; delivery state unknown, not retrying to avoid a duplicate photo")
				done = true
			} else {
				// A definite 4xx proves nothing was delivered, and a bad
				// caption must never cost the photo: retry once with the
				// caption stripped and deliver the caption as its own text
				// message instead.
				log.WithString("path", group[0]).WithError(err).
					Warn("Captioned photo send failed; retrying without the caption")
				if bareErr := sendWithRetry(ctx, part, func() error {
					return teleCtx.Send(&tele.Photo{File: tele.FromDisk(group[0])}, opts)
				}); bareErr != nil {
					log.WithString("path", group[0]).WithError(bareErr).
						Error("Photo send failed without caption too; dropping the caption")
					done = true
				} else if paceOrAbort(ctx, log, gi+1, len(sizes), part) {
					// Shutdown between the bare photo and its caption text:
					// the caption would be lost, which the log records.
					return
				} else {
					if capErr := sendWithRetry(ctx, part, func() error { return teleCtx.Send(groupCaption.Text, opts) }); capErr != nil {
						log.WithError(capErr).Error("Failed to send caption as a text message")
					}
					done = true
				}
			}
		} else {
			makeAlbum := func() tele.Album {
				album := make(tele.Album, 0, len(group))
				for _, path := range group {
					album = append(album, &tele.Photo{File: tele.FromDisk(path)})
				}
				return album
			}
			if groupCaption.Text == "" {
				log.WithInt("images", len(group)).Debug("Sending photo album")
				if err := sendWithRetry(ctx, part, func() error { return teleCtx.SendAlbum(makeAlbum(), opts) }); err != nil {
					log.WithError(err).
						WithString("part", part).
						Error("Failed to send photo album")
				}
				done = true
			} else {
				captioned := makeAlbum()
				captioned.SetCaption(groupCaption.Text)
				log.WithInt("images", len(group)).Debug("Sending photo album")
				err := sendWithRetry(ctx, part, func() error { return teleCtx.SendAlbum(captioned, opts) })
				if err == nil {
					done = true
				} else if !definiteRejection(err) {
					// Without a definite rejection Telegram may already have
					// accepted the upload: a bare re-send could duplicate the
					// album, so the group is dropped instead.
					log.WithString("part", part).WithError(err).Error(
						"Captioned album send failed without a definite rejection; delivery state unknown, not retrying to avoid a duplicate album")
					done = true
				} else {
					// A definite 4xx proves nothing was delivered, and a bad
					// caption must never cost the album (mirrors the
					// single-photo path): retry once bare and deliver the
					// caption as its own text message instead.
					log.WithError(err).Warn("Captioned album send failed; retrying without the caption")
					if bareErr := sendWithRetry(ctx, part, func() error { return teleCtx.SendAlbum(makeAlbum(), opts) }); bareErr != nil {
						log.WithError(bareErr).Error("Album send failed without caption too; dropping the caption")
						done = true
					} else if paceOrAbort(ctx, log, gi+1, len(sizes), part) {
						// Shutdown between the bare album and its caption
						// text: the caption would be lost, which the log
						// records.
						return
					} else {
						if capErr := sendWithRetry(ctx, part, func() error { return teleCtx.Send(groupCaption.Text, opts) }); capErr != nil {
							log.WithError(capErr).Error("Failed to send caption as a text message")
						}
						done = true
					}
				}
			}
		}

		// Pace only between groups; the caption-rescue path already paced
		// internally between the bare media and the caption text.
		if done && gi < len(sizes)-1 && paceOrAbort(ctx, log, gi+1, len(sizes), part) {
			return
		}
	}
}
