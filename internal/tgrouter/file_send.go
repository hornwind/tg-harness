package tgrouter

import (
	"path/filepath"
	"slices"
	"time"

	"github.com/hornwind/tg-harness/internal/models"

	tele "gopkg.in/telebot.v4"
)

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

// groupSendSizes splits n document sends into consecutive groups: full
// tens, then the remainder. A remainder of one stays a size-1 group on
// purpose: Telegram rejects one-item albums, and the sender dispatches a
// size-1 group as a plain document send instead of an album.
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
// validation and send fails here and is accepted residual risk.
func (o *routerOptions) sendDocuments(carriage *models.Carriage, paths []string) {
	opts := attachmentSendOptions(carriage.ReplyTo)
	if opts == nil {
		// A typed-nil *SendOptions passed as a send option panics inside
		// telebot's option copy, so a plain send passes the zero value.
		opts = &tele.SendOptions{}
	}
	teleCtx := o.attachmentTeleContext(carriage)

	offset := 0
	for _, size := range groupSendSizes(len(paths)) {
		group := paths[offset : offset+size]
		offset += size

		if size == 1 {
			// The media pipeline overwrites FromDisk's on-disk name default
			// with the exported FileName field, so it must be set explicitly
			// or Telegram receives a nameless document.
			doc := &tele.Document{File: tele.FromDisk(group[0]), FileName: filepath.Base(group[0])}
			logger.Debugf("Sending %s document to chat %d", carriage.MsgType, carriage.ChatID)
			if err := teleCtx.Send(doc, opts); err != nil {
				logger.Errorf("Error sending document %s: %v", group[0], err)
			}
			time.Sleep(100 * time.Millisecond)
			continue
		}

		album := make(tele.Album, 0, len(group))
		for _, path := range group {
			album = append(album, &tele.Document{File: tele.FromDisk(path), FileName: filepath.Base(path)})
		}
		logger.Debugf("Sending %s document album of %d files to chat %d", carriage.MsgType, len(group), carriage.ChatID)
		if err := teleCtx.SendAlbum(album, opts); err != nil {
			logger.Errorf("Error sending document album: %v", err)
		}
		time.Sleep(100 * time.Millisecond)
	}
}

// sendPhotos sends an images-only carriage as one photo album (no
// captions). No producer sets Images on these message types today; this
// branch exists for matrix completeness.
func (o *routerOptions) sendPhotos(carriage *models.Carriage, photos []string) {
	// Telegram media groups accept at most 10 items, and nothing sets
	// Images on the reply message types today, so an over-10 album cannot
	// occur in practice. It is still sent as one album on purpose:
	// Telegram rejecting it is more visible than silently regrouping
	// photos into chunks the user never asked for.
	if len(photos) > 10 {
		logger.Warnf("Photo album of %d images exceeds Telegram's limit of 10; Telegram will reject this album", len(photos))
	}

	album := make(tele.Album, 0, len(photos))
	for _, path := range photos {
		album = append(album, &tele.Photo{File: tele.FromDisk(path)})
	}

	opts := attachmentSendOptions(carriage.ReplyTo)
	if opts == nil {
		// A typed-nil *SendOptions passed as a send option panics inside
		// telebot's option copy, so a plain send passes the zero value.
		opts = &tele.SendOptions{}
	}

	teleCtx := o.attachmentTeleContext(carriage)
	logger.Debugf("Sending %s photo album of %d images to chat %d", carriage.MsgType, len(photos), carriage.ChatID)
	if err := teleCtx.SendAlbum(album, opts); err != nil {
		logger.Errorf("Error sending photo album: %v", err)
	}
}
