package tgrouter

import (
	"crypto/rand"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"mime"
	"os"
	"path/filepath"
	"strings"
	"unicode"

	tele "gopkg.in/telebot.v4"
)

var filesDir = "./files"

const maxDocumentSize = 128 << 20

var errDocumentTooLarge = errors.New("document exceeds 128 MiB")

type inboundFile struct {
	path     string
	document *documentInfo
}

type documentInfo struct {
	Path string `xml:"path,attr"`
	Size int64  `xml:"size,attr"`
	MIME string `xml:"mime,attr"`
}

func documentPath(chatID int64, msg *tele.Message) string {
	doc := msg.Document
	name := filepath.Base(strings.ReplaceAll(doc.FileName, `\`, "/"))
	name = strings.TrimSpace(strings.Map(func(r rune) rune {
		if unicode.IsControl(r) || unicode.Is(unicode.Cf, r) || strings.ContainsRune(`<>:"|?*`, r) {
			return '_'
		}
		return r
	}, name))
	if name == "" || name == "." || name == ".." || !filepath.IsLocal(name) {
		name = "document"
		if exts, err := mime.ExtensionsByType(doc.MIME); err == nil && len(exts) > 0 {
			name = fmt.Sprint(name, exts[0])
		}
	}
	if len(name) > 255 {
		name = strings.ToValidUTF8(name[:255], "")
	}
	return fmt.Sprintf("%d/%d/%s", chatID, msg.ID, name)
}

func copyDocument(dst io.Writer, src io.Reader, limit int64) (int64, error) {
	n, err := io.Copy(dst, io.LimitReader(src, limit+1))
	if n > limit {
		return 0, errDocumentTooLarge
	}
	return n, err
}

func (o *routerOptions) downloadDocument(chatID int64, msg *tele.Message) (inboundFile, error) {
	doc := msg.Document
	if doc.FileSize > maxDocumentSize {
		return inboundFile{}, errDocumentTooLarge
	}
	file := doc.File
	src, err := o.downloader.File(&file)
	if err != nil {
		return inboundFile{}, err
	}
	defer func() { _ = src.Close() }()
	if err := os.MkdirAll(filesDir, 0o750); err != nil {
		return inboundFile{}, err
	}
	root, err := os.OpenRoot(filesDir)
	if err != nil {
		return inboundFile{}, err
	}
	defer func() { _ = root.Close() }()
	path := documentPath(chatID, msg)
	dir := filepath.Dir(path)
	if err := root.MkdirAll(dir, 0o750); err != nil {
		return inboundFile{}, err
	}
	// Publish only complete files, including when a Telegram update is retried.
	tmp := filepath.Join(dir, fmt.Sprintf(".%s.part", rand.Text()))
	dst, err := root.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return inboundFile{}, err
	}
	size, copyErr := copyDocument(dst, src, maxDocumentSize)
	err = errors.Join(copyErr, dst.Close())
	if err == nil {
		err = root.Rename(tmp, path)
	}
	if err != nil {
		return inboundFile{}, errors.Join(err, root.Remove(tmp))
	}
	return documentFile(path, size, doc.MIME), nil
}

func documentFile(path string, size int64, mimeType string) inboundFile {
	local := fmt.Sprintf("%s/%s", filesDir, path)
	return inboundFile{path: local, document: &documentInfo{Path: local, Size: size, MIME: mimeType}}
}

func renderAttachments(caption string, attachments []inboundFile, album bool) (text string, images, files []string) {
	var docs []documentInfo
	for _, f := range attachments {
		if f.document != nil {
			files = append(files, f.path)
			docs = append(docs, *f.document)
		} else if f.path != "" {
			images = append(images, f.path)
		}
	}
	if album && len(images) > 0 && len(files) == 0 {
		return buildAlbumText(caption, len(images), images), images, nil
	}
	text = buildImageText(caption, images)
	if len(files) > 0 {
		block, _ := xml.MarshalIndent(struct {
			XMLName xml.Name       `xml:"list_of_files"`
			Files   []documentInfo `xml:"file"`
		}{Files: docs}, "", "  ")
		if text != "" {
			text = fmt.Sprintf("%s\n%s", text, block)
		} else {
			text = string(block)
		}
	}
	return text, images, files
}
