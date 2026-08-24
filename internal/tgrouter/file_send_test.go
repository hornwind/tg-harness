package tgrouter

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/tests/unit/factories"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestPlanAttachments_Matrix covers the delivery matrix: only
// Images means a photo album; any Files means every item is sent as a
// document, image-typed Files entries included; neither means no
// attachments.
func TestPlanAttachments_Matrix(t *testing.T) {
	f := factories.NewMessageFactory()

	filesOnly := f.CreateCarriageWithFiles("see the attached report", 1, 2,
		[]string{"./out/report.pdf", "./out/data.csv"})

	imagesOnly := f.CreateCarriage("generated images", 1, 2)
	imagesOnly.Images = []string{"./images/a.jpg", "./images/b.jpg"}

	both := f.CreateCarriageWithFiles("mixed payload", 1, 2,
		[]string{"./out/report.pdf"})
	both.Images = []string{"./images/a.jpg"}

	neither := f.CreateCarriage("plain text only", 1, 2)

	// Image-typed paths inside Files must stay documents: no producer
	// converts them to photos just because the extension looks like one.
	imageFiles := f.CreateCarriageWithFiles("photos as documents", 1, 2,
		[]string{"./out/x.jpg", "./out/y.png"})

	// Empty text with files still plans a full document send:
	// the text loop produces zero chunks, the attachment send still runs.
	emptyText := f.CreateCarriageWithFiles("", 1, 2, []string{"./out/a.pdf"})

	t.Run("files only yields documents", func(t *testing.T) {
		plan := planAttachments(filesOnly)
		assert.Equal(t, attachmentDocuments, plan.mode)
		assert.Equal(t, []string{"./out/report.pdf", "./out/data.csv"}, plan.documents)
		assert.Empty(t, plan.photos)
	})

	t.Run("images only yields photo album", func(t *testing.T) {
		plan := planAttachments(imagesOnly)
		assert.Equal(t, attachmentPhotoAlbum, plan.mode)
		assert.Equal(t, []string{"./images/a.jpg", "./images/b.jpg"}, plan.photos)
		assert.Empty(t, plan.documents)
	})

	t.Run("both yields all items as documents, Files then Images", func(t *testing.T) {
		plan := planAttachments(both)
		assert.Equal(t, attachmentDocuments, plan.mode)
		assert.Equal(t,
			[]string{"./out/report.pdf", "./images/a.jpg"},
			plan.documents,
			"Files entries must precede Images entries")
		assert.Empty(t, plan.photos)
	})

	t.Run("neither yields no attachments", func(t *testing.T) {
		plan := planAttachments(neither)
		assert.Equal(t, attachmentNone, plan.mode)
		assert.Empty(t, plan.documents)
		assert.Empty(t, plan.photos)
	})

	t.Run("image-typed Files stay documents", func(t *testing.T) {
		plan := planAttachments(imageFiles)
		assert.Equal(t, attachmentDocuments, plan.mode)
		assert.Equal(t, []string{"./out/x.jpg", "./out/y.png"}, plan.documents)
	})

	t.Run("empty text with files still plans documents", func(t *testing.T) {
		plan := planAttachments(emptyText)
		assert.Equal(t, attachmentDocuments, plan.mode)
		assert.Equal(t, []string{"./out/a.pdf"}, plan.documents)
	})
}

// TestPlanAttachments_StopDecision asserts the mode-level decision the
// restructured send switch keys on: plan.mode != attachmentNone
// decides whether the per-chunk notifier stop is suppressed and a single
// stop fires after the final attachment send.
func TestPlanAttachments_StopDecision(t *testing.T) {
	f := factories.NewMessageFactory()

	hasAttachments := func(c *models.Carriage) bool {
		return planAttachments(c).mode != attachmentNone
	}

	neither := f.CreateCarriage("plain", 1, 2)
	assert.False(t, hasAttachments(neither), "no attachments means historical per-chunk stops")

	filesOnly := f.CreateCarriageWithFiles("doc", 1, 2, []string{"./out/a.pdf"})
	assert.True(t, hasAttachments(filesOnly))

	imagesOnly := f.CreateCarriage("", 1, 2)
	imagesOnly.Images = []string{"./images/a.jpg"}
	assert.True(t, hasAttachments(imagesOnly))

	both := f.CreateCarriageWithFiles("", 1, 2, []string{"./out/a.pdf"})
	both.Images = []string{"./images/a.jpg"}
	assert.True(t, hasAttachments(both))
}

// TestGroupSendSizes covers the album grouping boundaries: Telegram
// media groups accept 2-10 items, so a remainder of one is kept as a size-1
// group the sender dispatches as a plain document send.
func TestGroupSendSizes(t *testing.T) {
	for _, tc := range []struct {
		n    int
		want []int
	}{
		{1, []int{1}},
		{2, []int{2}},
		{10, []int{10}},
		{11, []int{10, 1}},
		{12, []int{10, 2}},
		{20, []int{10, 10}},
		{21, []int{10, 10, 1}},
		{25, []int{10, 10, 5}},
	} {
		assert.Equal(t, tc.want, groupSendSizes(tc.n), "n=%d", tc.n)
	}

	assert.Nil(t, groupSendSizes(0))

	// Invariants across a wider range: sizes cover n exactly, every group
	// is 1..10, and a size-1 group only ever appears as the trailing
	// remainder (the single-document send), never as an album.
	for n := range 31 {
		groups := groupSendSizes(n)
		sum := 0
		for i, size := range groups {
			assert.GreaterOrEqual(t, size, 1, "n=%d group %d", n, i)
			assert.LessOrEqual(t, size, 10, "n=%d group %d", n, i)
			if size == 1 {
				assert.Equal(t, len(groups)-1, i,
					"n=%d: a size-1 group must be the trailing remainder, never an album", n)
			}
			sum += size
		}
		assert.Equal(t, n, sum, "n=%d groups must cover n exactly", n)
	}
}

// TestAttachmentSendOptions verifies that reply-linked options carry the
// message ID when replyTo is set, nil for a plain send.
func TestAttachmentSendOptions(t *testing.T) {
	assert.Nil(t, attachmentSendOptions(0))

	opts := attachmentSendOptions(42)
	require.NotNil(t, opts)
	require.NotNil(t, opts.ReplyTo)
	assert.Equal(t, 42, opts.ReplyTo.ID)
}
