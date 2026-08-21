package factories

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestCreateCarriageWithFiles(t *testing.T) {
	f := NewMessageFactory()

	files := []string{"/abs/one.pdf", "/abs/two.png"}
	c := f.CreateCarriageWithFiles("text", 1, 2, files)
	assert.Equal(t, files, c.Files)

	nilFiles := f.CreateCarriageWithFiles("text", 3, 4, nil)
	assert.Empty(t, nilFiles.Files)
}
