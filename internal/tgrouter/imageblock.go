package tgrouter

import (
	"fmt"
	"strings"
)

// buildImageListBlock constructs the <list_of_images> block from the image path
// slice (Algorithm B, vision-tool spec). Returns an empty string when the slice
// is empty, so callers appending the block to caption text produce no decoration
// for image-less messages. One path is emitted per line, wrapped in
// <list_of_images>...</list_of_images>. Uses strings.Builder (never "+").
func buildImageListBlock(images []string) string {
	if len(images) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("<list_of_images>\n")
	for _, p := range images {
		b.WriteString(p)
		b.WriteString("\n")
	}
	b.WriteString("</list_of_images>")
	return b.String()
}

// buildImageText composes the user-visible Text from a caption and the image
// list block. Image-only (empty caption) yields just the block; caption and
// images yield the caption followed by the block. No images yields the caption
// unchanged. Uses fmt.Sprintf for the join (never "+").
func buildImageText(caption string, images []string) string {
	block := buildImageListBlock(images)
	if block == "" {
		return caption
	}
	if caption == "" {
		return block
	}
	return fmt.Sprintf("%s\n%s", caption, block)
}
