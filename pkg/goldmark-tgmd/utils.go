package tgmd

import (
	"unsafe"
)

// StringToBytes convert a string to a byte slice.
func StringToBytes(v string) []byte {
	return unsafe.Slice(unsafe.StringData(v), len(v))
}
