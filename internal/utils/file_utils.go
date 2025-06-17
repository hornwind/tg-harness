package utils

import (
	"os"
)

// ReadFile reads the contents of a file and returns both the content as a string
// and any error that occurred during the operation.
func ReadFile(filePath string) (string, error) {
	content, err := os.ReadFile(filePath)
	if err != nil {
		return "", err
	}
	return string(content), nil
} 