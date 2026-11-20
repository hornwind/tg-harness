package graphmemory

import (
	"crypto/rand"
	"fmt"
	"time"
)

// Clock returns UTC wall time; injected so tests freeze time.
type Clock interface {
	Now() time.Time
}

// UUIDSource returns new UUIDv4 strings (canonical dashed hex); injected
// so tests pin identities.
type UUIDSource interface {
	NewUUID() (string, error)
}

type systemClock struct{}

func (systemClock) Now() time.Time { return time.Now().UTC() }

type randomUUIDSource struct{}

func (randomUUIDSource) NewUUID() (string, error) {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", fmt.Errorf("uuid generation failed: the system entropy source returned %v; check system entropy availability and retry", err)
	}
	b[6] = (b[6] & 0x0f) | 0x40 // version 4
	b[8] = (b[8] & 0x3f) | 0x80 // RFC 4122 variant
	return fmt.Sprintf("%x-%x-%x-%x-%x", b[0:4], b[4:6], b[6:8], b[8:10], b[10:16]), nil
}

// DefaultClock and DefaultUUIDSource are the production seams.
var (
	DefaultClock      Clock      = systemClock{}
	DefaultUUIDSource UUIDSource = randomUUIDSource{}
)
