package models

// Capability declares an input modality a backend supports. It is orthogonal
// to ModelPurpose (which describes the backend's role). An empty capabilities
// list is normalized to [CapabilityText] at backend registration.
type Capability string

const (
	// CapabilityText means the backend accepts plain text input. Every
	// backend is guaranteed to have at least this capability after
	// registration.
	CapabilityText Capability = "text"
	// CapabilityImageUnderstanding means the backend can process images.
	CapabilityImageUnderstanding Capability = "image-understanding"
	// CapabilityVideoUnderstanding means the backend can process video.
	CapabilityVideoUnderstanding Capability = "video-understanding"
	// CapabilityAudioUnderstanding means the backend can process audio.
	CapabilityAudioUnderstanding Capability = "audio-understanding"
)
