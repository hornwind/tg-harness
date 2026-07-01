// Package vision implements the vision_analyze tool for image analysis via a
// vision-capable LLM subagent.
//
// BUILD/RUNTIME PREREQUISITE: this package depends on github.com/h2non/bimg,
// which wraps the libvips C library. libvips must be installed on the build
// host (dev headers) and present at runtime. CGO must be enabled (it is by
// default when a C compiler is present); do not set CGO_ENABLED=0 or the
// build will fail with a linker error.
//
// Install commands for the supported dev/CI environments:
//   - Debian/Ubuntu: sudo apt-get install -y libvips-dev
//   - macOS (Homebrew): brew install vips
//   - Alpine: apk add --no-cache vips-dev
//
// If the build fails with errors referencing "vips" or undefined C symbols,
// install the system package for your platform using the command above and
// rebuild.
package vision

import _ "github.com/h2non/bimg"
