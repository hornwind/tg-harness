package pathscope

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func rawTestPath(parts ...string) string {
	return strings.Join(parts, string(os.PathSeparator))
}

func mustCanonicalPath(t *testing.T, path string) string {
	t.Helper()
	abs, err := filepath.Abs(path)
	require.NoError(t, err)
	eval, err := filepath.EvalSymlinks(abs)
	require.NoError(t, err)
	return eval
}

func writeTestFile(t *testing.T, path, content string) {
	t.Helper()
	require.NoError(t, os.WriteFile(path, []byte(content), 0o644))
}

func mustSymlink(t *testing.T, target, link string) {
	t.Helper()
	if err := os.Symlink(target, link); err != nil {
		t.Skipf("symlinks are not supported on this filesystem: %v", err)
	}
}

func closeTestRoots(roots RootSet) {
	for _, root := range roots.Roots() {
		if root.Handle != nil {
			_ = root.Handle.Close()
		}
	}
}

type pathscopeFixture struct {
	root       string
	secondRoot string
	outside    string
	rootAlias  string
	sibling    string
	roots      RootSet
}

func newPathscopeFixture(t *testing.T) *pathscopeFixture {
	t.Helper()
	base := t.TempDir()
	root := filepath.Join(base, "allowed")
	secondRoot := filepath.Join(base, "second")
	outside := filepath.Join(base, "outside")
	sibling := filepath.Join(base, "allowed-sibling")
	for _, dir := range []string{root, secondRoot, outside, sibling, filepath.Join(root, "sub", "deep")} {
		require.NoError(t, os.MkdirAll(dir, 0o755))
	}
	writeTestFile(t, filepath.Join(root, "sub", "file"), "root file")
	writeTestFile(t, filepath.Join(secondRoot, "target.txt"), "second file")
	writeTestFile(t, filepath.Join(outside, "secret.txt"), "secret")
	writeTestFile(t, filepath.Join(sibling, "secret.txt"), "sibling")

	canonicalRoot := mustCanonicalPath(t, root)
	canonicalSecond := mustCanonicalPath(t, secondRoot)
	canonicalOutside := mustCanonicalPath(t, outside)

	rootAlias := filepath.Join(base, "allowed-alias")
	mustSymlink(t, "allowed", rootAlias)
	mustSymlink(t, "sub/deep", filepath.Join(root, "link"))
	mustSymlink(t, "sub/file", filepath.Join(root, "alias"))
	mustSymlink(t, "missing-target", filepath.Join(root, "dangling"))
	mustSymlink(t, "absent-dir", filepath.Join(root, "dangle-dir"))
	mustSymlink(t, filepath.Join(canonicalOutside, "secret.txt"), filepath.Join(root, "escape"))
	mustSymlink(t, rawTestPath("..", "outside", "secret.txt"), filepath.Join(root, "escape-rel"))
	mustSymlink(t, rawTestPath("..", "outside"), filepath.Join(root, "escape-parent"))
	mustSymlink(t, filepath.Join(canonicalSecond, "target.txt"), filepath.Join(root, "crosslink"))
	mustSymlink(t, filepath.Join(canonicalOutside, "created-via-escape"), filepath.Join(root, "escape-dangling"))
	mustSymlink(t, rawTestPath("..", "outside", "created-via-relative-escape"), filepath.Join(root, "escape-dangling-rel"))
	mustSymlink(t, filepath.Join(canonicalRoot, "sub", "file"), filepath.Join(root, "abs-inroot"))

	roots, invalid := BuildRoots([]string{root, secondRoot})
	require.Empty(t, invalid)
	t.Cleanup(func() { closeTestRoots(roots) })
	return &pathscopeFixture{
		root:       canonicalRoot,
		secondRoot: canonicalSecond,
		outside:    canonicalOutside,
		rootAlias:  mustCanonicalPath(t, rootAlias),
		sibling:    mustCanonicalPath(t, sibling),
		roots:      roots,
	}
}

func TestBuildRoots_ValidatesCanonicalizesDeduplicatesAndPreservesOrder(t *testing.T) {
	base := t.TempDir()
	alpha := filepath.Join(base, "alpha")
	beta := filepath.Join(base, "beta")
	require.NoError(t, os.Mkdir(alpha, 0o755))
	require.NoError(t, os.Mkdir(beta, 0o755))
	alphaLink := filepath.Join(base, "alpha-link")
	mustSymlink(t, "alpha", alphaLink)
	file := filepath.Join(base, "file.txt")
	writeTestFile(t, file, "content")
	missing := filepath.Join(base, "missing")
	t.Chdir(base)

	roots, invalid := BuildRoots([]string{
		file,
		"beta",
		rawTestPath("alpha", ""),
		alphaLink,
		rawTestPath("beta", ""),
		missing,
	})
	defer closeTestRoots(roots)

	require.Len(t, invalid, 2)
	assert.Equal(t, file, invalid[0].Entry)
	assert.Contains(t, invalid[0].Reason, "is not a directory")
	assert.Equal(t, missing, invalid[1].Entry)
	assert.Contains(t, invalid[1].Reason, "does not exist or is inaccessible")

	canonicalBeta := mustCanonicalPath(t, beta)
	canonicalAlpha := mustCanonicalPath(t, alpha)
	assert.Equal(t, []string{canonicalBeta, canonicalAlpha}, roots.DisplayPaths())

	accepted := roots.Roots()
	require.Len(t, accepted, 2)
	for _, root := range accepted {
		require.NotNil(t, root.Handle)
		info, err := root.Handle.Stat(".")
		require.NoError(t, err)
		assert.True(t, info.IsDir())
	}

	accepted[0].DisplayPath = "mutated"
	assert.Equal(t, []string{canonicalBeta, canonicalAlpha}, roots.DisplayPaths())
}

func TestBuildRoots_EmptyEntriesAndCallerOwnedPolicies(t *testing.T) {
	base := t.TempDir()
	home := filepath.Join(base, "home")
	require.NoError(t, os.Mkdir(home, 0o755))
	t.Setenv("HOME", home)
	t.Chdir(base)

	emptyRoots, invalid := BuildRoots(nil)
	defer closeTestRoots(emptyRoots)
	assert.Empty(t, emptyRoots.DisplayPaths())
	assert.Empty(t, invalid)

	// Blank entries are not rejected here; a raw relative join resolves to
	// the working directory for callers that do not screen them.
	blankRoots, invalid := BuildRoots([]string{""})
	defer closeTestRoots(blankRoots)
	assert.Empty(t, invalid)
	assert.Equal(t, []string{mustCanonicalPath(t, base)}, blankRoots.DisplayPaths())

	// Tilde expansion belongs to the caller; a literal "~" is relative here.
	tildeRoots, invalid := BuildRoots([]string{"~"})
	defer closeTestRoots(tildeRoots)
	assert.Empty(t, tildeRoots.DisplayPaths())
	require.Len(t, invalid, 1)
	assert.Equal(t, "~", invalid[0].Entry)
	assert.Contains(t, invalid[0].Reason, "does not exist or is inaccessible")
}

func TestBuildRoots_SymlinkParentTraversalPreservesSymlinkSemantics(t *testing.T) {
	for _, tc := range []struct {
		name     string
		relative bool
	}{
		{name: "absolute entry"},
		{name: "relative entry", relative: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			base := t.TempDir()
			srv := filepath.Join(base, "srv")
			project := filepath.Join(base, "data", "project")
			nested := filepath.Join(project, "nested")
			require.NoError(t, os.MkdirAll(srv, 0o755))
			require.NoError(t, os.MkdirAll(nested, 0o755))
			mustSymlink(t, nested, filepath.Join(srv, "link"))

			entry := rawTestPath(srv, "link", "..")
			if tc.relative {
				t.Chdir(srv)
				entry = rawTestPath("link", "..")
			}
			roots, invalid := BuildRoots([]string{entry})
			require.Empty(t, invalid)
			t.Cleanup(func() { closeTestRoots(roots) })

			expected := mustCanonicalPath(t, project)
			assert.Equal(t, []string{expected}, roots.DisplayPaths())
			assert.NotEqual(t, mustCanonicalPath(t, srv), roots.DisplayPaths()[0])

			openedInfo, err := roots.Roots()[0].Handle.Stat(".")
			require.NoError(t, err)
			projectInfo, err := os.Stat(project)
			require.NoError(t, err)
			assert.True(t, os.SameFile(projectInfo, openedInfo))
		})
	}
}

func TestOpenConfinedRootRejectsDifferentDirectoryInfo(t *testing.T) {
	first := mustCanonicalPath(t, t.TempDir())
	second := mustCanonicalPath(t, t.TempDir())
	secondInfo, err := os.Stat(second)
	require.NoError(t, err)

	root, err := openConfinedRoot(first, secondInfo)
	require.ErrorIs(t, err, errRootChanged)
	assert.Nil(t, root)
	assert.Contains(t, err.Error(), "directory changed while opening the confined root")

	firstInfo, err := os.Stat(first)
	require.NoError(t, err)
	root, err = openConfinedRoot(first, firstInfo)
	require.NoError(t, err)
	require.NotNil(t, root)
	require.NoError(t, root.Close())
}

func TestTrimTrailingSeparatorsPreservesFilesystemRoot(t *testing.T) {
	sep := string(os.PathSeparator)
	root := fmt.Sprintf("%s%s", filepath.VolumeName(os.TempDir()), sep)
	assert.Equal(t, root, trimTrailingSeparators(root))

	dir := filepath.Join(os.TempDir(), "trim-check")
	trailing := fmt.Sprintf("%s%s%s", dir, sep, sep)
	assert.Equal(t, dir, trimTrailingSeparators(trailing))
}

func TestCanonicalRootPaths_ValidatesDeduplicatesAndReturnsPaths(t *testing.T) {
	base := t.TempDir()
	alpha := filepath.Join(base, "alpha")
	beta := filepath.Join(base, "beta")
	require.NoError(t, os.Mkdir(alpha, 0o755))
	require.NoError(t, os.Mkdir(beta, 0o755))
	alias := filepath.Join(base, "alpha-link")
	mustSymlink(t, "alpha", alias)
	file := filepath.Join(base, "file.txt")
	writeTestFile(t, file, "content")
	missing := filepath.Join(base, "missing")
	t.Chdir(base)

	paths, invalid := CanonicalRootPaths([]string{file, "beta/", alias, "alpha", missing})
	assert.Equal(t, []string{mustCanonicalPath(t, beta), mustCanonicalPath(t, alpha)}, paths)
	require.Len(t, invalid, 2)
	assert.Equal(t, file, invalid[0].Entry)
	assert.Contains(t, invalid[0].Reason, "is not a directory")
	assert.Equal(t, missing, invalid[1].Entry)
	assert.Contains(t, invalid[1].Reason, "does not exist or is inaccessible")
}

func TestRootSetResolve_SuccessCases(t *testing.T) {
	fx := newPathscopeFixture(t)
	cases := []struct {
		name         string
		raw          string
		wantRoot     string
		wantRelative string
		wantDisplay  string
	}{
		{"root itself", fx.root, fx.root, ".", fx.root},
		{"root with trailing separator", rawTestPath(fx.root, ""), fx.root, ".", fx.root},
		{"root via symlink alias", fx.rootAlias, fx.root, ".", fx.root},
		{"second root itself", fx.secondRoot, fx.secondRoot, ".", fx.secondRoot},
		{
			"existing file",
			rawTestPath(fx.root, "sub", "file"),
			fx.root,
			rawTestPath("sub", "file"),
			rawTestPath(fx.root, "sub", "file"),
		},
		{
			"existing symlink alias",
			rawTestPath(fx.root, "alias"),
			fx.root,
			rawTestPath("sub", "file"),
			rawTestPath(fx.root, "sub", "file"),
		},
		{
			"absolute in-root symlink",
			rawTestPath(fx.root, "abs-inroot"),
			fx.root,
			rawTestPath("sub", "file"),
			rawTestPath(fx.root, "sub", "file"),
		},
		{
			"relative dot and parent components",
			rawTestPath(fx.root, "sub", ".."),
			fx.root,
			".",
			fx.root,
		},
		{
			"nonexistent leaf with existing ancestor",
			rawTestPath(fx.root, "newdir", "newfile"),
			fx.root,
			rawTestPath("newdir", "newfile"),
			rawTestPath(fx.root, "newdir", "newfile"),
		},
		{
			"dot component over existing directory",
			rawTestPath(fx.root, "sub", ".", "newfile"),
			fx.root,
			rawTestPath("sub", "newfile"),
			rawTestPath(fx.root, "sub", "newfile"),
		},
		{
			"link parent traversal",
			rawTestPath(fx.root, "link", "..", "file"),
			fx.root,
			rawTestPath("sub", "file"),
			rawTestPath(fx.root, "sub", "file"),
		},
		{
			"link parent traversal to missing leaf",
			rawTestPath(fx.root, "link", "..", "missing"),
			fx.root,
			rawTestPath("sub", "missing"),
			rawTestPath(fx.root, "sub", "missing"),
		},
		{
			"dangling leaf resolves to link path",
			rawTestPath(fx.root, "dangling"),
			fx.root,
			"dangling",
			rawTestPath(fx.root, "dangling"),
		},
		{
			"intermediate dangling resolves to link path",
			rawTestPath(fx.root, "dangle-dir", "child"),
			fx.root,
			rawTestPath("dangle-dir", "child"),
			rawTestPath(fx.root, "dangle-dir", "child"),
		},
		{
			"direct symlink into second allowed root",
			rawTestPath(fx.root, "crosslink"),
			fx.secondRoot,
			"target.txt",
			rawTestPath(fx.secondRoot, "target.txt"),
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res, err := fx.roots.Resolve(tc.raw)
			require.NoError(t, err)
			assert.Equal(t, tc.wantRoot, res.Root.DisplayPath)
			assert.Equal(t, tc.wantRelative, res.Relative)
			assert.Equal(t, tc.wantDisplay, res.DisplayPath)
			require.NotNil(t, res.Root.Handle)
		})
	}
}

func TestCanonicalRootPaths_SymlinkParentTraversalUsesLegacyLexicalCleaning(t *testing.T) {
	for _, tc := range []struct {
		name     string
		relative bool
	}{
		{name: "absolute entry"},
		{name: "relative entry", relative: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			base := t.TempDir()
			srv := filepath.Join(base, "srv")
			project := filepath.Join(base, "data", "project")
			nested := filepath.Join(project, "nested")
			require.NoError(t, os.MkdirAll(srv, 0o755))
			require.NoError(t, os.MkdirAll(nested, 0o755))
			mustSymlink(t, nested, filepath.Join(srv, "link"))

			entry := rawTestPath(srv, "link", "..")
			if tc.relative {
				t.Chdir(srv)
				entry = rawTestPath("link", "..")
			}

			paths, invalid := CanonicalRootPaths([]string{entry})
			require.Empty(t, invalid)
			assert.Equal(t, []string{mustCanonicalPath(t, srv)}, paths)

			roots, invalid := BuildRoots([]string{entry})
			require.Empty(t, invalid)
			t.Cleanup(func() { closeTestRoots(roots) })
			assert.Equal(t, []string{mustCanonicalPath(t, project)}, roots.DisplayPaths())
		})
	}
}

func TestRootSetResolve_AccessDeniedHidesCanonicalOutsideTarget(t *testing.T) {
	fx := newPathscopeFixture(t)
	raw := rawTestPath(fx.root, "escape")

	resolved, err := fx.roots.Resolve(raw)
	require.Error(t, err)
	assert.Equal(t, Resolved{}, resolved)
	message := err.Error()
	assert.Contains(t, message, raw)
	assert.Contains(t, message, "access denied")
	assert.Contains(t, message, "outside the allowed directories")
	assert.Contains(t, message, fx.root)
	assert.Contains(t, message, fx.secondRoot)
	assert.Contains(t, message, "use a path inside one of the allowed directories")
	assert.NotContains(t, message, fx.outside)
	assert.NotContains(t, message, "secret.txt")
}

func TestRootSetResolve_PermissionDeniedAncestorHidesOutsidePath(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("running as root can traverse mode-000 directories")
	}
	base := t.TempDir()
	root := filepath.Join(base, "allowed")
	outside := filepath.Join(base, "outside-vault")
	locked := filepath.Join(outside, "locked")
	require.NoError(t, os.MkdirAll(root, 0o755))
	require.NoError(t, os.MkdirAll(locked, 0o755))
	writeTestFile(t, filepath.Join(locked, "classified.txt"), "secret")
	roots, invalid := BuildRoots([]string{root})
	require.Empty(t, invalid)
	t.Cleanup(func() { closeTestRoots(roots) })
	mustSymlink(t, locked, filepath.Join(root, "vault-link"))
	require.NoError(t, os.Chmod(locked, 0o000))
	t.Cleanup(func() { _ = os.Chmod(locked, 0o755) })

	raw := rawTestPath(root, "vault-link", "classified.txt")
	resolved, err := roots.Resolve(raw)
	require.Error(t, err)
	assert.Equal(t, Resolved{}, resolved)
	message := err.Error()
	assert.Contains(t, message, raw)
	assert.Contains(t, message, "invalid path")
	assert.Contains(t, message, "permission denied")
	assert.NotContains(t, message, outside)
	assert.NotContains(t, message, locked)
	assert.NotContains(t, message, "outside-vault")
}

func TestRootSetResolveExpandedReportsRawPathInErrors(t *testing.T) {
	fx := newPathscopeFixture(t)
	raw := "~/escape"
	expanded := rawTestPath(fx.root, "escape")

	resolved, err := fx.roots.ResolveExpanded(raw, expanded)
	require.Error(t, err)
	assert.Equal(t, Resolved{}, resolved)
	message := err.Error()
	assert.Contains(t, message, raw)
	assert.Contains(t, message, "access denied")
	assert.Contains(t, message, fx.root)
	assert.Contains(t, message, fx.secondRoot)
	assert.NotContains(t, message, expanded)
	assert.NotContains(t, message, fx.outside)
	assert.NotContains(t, message, "secret.txt")

	resolved, err = fx.roots.ResolveExpanded("~/alias", rawTestPath(fx.root, "alias"))
	require.NoError(t, err)
	assert.Equal(t, rawTestPath("sub", "file"), resolved.Relative)
	assert.Equal(t, rawTestPath(fx.root, "sub", "file"), resolved.DisplayPath)

	var zero RootSet
	_, err = zero.ResolveExpanded(raw, expanded)
	require.Error(t, err)
	assert.Contains(t, err.Error(), raw)
	assert.Contains(t, err.Error(), "allowed directories list is empty")
	assert.NotContains(t, err.Error(), expanded)
}

func TestRootSetResolve_ErrorCases(t *testing.T) {
	fx := newPathscopeFixture(t)
	cases := []struct {
		name string
		raw  string
		want []string
	}{
		{
			"empty path",
			"",
			[]string{"path is empty or contains only whitespace"},
		},
		{
			"whitespace path",
			" \t ",
			[]string{"path is empty or contains only whitespace"},
		},
		{
			"NUL byte",
			"sub/file\x00extra",
			[]string{"NUL bytes", "sub/file"},
		},
		{
			"unresolved parent over missing component",
			rawTestPath(fx.root, "missing", "..", "file"),
			[]string{"invalid path", "parent"},
		},
		{
			"unresolved parent over missing component under symlink",
			rawTestPath(fx.root, "link", "missing", "..", "file"),
			[]string{"invalid path", "parent"},
		},
		{
			"dot over missing component",
			rawTestPath(fx.root, "missing", ".", "file"),
			[]string{"invalid path", "parent"},
		},
		{
			"sibling prefix directory",
			rawTestPath(fx.sibling, "secret.txt"),
			[]string{"access denied", "outside the allowed directories", fx.root, fx.secondRoot},
		},
		{
			"escaping absolute symlink",
			rawTestPath(fx.root, "escape"),
			[]string{"access denied", "outside the allowed directories"},
		},
		{
			"escaping relative symlink",
			rawTestPath(fx.root, "escape-rel"),
			[]string{"access denied", "outside the allowed directories"},
		},
		{
			"parent symlink escape with existing child",
			rawTestPath(fx.root, "escape-parent", "secret.txt"),
			[]string{"access denied", "outside the allowed directories"},
		},
		{
			"parent symlink escape with missing child",
			rawTestPath(fx.root, "escape-parent", "secret.txt.missing"),
			[]string{"access denied", "outside the allowed directories"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := fx.roots.Resolve(tc.raw)
			require.Error(t, err)
			for _, want := range tc.want {
				assert.Contains(t, err.Error(), want)
			}
		})
	}
}

func TestRootSetResolve_RelativePathsJoinWorkingDirectoryWithoutCleaning(t *testing.T) {
	fx := newPathscopeFixture(t)
	t.Chdir(fx.root)

	res, err := fx.roots.Resolve(rawTestPath("sub", "file"))
	require.NoError(t, err)
	assert.Equal(t, fx.root, res.Root.DisplayPath)
	assert.Equal(t, rawTestPath("sub", "file"), res.Relative)
	assert.Equal(t, rawTestPath(fx.root, "sub", "file"), res.DisplayPath)

	res, err = fx.roots.Resolve(rawTestPath("link", "..", "file"))
	require.NoError(t, err)
	assert.Equal(t, rawTestPath("sub", "file"), res.Relative)
	assert.Equal(t, rawTestPath(fx.root, "sub", "file"), res.DisplayPath)

	res, err = fx.roots.Resolve(".")
	require.NoError(t, err)
	assert.Equal(t, ".", res.Relative)
	assert.Equal(t, fx.root, res.DisplayPath)

	_, err = fx.roots.Resolve(rawTestPath("missing", "..", "file"))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "invalid path")

	_, err = fx.roots.Resolve(rawTestPath("..", "outside", "secret.txt"))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "access denied")
}

func TestRootSetResolve_TrailingSeparatorOnExistingFileRejected(t *testing.T) {
	fx := newPathscopeFixture(t)
	raw := rawTestPath(fx.root, "sub", "file", "")

	resolved, err := fx.roots.Resolve(raw)
	require.Error(t, err)
	assert.Equal(t, Resolved{}, resolved)
	assert.Contains(t, err.Error(), "invalid path")
	assert.Contains(t, err.Error(), "not a directory")
	assert.Contains(t, err.Error(), "trailing separator")
}

func TestRootSetResolve_PermissionDeniedAncestorRejected(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("running as root can traverse mode-000 directories")
	}
	fx := newPathscopeFixture(t)
	locked := filepath.Join(fx.root, "locked")
	require.NoError(t, os.MkdirAll(locked, 0o755))
	writeTestFile(t, filepath.Join(locked, "secret.txt"), "secret")
	require.NoError(t, os.Chmod(locked, 0o000))
	t.Cleanup(func() { _ = os.Chmod(locked, 0o755) })

	_, err := fx.roots.Resolve(rawTestPath(fx.root, "locked", "secret.txt"))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "invalid path")
	assert.Contains(t, err.Error(), "permission denied")
}

func TestRootSetResolve_SymlinkLoopRejected(t *testing.T) {
	fx := newPathscopeFixture(t)
	mustSymlink(t, "loop", filepath.Join(fx.root, "loop"))

	_, err := fx.roots.Resolve(filepath.Join(fx.root, "loop"))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "invalid path")
	assert.Contains(t, strings.ToLower(err.Error()), "loop")
}

func TestRootSetResolve_UsesFirstMatchingRootInConfigurationOrder(t *testing.T) {
	fx := newPathscopeFixture(t)
	subRoot := rawTestPath(fx.root, "sub")

	broadFirst, invalid := BuildRoots([]string{fx.root, subRoot})
	require.Empty(t, invalid)
	t.Cleanup(func() { closeTestRoots(broadFirst) })
	res, err := broadFirst.Resolve(rawTestPath(fx.root, "sub", "file"))
	require.NoError(t, err)
	assert.Equal(t, fx.root, res.Root.DisplayPath)
	assert.Equal(t, rawTestPath("sub", "file"), res.Relative)

	narrowFirst, invalid := BuildRoots([]string{subRoot, fx.root})
	require.Empty(t, invalid)
	t.Cleanup(func() { closeTestRoots(narrowFirst) })
	res, err = narrowFirst.Resolve(rawTestPath(fx.root, "sub", "file"))
	require.NoError(t, err)
	assert.Equal(t, mustCanonicalPath(t, subRoot), res.Root.DisplayPath)
	assert.Equal(t, "file", res.Relative)
}

func TestRootSetResolve_EmptyAllowlistFailsClosed(t *testing.T) {
	var zero RootSet
	_, err := zero.Resolve("anything")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "allowed directories list is empty")
	assert.Contains(t, err.Error(), "no valid roots are configured")
	assert.Contains(t, err.Error(), "anything")

	_, err = zero.Resolve("")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "allowed directories list is empty")

	missing := filepath.Join(t.TempDir(), "missing")
	built, invalid := BuildRoots([]string{missing})
	defer closeTestRoots(built)
	assert.Empty(t, built.DisplayPaths())
	require.Len(t, invalid, 1)
	_, err = built.Resolve("anything")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "allowed directories list is empty")
}

func TestRootSetResolve_ConfinedHandleSemantics(t *testing.T) {
	fx := newPathscopeFixture(t)
	rootEntries := fx.roots.Roots()
	require.Len(t, rootEntries, 2)
	firstRoot := rootEntries[0]
	require.NotNil(t, firstRoot.Handle)

	// Relative in-root symlinks are followed by the confined handle.
	info, err := firstRoot.Handle.Stat("alias")
	require.NoError(t, err)
	assert.False(t, info.IsDir())
	file, err := firstRoot.Handle.Open("alias")
	require.NoError(t, err)
	data, readErr := io.ReadAll(file)
	closeErr := file.Close()
	require.NoError(t, readErr)
	require.NoError(t, closeErr)
	assert.Equal(t, "root file", string(data))

	info, err = firstRoot.Handle.Stat(rawTestPath("link", "..", "file"))
	require.NoError(t, err)
	assert.False(t, info.IsDir())

	// A dangling in-root symlink resolves to the link path; stat fails, while
	// create/write through the handle follows the link and creates the target.
	dangling, err := fx.roots.Resolve(rawTestPath(fx.root, "dangling"))
	require.NoError(t, err)
	assert.Equal(t, "dangling", dangling.Relative)
	_, err = dangling.Root.Handle.Stat(dangling.Relative)
	require.Error(t, err)
	created, err := dangling.Root.Handle.OpenFile(
		dangling.Relative, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o644,
	)
	require.NoError(t, err)
	_, writeErr := created.WriteString("created target")
	require.NoError(t, writeErr)
	require.NoError(t, created.Close())
	createdData, err := os.ReadFile(rawTestPath(fx.root, "missing-target"))
	require.NoError(t, err)
	assert.Equal(t, "created target", string(createdData))
	info, err = dangling.Root.Handle.Stat(dangling.Relative)
	require.NoError(t, err)
	assert.False(t, info.IsDir())

	// An intermediate dangling symlink parent resolves to the link path, but
	// confined stat and create fail because the parent is missing.
	intermediate, err := fx.roots.Resolve(rawTestPath(fx.root, "dangle-dir", "child"))
	require.NoError(t, err)
	assert.Equal(t, rawTestPath("dangle-dir", "child"), intermediate.Relative)
	_, err = intermediate.Root.Handle.Stat(intermediate.Relative)
	require.Error(t, err)
	_, err = intermediate.Root.Handle.OpenFile(
		intermediate.Relative, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o644,
	)
	require.Error(t, err)

	// Escaping existing symlinks are denied during resolution and rejected by
	// the confined handle.
	for _, name := range []string{"escape", "escape-rel"} {
		_, err := fx.roots.Resolve(rawTestPath(fx.root, name))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "access denied")
		_, err = firstRoot.Handle.Open(name)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "escape")
	}

	// os.Root rejects absolute symlink targets even when they point inside the
	// same root; the canonical resolved relative path still works.
	inRootAbs, err := fx.roots.Resolve(rawTestPath(fx.root, "abs-inroot"))
	require.NoError(t, err)
	assert.Equal(t, rawTestPath("sub", "file"), inRootAbs.Relative)
	_, err = firstRoot.Handle.Open("abs-inroot")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "escape")
	info, err = inRootAbs.Root.Handle.Stat(inRootAbs.Relative)
	require.NoError(t, err)
	assert.False(t, info.IsDir())

	// A direct symlink into another allowed root resolves under that target
	// root, while the containing root's handle rejects the escaping entry.
	cross, err := fx.roots.Resolve(rawTestPath(fx.root, "crosslink"))
	require.NoError(t, err)
	assert.Equal(t, fx.secondRoot, cross.Root.DisplayPath)
	assert.Equal(t, "target.txt", cross.Relative)
	assert.Equal(t, rawTestPath(fx.secondRoot, "target.txt"), cross.DisplayPath)
	_, err = firstRoot.Handle.Stat("crosslink")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "escape")
	info, err = cross.Root.Handle.Stat(cross.Relative)
	require.NoError(t, err)
	assert.False(t, info.IsDir())

	// Dangling escaping symlinks resolve to their link path, but the root
	// handle rejects create/write through them.
	escapingDangling := []struct {
		name        string
		outsideFile string
	}{
		{"escape-dangling", rawTestPath(fx.outside, "created-via-escape")},
		{"escape-dangling-rel", rawTestPath(fx.outside, "created-via-relative-escape")},
	}
	for _, tc := range escapingDangling {
		res, err := fx.roots.Resolve(rawTestPath(fx.root, tc.name))
		require.NoError(t, err)
		assert.Equal(t, tc.name, res.Relative)
		_, err = res.Root.Handle.OpenFile(
			res.Relative, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o644,
		)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "escape")
		_, statErr := os.Stat(tc.outsideFile)
		assert.Error(t, statErr)
	}
}

func TestRootSetResolve_Concurrent(t *testing.T) {
	fx := newPathscopeFixture(t)
	type expectation struct {
		raw      string
		relative string
		display  string
	}
	expectations := []expectation{
		{rawTestPath(fx.root, "sub", "file"), rawTestPath("sub", "file"), rawTestPath(fx.root, "sub", "file")},
		{rawTestPath(fx.root, "link", "..", "file"), rawTestPath("sub", "file"), rawTestPath(fx.root, "sub", "file")},
		{rawTestPath(fx.root, "alias"), rawTestPath("sub", "file"), rawTestPath(fx.root, "sub", "file")},
		{rawTestPath(fx.root, "newdir", "newfile"), rawTestPath("newdir", "newfile"), rawTestPath(fx.root, "newdir", "newfile")},
	}

	const workers = 8
	const iterations = 25
	errCh := make(chan error, workers*iterations*len(expectations))
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range iterations {
				for _, exp := range expectations {
					res, err := fx.roots.Resolve(exp.raw)
					if err != nil {
						errCh <- fmt.Errorf("resolve %q: %w", exp.raw, err)
						continue
					}
					if res.Relative != exp.relative || res.DisplayPath != exp.display {
						errCh <- fmt.Errorf(
							"resolve %q = (%q, %q), want (%q, %q)",
							exp.raw, res.Relative, res.DisplayPath, exp.relative, exp.display,
						)
					}
				}
			}
		}()
	}

	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("concurrent resolution timed out")
	}
	close(errCh)
	for err := range errCh {
		t.Error(err)
	}
}

func TestContains(t *testing.T) {
	cases := []struct {
		name string
		root string
		path string
		want bool
	}{
		{"root itself", "/allowed", "/allowed", true},
		{"descendant", "/allowed", "/allowed/sub/file", true},
		{"sibling prefix", "/allowed", "/allowed2", false},
		{"sibling descendant", "/allowed", "/allowed2/file", false},
		{"ancestor path", "/allowed/sub", "/allowed", false},
		{"filesystem root contains descendant", "/", "/allowed/file", true},
		{"filesystem root itself", "/", "/", true},
		{"root with trailing separator", "/allowed/", "/allowed/file", true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, Contains(tc.root, tc.path))
		})
	}
}
