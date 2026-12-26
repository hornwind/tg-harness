package filesystem

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCompileGlobReferenceSyntax(t *testing.T) {
	cases := []struct {
		name    string
		pattern string
		matches []string
		misses  []string
	}{
		{
			name:    "star extension",
			pattern: "*.txt",
			matches: []string{"test1.txt", ".txt", "a.b.txt"},
			misses:  []string{"test1.txt.bak", "sub/test1.txt", "TEST1.TXT"},
		},
		{
			name:    "brace alternatives match top-level through zero segments",
			pattern: "**/*.{java,ts}",
			matches: []string{
				"file1.ts",
				"file2.java",
				"sub1/file4.ts",
				"sub2/nested/file7.ts",
				"file7.ts",
			},
			misses: []string{
				"file3.js",
				"file8.rs",
				"sub2/nested/file8.rs",
				"file1.ts.bak",
				"sub1.ts/",
			},
		},
		{
			name:    "target tree",
			pattern: "target/**",
			matches: []string{"target/dont_find.ts", "target/a/b/c", "target/"},
			misses:  []string{"target", "sub/target/dont_find.ts", "target2/x"},
		},
		{
			name:    "double star matches zero segments",
			pattern: "a/**/b",
			matches: []string{"a/b", "a/x/b", "a/x/y/b"},
			misses:  []string{"a/xb", "ab", "a/b/c", "x/a/b"},
		},
		{
			name:    "double star prefix",
			pattern: "**/file.ts",
			matches: []string{"file.ts", "sub/file.ts", "a/b/file.ts"},
			misses:  []string{"file.ts.bak", "sub/file.ts/x"},
		},
		{
			name:    "question mark",
			pattern: "file?.txt",
			matches: []string{"file1.txt", "fileA.txt"},
			misses:  []string{"file.txt", "file12.txt", "sub/file1.txt"},
		},
		{
			name:    "question mark excludes slash",
			pattern: "a?b",
			matches: []string{"axb"},
			misses:  []string{"a/b", "ab", "axxb"},
		},
		{
			name:    "character class",
			pattern: "[a-z][0-9].txt",
			matches: []string{"m7.txt", "a0.txt"},
			misses:  []string{"A7.txt", "m.txt", "m77.txt"},
		},
		{
			name:    "negated character class",
			pattern: "[!0-9]*.txt",
			matches: []string{"abc.txt", "_x.txt"},
			misses:  []string{"1abc.txt", ".txt", "9.txt"},
		},
		{
			name:    "brace alternatives",
			pattern: "{foo,bar}.txt",
			matches: []string{"foo.txt", "bar.txt"},
			misses:  []string{"baz.txt", "foo.txt.bak", "FOO.txt"},
		},
		{
			name:    "nested brace alternatives",
			pattern: "{a,{b,c}}.txt",
			matches: []string{"a.txt", "b.txt", "c.txt"},
			misses:  []string{"d.txt"},
		},
		{
			name:    "brace alternatives with wildcards",
			pattern: "src/{*.go,*.md}",
			matches: []string{"src/main.go", "src/README.md"},
			misses:  []string{"src/x.txt", "main.go", "src/nested/main.go"},
		},
		{
			name:    "escaped metacharacters",
			pattern: `\*.txt`,
			matches: []string{"*.txt"},
			misses:  []string{"a.txt", "*.txt.bak"},
		},
		{
			name:    "escaped question mark and brackets",
			pattern: `a\?b\[c`,
			matches: []string{`a?b[c`},
			misses:  []string{"axb[c", "a?bxc", "a?bc"},
		},
		{
			name:    "escaped backslash",
			pattern: `a\\b`,
			matches: []string{`a\b`},
			misses:  []string{"ab", `a\\b`},
		},
		{
			name:    "regex metacharacters are literals",
			pattern: `file(1)+.txt`,
			matches: []string{"file(1)+.txt"},
			misses:  []string{"file11.txt", "file(1)+xtxt", "file1.txt"},
		},
		{
			name:    "regex anchors and alternation are literals",
			pattern: `^a|b$`,
			matches: []string{"^a|b$"},
			misses:  []string{"a", "b"},
		},
		{
			name:    "star does not cross slash",
			pattern: "a*b",
			matches: []string{"ab", "axb"},
			misses:  []string{"a/xb", "a/x/yb", "ax/yb"},
		},
		{
			name:    "double star crosses slash",
			pattern: "a**b",
			matches: []string{"a/x/yb", "ab"},
			misses:  []string{"a/x/ybc"},
		},
		{
			name:    "double star matches newline characters",
			pattern: "prefix/**",
			matches: []string{"prefix/a\nb", "prefix/dir\nname/file", "prefix/\n"},
			misses:  []string{"other/a\nb", "prefix2/a\nb", "prefix"},
		},
		{
			name:    "literal slash path",
			pattern: "sub/*.java",
			matches: []string{"sub/file.java"},
			misses:  []string{"file.java", "sub/nested/file.java", "sub/.java.bak"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			matcher, err := compileGlob(tc.pattern)
			require.NoError(t, err)
			require.NotNil(t, matcher)
			for _, candidate := range tc.matches {
				assert.True(t, matcher.match(candidate), "pattern %q should match %q", tc.pattern, candidate)
			}
			for _, candidate := range tc.misses {
				assert.False(t, matcher.match(candidate), "pattern %q should not match %q", tc.pattern, candidate)
			}
		})
	}
}

func TestCompileGlobRejectsMalformedPatterns(t *testing.T) {
	cases := []struct {
		name        string
		pattern     string
		wantMessage string
	}{
		{name: "unclosed class", pattern: "file[abc", wantMessage: "unclosed character class"},
		{name: "unclosed negated class", pattern: "[!abc", wantMessage: "unclosed character class"},
		{name: "unclosed brace", pattern: "{a,b", wantMessage: "unclosed brace group"},
		{name: "trailing backslash", pattern: `abc\`, wantMessage: "trailing backslash"},
		{name: "invalid range", pattern: "[z-a].txt", wantMessage: "invalid glob pattern"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			matcher, err := compileGlob(tc.pattern)
			require.Error(t, err)
			assert.Nil(t, matcher)

			message := err.Error()
			assert.Contains(t, message, tc.pattern)
			assert.Contains(t, message, "pattern")
			assert.Contains(t, message, tc.wantMessage)
			assert.Contains(t, message, "fix")
		})
	}
}

func TestCompileIncludeGlobConstruction(t *testing.T) {
	t.Run("star pattern is lowercased and used as-is", func(t *testing.T) {
		matcher, err := compileIncludeGlob("*.TXT")
		require.NoError(t, err)
		assert.True(t, matcher.match("test1.txt"))
		assert.False(t, matcher.match("test1.txt.bak"))
		assert.False(t, matcher.match("TEST1.TXT"))
	})

	t.Run("starless pattern becomes case-insensitive substring glob", func(t *testing.T) {
		matcher, err := compileIncludeGlob("README")
		require.NoError(t, err)
		assert.True(t, matcher.match("readme"))
		assert.True(t, matcher.match("readme.md"))
		assert.True(t, matcher.match("myreadme"))
		assert.True(t, matcher.match("readme.md.bak"))
		assert.False(t, matcher.match("other.txt"))
	})

	t.Run("slash in include pattern cannot match base name", func(t *testing.T) {
		withStar, err := compileIncludeGlob("sub/*.java")
		require.NoError(t, err)
		assert.False(t, withStar.match("file.java"))
		assert.False(t, withStar.match("sub"))
		assert.False(t, withStar.match("file.java.bak"))

		withoutStar, err := compileIncludeGlob("sub/file")
		require.NoError(t, err)
		assert.False(t, withoutStar.match("file"))
		assert.False(t, withoutStar.match("sub"))
	})

	t.Run("directory and file base names match alike", func(t *testing.T) {
		matcher, err := compileIncludeGlob("vendor")
		require.NoError(t, err)
		assert.True(t, matcher.match("vendor"))
		assert.True(t, matcher.match("vendor.txt"))
	})
}

func TestCompileExcludeGlobConstruction(t *testing.T) {
	t.Run("star pattern strips one leading slash", func(t *testing.T) {
		matcher, err := compileExcludeGlob("/target/**")
		require.NoError(t, err)
		assert.True(t, matcher.match("target/dont_find.ts"))
		assert.True(t, matcher.match("target/a/b"))
		assert.False(t, matcher.match("target"))
		assert.False(t, matcher.match("sub/target/dont_find.ts"))
	})

	t.Run("starless pattern is wrapped as substring glob", func(t *testing.T) {
		matcher, err := compileExcludeGlob("test2.txt")
		require.NoError(t, err)
		assert.True(t, matcher.match("test2.txt"))
		assert.True(t, matcher.match("test2.txt.bak"))
		assert.False(t, matcher.match("sub/test2.txt"))
		assert.False(t, matcher.match("other.txt"))
	})

	t.Run("leading slash starless pattern is wrapped without stripping", func(t *testing.T) {
		matcher, err := compileExcludeGlob("/node_modules/")
		require.NoError(t, err)
		assert.False(t, matcher.match("node_modules/file1.js"))
		assert.True(t, matcher.match("sub/node_modules/file1.js"))
	})

	t.Run("exclude matching is case sensitive", func(t *testing.T) {
		withStar, err := compileExcludeGlob("TARGET/**")
		require.NoError(t, err)
		assert.True(t, withStar.match("TARGET/file.ts"))
		assert.False(t, withStar.match("target/file.ts"))

		withoutStar, err := compileExcludeGlob("secret")
		require.NoError(t, err)
		assert.True(t, withoutStar.match("mysecret.txt"))
		assert.False(t, withoutStar.match("mySecret.txt"))
	})
}

func TestCompileIncludeAndExcludeGlobErrorsNameOriginalPattern(t *testing.T) {
	includeMatcher, err := compileIncludeGlob("[bad")
	require.Error(t, err)
	assert.Nil(t, includeMatcher)
	assert.Contains(t, err.Error(), "[bad")
	assert.Contains(t, err.Error(), "include pattern")
	assert.Contains(t, err.Error(), "fix")

	excludeMatcher, err := compileExcludeGlob("{bad")
	require.Error(t, err)
	assert.Nil(t, excludeMatcher)
	assert.Contains(t, err.Error(), "{bad")
	assert.Contains(t, err.Error(), "exclude pattern")
	assert.Contains(t, err.Error(), "fix")
}
