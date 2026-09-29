package tgrouter

import (
	"fmt"
	"slices"
	"strings"
	"unicode/utf8"

	tele "gopkg.in/telebot.v4"
)

const (
	// telegramTextLimit is Telegram's hard sendMessage length cap, counted
	// in UTF-16 code units.
	telegramTextLimit = 4096
	// telegramCaptionLimit is Telegram's hard photo caption cap, counted in
	// UTF-16 code units. Chunks destined for a caption must respect it or
	// the whole send is rejected.
	telegramCaptionLimit = 1024
	// transportChunkLimit keeps delivered chunks under telegramTextLimit
	// with headroom for the closers and reopen markers a forced cut appends.
	transportChunkLimit = 4000
)

// fenceMarker delimits fenced code blocks in TGMD output.
const fenceMarker = "```"

// wsKind classifies an atom for cut-point selection.
type wsKind int

const (
	wsNone wsKind = iota
	wsSpace
	wsNewline
)

// entityKind identifies a balanceable markup construct.
type entityKind int

const (
	kindBold entityKind = iota
	kindItalic
	kindStrike
	kindSpoiler
	kindCode
	kindLink
	kindFence
	kindTag
)

// splitEntity is one balanceable markup construct: a marker pair, a link, a
// fence, or an HTML tag pair. close synthesizes a valid ending when a forced
// cut lands inside it, reopen restarts it on the next chunk (a fence reopens
// bare - the language stays on the original first chunk only).
type splitEntity struct {
	kind   entityKind
	name   string // HTML tag name; empty elsewhere
	close  string
	reopen string
}

// splitAtom is one indivisible unit of rendered text. Atoms partition the
// input byte-for-byte; a cut may only fall on atom boundaries.
type splitAtom struct {
	text   string
	ws     wsKind
	opens  *splitEntity // the atom begins an entity
	closes *splitEntity // the atom ends an entity
	// atomic marks markup that must never be halved by a forced cut even
	// though it opens no entity: escape pairs, tags, character references.
	atomic bool
	// raw marks a hard-cut piece of a markup atom: its bytes are stray
	// markup fragments, so any chunk containing one must go out plain.
	raw bool
}

// transportChunk is one outbound piece: its text and the Telegram parse
// mode it is valid under. Mode is zero (tele.ModeDefault) for degraded
// chunks whose serialized markup was abandoned - they are sent plain so
// Telegram renders the raw text instead of rejecting the part.
type transportChunk struct {
	Text string
	Mode tele.ParseMode
}

// splitForTransport splits rendered output text into chunks that are each
// (a) at most limit UTF-16 code units and (b) independently parseable under
// their own parse mode: normal chunks carry the given mode, degraded chunks
// (whose entity balancing was abandoned) carry ModeDefault. Zero overlap:
// plain-mode chunks concatenate back to the input byte-exactly; markup modes
// may insert entity closers/reopeners at forced cuts but never duplicate or
// drop content. The only error is a non-positive limit.
func splitForTransport(text string, mode tele.ParseMode, limit int) ([]transportChunk, error) {
	if limit <= 0 {
		return nil, fmt.Errorf("split limit must be positive, got %d", limit)
	}
	var chunks []transportChunk
	switch mode {
	case tele.ModeMarkdownV2, tele.ModeMarkdown:
		// Legacy Markdown keeps the same TGMD rendering and the same
		// marker-aware splitting as MarkdownV2. Retiring the legacy mode is
		// a config-level decision left for a possible follow-up.
		chunks = packAtoms(tokenizeTG(text), mode, limit)
	case tele.ModeHTML:
		chunks = packAtoms(tokenizeHTML(text), mode, limit)
	default:
		chunks = packAtoms(tokenizePlain(text), mode, limit)
	}
	return enforceLimit(chunks, limit), nil
}

// splitPlain is the mode-unaware fallback: it never interprets markup, so
// any text survives it byte-exactly in chunk order. Every chunk is plain.
func splitPlain(text string, limit int) []transportChunk {
	return enforceLimit(packAtoms(tokenizePlain(text), tele.ModeDefault, limit), limit)
}

// utf16Len reports the length of s in UTF-16 code units - the metric
// Telegram enforces. Astral runes count as two, so a bound in UTF-16 units
// can be enforced without ever cutting inside a rune.
func utf16Len(s string) int {
	n := 0
	for _, r := range s {
		if r > 0xFFFF {
			n += 2
		} else {
			n++
		}
	}
	return n
}

// tokenizePlain cuts text into word, space, and newline atoms.
func tokenizePlain(text string) []splitAtom {
	var atoms []splitAtom
	i := 0
	for i < len(text) {
		switch text[i] {
		case ' ':
			atoms = append(atoms, splitAtom{text: " ", ws: wsSpace})
			i++
		case '\n':
			atoms = append(atoms, splitAtom{text: "\n", ws: wsNewline})
			i++
		default:
			start := i
			for i < len(text) && text[i] != ' ' && text[i] != '\n' {
				i++
			}
			atoms = append(atoms, splitAtom{text: text[start:i]})
		}
	}
	return atoms
}

// tokenizeTG atomizes TGMD-rendered text (pkg/goldmark-tgmd output). The
// renderer emits exactly these unescaped constructs; every other special
// byte reaches the output backslash-escaped and inert:
//
//	***            bold (also headings 1-2)
//	_              italic (also headings 3-6)
//	~~~            strikethrough
//	||             spoiler
//	`              code span
//	```lang        fenced code block
//	[label](url)   link; the URL is raw and ends at the first ')'
//
// A code span's content is escaped like plain text, so an unescaped
// backtick outside a fence is always a delimiter. A fence body is scanned
// line-wise because markup inside it is literal; the closing fence is the
// only line-initial ``` followed directly by a newline or end of text (code
// content can never contain one - such a line closes the source fence at
// parse time - and an indented ``` stays content).
func tokenizeTG(text string) []splitAtom {
	var atoms []splitAtom
	var stack []*splitEntity

	top := func() *splitEntity {
		if len(stack) == 0 {
			return nil
		}
		return stack[len(stack)-1]
	}

	// paired applies an open/close marker whose two spellings are identical
	// (***, _, ~~~, ||, `): it closes when the same kind sits on top of the
	// stack, otherwise it opens. TGMD output nests these constructs
	// properly, so LIFO pairing recovers the original structure.
	paired := func(kind entityKind, marker string) {
		if e := top(); e != nil && e.kind == kind {
			stack = stack[:len(stack)-1]
			atoms = append(atoms, splitAtom{text: marker, closes: e})
			return
		}
		e := &splitEntity{kind: kind, close: marker, reopen: marker}
		stack = append(stack, e)
		atoms = append(atoms, splitAtom{text: marker, opens: e})
	}

	wordStart := 0
	flushWord := func(end int) {
		if end > wordStart {
			atoms = append(atoms, splitAtom{text: text[wordStart:end]})
		}
	}

	i := 0
	inFence := false
	for i < len(text) {
		if inFence {
			atLineStart := i == 0 || text[i-1] == '\n'
			if atLineStart && strings.HasPrefix(text[i:], fenceMarker) &&
				(len(text)-i == len(fenceMarker) || text[i+len(fenceMarker)] == '\n') {
				if e := top(); e != nil && e.kind == kindFence {
					stack = stack[:len(stack)-1]
					atoms = append(atoms, splitAtom{text: fenceMarker, closes: e})
				} else {
					atoms = append(atoms, splitAtom{text: fenceMarker})
				}
				i += len(fenceMarker)
				wordStart = i
				inFence = false
				continue
			}
			end := len(text)
			if j := strings.IndexByte(text[i:], '\n'); j >= 0 {
				end = i + j + 1
			}
			atoms = append(atoms, splitAtom{text: text[i:end]})
			i = end
			wordStart = i
			continue
		}
		switch c := text[i]; {
		case c == ' ':
			flushWord(i)
			atoms = append(atoms, splitAtom{text: " ", ws: wsSpace})
			i++
			wordStart = i
		case c == '\n':
			flushWord(i)
			atoms = append(atoms, splitAtom{text: "\n", ws: wsNewline})
			i++
			wordStart = i
		case c == '\\' && i+1 < len(text):
			flushWord(i)
			// \X escape, inert: halving the pair would leave a dangling
			// backslash, so it is one atomic unit.
			atoms = append(atoms, splitAtom{text: text[i : i+2], atomic: true})
			i += 2
			wordStart = i
		case c == '`' && strings.HasPrefix(text[i:], fenceMarker):
			flushWord(i)
			// Opening fence: ``` plus the language up to the newline.
			j := i + len(fenceMarker)
			for j < len(text) && text[j] != '\n' {
				j++
			}
			e := &splitEntity{
				kind:   kindFence,
				close:  fenceMarker,
				reopen: fenceMarker,
			}
			stack = append(stack, e)
			atoms = append(atoms, splitAtom{text: text[i:j], opens: e})
			i = j
			wordStart = i
			inFence = true
		case c == '`':
			flushWord(i)
			paired(kindCode, "`")
			i++
			wordStart = i
		case c == '*' && strings.HasPrefix(text[i:], "***"):
			flushWord(i)
			paired(kindBold, "***")
			i += 3
			wordStart = i
		case c == '~' && strings.HasPrefix(text[i:], "~~~"):
			flushWord(i)
			paired(kindStrike, "~~~")
			i += 3
			wordStart = i
		case c == '|' && strings.HasPrefix(text[i:], "||"):
			flushWord(i)
			paired(kindSpoiler, "||")
			i += 2
			wordStart = i
		case c == '_':
			flushWord(i)
			paired(kindItalic, "_")
			i++
			wordStart = i
		case c == '[':
			flushWord(i)
			// The URL is unknown until the matching ]( is scanned, so the
			// close text is filled in when the pair resolves.
			e := &splitEntity{kind: kindLink, reopen: "["}
			stack = append(stack, e)
			atoms = append(atoms, splitAtom{text: "[", opens: e})
			i++
			wordStart = i
		case c == ']' && i+1 < len(text) && text[i+1] == '(':
			j := strings.IndexByte(text[i:], ')')
			if j < 0 {
				// No closing paren: keep scanning as an ordinary word.
				i++
				continue
			}
			tail := text[i : i+j+1]
			flushWord(i)
			if e := top(); e != nil && e.kind == kindLink {
				stack = stack[:len(stack)-1]
				e.close = tail
				atoms = append(atoms, splitAtom{text: tail, closes: e})
			} else {
				atoms = append(atoms, splitAtom{text: tail})
			}
			i += j + 1
			wordStart = i
		default:
			i++
		}
	}
	flushWord(len(text))
	return atoms
}

// voidTags never take a closing tag, so they must not join the open-tag
// stack; a synthesized closer would be invalid markup.
var voidTags = map[string]bool{"br": true, "hr": true}

// tokenizeHTML atomizes HTML parse-mode text: tags and character references
// are indivisible atoms, and tag pairs are tracked so forced cuts close and
// reopen them.
func tokenizeHTML(text string) []splitAtom {
	var atoms []splitAtom
	var stack []*splitEntity

	wordStart := 0
	flushWord := func(end int) {
		if end > wordStart {
			atoms = append(atoms, splitAtom{text: text[wordStart:end]})
		}
	}

	i := 0
	for i < len(text) {
		switch text[i] {
		case ' ':
			flushWord(i)
			atoms = append(atoms, splitAtom{text: " ", ws: wsSpace})
			i++
			wordStart = i
		case '\n':
			flushWord(i)
			atoms = append(atoms, splitAtom{text: "\n", ws: wsNewline})
			i++
			wordStart = i
		case '<':
			end := strings.IndexByte(text[i:], '>')
			if end < 0 {
				// Unterminated '<' is literal text.
				i++
				continue
			}
			tag := text[i : i+end+1]
			flushWord(i)
			// A tag cut mid-way is invalid HTML, so tags are atomic.
			atom := htmlTagAtom(&stack, tag)
			atom.atomic = true
			atoms = append(atoms, atom)
			i += end + 1
			wordStart = i
		case '&':
			if n := entityRefLen(text[i:]); n > 0 {
				flushWord(i)
				// A character reference cut mid-way is invalid markup.
				atoms = append(atoms, splitAtom{text: text[i : i+n], atomic: true})
				i += n
				wordStart = i
				continue
			}
			i++
		default:
			i++
		}
	}
	flushWord(len(text))
	return atoms
}

// htmlTagAtom classifies one tag atom, updating the open-tag stack.
func htmlTagAtom(stack *[]*splitEntity, tag string) splitAtom {
	inner := tag[1 : len(tag)-1]
	if strings.HasPrefix(inner, "/") {
		name := strings.TrimSpace(inner[1:])
		s := *stack
		if len(s) > 0 && s[len(s)-1].name == name {
			e := s[len(s)-1]
			*stack = s[:len(s)-1]
			return splitAtom{text: tag, closes: e}
		}
		return splitAtom{text: tag} // stray closer: literal
	}
	name := inner
	if k := strings.IndexAny(inner, " \t"); k >= 0 {
		name = inner[:k]
	}
	if name == "" || strings.HasSuffix(name, "/") || voidTags[name] {
		return splitAtom{text: tag}
	}
	e := &splitEntity{
		kind:   kindTag,
		name:   name,
		close:  fmt.Sprintf("</%s>", name),
		reopen: tag,
	}
	*stack = append(*stack, e)
	return splitAtom{text: tag, opens: e}
}

// entityRefLen returns the byte length of a character reference at the head
// of s (e.g. &amp;, &#39;, &#x1F600;), or 0 when s does not start with one.
func entityRefLen(s string) int {
	if len(s) < 3 || s[0] != '&' {
		return 0
	}
	i := 1
	if s[i] == '#' {
		i++
	}
	start := i
	for i < len(s) && i-start < 10 && isRefByte(s[i]) {
		i++
	}
	if i > start && i < len(s) && s[i] == ';' {
		return i + 1
	}
	return 0
}

func isRefByte(b byte) bool {
	return b >= '0' && b <= '9' || b >= 'a' && b <= 'z' || b >= 'A' && b <= 'Z'
}

// packAtoms assembles atoms into chunks of at most limit UTF-16 units.
// Cuts prefer stack-empty boundaries in the order paragraph break, line
// break, then space; separators stay attached to the end of the preceding
// chunk, so chunks cut at such boundaries concatenate back to the input
// exactly. When no safe point exists inside an open entity, the cut is
// forced: open entities are closed in reverse order at the chunk end and
// reopened at the start of the next one. When even that is impossible (an
// entity whose serialized overhead cannot fit one chunk), balancing is
// abandoned: the stretch is split like plain text and its chunks carry
// ModeDefault so Telegram renders the raw markup as text instead of
// rejecting the part.
func packAtoms(atoms []splitAtom, mode tele.ParseMode, limit int) []transportChunk {
	if limit <= 0 || len(atoms) == 0 {
		return nil
	}
	work := atoms
	var chunks []transportChunk
	var cur strings.Builder
	var stack []*splitEntity
	curLen := 0
	base := 0 // index of the first atom of the current chunk
	// contentSeen marks that the current chunk holds inert user content
	// (text, escapes, fence lines); synthesized markers alone do not count.
	contentSeen := false
	// synthLen is the byte length of synthesized reopen markers sitting at
	// the head of the current chunk; zero for chunks built from the input.
	synthLen := 0
	// degraded is the abandonment latch: entity balancing was suspended
	// somewhere in the current stretch and at least one abandoned entity
	// has not closed yet. While it holds, openers are not tracked (their
	// markers are raw text), closeLen is zero, forceEmit degenerates to a
	// plain flush, and any atom may be cut like plain text. It releases
	// when the last abandoned entity closes, so entities opened afterwards
	// balance normally again.
	degraded := false
	// clearedEntities holds the entities abandoned so far. Presence marks
	// an entity's markup as raw text for the rest of the stream; the value
	// tracks whether its closer has already retired it, so a best-cut
	// replay never decrements pending twice. pending counts the entries
	// still waiting for their closer. A closer that never arrives
	// (truncated stream, or one destroyed by a raw cut) keeps the latch on
	// to the end, which is safe: plain chunks are never rejected.
	clearedEntities := make(map[*splitEntity]bool)
	pending := 0
	// chunkPlain marks the chunk under construction as plain: the latch
	// turned on at some point while building it. It never turns back off
	// mid-chunk - a chunk that was ever degraded is sent plain.
	chunkPlain := false
	prevNL := false
	paraCut, lineCut, spaceCut := -1, -1, -1
	var paraOff, lineOff, spaceOff int

	resetCuts := func() {
		paraCut, lineCut, spaceCut = -1, -1, -1
		prevNL = false
	}

	// chunkMode is the parse mode the chunk under construction is valid
	// under: the configured mode, or plain once the latch has fired inside
	// it and its markup can no longer be trusted.
	chunkMode := func() tele.ParseMode {
		if chunkPlain {
			return tele.ModeDefault
		}
		return mode
	}

	// abandonStack suspends balancing: the open entities (and extra, the
	// entity of an atom about to be treated as raw text) move to the
	// cleared set, and the latch engages while any of them is still open.
	abandonStack := func(extra *splitEntity) {
		for _, e := range stack {
			if _, ok := clearedEntities[e]; !ok {
				clearedEntities[e] = true
				pending++
			}
		}
		stack = stack[:0]
		if extra != nil {
			if _, ok := clearedEntities[extra]; !ok {
				clearedEntities[extra] = true
				pending++
			}
		}
		degraded = pending > 0
		if degraded {
			chunkPlain = true
		}
	}

	// abandoned reports whether e was dropped from balancing: its markup is
	// raw text from the abandonment on, wherever later cuts place it.
	abandoned := func(e *splitEntity) bool {
		_, ok := clearedEntities[e]
		return ok
	}

	apply := func(i int) {
		a := work[i]
		cur.WriteString(a.text)
		curLen += utf16Len(a.text)
		if a.raw {
			// A hard-cut piece of a markup atom is a stray fragment; the
			// chunk holding it can never go out in markup mode.
			chunkPlain = true
		}
		if a.opens != nil && !degraded && !abandoned(a.opens) {
			stack = append(stack, a.opens)
		}
		if a.closes != nil {
			if abandoned(a.closes) {
				// The closer retires an abandoned entity - or already did,
				// in a best-cut replay - so it is raw text and never pops
				// the healthy stack. The latch holds until the last one
				// closes. The opener sits in an earlier chunk, so even a
				// released latch cannot make this chunk markup-safe.
				if clearedEntities[a.closes] {
					clearedEntities[a.closes] = false
					pending--
					degraded = pending > 0
				}
				chunkPlain = true
			} else if len(stack) > 0 {
				stack = stack[:len(stack)-1]
			}
		}
		if a.opens == nil && a.closes == nil && strings.TrimSpace(a.text) != "" {
			contentSeen = true
		}
		if len(stack) == 0 && a.ws == wsNewline {
			if prevNL {
				paraCut, paraOff = i, cur.Len()
			} else {
				lineCut, lineOff = i, cur.Len()
			}
		}
		if len(stack) == 0 && a.ws == wsSpace {
			spaceCut, spaceOff = i, cur.Len()
		}
		prevNL = a.ws == wsNewline
	}

	closeLen := func() int {
		n := 0
		for _, e := range stack {
			n += utf16Len(e.close)
		}
		return n
	}

	// forceEmit closes every open entity in reverse order, emits the chunk,
	// and reopens the entities at the head of the next one. While the latch
	// holds the stack is empty, so this degenerates to a plain flush.
	forceEmit := func() {
		var out strings.Builder
		out.WriteString(cur.String())
		for _, e := range slices.Backward(stack) {
			out.WriteString(e.close)
		}
		chunks = append(chunks, transportChunk{Text: out.String(), Mode: chunkMode()})
		cur.Reset()
		curLen = 0
		synthLen = 0
		for _, e := range stack {
			cur.WriteString(e.reopen)
			n := utf16Len(e.reopen)
			curLen += n
			synthLen += len(e.reopen)
		}
		contentSeen = false
		chunkPlain = degraded
		resetCuts()
	}

	i := 0
	for i < len(work) {
		a := work[i]
		if closeLen() >= limit {
			// The open entities can no longer be closed within one chunk
			// (for example a link whose URL alone fills the budget): keep
			// splitting this stretch without balancing rather than emit
			// closers and reopen markers that would corrupt every chunk.
			abandonStack(nil)
		}
		need := closeLen()
		if len(stack) > 0 && stack[len(stack)-1] == a.closes {
			// Applying this atom closes the top entity, removing exactly
			// its own close text from the budget - the atom must not be
			// counted twice.
			need -= utf16Len(a.text)
		} else if a.opens != nil && !degraded && !abandoned(a.opens) {
			// An opener commits its own closer to this chunk; reserving the
			// close text now keeps the cut before the opener, so a later
			// forced emit can never append closers past the limit and push
			// the whole chunk into the plain rescue cut.
			need += utf16Len(a.opens.close)
		}
		if curLen+utf16Len(a.text)+need <= limit {
			apply(i)
			i++
			continue
		}
		// Over budget: take the best stack-empty boundary recorded so far.
		if cut, off, ok := bestCut(paraCut, lineCut, spaceCut, paraOff, lineOff, spaceOff, base); ok {
			chunks = append(chunks, transportChunk{Text: cur.String()[:off], Mode: chunkMode()})
			cur.Reset()
			curLen = 0
			stack = stack[:0]
			contentSeen = false
			synthLen = 0
			base = cut + 1
			chunkPlain = degraded
			resetCuts()
			for j := base; j < i; j++ {
				apply(j)
			}
			continue
		}
		// Forced cut. With no content beyond reopen markers and separator
		// atoms, the incoming atom itself is hard-cut to fit the room.
		//
		// Termination invariant: every pass either advances i or emits at
		// least one chunk. The splice runs only when the room fits the
		// atom's first rune, so its first piece always applies on the next
		// pass; the degrade path clears the stack and flushes the pending
		// chunk (a no-op when nothing is pending), so the retry always
		// faces the full limit; the verbatim path appends a chunk and
		// advances. An unchanged atom can never sit at the same position
		// twice.
		if !contentSeen {
			room := limit - curLen - closeLen()
			if room <= 0 {
				// Entities too deep to close and reopen within the limit:
				// stop balancing this stretch rather than loop forever.
				abandonStack(nil)
				room = limit - curLen
			}
			if room > 0 && room < firstRuneUnits(a.text) {
				// Degenerate room: not even the atom's first rune fits, so
				// no valid cut exists. Retry in a fresh chunk while this
				// one holds content, else emit the atom verbatim as its own
				// chunk (over the limit only when the limit is smaller than
				// one rune) and keep pending reopen markers for what
				// follows.
				if cur.Len() > synthLen {
					forceEmit()
					continue
				}
				chunks = append(chunks, transportChunk{Text: a.text, Mode: chunkMode()})
				chunkPlain = degraded
				i++
				continue
			}
			if room > 0 && !degraded && (a.atomic || a.opens != nil || a.closes != nil) {
				// Cutting through markup - half an escape, tag, entity
				// reference, or marker - would corrupt both chunks, so the
				// needed cut is itself the degradation event: stop
				// balancing this stretch and retry against the full
				// limit. The flush runs with an empty stack, so it emits
				// the pending chunk raw: no synthesized closers, no reopen
				// seeding. Original closers still arrive later in the
				// stream, so content stays byte-exact; the affected chunks
				// go out plain.
				abandonStack(a.opens)
				if cur.Len() > 0 {
					forceEmit()
					continue
				}
				if degraded {
					continue
				}
				// Nothing was abandoned (a lone oversized atomic atom with
				// no entity to pair): the latch cannot engage and a retry
				// would loop - the raw splice below is the only option.
			}
			if room > 0 {
				// Pieces of a markup atom are stray fragments; mark them so
				// every chunk they land in goes out plain. Under a live
				// latch the chunks are plain already; without one (the lone
				// atom fall-through above) this is the only plain-forcing
				// they get.
				raw := a.atomic || a.opens != nil || a.closes != nil
				pieces := utf16HardCut(a.text, room)
				pieceAtoms := make([]splitAtom, len(pieces))
				for k, p := range pieces {
					pieceAtoms[k] = splitAtom{text: p, raw: raw}
				}
				tail := append([]splitAtom(nil), work[i+1:]...)
				work = append(work[:i:i], pieceAtoms...)
				work = append(work, tail...)
				continue
			}
		}
		forceEmit()
	}
	// A pending chunk holding only synthesized reopen markers (and at most
	// whitespace) carries no user content - its close text already rode on
	// earlier chunks - so emitting it would just deliver a junk message.
	if cur.Len() > 0 && (contentSeen || synthLen == 0) {
		chunks = append(chunks, transportChunk{Text: cur.String(), Mode: chunkMode()})
	}
	return chunks
}

// bestCut picks the strongest safe boundary: paragraph break over line
// break over space, regardless of which came later in the window.
func bestCut(para, line, space int, paraOff, lineOff, spaceOff, base int) (int, int, bool) {
	switch {
	case para >= base:
		return para, paraOff, true
	case line >= base:
		return line, lineOff, true
	case space >= base:
		return space, spaceOff, true
	}
	return 0, 0, false
}

// firstRuneUnits returns the UTF-16 width of the first rune of s - the
// smallest piece a rune-boundary cut can leave. Room decisions use this
// uniformly for every atom; whether an atom may be cut at all is decided
// separately by its markup flags.
func firstRuneUnits(s string) int {
	r, _ := utf8.DecodeRuneInString(s)
	if r > 0xFFFF {
		return 2
	}
	return 1
}

// utf16HardCut splits s into pieces of at most limit UTF-16 units on rune
// boundaries. Concatenating the pieces reproduces s exactly.
func utf16HardCut(s string, limit int) []string {
	if limit <= 0 {
		return []string{s}
	}
	var pieces []string
	var b strings.Builder
	n := 0
	for _, r := range s {
		w := 1
		if r > 0xFFFF {
			w = 2
		}
		if n > 0 && n+w > limit {
			pieces = append(pieces, b.String())
			b.Reset()
			n = 0
		}
		b.WriteRune(r)
		n += w
	}
	if b.Len() > 0 {
		pieces = append(pieces, b.String())
	}
	return pieces
}

// enforceLimit is the defensive final pass: the producers above already
// bound their chunks, so this only fires on input no producer could
// classify safely - an ugly split chunk beats a Telegram length rejection.
// A raw cut cannot preserve markup validity, so the cut pieces go out
// plain whatever mode the chunk carried.
func enforceLimit(chunks []transportChunk, limit int) []transportChunk {
	if len(chunks) == 0 {
		return nil
	}
	out := make([]transportChunk, 0, len(chunks))
	for _, c := range chunks {
		if utf16Len(c.Text) <= limit {
			out = append(out, c)
			continue
		}
		for _, p := range utf16HardCut(c.Text, limit) {
			out = append(out, transportChunk{Text: p, Mode: tele.ModeDefault})
		}
	}
	return out
}
