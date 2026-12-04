"""Headless AI rewrite extraction and word-level track-change hunk generation."""

from datetime import datetime, timezone
import difflib
import re
from typing import List, Optional, Tuple


_FENCE_OPEN_RE = re.compile(r'^[ \t]*(`{3,}|~{3,})([^\n]*)$')
_TOKEN_RE = re.compile(r'\S+|\s+')


def _find_fenced_blocks(lines: List[str]) -> List[Tuple[int, int, str, str]]:
    """Return list of (start_idx, end_idx, info_string, inner_body) for top-level fenced blocks."""
    blocks: List[Tuple[int, int, str, str]] = []
    i = 0
    n = len(lines)
    while i < n:
        m = _FENCE_OPEN_RE.match(lines[i])
        if m:
            fence = m.group(1)
            fence_char = fence[0]
            fence_len = len(fence)
            info = (m.group(2) or '').strip().lower()
            if fence_char == '`' and '`' in info:
                i += 1
                continue
            close_re = re.compile(rf'^[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$')
            start = i
            i += 1
            body_lines: List[str] = []
            closed = False
            while i < n:
                if close_re.match(lines[i]):
                    closed = True
                    break
                body_lines.append(lines[i])
                i += 1
            if closed:
                blocks.append((start, i, info, '\n'.join(body_lines)))
        i += 1
    return blocks


def extract_ai_rewrite_text(ai_response: str) -> str:
    """Extract clean rewritten document body from an AI response.

    If the response is wrapped in a single outer fenced block (or contains a single
    clearly labeled rewrite/markdown fenced block with minimal framing prose),
    returns its inner body; otherwise returns the trimmed response.
    """
    if not ai_response:
        return ''
    text = ai_response.replace('\r\n', '\n').replace('\r', '\n').strip()
    if not text:
        return ''

    lines = text.split('\n')
    blocks = _find_fenced_blocks(lines)
    if len(blocks) == 1:
        start, end, info, body = blocks[0]
        outside_lines = [
            ln.strip()
            for idx, ln in enumerate(lines)
            if idx < start or idx > end
        ]
        non_empty_outside = [ln for ln in outside_lines if ln]
        # Pure single-fence wrapper or brief intro/outro around a labeled rewrite fence
        if not non_empty_outside:
            return body.strip()
        rewrite_labels = {'markdown', 'md', 'text', 'txt', 'rewrite', 'document', 'prose'}
        if info in rewrite_labels and len(non_empty_outside) <= 3 and len(body.strip()) >= len(text) * 0.4:
            return body.strip()

    return text


def compute_track_change_hunks(
    original_text: str,
    suggested_text: str,
    author: str = 'AI Assistant',
    date: Optional[str] = None,
) -> List[dict]:
    """Compute ordered word-level track-change hunks between original and suggested text."""
    orig_tokens = _TOKEN_RE.findall(original_text or '')
    new_tokens = _TOKEN_RE.findall(suggested_text or '')
    matcher = difflib.SequenceMatcher(None, orig_tokens, new_tokens, autojunk=False)

    stamp = date or datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    eff_author = author or 'AI Assistant'

    hunks: List[dict] = []
    change_seq = 1

    def _next_id() -> str:
        nonlocal change_seq
        cid = f'ai-{change_seq}'
        change_seq += 1
        return cid

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == 'equal':
            txt = ''.join(orig_tokens[i1:i2])
            if txt:
                hunks.append({
                    'op': 'equal',
                    'text': txt,
                    'changeId': '',
                    'author': eff_author,
                    'date': stamp,
                })
        elif tag == 'delete':
            txt = ''.join(orig_tokens[i1:i2])
            if txt:
                hunks.append({
                    'op': 'delete',
                    'text': txt,
                    'changeId': _next_id(),
                    'author': eff_author,
                    'date': stamp,
                })
        elif tag == 'insert':
            txt = ''.join(new_tokens[j1:j2])
            if txt:
                hunks.append({
                    'op': 'insert',
                    'text': txt,
                    'changeId': _next_id(),
                    'author': eff_author,
                    'date': stamp,
                })
        elif tag == 'replace':
            del_txt = ''.join(orig_tokens[i1:i2])
            ins_txt = ''.join(new_tokens[j1:j2])
            if del_txt:
                hunks.append({
                    'op': 'delete',
                    'text': del_txt,
                    'changeId': _next_id(),
                    'author': eff_author,
                    'date': stamp,
                })
            if ins_txt:
                hunks.append({
                    'op': 'insert',
                    'text': ins_txt,
                    'changeId': _next_id(),
                    'author': eff_author,
                    'date': stamp,
                })

    return hunks
