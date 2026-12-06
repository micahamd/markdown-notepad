"""Headless AI rewrite extraction and word-level track-change hunk generation."""

import json
from datetime import datetime, timezone
import difflib
import re
from typing import Any, Dict, List, Optional, Tuple


_FENCE_OPEN_RE = re.compile(r'^[ \t]*(`{3,}|~{3,})([^\n]*)$')
_TOKEN_RE = re.compile(r'\S+|\s+')
_REWRITE_FENCE_LABELS = {'markdown', 'md', 'text', 'txt', 'rewrite', 'document', 'prose'}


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
            track_nested = info in _REWRITE_FENCE_LABELS
            nested_stack: List[Tuple[re.Pattern, str]] = []
            start = i
            i += 1
            body_lines: List[str] = []
            closed = False
            while i < n:
                line = lines[i]
                if nested_stack:
                    if nested_stack[-1][0].match(line):
                        nested_stack.pop()
                        body_lines.append(line)
                        i += 1
                        continue
                else:
                    if close_re.match(line):
                        closed = True
                        break
                if track_nested and (not nested_stack or nested_stack[-1][1] in _REWRITE_FENCE_LABELS):
                    inner_m = _FENCE_OPEN_RE.match(line)
                    if inner_m:
                        in_fence = inner_m.group(1)
                        in_char = in_fence[0]
                        in_len = len(in_fence)
                        in_info = (inner_m.group(2) or '').strip().lower()
                        if in_info and not (in_char == '`' and '`' in in_info):
                            in_close_re = re.compile(
                                rf'^[ \t]*{re.escape(in_char)}{{{in_len},}}[ \t]*$'
                            )
                            nested_stack.append((in_close_re, in_info))
                body_lines.append(line)
                i += 1
            if closed:
                blocks.append((start, i, info, '\n'.join(body_lines)))
        i += 1
    return blocks


_VALID_COMMENT_ACTIONS = {'reply', 'resolve', 'reopen', 'edit', 'add'}


def _strip_comment_action_blocks(text: str) -> str:
    """Remove fenced ``comment-actions`` (or JSON comment-action) blocks from text."""
    lines = text.split('\n')
    blocks = _find_fenced_blocks(lines)
    if not blocks:
        return text
    remove_ranges: List[Tuple[int, int]] = []
    for start, end, info, body in blocks:
        if info in ('comment-actions', 'comment_actions', 'comments-actions'):
            remove_ranges.append((start, end))
        elif info == 'json' and _parse_comment_actions_json(body):
            remove_ranges.append((start, end))
    if not remove_ranges:
        return text
    kept: List[str] = []
    for idx, ln in enumerate(lines):
        if any(s <= idx <= e for s, e in remove_ranges):
            continue
        kept.append(ln)
    return '\n'.join(kept).strip()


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
    text = _strip_comment_action_blocks(text)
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
        if info in _REWRITE_FENCE_LABELS and len(non_empty_outside) <= 3 and len(body.strip()) >= len(text) * 0.4:
            return body.strip()

    return text


def format_comments_for_ai(comments: List[dict]) -> str:
    """Format document comment threads and reply chains into an AI-readable summary."""
    threads = [c for c in (comments or []) if isinstance(c, dict) and str(c.get('id') or '').strip()]
    if not threads:
        return ''

    lines: List[str] = [
        '[Document Comments & Reply Threads]',
        (
            'Note: Inline markers `<!-- c:ID -->...<!-- /c:ID -->` in the document indicate anchored text. '
            'If asked to reply to, resolve, reopen, edit, or add comments, include a fenced ```comment-actions '
            'JSON array with items such as '
            '{"action": "reply", "comment_id": "c1", "text": "..."}, '
            '{"action": "resolve", "comment_id": "c1", "resolved": true}, '
            '{"action": "edit", "comment_id": "c1", "text": "..."}, or '
            '{"action": "add", "quote": "exact text", "text": "..."}.'
        ),
    ]
    for c in threads:
        cid = str(c.get('id') or '').strip()
        status = 'Resolved' if c.get('resolved') else 'Open'
        author = str(c.get('author') or 'Reviewer').strip() or 'Reviewer'
        date_str = str(c.get('date') or '').strip()
        quote = str(c.get('quote') or '').strip()
        body = str(c.get('text') or '').strip()

        header = f'- Comment {cid} [{status}] by {author}'
        if date_str:
            header += f' ({date_str})'
        if quote:
            header += f' on "{quote}"'
        header += ':'
        lines.append(header)
        lines.append(f'  "{body}"')

        for r in (c.get('replies') or []):
            if not isinstance(r, dict):
                continue
            rid = str(r.get('id') or '').strip() or 'r?'
            r_author = str(r.get('author') or 'Reviewer').strip() or 'Reviewer'
            r_date = str(r.get('date') or '').strip()
            r_text = str(r.get('text') or '').strip()
            r_hdr = f'  - Reply {rid} by {r_author}'
            if r_date:
                r_hdr += f' ({r_date})'
            lines.append(f'{r_hdr}: "{r_text}"')

    lines.append('[End Document Comments]')
    return '\n'.join(lines)


def _normalize_comment_action(raw: Any) -> Optional[Dict[str, Any]]:
    """Normalize a raw JSON object into a canonical comment action dictionary."""
    if not isinstance(raw, dict):
        return None
    act = str(raw.get('action') or '').strip().lower()
    if act not in _VALID_COMMENT_ACTIONS:
        return None
    cid = str(raw.get('comment_id') or raw.get('id') or '').strip()
    text = str(raw.get('text') or raw.get('reply') or '').strip()
    quote = str(raw.get('quote') or '').strip()

    if act == 'reply':
        if not cid or not text:
            return None
        return {'action': 'reply', 'comment_id': cid, 'text': text}
    if act == 'resolve':
        if not cid:
            return None
        resolved = raw.get('resolved', True)
        if isinstance(resolved, str):
            resolved = resolved.strip().lower() in ('true', '1', 'yes')
        else:
            resolved = bool(resolved)
        return {'action': 'resolve', 'comment_id': cid, 'resolved': resolved}
    if act == 'reopen':
        if not cid:
            return None
        return {'action': 'resolve', 'comment_id': cid, 'resolved': False}
    if act == 'edit':
        if not cid or not text:
            return None
        return {'action': 'edit', 'comment_id': cid, 'text': text}
    if act == 'add':
        if not text:
            return None
        return {'action': 'add', 'quote': quote, 'text': text}
    return None


def _parse_comment_actions_json(raw_json: str) -> List[Dict[str, Any]]:
    """Parse JSON text (list or dict with 'actions') into validated comment action dicts."""
    s = (raw_json or '').strip()
    if not s:
        return []
    try:
        parsed = json.loads(s)
    except Exception:
        return []
    if isinstance(parsed, dict):
        if isinstance(parsed.get('actions'), list):
            items = parsed['actions']
        else:
            items = [parsed]
    elif isinstance(parsed, list):
        items = parsed
    else:
        return []

    out: List[Dict[str, Any]] = []
    for item in items:
        norm = _normalize_comment_action(item)
        if norm is not None:
            out.append(norm)
    return out


def extract_ai_comment_actions(ai_response: str) -> List[Dict[str, Any]]:
    """Extract structured comment action objects from fenced blocks in an AI response."""
    if not ai_response:
        return []
    text = ai_response.replace('\r\n', '\n').replace('\r', '\n')
    lines = text.split('\n')
    actions: List[Dict[str, Any]] = []
    for _start, _end, info, body in _find_fenced_blocks(lines):
        if info in ('comment-actions', 'comment_actions', 'comments-actions', 'json'):
            actions.extend(_parse_comment_actions_json(body))
    return actions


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
