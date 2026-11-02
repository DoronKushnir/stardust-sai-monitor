"""Remove the manuscript's review markers from generated LaTeX.

The producers were written while the manuscript was under review and tag
inserted text with ``\\ClaudeText{...}`` (kept) and notes with ``\\Claude{...}``,
``\\ClaudeTextOut{...}`` and ``\\Doron{...}`` (dropped).  The submitted manuscript
carries no markers, so every generated table passes through ``strip_markers``
before it is written.
"""
import re

_PAT = re.compile(r"\\(ClaudeTextOut|ClaudeText|Claude|DoronTextOut|DoronText|Doron)\{")
_KEEP = {"ClaudeText", "DoronText"}


def strip_markers(s: str) -> str:
    out, i = [], 0
    while True:
        m = _PAT.search(s, i)
        if not m:
            out.append(s[i:])
            break
        out.append(s[i:m.start()])
        j, depth = m.end(), 1
        while depth and j < len(s):
            c = s[j]
            if c == "\\":
                j += 2
                continue
            depth += {"{": 1, "}": -1}.get(c, 0)
            j += 1
        if m.group(1) in _KEEP:
            out.append(strip_markers(s[m.end():j - 1]))
        i = j
    return "".join(out)
