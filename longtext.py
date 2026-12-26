"""Cuts a long text into parts that Caramel-2 can say one after another: long lines go wrong more often.

Standard library only.
"""

import re

PART = 300                              # characters a part of a long text gets at most
SHORT = 40                              # a part shorter than this is joined to its neighbour where it fits
# Seconds of quiet after a part. Its own beginning and end add about 0.4 to that.
GAP = {"paragraph": 0.4, "sentence": 0.1, "comma": 0.0, "space": 0.0}
LONGEST = 5.0                           # and what a row of pause tags can add up to

TAG = r"<p:(?:200|500|900)>"
AFTER = r"[\"'”’)\]*_]*"                # what may close a sentence after its full stop
SPACE = rf"(?:\s|{TAG})+"               # between two words; pause tags belong to it
# Words whose full stop doesn't end the sentence, or not surely: better one cut too few than one in "Dr. | Smith".
SHORTENED = re.compile(r"(?:^|[\s(\"'“‘\[])(?:mrs?|ms|mx|dr|prof|sr|jr|st|mt|rev|hon|gen|col|capt|cmdr|lt|sgt|gov|sen|rep"
                       r"|pres|vs|etc|e\.g|i\.e|cf|al|approx|est|dept|no|nos|vol|pp?|ch|fig|figs|eq|sec|inc|ltd|co|corp"
                       r"|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec|[a-z]|(?:[a-z]\.)+[a-z])\.$", re.I)
SENTENCE = re.compile(rf"[.!?…]+{AFTER}(?={SPACE})")
COMMA = re.compile(rf"(?:[,;:]{AFTER}|\s[-–—]|—)(?={SPACE})")
LINE = re.compile(r"(?=\s*\n)")
WORD = re.compile(rf"(?={SPACE})|(?<=>)")


def _sentence_ends(text):
    for m in SENTENCE.finditer(text):
        before = text[:m.start() + 1]
        follows = re.sub(rf"^{SPACE}[\"'“‘(\[*_]*", "", text[m.end():m.end() + 80])
        if follows[:1].islower():                                   # "Stop!" he said
            continue
        if m.group()[0] == "." and SHORTENED.search(before[-20:]):
            continue
        if re.search(r"(?:^|\n)\s*\d+\.$", before[-12:]):           # the number of a list
            continue
        yield m.end()


def _cut(text, most):
    """Where to end the first part of `text`, which is longer than `most`, and what kind of place that is."""
    head = text[:most + 40]                                         # a little more, to see what follows
    for kind, places in (("sentence", _sentence_ends(head)), ("comma", (m.end() for m in COMMA.finditer(head))),
                         ("comma", (m.end() for m in LINE.finditer(head))),
                         ("space", (m.end() for m in WORD.finditer(head)))):
        # not a tiny part, if there is any other place; a comma or space only well into the text
        least = SHORT if kind == "sentence" else most // 3
        good = [p for p in places if least <= p <= most]
        if good:
            return good[-1], kind
    return most, "space"                                            # one endless word


def _tags(quiet):
    return sum(int(n) for n in re.findall(r"<p:(\d+)>", quiet)) / 1000


def split(text, whole=400):
    """[(part, seconds of quiet after it)]. A text of up to `whole` characters stays as it is, in one part."""
    text = text.strip()
    if len(text) <= whole:
        return [(text, 0.0)] if text else []
    paragraphs = [p.strip() for p in re.split(r"\n[^\S\n]*\n\s*", text) if p.strip()]
    joined = []                                                     # a heading or a very short line goes with the next
    for p in paragraphs:
        if joined and len(joined[-1]) < SHORT and len(joined[-1]) + len(p) < PART:
            joined[-1] += ("" if re.search(rf"[.!?…:,;]{AFTER}$", joined[-1]) else ".") + " " + p
        else:
            joined.append(p)
    parts = []
    for p in joined:
        while p:
            if len(p) <= PART:
                end, kind = len(p), "paragraph"
            else:
                end, kind = _cut(p, PART)
                if len(p) - end < SHORT and len(p) <= whole:        # don't leave a crumb for the end
                    end, kind = len(p), "paragraph"
            part, p = p[:end], p[end:]
            # A pause at a cut is made of quiet: at the edge of a line the model has nothing to pause between.
            quiet = re.match(rf"(?:{SPACE})?", p).group()
            p = p[len(quiet):]
            inside = re.search(rf"(?:{SPACE})?$", part).group()
            part = part[:len(part) - len(inside)]
            gap = max(GAP[kind], _tags(inside + quiet))
            if re.sub(TAG, "", part).strip():
                parts.append((part, gap))
            elif parts:                                             # nothing but pauses
                parts[-1] = parts[-1][0], parts[-1][1] + gap
    if not parts:
        raise ValueError("there is nothing in it but pauses")
    parts[-1] = parts[-1][0], _tags(re.search(rf"(?:{SPACE})?$", text).group())
    return [(part, min(gap, LONGEST)) for part, gap in parts]
