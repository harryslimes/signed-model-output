"""Request and token (answer) files, built with FlashProve's own integrations/spool.py.

Request file (docs/format/FORMAT.md 12.2): T little-endian u32 tokens, then r and e. The proof
checks positions r .. e-1, i.e. tokens r+1 .. min(e, T-1). For a context of P tokens and a reply of
R tokens (end token included) with P + R <= T: r = P-1, e = P+R-1, so the checked tokens are exactly
the reply's (positions P .. P+R-1 of the window). Filler after the reply is token 0, as in spool.py.
Since e < T, the token file (y) holds 0.
"""

import hashlib
import importlib.util
import re
import struct

_SPOOL = "/home/jc2301/Projects/signed-model-output/FlashProve/integrations/spool.py"
_spec = importlib.util.spec_from_file_location("flashprove_spool", _SPOOL)
spool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(spool)

FILL = 0


def window_T(policy_path):
    text = open(policy_path, encoding="ascii").read()
    lt = int(re.search(r"^lt (\d+)$", text, re.M).group(1))
    return 1 << lt


def build_request(context, reply, T, end_token=None):
    """Bytes of the request whose checked range is the whole reply. With end_token=None the reply's
    end is not required (used only to build a deliberately truncated negative example)."""
    if len(context) + len(reply) > T:
        raise ValueError(f"context {len(context)} + reply {len(reply)} > window {T}")
    return spool.whole_reply(list(context), list(reply), T, end_token, FILL)


def answer_bytes():
    """The token file for e < T: y = 0, four zero bytes."""
    return bytes(4)


def parse_request(data):
    tokens, r, e = spool.request_fields(data)
    return tokens, r, e


def checked_positions(r, e, T):
    """First and last checked token index (FORMAT 12.2)."""
    return r + 1, min(e, T - 1)


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def tokens_u32(tokens):
    return struct.pack("<%dI" % len(tokens), *tokens)
