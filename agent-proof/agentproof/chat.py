"""Turning a conversation into the token window that a reply answers.

A conversation is a list of messages; each message has a speaker (agent ID) and its exact token
IDs, which end with the end-of-turn token <|eot_id|>. Text is never re-tokenized: the next context
uses the token IDs that were sent and signed.

The rendering is from the replier's perspective (Llama 3 chat format, no system message, to save
window space):

    <|begin_of_text|>
    for each message m:  <|start_header_id|> ROLE <|end_header_id|> "\\n\\n"  m.tokens   (m.tokens end with <|eot_id|>)
    <|start_header_id|> assistant <|end_header_id|> "\\n\\n"

ROLE is "assistant" for the replier's own earlier messages and "user" for everyone else's. The
reply's tokens follow directly; they end with <|eot_id|>.
"""

BOS = 128000
START_HEADER = 128006
END_HEADER = 128007
EOT = 128009
NEWLINES = 271  # "\n\n"
ROLE_TOKENS = {"user": [882], "assistant": [78191]}
FORMAT_ID = "llama3-chat-nosystem-v1"


def header(role):
    return [START_HEADER, *ROLE_TOKENS[role], END_HEADER, NEWLINES]


def render_context(messages, replier):
    """messages: list of dicts with 'speaker' and 'tokens'. Returns the context token ids."""
    out = [BOS]
    for m in messages:
        toks = list(m["tokens"])
        if not toks or toks[-1] != EOT:
            raise ValueError("every message in a context must end with <|eot_id|>")
        out += header("assistant" if m["speaker"] == replier else "user") + toks
    return out + header("assistant")


class Tokenizer:
    def __init__(self, path):
        from tokenizers import Tokenizer as _T
        self._t = _T.from_file(str(path))

    def encode_message(self, text):
        """Token IDs of a message text plus the end-of-turn token."""
        return self._t.encode(text, add_special_tokens=False).ids + [EOT]

    def decode(self, ids, skip_special=True):
        return self._t.decode(list(ids), skip_special_tokens=skip_special)
