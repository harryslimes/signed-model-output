"""Signed envelopes (PROTOCOL.md). Canonical JSON + Ed25519.

canonical(obj) = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
signed bytes   = DOMAIN[type] + b"\\n" + canonical(body)
"""

import base64
import hashlib
import json
import os
import time

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.exceptions import InvalidSignature

PROTOCOL = "agentproof/1"
DOMAIN = {
    "open": b"agentproof/1 open",
    "reply": b"agentproof/1 reply",
    "rollover": b"agentproof/1 rollover",
}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def sha256_hex(b):
    return hashlib.sha256(b).hexdigest()


def b64(b):
    return base64.b64encode(b).decode("ascii")


def unb64(s):
    return base64.b64decode(s.encode("ascii"), validate=True)


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---- keys ----

def new_key(path):
    k = Ed25519PrivateKey.generate()
    raw = k.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                          serialization.NoEncryption())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(raw)
    return k


def load_key(path):
    return Ed25519PrivateKey.from_private_bytes(open(path, "rb").read())


def public_hex(k):
    return k.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()


def key_id(pub_hex):
    return sha256_hex(bytes.fromhex(pub_hex))[:16]


# ---- sign / verify ----

def sign(kind, body, private_key):
    msg = DOMAIN[kind] + b"\n" + canonical(body)
    pub = public_hex(private_key)
    return {"type": kind, "body": body,
            "signature": {"alg": "Ed25519", "key_id": key_id(pub), "sig": b64(private_key.sign(msg))}}


def verify_signature(env, pub_hex):
    """True iff env['signature'] is a valid Ed25519 signature by pub_hex over env's type and body."""
    try:
        kind = env["type"]
        msg = DOMAIN[kind] + b"\n" + canonical(env["body"])
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex)).verify(unb64(env["signature"]["sig"]), msg)
        return True
    except (InvalidSignature, KeyError, ValueError, TypeError):
        return False


def envelope_hash(env):
    """Hash of a whole signed envelope (body and signature); used for the hash chain and replay set."""
    return sha256_hex(canonical(env))


# ---- conversation context ----

def context_hash(conversation_id, chat_format, replier, messages):
    """Hash of the full context a reply answers: the conversation, the replier (whose perspective the
    window is rendered from) and every earlier message's speaker and exact token IDs."""
    return sha256_hex(canonical({
        "conversation_id": conversation_id,
        "chat_format": chat_format,
        "replier": replier,
        "messages": [{"speaker": m["speaker"], "tokens": list(m["tokens"])} for m in messages],
    }))
