# agentproof/1: proof-carrying messages between agents

Each reply an agent sends is the greedy output of a FlashProve-committed integer model (here the
Llama 3.2 3B Instruct port, kit `r28b`, 64-token window). The reply carries a FlashProve proof that
covers every reply token, the end-of-turn token included, at exact match, plus an Ed25519 signature
by the sender. The receiver checks both. If it accepts, it knows:

- **which model** produced the reply: the integer model under a commitment ID that the receiver
  pinned beforehand for that sender;
- **from which context**: the receiver rebuilt the request from its own copy of the conversation;
- **which agent sent it**: the signature verifies against the sender's pinned key.

## 1. What each party holds beforehand (the registry)

Each receiver's operator pins a registry (`registry.json`) **before any prompt is sent**, over a
channel that no sender controls. A sender's own message never supplies any of it. Per agent ID it
holds:

| field | meaning |
|---|---|
| `ed25519_pub` | the agent's Ed25519 public key (32 bytes, hex) |
| `commitments{ID}` | each commitment ID this agent may answer under, with: `config_sha256` (SHA-256 of `policy.txt`, `KL.bin`, `layout.txt`), `config_dir` (the receiver's own copy of those three files), `public_key_dir` (`key.bin` and `leaf/<k>.bin`; these may come from anyone, as `cp_verify` checks them on every call), `window_T`, `tokenizer_sha256`, `end_tokens` (from the model's published `generation_config.json`: 128001, 128008, 128009), `chat_format`, `proof_of_work_bits` (32: what `cp_verify` must print, decided beforehand) |
| `vouched_commitments{ID}` | commitment IDs that the party vouching for the model has given out for later use (rollover, section 6) |

The receiver also builds and holds its own `cp_verify` from unmodified FlashProve source
(`FlashProve/bin/cp_verify`).

The window and kit are configuration (`deploy/<name>.json` on the sender side, the registry entry
on the receiver side). Changing to the 128-token commitment means adding its deployment file and
pinning its ID and config hashes. No code changes.

## 2. Conversation and context

A conversation has a random 128-bit `conversation_id` and two participants. Message `seq` 0 is the
**open** (section 4.1). It carries an operator-written opener, which is signed but is not model output
and is not proved. Replies have `seq` 1, 2, 3, ... and alternate between the participants.

Every message is kept as its **exact token IDs**, ending in `<|eot_id|>` (128009). Text is never
re-tokenized.

**Rendering** (`chat_format = llama3-chat-nosystem-v1`). The context of a reply by agent X is

    <|begin_of_text|>
    for each earlier message m:  <|start_header_id|> ROLE <|end_header_id|> "\n\n"  m.tokens
    <|start_header_id|> assistant <|end_header_id|> "\n\n"

ROLE is `assistant` for X's own earlier messages and `user` for the other participant's. There is no
system message, which saves window space.

**Context hash**: `sha256(canonical({conversation_id, chat_format, replier, messages: [{speaker,
tokens}]}))`, taken over every earlier message, the open included.

## 3. Request file (what the proof covers)

For a context of P tokens and a reply of R tokens (end token included, P + R <= T), the request
file is built with FlashProve's `integrations/spool.py` (`whole_reply`):

    T little-endian u32 tokens: context, reply, then filler token 0 up to T;  then r = P-1, e = P+R-1

The proof checks positions r .. e-1, which means tokens P .. P+R-1: exactly the reply. Each token is
the committed integer model's greedy choice given every token before it. Because e < T, the token
("answer", y) file holds 0. A reply that would not fit the window is not sent.

## 4. Envelopes

Every envelope is `{"type", "body", "signature": {"alg": "Ed25519", "key_id", "sig"}}`. The
signature is over `DOMAIN[type] + "\n" + canonical(body)`, where
`canonical = json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=True)` and DOMAIN is
`agentproof/1 open`, `agentproof/1 reply` or `agentproof/1 rollover`. `key_id` is the first 16 hex
digits of SHA-256 of the public key; it is a hint only, because the receiver verifies with the key
it pinned for `body.sender`. Binary files are base64 inside the body, so the signature covers their
bytes.

### 4.1 open (`seq` 0)

`protocol, sender, receiver, conversation_id, seq=0, timestamp, chat_format, opener{text,
token_ids, note}`

### 4.2 reply

| body field | content |
|---|---|
| `protocol` | `agentproof/1` |
| `sender`, `receiver` | agent IDs |
| `conversation_id`, `seq`, `timestamp` (UTC, ISO 8601) | freshness |
| `prev_hash` | SHA-256 of the canonical previous envelope (body and signature) in this conversation: a hash chain |
| `context` | `sha256` (context hash, section 2), `chat_format`, `n_tokens` = P, `tokens_sha256` (SHA-256 of the rendered context as u32) |
| `reply` | `text` (the decoding of the IDs) and `token_ids` |
| `model` | `commitment_id`, `config_sha256{policy.txt, KL.bin, layout.txt}`, `window_T`, `tokenizer_sha256` |
| `proof` | `range` [r, e], `request_b64` + `request_sha256`, `answer_b64` (y file), `proof_b64` + `proof_sha256` |

A 64-token reply envelope is about 16 MB, almost all of it the 12 MB proof in base64.

### 4.3 rollover (section 6)

`protocol, sender, timestamp, old_commitment_id, new_commitment{commitment_id, config_sha256,
window_T}, reason`

## 5. The receiver's checks (all must pass)

The checks run in this order. All of them are evaluated and reported, and the first failure is
given as the reason.

1. **signature**: `type` is `reply`, and the Ed25519 signature verifies with the registry key of
   `body.sender`.
2. **freshness**: the conversation is known (its open was accepted); `receiver` is me; `sender` is
   the other participant; the envelope hash has not been accepted before; `seq` = last accepted + 1;
   `prev_hash` = hash of the last accepted message; the timestamp is no earlier than the previous
   message's and within 1 hour of my clock.
3. **commitment**: `model.commitment_id` is pinned for this sender. The `config_sha256`,
   `window_T` and `tokenizer_sha256` equal the pinned ones, and my pinned config files still hash
   to them.
4. **context**: I render the context from **my own copy** of the conversation. Its hash, its token
   hash and its length must equal the envelope's.
5. **request**: I build the request file myself from my context and the reply's token IDs
   (section 3). It must equal the sender's request file byte for byte. (I never pass the sender's
   file to the verifier.)
6. **end-token**: the reply's last token is one of the pinned end tokens, and no earlier reply
   token is.
7. **text**: `reply.text` is the decoding of `reply.token_ids`, so the text a person reads is the
   text that was proved.
8. **cp_verify**: the unmodified `cp_verify` runs on my config copy, the pinned public key
   directory, **my** request file, **my** y file (0), the sender's proof, and `-id` with the pinned
   ID, under `ulimit -v 8 GiB` and `timeout 600`. It is accepted only if: exit code 0 and last line
   exactly `YES`; the single distinct `covered:` line has my `r`, `e`, `T`, `policy=exact-match`,
   `sh=8`, `C/theta/cap = 256/256/0`, `tokens=<P>..<P+R-1>` (every reply token) and `y=no`; a
   `commitment:` line with `; the table has a record:`; `proof of work: up to 32 bits counted in
   ...` (pinned); and `result-v1` repeats `status=0 claim=exact-match`, my ID, r, e, T and
   `record=1`. Every comparison is with values I computed; I never search the output for a word.

These are rules 1 to 8 of FlashProve `guide/verify-a-proof.md` ("When to accept"). Rule 1 is my own
verifier, rule 2 my own request and token files, rule 3 a pinned ID and config, rules 4 to 7 the
output lines, and rule 8 the end token. On top of them come the signature and freshness, which a
proof cannot give.

The sender also runs `cp_verify` on its own proof before sending: `cp_prove` does not check its own
proofs.

## 6. Commitment rollover

A leaf of the 64-token commitment serves at most 1,169 proving batches (one proof is one batch
here, M = 1). When they run out, the sender needs a new commitment, and therefore a new ID. **No
proof links two commitment IDs**: a renewal looks exactly like a switch to another model. So:

- The sender signs a `rollover` naming the old ID, the new ID, its config hashes and its window.
- The receiver accepts it only if the signature verifies with the pinned key, the old ID is pinned
  for that sender, **and** the new ID with the same config hashes and window is already in the
  receiver's `vouched_commitments`, put there by its operator from the party that vouches for the
  model, over a channel the sender does not control. A signed rollover alone only shows that the
  agent says it switched. It is not grounds to trust the new ID.
- After acceptance the new ID moves into `commitments` for that sender. The receiver may compare
  config files (equal bytes mean only the randomness changed) and re-send kept prompts under the new
  ID (guide/verify-a-proof.md, "When the commitment ID changes").

## 7. What the scheme guarantees, and what it does not

**Guaranteed, if the receiver accepts.** These rest on FlashProve's soundness, which is proved in
Lean for the Lean verifier at exact match and *tested, not proved*, for the C++ `cp_verify` used
here, and on Ed25519 and SHA-256:

- Every reply token, including the end-of-turn token, is the greedy (argmax, lowest ID on ties)
  choice of the **committed integer model**, given the receiver's own rendering of the conversation
  so far and the reply tokens before it. Because the reply ends at its first end token, it is the
  model's complete greedy reply to that context. Nothing was cut and nothing was appended.
- That integer model is the one under the commitment ID the receiver pinned for this sender. Here,
  that is a specific fixed-point form of Llama 3.2 3B Instruct, with its config files pinned by
  hash.
- The message was signed by the holder of the sender's registered private key. It is for this
  receiver, in this conversation, at this position (seq and hash chain), and it was not accepted
  before (no replay).

**Not guaranteed:**

- **Public weights mean that anyone can make a valid proof.** The weights are public, so anyone can
  run the integer model and `cp_prove` under the same commitment, or make a commitment of their own.
  A valid proof shows *what was computed*, not *who computed it*. The agent's identity comes only
  from the signature. If the private key leaks, anyone can speak as that agent, with valid proofs.
- **The proof covers only the checked tokens, given the context.** It says nothing about how the
  context came about. The opener is operator text and is not proved. Earlier messages are proved
  only by their own envelopes. The proof does not cover anything the agent did outside the model:
  tools, retrieval, hidden prompting before the conversation, or choosing the opener. The "agent" is
  exactly "the committed model, greedy, on this transcript". There is no system prompt or hidden
  state: the receiver can recompute the whole context.
- **It is the integer model, not the floating-point model.** How closely the integer model tracks
  float Llama 3.2 3B was measured (about 95% top-1 agreement on held-out windows), not proved.
  Rotary scaling (`llama3` rope) is not represented. The provider chose the scales, and a scale
  file within the admitted range can switch off model blocks, so the receiver trusts the vouching
  party for *which* model the ID stands for.
- **The proof names no client, time or sender.** The signature, seq, timestamp and hash chain bind
  those. The timestamp is the sender's claim; the receiver checks it only against a skew window.
- **Soundness figures** are FlashProve's own accounting: 128 "bits" with 32 bits of proof of work
  counted, 96.23 without. That is not a security level. It rests on a cited theorem on codes and on
  arguments in a non-public technical report. Nothing is proved about the CUDA prover or the C++
  verifier.
- **No confidentiality.** Messages are signed, not encrypted. The proof is not checked for
  weight hiding, which does not matter for public weights.
- **Liveness.** A reply that would not fit the window cannot be sent with an end token. A
  truncated reply is rejected by design.
