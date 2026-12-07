# Proof-carrying messages between AI agents

When one AI agent receives a message from another, how does it know which model actually wrote it, and from what conversation? This project explores one answer.

In this protocol, every message carries two things:

1. A **signature** (Ed25519). It shows which agent sent the message.
2. A **zero-knowledge proof of inference**. It shows the reply is exactly what a specific, publicly committed model produces, greedily, from that conversation.

The receiver checks both. A message that was edited, cut short, written by a different model, generated from a different context, replayed, or signed by the wrong key is rejected.

The proofs come from Anthropic's [FlashProve](https://github.com/anthropics/FlashProve), a GPU prover for LLM inference. My work is around it:

- porting FlashProve to new hardware;
- getting a new model through FlashProve's *unmodified* verifier;
- designing the messaging protocol and building a working two-agent demo;
- measuring what it costs, and making it faster.

I built this as a learning project for my BlueDot AI Safety application, working with Claude Code as a coding assistant.

## Why this matters for AI safety

As agents increasingly talk to other agents, "who am I talking to?" becomes a safety question. Without some check, any of these can impersonate an evaluated, trusted model:

- a model swapped in for a cheaper or less safe one;
- a fine-tuned or jailbroken copy;
- a hidden system prompt;
- a human pretending to be a model.

A proof of inference ties each message to *a specific committed model* run on *a specific visible context*. That makes it auditable which model said what.

## What it does and doesn't guarantee

If the receiver accepts a message:

- Every reply token is the greedy choice of the committed model, given the conversation the receiver can see.
- The reply is complete: nothing was cut and nothing was appended.
- The sender signed the message, for this receiver, in this conversation, at this position, and it isn't a replay.

What it does *not* guarantee:

- **That the model is safe.** It proves *which* model ran, not that the model is good. Knowing which model ran is a precondition for any safety evaluation to mean something.
- **That the sender ran it.** The weights are public, so anyone can prove an output from this model. The sender's identity comes from the signature alone.
- **That this is the original Llama.** The proved model is a fixed-point integer version of Llama 3.2 3B Instruct. Its top token matches the float model's on about 95–97% of positions.
- **Anything outside the model call.** Tools, retrieval, and anything that happened before the conversation are not covered.
- **Proven-correct code.** FlashProve's soundness is proved in Lean for its Lean verifier. For the C++ verifier used here it is tested, not proved, and parts rest on a cited theorem.

The full threat model is in [`agent-proof/PROTOCOL.md`](agent-proof/PROTOCOL.md), section 7.

## What's here

| Part | Where | What it is |
|---|---|---|
| Messaging protocol and demo | [`agent-proof/`](agent-proof/) | Envelope format, receiver checks, commitment rollover, and a live two-agent demo with 11 attack cases |
| GB10 port | fork, branch [`gb10-port`](https://github.com/harryslimes/FlashProve/tree/gb10-port) | FlashProve builds and runs on an NVIDIA GB10 (ARM, sm_121), not only the x86 H100-class GPUs it was released for |
| Llama 3.2 3B port | fork, branch [`llama32-3b`](https://github.com/harryslimes/FlashProve/tree/llama32-3b), see `llama32/README.md` | A dense 3B model packed into FlashProve's mixture-of-experts layout, so the **unmodified upstream verifier** accepts its proofs. Also contains the exact int8 decoder and all measurements |
| TinyLlama 1.1B (experimental) | fork, branch [`tinyllama`](https://github.com/harryslimes/FlashProve/tree/tinyllama) | Works only with a modified verifier, so it's kept as an experiment only |
| Qwen3.5 feasibility | [`qwen-toy/`](qwen-toy/), [`docs/qwen-port-proposal.md`](docs/qwen-port-proposal.md) | A tiny trained Qwen3.5-architecture model, showing its Gated DeltaNet layers can be written in FlashProve's integer arithmetic (99.77% top-1 agreement), plus a costed porting proposal |

## Results

All runs use Llama 3.2 3B on one NVIDIA GB10, checked with FlashProve's unmodified verifier.

**The demo behaves as expected in all 13 cases.** The 2 honest cases are accepted: a normal turn, and a commitment rollover that was vouched for. Each of the 11 attacks is rejected:

- a tampered reply token;
- a tampered context;
- the wrong model commitment;
- a replay;
- a bit-flipped signature;
- a signature by an impostor key;
- a tampered token that wasn't re-signed;
- a truncated reply;
- a proof for a different context;
- a commitment rollover nobody vouched for;
- a rollover signed by an impostor.

See [`agent-proof/demo-out/`](agent-proof/demo-out/).

**Cost of proving.** At a 512-token context window, with a 64-token prompt and a 448-token reply:

| Step | Time |
|---|---|
| Generate the reply (exact int8 decoder, 0.068 s per token) | ~30 s |
| Prove | ~83 s (70 s of GPU compute) |
| Verify | ~9 s on CPU, 2.4 GB |
| Proof size | 12.7 MB |
| Commit to the model (once per model) | ~32 min |

How cost grows with the context window:

| Window | Prove (GPU compute) | Verify | Proof |
|---|---|---|---|
| 64 tokens | 86 s | 2.8 s | 12.1 MB |
| 128 tokens | 84 s | 3.6 s | 12.0 MB |
| 512 tokens | 70 s | 8.6 s | 12.7 MB |

Proving time barely changes with context length: it's dominated by fixed per-model work. With FlashProve's built-in `-memory experts-by-layer,rest-by-turns,late-on-keys` option, the prover needs 14.9 GiB of GPU memory. That should fit a 32 GB consumer RTX 5090, although the machine also needs about 42 GB of host RAM.

**Generation speed.** The first exact generator ran the integer model in float64 and took 0.44 s per token. Profiling showed the time went on converting weights and re-copying the same expert every token. A rewrite stores each weight as int8 pieces and runs on int8 tensor cores with CUDA graphs. It now takes 0.068 s per token, about 6.4× faster, and every logit is bit-for-bit identical to the reference.

## Limitations and what I'd do next

- **The demo uses the 64-token setup.** The 512-token and int8-decoder results come from the port's own scripts, not the demo.
- **It hasn't run on the RTX 5090 yet.** The memory analysis says it should fit.
- **About 85% of the committed weights are dummy expert copies.** The prover needs a minimum number of expert columns, so the dense model is padded with copies. Relaxing that rule in the prover would cut memory and time several-fold, but it's a substantial change.
- **The proof is a zero-knowledge proof, and that may be more than this setting needs.** With public weights, a receiver could cheaply re-execute the integer model itself, which would be an alternative or complementary check.

## Credits and licences

- [FlashProve](https://github.com/anthropics/FlashProve) by Anthropic (Apache-2.0); the fork keeps its licence and notices.
- Some GB10 shared-memory fixes were adapted from community patches.
- The TinyLlama verifier changes come from [marcellobardus/FlashProve-TinyLlama1.1B](https://github.com/marcellobardus/FlashProve-TinyLlama1.1B).
- Built with Llama: Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright © Meta Platforms, Inc. No model weights are included in these repositories.
