import sys, time, torch
sys.path.insert(0, '.')
from agentproof.intgen import Generator
from agentproof.chat import Tokenizer, render_context, EOT
END = {128001, 128008, 128009}
tok = Tokenizer('/home/jc2301/fp3b-runs/hf/Llama-3.2-3B-Instruct/tokenizer.json')
g = Generator('/home/jc2301/fp3b-runs/s3b/config', '/home/jc2301/fp3b-runs/gguf_L28')
openers = sys.argv[1:] or [
  "Hi! In one short sentence, what is your name?",
  "Name one planet. Answer in two words.",
  "Agent B, confirm you got this. Reply in five words.",
  "What is 2+2? Answer briefly.",
  "Say hello in five words or fewer.",
]
tot_tok = tot_s = 0
for op in openers:
    msgs = [{"speaker": "A", "tokens": tok.encode_message(op)}]
    print("=== opener:", op)
    for turn, who in enumerate(["B", "A", "B", "A"], 1):
        ctx = render_context(msgs, who)
        if len(ctx) >= g.T - 1: print("  window full"); break
        reply, ended, secs, _ = g.greedy(ctx, END)
        tot_tok += len(reply); tot_s += secs
        print(f"  turn {turn} {who}: ctx={len(ctx)} reply={len(reply)} ended={ended} total={len(ctx)+len(reply)} {secs:.2f}s :: {tok.decode(reply)!r}")
        if not ended: break
        msgs.append({"speaker": who, "tokens": reply})
print(f"decode+prefill throughput: {tot_tok/tot_s:.2f} tok/s over {tot_tok} tokens")
torch.cuda.empty_cache()
