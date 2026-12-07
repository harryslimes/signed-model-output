"""Run the planet conversation greedily on the CPU (same reference forward pass, CPU float64 BLAS
instead of cuBLAS) and save every turn's context and reply token IDs, for comparison with the GPU."""
import sys, json, time, torch
sys.path.insert(0, '.')
torch.set_num_threads(8)
from agentproof.intgen import Generator
from agentproof.chat import Tokenizer, render_context
END = {128001, 128008, 128009}
tok = Tokenizer('/home/jc2301/fp3b-runs/hf/Llama-3.2-3B-Instruct/tokenizer.json')
g = Generator('/home/jc2301/fp3b-runs/s3b/config', '/home/jc2301/fp3b-runs/gguf_L28', device='cpu', verify_sums=False)
op = sys.argv[1]
msgs = [{"speaker": "A", "tokens": tok.encode_message(op)}]
turns = []
for turn, who in enumerate(["B", "A", "B", "A"], 1):
    ctx = render_context(msgs, who)
    reply, ended, secs, _ = g.greedy(ctx, END)
    turns.append({"who": who, "context": ctx, "reply": reply, "ended": ended, "seconds": secs})
    print(turn, who, len(ctx), len(reply), ended, f"{len(reply)/secs:.2f} tok/s", repr(tok.decode(reply)), flush=True)
    if not ended: break
    msgs.append({"speaker": who, "tokens": reply})
json.dump(turns, open(sys.argv[2], 'w'))
