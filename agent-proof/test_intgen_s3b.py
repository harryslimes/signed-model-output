import sys, time, numpy as np, torch
sys.path.insert(0, '/home/jc2301/Projects/signed-model-output/agent-proof')
from agentproof.intgen import Generator
g = Generator('/home/jc2301/fp3b-runs/s3b/config', '/home/jc2301/fp3b-runs/gguf_L28')
print('cuda mem alloc GB', torch.cuda.memory_allocated()/1e9, 'reserved', torch.cuda.memory_reserved()/1e9)
req = np.fromfile('/home/jc2301/fp3b-runs/s3b/in/example.req', dtype='<u4')
toks = [int(t) for t in req[:64]]
t0=time.time(); ch = g.teacher_forced(toks); print('prefill 64', time.time()-t0)
print('pred at 63:', ch[63], 'proof y = 60704', ch[63]==60704)
ctx = toks[:64]
# greedy from the chat prompt cut to leave room: context = tokens up to the assistant header
reply, ended, secs, _ = g.greedy(toks[:-1] if False else toks[:40], {128001,128008,128009})
print('greedy from 40 tokens', len(reply), 'tokens', secs, 's', len(reply)/secs, 'tok/s', reply)
