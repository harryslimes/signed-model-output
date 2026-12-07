"""Greedy generation with the committed integer model (FlashProve, Llama 3.2 3B port).

The forward pass is the 3B worktree's Python integer reference, imported unchanged
(wt-llama32-3b/integrations/vllm/integer_model). Only the weight source differs: the reference's
BlockWeights keeps all 32 routed experts of every odd layer as blocks in host memory (about 33 GB
for this F16 file), because the dense model is packed into a mixture-of-experts layout in which
experts 1..31 are copies of expert 0. CompactBlockWeights decodes expert 0 once into int16 on the
device and serves it for every expert index. That this is the same function is checked, not
assumed: with verify_sums=True every tensor's SHA-256 is compared with wsums.txt (the checksums the
commitment was made from); for a routed tensor the digest is fed with expert 0's integers 32 times,
so it matches only if every expert's committed integers equal expert 0's.

Everything else (decoding of blocks, conversion rule, limit checks, the forward pass, range
conditions, the tie rule of the argmax) is the reference's own code.
"""

import hashlib
import os
import sys
import time
from pathlib import Path

import torch

_REF = Path("/home/jc2301/Projects/signed-model-output/wt-llama32-3b/integrations/vllm/integer_model")


def _import_reference(ref_dir=None):
    d = str(ref_dir or _REF)
    if d not in sys.path:
        sys.path.insert(0, d)
    sys.dont_write_bytecode = True  # never write __pycache__ into the worktree
    from integer_model import block_weights, model, parameters  # noqa: F401
    return block_weights, model, parameters


block_weights, model_mod, parameters_mod = _import_reference()
BlockWeights = block_weights.BlockWeights
GgufBlocks = block_weights.GgufBlocks
tensor_name = block_weights.tensor_name
tensor_shape = block_weights.tensor_shape
_ROUTED = block_weights._ROUTED
_Stored = block_weights._Stored
_check_multipliers = block_weights._check_multipliers
_check_exponent = block_weights._check_exponent
WeightsRejected = block_weights.WeightsRejected
Parameters = parameters_mod.Parameters
IntegerModel = model_mod.IntegerModel
RangeConditionFailed = model_mod.RangeConditionFailed


class CompactBlockWeights(BlockWeights):
    """BlockWeights with each routed tensor held once (expert 0), decoded to int16 on the device."""

    def _load(self, source, name, layer, hash_integers):
        if name not in _ROUTED:
            return super()._load(source, name, layer, hash_integers)
        file_name = tensor_name(self._p, name, layer)
        experts, outputs, inputs = tensor_shape(self._p, name, layer)
        multipliers = source.multipliers(name, layer)
        if multipliers is not None:
            multipliers = _check_multipliers(multipliers.to(self.device), file_name)
        storage_type = source.storage_type(name, layer)
        exponent = _check_exponent(source.exponent(name, layer), file_name)
        stored = self._stored[(name, layer)] = _Stored(
            storage_type, exponent, multipliers, experts, outputs, inputs
        )
        blocks = source.blocks(name, layer, range(0, outputs)).to(self.device)
        try:
            kept = self._integers(stored, blocks, torch.int16)
        except WeightsRejected as fault:
            raise WeightsRejected(f"{file_name}: {fault}") from None
        self._on_device[(name, layer)] = kept
        if hash_integers:
            digest = hashlib.sha256()
            host = kept.cpu().numpy()
            for _ in range(experts):  # matches wsums.txt only if every expert equals expert 0
                digest.update(host)
            self.digests[file_name] = (experts * outputs * inputs, digest.hexdigest())

    def matrix(self, name, layer=None, expert=None):
        if name in _ROUTED:
            return self._on_device[(name, layer)]
        return self._on_device[(name, layer)]


def _drop_page_cache(path):
    """Tell the kernel this process no longer needs the file's pages (GB10: page cache counts as GPU
    memory in use for cp_prove's start-up test). Changes nothing on disk."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


class Generator:
    """Loads the committed integer model and generates greedy replies."""

    def __init__(self, config_dir, gguf_dir, device="cuda", verify_sums=True, log=print):
        t0 = time.monotonic()
        self.params = Parameters.read(Path(config_dir) / "policy.txt")
        shard = Path(gguf_dir) / "model.gguf"
        source = GgufBlocks(self.params, gguf_dir, [shard])
        try:
            self.weights = CompactBlockWeights(
                self.params, device, blocks=source, verify_sums=verify_sums,
                check_free_memory=False,
            )
        finally:
            source.close()
            _drop_page_cache(shard)
        self.model = IntegerModel(self.params, self.weights, device)
        self.T = self.params.T
        self.load_seconds = time.monotonic() - t0
        self.sums_verified = verify_sums
        log(f"intgen: loaded L={self.params.L} T={self.T} V={self.params.V} on {device} "
            f"in {self.load_seconds:.0f} s; wsums.txt comparison: {'MATCH' if verify_sums else 'skipped'}")

    def greedy(self, context, end_tokens, max_tokens=None):
        """Greedy reply to `context` (list of token ids) until an end token (included) or the window
        is full. Returns (reply_ids, stopped_by_end, seconds, greedy_after_each_context_token)."""
        T = self.T
        if not 1 <= len(context) < T:
            raise ValueError(f"context of {len(context)} tokens does not leave room in a window of {T}")
        limit = T - len(context) if max_tokens is None else min(max_tokens, T - len(context))
        seq = self.model.new_sequence()
        t0 = time.monotonic()
        try:
            choices = self.model.extend(seq, list(context))
            nxt = int(choices[-1])
            reply = []
            while True:
                reply.append(nxt)
                if nxt in end_tokens or len(reply) >= limit:
                    break
                nxt = int(self.model.extend(seq, [nxt])[0])
        finally:
            self.model.free(seq)
        if self.weights.device.type == "cuda":
            torch.cuda.synchronize()
        return reply, reply[-1] in end_tokens, time.monotonic() - t0, [int(c) for c in choices]

    def teacher_forced(self, tokens):
        """Greedy choice after each token of `tokens` (one prefill). Entry i predicts token i+1."""
        seq = self.model.new_sequence()
        try:
            return [int(c) for c in self.model.extend(seq, list(tokens))]
        finally:
            self.model.free(seq)
