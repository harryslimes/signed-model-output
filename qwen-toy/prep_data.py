"""Train a 4,096-entry byte-level BPE tokenizer on TinyStories and tokenize the data.

Writes
  tokenizer/tokenizer.json       the tokenizer (special token <|endoftext|> = id 0)
  data/train.bin                 uint16 token ids of the training stories, each story followed by id 0
  data/calib.npy                 (64, 64) int32 calibration windows (validation stories, first half)
  data/heldout.npy               (256, 64) int32 held-out windows (validation stories, second half)

Every window starts with id 0 (<|endoftext|>, which also serves as the start token) followed by the
first 63 tokens of one story, so position 0 always holds the same token and a window never straddles
two stories. Stories shorter than 63 tokens are skipped for windows.
"""

import os
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

HERE = os.path.dirname(os.path.abspath(__file__))
VOCAB = 4096
WINDOW = 64
N_TRAIN_STORIES = 1_000_000


def main():
    os.makedirs(f"{HERE}/tokenizer", exist_ok=True)
    os.makedirs(f"{HERE}/data", exist_ok=True)
    ds = load_dataset("roneneldan/TinyStories")
    train = ds["train"].select(range(N_TRAIN_STORIES))
    val = ds["validation"]

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator((t for t in train.select(range(200_000))["text"]), trainer=trainer)
    assert tok.token_to_id("<|endoftext|>") == 0 and tok.get_vocab_size() == VOCAB
    tok.save(f"{HERE}/tokenizer/tokenizer.json")

    def encode(texts):
        return [e.ids for e in tok.encode_batch([t.strip() for t in texts])]

    ids = []
    B = 50_000
    for s in range(0, len(train), B):
        for e in encode(train[s : s + B]["text"]):
            ids.extend(e)
            ids.append(0)
    arr = np.array(ids, dtype=np.uint16)
    arr.tofile(f"{HERE}/data/train.bin")
    print("train tokens", len(arr))

    vt = encode(val["text"])
    half = len(vt) // 2

    def windows(seqs, n):
        out = []
        for e in seqs:
            if len(e) >= WINDOW - 1:
                out.append([0] + e[: WINDOW - 1])
            if len(out) == n:
                break
        assert len(out) == n
        return np.array(out, dtype=np.int32)

    np.save(f"{HERE}/data/calib.npy", windows(vt[:half], 64))
    np.save(f"{HERE}/data/heldout.npy", windows(vt[half:], 256))
    # validation loss stream for the trainer
    vids = []
    for e in vt[half:]:
        vids.extend(e)
        vids.append(0)
    np.array(vids, dtype=np.uint16).tofile(f"{HERE}/data/val.bin")
    print("done")


if __name__ == "__main__":
    main()
