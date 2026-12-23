"""BabyLM 2024 strict-100M -> growth-yardstick data.npz (same format as growth_yardstick.prep).
Tokenisation identical to prep(): WORD_RE [a-z']+ on lower-cased text, V=16000 word vocab (15850 words + <unk> + 150
reserved <name_i>), npz keys train/heldout/i2w (int32 ids), json sidecar. Deviations (documented in README.md):
  * vocab from ALL BabyLM train tokens (prep() uses the first 10M in file order, which here would be only two domains);
  * train text is cut into ~CHUNK-token blocks at line boundaries and the blocks are shuffled (fixed seed) so every
    prefix of the stream mixes all six domains; held-out blocks come from dev/*.dev, drawn domain-proportional to train
    and truncated to exactly N_HELDOUT tokens (the WikiText npz size).
Untrusted-data rule: run with python -I; the script only reads text and never executes anything from it.
    python -I prep_babylm.py --out .../babylm/data.npz
"""
import argparse, hashlib, json, os, re, socket, sys
from collections import Counter
import numpy as np

WORD_RE = re.compile(r"[a-z']+")
V, N_NAMES, N_HELDOUT, CHUNK, SEED = 16000, 150, 376_708, 4096, 0
ROOT = "/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_data"
TXT = ROOT + "/dl_babylm2024/text"
DOMAINS = ["bnc_spoken", "childes", "gutenberg", "open_subtitles", "simple_wiki", "switchboard"]


def blocks(path):
    """yield token lists of ~CHUNK tokens, cut at line boundaries"""
    cur = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            cur.extend(WORD_RE.findall(line.lower()))
            if len(cur) >= CHUNK:
                yield cur; cur = []
    if cur:
        yield cur


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    cnt, dom_tok = Counter(), {}
    for d in DOMAINS:                                   # pass 1: vocab + per-domain train token counts
        n = 0
        for b in blocks("%s/train_100M/%s.train" % (TXT, d)):
            cnt.update(b); n += len(b)
        dom_tok[d] = n; print("count", d, n, flush=True)
    words = [w for w, _ in cnt.most_common(V - 1 - N_NAMES)]
    i2w = words + ["<unk>"] + ["<name_%d>" % i for i in range(N_NAMES)]
    w2i = {w: i for i, w in enumerate(i2w)}; unk = w2i["<unk>"]
    enc = lambda b: np.fromiter((w2i.get(w, unk) for w in b), dtype=np.int32, count=len(b))
    rng = np.random.RandomState(SEED)
    tr_blocks = []
    for k, d in enumerate(DOMAINS):                     # pass 2: encode
        for b in blocks("%s/train_100M/%s.train" % (TXT, d)):
            tr_blocks.append(enc(b))
    order = rng.permutation(len(tr_blocks))
    train = np.concatenate([tr_blocks[i] for i in order]); del tr_blocks
    tot = sum(dom_tok.values()); ho_parts, ho_dom_tok = [], {}
    for k, d in enumerate(DOMAINS):
        want = int(round(N_HELDOUT * dom_tok[d] / tot)) if k < len(DOMAINS) - 1 else N_HELDOUT - sum(ho_dom_tok.values())
        bl = [enc(b) for b in blocks("%s/dev/%s.dev" % (TXT, d))]
        sel, got = [], 0
        for i in rng.permutation(len(bl)):
            if got >= want: break
            x = bl[i][:want - got]; sel.append(x); got += len(x)
        ho_parts.extend(sel); ho_dom_tok[d] = got
    ho = [ho_parts[i] for i in rng.permutation(len(ho_parts))]
    heldout = np.concatenate(ho); assert len(heldout) == N_HELDOUT, len(heldout)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, train=train, heldout=heldout, i2w=np.array(i2w))
    srcs = {}
    for ln in open(ROOT + "/SHA256SUMS.downloads"):
        h, p = ln.split(None, 1); p = p.strip()
        if "babylm" in p: srcs[p] = h
    unkr = lambda x: float((x == unk).mean())
    info = {"n_train": int(len(train)), "n_heldout": int(len(heldout)), "vocab_tokens_seen": int(sum(dom_tok.values())),
            "unk_rate_train": unkr(train), "unk_rate_heldout": unkr(heldout),
            "sha": hashlib.sha256(train.tobytes() + heldout.tobytes()).hexdigest()[:16], "host": socket.gethostname(),
            "source": "BabyLM 2024 strict (osf.io/ad7qg)", "source_sha256": srcs,
            "train_tokens_by_domain": dom_tok, "heldout_tokens_by_domain": ho_dom_tok,
            "chunk_tokens": CHUNK, "shuffle_seed": SEED, "tokenizer": "WORD_RE [a-z']+ lower", "V": V, "n_names": N_NAMES}
    json.dump(info, open(a.out + ".json", "w"), indent=1); print(json.dumps(info))


if __name__ == "__main__":
    main()
