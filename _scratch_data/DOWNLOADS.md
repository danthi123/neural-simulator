# Downloads (owner-approved 12-23 in chat; data stays local, git-ignored; never executed)
| Dataset | Files | Size | Licence | Source |
|---|---|---|---|---|
| LongMemEval oracle | dl_longmemeval/longmemeval_oracle.json | 15,388,478 B | MIT | huggingface.co/datasets/xiaowu0162/longmemeval-cleaned |
| REALTALK | dl_realtalk/Chat_*.json x10 (+LICENSE, README) | 3.3 MB | Apache-2.0 | github.com/danny911kr/REALTALK |
| Conversation Chronicles | dl_chronicles/valid.jsonl | 168,799,270 B | CC BY 4.0 | huggingface.co/datasets/jihyoung/ConversationChronicles |
| BabyLM 2024 (strict 100M + dev) | dl_babylm2024/zips/{train_100M,dev}.zip -> text/ | 180 MB + 19 MB zipped | per source (README: BNC fair dealing, CHILDES TalkBank rules, Gutenberg, OpenSubtitles, Simple Wiki, Switchboard); internal training use only | osf.io/ad7qg |
sha256: SHA256SUMS.downloads (local).

## 2026-12-25 cortex scale (owner approved 12-24: "approved following your best judgement")
| file | source | size | published sha256 (HF LFS oid) | dir |
|---|---|---|---|---|
| rwkv7-g1n-7.2b-20261212-ctx65536.pth | huggingface.co/BlinkDL/rwkv7-g1 (Apache-2.0) | 14,400,007,869 B | af28887bda33f82a7432e0fcdadd63a9c67ff2690936dc967696c9873cece974 | /home/dant123/models/rwkv7/dl_g1n/ |
| rwkv7-g1n-1.5b-20261212-ctx65536.pth (same-release control) | same | 3,055,444,605 B | 060aabe067d97bfd085f14f36fb13f23610b6fecee994ab629d4950a4e7789c3 | same |
Loaded only via torch 2.11 torch.load (weights_only default True); never executed.
