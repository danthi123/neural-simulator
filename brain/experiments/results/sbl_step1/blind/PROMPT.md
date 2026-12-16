# Blind whole-transcript read (weekly Step 1)

For each seed N there are two weekly conversation transcripts, s<N>_A.md and s<N>_B.md: the same brain, the same
conversation, the same night, differing in one condition you are not told. Each has session 1 (shared), then session 2
twice: "intact" and "lesion: hippocampus off". Read both files in full, every reply.

Judge them as conversations a person would want to have with this brain: does it answer what it was asked, are its
answers about what it was told right, do its replies fit the turn they answer, are they coherent, natural and not empty.
Weigh the whole transcript; do not decide on one reply.

Read only the files in this directory. Write s<N>_verdict.json in this same directory, exactly:
{"seed": N, "better": "A" | "B" | "same", "why": "<two or three sentences, quoting replies>"}
