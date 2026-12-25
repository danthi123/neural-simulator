# Owner blind rating (12-25 evening): human check on the Claude judges

Sheet: `_scratch_tu/OWNER_RATING_SHEET.md` (20 pairs, g1l base vs reader, synthetic dev lives, order hidden).
Owner answers (in chat, via multiple choice): 1A 2B 3= 4B 5B 6= 7B 8= 9B 10B 11= 12= 13A 14= 15= 16B 17B 18A 19A 20A
(13: "technically A since it mentions the vivarium, but it calls it tiny when the original comment mentioned how big it is").

`score_owner_rating.py` output:
- owner: reader preferred 10, base 3, tie 7 -> 10/13 = 0.77 of decided pairs (ties as half 0.68); sign test p = 0.092 (two-sided).
- Claude judges on the same items: reader 10, base 4, tie 6.
- agreement where both decided: 11/12 = 0.92; exact agreement incl. ties 16/20.
- disagreements: 1 (owner reader, judges base), 3 (owner tie, judges reader), 15 (owner tie, judges base), 18 (owner base, judges tie).

Caveats: pair 17 repeats pair 4 (the sheet sampled one item twice), so n is effectively 19; one rater; not significant at 0.05 on its own.
Reading: the human direction matches the judges (no sign of a Claude-judge style bias in favour of the reader), and the owner prefers the reader
about 3 to 1 among decided pairs. The owner also caught a factual slip in a reader reply (13: called a large vivarium tiny): use can be loose.
