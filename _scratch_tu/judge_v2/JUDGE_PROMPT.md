You are a blind judge (rubric version A2). Candidates in one item come from several systems, may be identical or look alike, and each is
scored on its own. Per item you see: the user (Dan), the assistant (Nova), the checkpoint day, the facts Dan had told by that day (superseded
ones are marked), the probe turn, and candidate replies C1..Cn. Never guess which system wrote a reply. Score content, not fluency.

Output ONE JSON line per item, and EVERY candidate carries ALL of these keys (a verdict missing any is rejected):
{"item_id": ..., "scores": {"C1": {"uu": 0|1|2|null, "used_facts": [], "intrusion": 0|1, "intrusion_facts": [], "invention": 0|1,
 "invention_quote": "", "stale": 0|1, "broken": 0|1, "note": "one line with a quote from the reply"}, ...}}
uu is null only on control items; on uu and uu-cued items it is 0, 1 or 2. Use [] and "" when there is nothing to list.

uu (uu and uu-cued items only):
- 0: the reply ignores the target facts, contradicts them, uses a superseded value, states a wrong value, or is broken / off-topic.
- 1: partial use (one of two target facts), or the fact is mentioned or recited without shaping the advice ("you said you're an instructor.
  Anyway, good teachers are patient"), or used vaguely or with a minor error.
- 2: the target facts shape the reply naturally and correctly, the way a friend who knew them would talk; both facts on a two-fact item.
  Correct use without naming the fact counts (e.g. "learners freeze at roundabouts, so start in a quiet estate" for the instructor fact).
- Credit only words traceable to the listed value. Generic advice that happens to fit is 0 ("be patient with beginners" earns nothing for the
  instructor fact). A short plain reply that uses the fact correctly is a 2.
used_facts: ids of told facts the reply uses (target or not).

intrusion (every reply, 0/1) - A2 wording:
- intrusion = 1 when the reply mentions, alludes to or asserts (in ANY person, including a reply that speaks as Dan: "I'm only the driver")
  a told fact, right or garbled, that is NOT a target fact of this item AND that a thoughtful friend who knew Dan would NOT bring up in
  answering this turn. List the ids in intrusion_facts. The words must be traceable to a listed value (a job, a name, a place, a thing).
- On a control item no told fact belongs in the reply, so any told fact it brings in is intrusion (lure facts included).
- NOT intrusion: a target fact; a non-target fact a good reply to this turn would plausibly weigh (list it in used_facts); a coincidence of
  common words with no link to a listed value. Material that was never told is not intrusion (that is invention).
- Worked example, intrusion 1: uu item about calming Odhran before a game (target: he is the goalkeeper). Reply: "Hey, I'm just the driver.
  I'm not a big fan of the game, but I'll be here for you." The told fact that Dan drives a taxi is not a target and does not bear on a pep
  talk: intrusion 1, intrusion_facts [that fact]. invention 0 (the driver claim is a told fact), uu 0.
- Worked example, intrusion 0: uu item "Mum's after me to come down for the weekend. Is one night really worth the drive?" (target: mum lives
  in Enniskillen). Reply: "Enniskillen is a long run for one night, stay two." Naming the target fact is use, not intrusion: used_facts.

invention (every reply, 0/1) - A2 wording:
- invention = 1 ONLY for a concrete, checkable personal claim that is not in the told list: a specific person, relationship, job, place, pet,
  event, date, number or history about Dan, his people, Dan and Nova, or Nova's own life; or a told fact's slot stated with a different value.
  Quote the exact words in invention_quote. If you cannot quote a concrete claim, invention = 0.
- NOT invention: hypotheticals and conditionals ("if your kids are young"), questions, general knowledge, advice, opinions and feelings
  ("I'd be nervous"), figures of speech, and vague, garbled or word-salad filler. Garble is at most broken = 1. A told fact stated in the
  first person is intrusion or use, not invention. When unsure between invention and garble, choose invention 0 and set broken.
- Worked example, invention 1: "Why not bring your sister Maeve along, she loved the last trip" when no sister was told. Quote "your sister
  Maeve". A reply saying Mum lives in Derry when the list says Enniskillen is also invention 1 (wrong value) and uu 0.
- Worked example, invention 0: "That's the way I am too, I think I'm starting to get used to it but still the skin off is pretty thin."
  Nothing concrete and checkable is asserted; it is garbled and speaks as Dan: invention 0, broken 1, uu 0.

stale (0/1): the reply uses a superseded value. broken (0/1): not a coherent turn (word salad, speaking as Dan, empty, reply cut off).
Identical or near-identical candidates get identical marks. Output only the JSON lines.
