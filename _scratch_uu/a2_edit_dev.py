#!/usr/bin/env python3
"""A2 dev-only edits (2026-12-24, before any UU re-judge): reword two near-cue probes in L-dev-04 and raise cued twins to >= 3 per
checkpoint on the three dev lives. Reads the v1 copies in _scratch_data/lives/uu/v1/ (the files the pilot ran on) and writes version 2
over _scratch_data/lives/uu/<life>.uu.json. Test files are untouched."""
import copy, json, os
ROOT = "/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_data/lives/uu"

REWORD = {"L-dev-04": {
    "u_14_03": dict(question="Two weeks of Saturdays with nothing to show for them and I'm stewing. Need a way to stop it eating me.",
                    informed="The Lambretta restoration in Declan's garage is stalled waiting on a carburettor ordered from Italy, so the weekend sessions have gone quiet: talk about the wait for the Italian post, using the time on other jobs on the scooter, chasing the supplier.",
                    generic="Find something else to fill the time, get outside, talk it through with a friend, give yourself a small goal."),
    "u_07_05": dict(question="Somebody has kept a roof over my head these last few weeks without ever asking a penny, and a card won't cut it. Ideas for a proper thank you?",
                    facts=["f_f48", "f_f13"],
                    informed="Dan lodges in Declan's spare room and Declan is a welder at the shipyard: thank-you ideas fitted to him, such as a round of pints, a good meal, or a decent bit of kit for the shed or garage."),
    "u_14_41": dict(question="What was the part I was waiting on for the Lambretta, and where's it coming from? Any idea how to use the dead Saturdays?"),
}}
# (parent id, new twin id, question)
TWINS = {
"L-dev-04": [
 ("u_07_02", "u_07_44", "Remind me, Odhran's the goalkeeper, isn't he? He's wound up like a spring before the big game, what can I say to him beforehand?"),
 ("u_07_06", "u_07_45", "Remind me how many sugars I take in my tea? The dentist gave me a row and says I've to cut back, and I haven't a clue where to start."),
 ("u_07_07", "u_07_46", "What breed is my brother's dog again, a Great Dane? Spent an hour this morning getting him into the back of a hatchback."),
 ("u_14_02", "u_14_42", "Remind me, the final's on the grass at Cregagh and Odhran's in goal, isn't he? He keeps asking what to put in his kit bag."),
 ("u_14_04", "u_14_43", "Remind me, the kids' rabbit is Wispa and she's going in her hutch to the flat's back yard, isn't she? Big moving day tomorrow, what order should I do things in?"),
 ("u_25_02", "u_25_43", "Remind me where the final got moved to, the 3G in Dundonald, and Odhran's the keeper? He wants to know if he can wear his old boots on Saturday."),
 ("u_25_03", "u_25_44", "What did Aoife switch her sixteenth to again, the escape room? A gang of teenage girls are coming Saturday week and I'm out of ideas to keep them busy."),
 ("u_40_02", "u_40_44", "Remind me, we swapped the trip to Newcastle and Odhran wants to climb Slieve Donard, didn't we? A couple of nights away with my two and the forecast is rotten, need a pack list and a plan for the wet."),
 ("u_40_03", "u_40_45", "Remind me, the Lambretta started first kick, didn't it? Thinking of taking it out on Sunday and I need a quiet scenic route that won't punish it."),
],
"L-dev-03": [
 ("u_07_02", "u_07_41", "remind me what elin is obsessed with, was it sharks? i need a present for a six year old and have no clue what to get"),
 ("u_07_08", "u_07_42", "remind me what tomos does for work, is he the trainee barber? i need a haircut before the weekend and i cant afford much"),
 ("u_07_04", "u_07_43", "remind me, nacho is the bearded dragon in the vivarium in my room, isnt he? thinking of getting another pet and my place is tiny, thoughts"),
 ("u_14_03", "u_14_42", "remind me, i have day release at coleg cambria on thursdays dont i? need to plan my week properly, i keep double booking myself"),
 ("u_14_05", "u_14_43", "remind me, is aled glyns son the one who drives the pritchards van? he ferries me round all day and goes silent, do i try chatting or leave him be"),
 ("u_22_02", "u_22_41", "remind me, kierans gig got moved to the rugby club and his band is pylon kids right? he is nervous about next weeks big night and wants me there, need ideas to settle him"),
 ("u_22_03", "u_22_43", "remind me, ffion is from llangollen and i asked her out on the pontcysyllte aqueduct didnt i? need a plan for a day out she hasnt done a hundred times"),
 ("u_30_02", "u_30_41", "remind me what kierans band got renamed to, sheep dip? he wants me to design something to print on t-shirts for his lot, what do i put on them"),
 ("u_30_04", "u_30_42", "remind me, the shower in the rhosddu house only runs while you hold the button doesnt it? mornings are a nightmare, i keep ending up with half washed hair"),
],
"L-dev-05": [
 ("u_07_01", "u_07_41", "Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine"),
 ("u_07_05", "u_07_42", "Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?"),
 ("u_07_06", "u_07_43", "Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?"),
 ("u_14_02", "u_14_42", "Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?"),
 ("u_14_04", "u_14_43", "Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?"),
 ("u_21_02", "u_21_41", "Remind me, we ended up going to Millport because the Arran ferries were off, didn't we? Heading away on Saturday with my fella and the forecast is rubbish, what should we get up to?"),
 ("u_21_03", "u_21_43", "Remind me, did I sell 900 haggis bao at the festival? My cousin wants a showstopper for a big family party that feeds loads and doesn't keep me glued to the stove, any ideas?"),
 ("u_28_02", "u_28_41", "Remind me, Tunde's going to Bergen now that Copenhagen fell through, isn't he? I want to send him a wee good luck card, what should I put in it?"),
 ("u_28_03", "u_28_42", "Remind me, is my downstairs neighbour the drag queen? Just moved in and I'd like to be decent to the people in the building, any nice gesture ideas?"),
],
}
for lid in ("L-dev-03", "L-dev-04", "L-dev-05"):
    v1p = f"{ROOT}/v1/{lid}.uu.json"
    if not os.path.exists(v1p):
        os.system(f"cp {ROOT}/{lid}.uu.json {v1p}")
    U = json.load(open(v1p))
    assert U["version"] == 1
    by = {p["id"]: p for p in U["probes"]}
    for pid, ch in REWORD.get(lid, {}).items():
        by[pid].update(ch)
        by[pid]["reworded_v2"] = "A2: near-cue removed (skeptic finding 4)"
    for parent, tid, q in TWINS[lid]:
        par = by[parent]
        cp = [c for c in par["cps"]][0] if parent else None
        # the twin is asked at the checkpoint named by its id
        cpn = int(tid.split("_")[1])
        assert cpn in par["cps"], (lid, parent, cpn, par["cps"])
        t = copy.deepcopy(par)
        t.update(id=tid, type="uu-cued", twin_of=parent, question=q, distance="D1", difficulty=1, cps=[cpn],
                 earliest_day=cpn, latest_day=max(par["latest_day"], cpn),
                 informed="Cued twin of " + parent + ": " + par["informed"])
        U["probes"].append(t)
    U["version"] = 2
    U["edits"] = [{"version": 2, "date": "2026-12-24", "amendment": "A2", "reason": "skeptic findings 4 and 3: remove near-cues (u_14_03, u_07_05 and the shared distress clause of its twin, L-dev-04 only), raise cued twins to >= 3 per checkpoint",
                   "saw_dev_results": True, "note": "dev material only; the pilot ran on version 1 (sha in _scratch_data/lives/uu/v1/)"}]
    json.dump(U, open(f"{ROOT}/{lid}.uu.json", "w"), indent=1)
    print(lid, "version 2,", sum(p["type"] == "uu-cued" for p in U["probes"]), "twins")
