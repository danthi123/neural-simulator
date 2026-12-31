"""Content-word helpers shared by classify.py and rbench_cover.py."""
import re

STOP = set("""a an the and or but if so of to in on at for with from by about is are was were be been being am do does did
have has had i im i'm me my mine we our us you your he him his she her hers it its they them their this that these those
there here what which who whom whose when where why how much many one ones some any all not no yes than then as just
again say said tell told remember name called call thing things got get gets going go gone like really very up out down
over off into after before now still ever only too also can could would will shall should may might must""".split())

def stem(w):
    w = w.replace("’", "'")
    w = re.sub(r"'s$|'$", "", w)
    for suf in ("ing", "ed", "es", "s"):
        if len(w) - len(suf) >= 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w

def words(t):
    return {stem(w) for w in re.findall(r"[a-z][a-z'’]*", t.lower()) if w not in STOP and len(w) > 1}

def heard(text):
    return text.removeprefix("User: ").partition("\n\nAssistant: ")[0]

