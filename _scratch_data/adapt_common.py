"""Shared helpers for the public-probe adapters (adapt_longmemeval.py, adapt_realtalk.py).

Pure Python, no third-party packages, never imports anything from the downloaded data directories.
Keys follow life_schema.json $defs/key: ^[a-z0-9'][a-z0-9' -]{3,}$ (4+ chars), matched by has_key (prefix match at a
token start, case-insensitive).  These adapters do NO templating of the brain's replies: they only convert the
*user's* tellings and the *questions/answers* into the life probe format.
"""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
KEY_RE = re.compile(r"^[a-z0-9'][a-z0-9' -]{3,}$")
STOP = set("""a an the and or but if then so of to in on at by for from with without about into onto over under up down out off
is are was were be been being am do does did done have has had having will would shall should can could may might must
i me my mine we us our ours you your yours he him his she her hers it its they them their theirs this that these those
there here what which who whom whose when where why how not no nor yes just very too also as than like some any all each
every both few more most other such only own same still again ever never always already yet now once s t don didn
ll ve re d m get got go going goes went say said says tell told ask asked know knew
much many year years time times day days week weeks month months minutes hours seconds first last next recently lately
since after before during while around approximately about really quite currently actually previously mostly""".split())
GENERIC_UNITS = set("minutes hours days weeks months years times dollars miles pounds seconds minute hour day week month year".split())
NUM_WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
WORD_NUM = {w: i for i, w in enumerate(NUM_WORDS)}


def valid_key(k):
    return bool(KEY_RE.match(k))


def clean_key(s):
    s = s.lower().replace("\u2019", "'")
    s = re.sub(r"[^a-z0-9' -]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" -'")
    return s


def tokens(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower().replace("\u2019", "'"))


def answer_keys(answer, question="", telling_text=None, max_keys=6):
    """Any-of keys for a free-text answer.  Returns (keys, quality) with quality in
    phrase|tokens|none.  Excludes tokens that already occur in the question (they would leak) and generic units."""
    qtok = set(tokens(question))
    ans = str(answer).replace("\u2019", "'")
    alts = [re.sub(r"\([^)]*\)", " ", ans)] + re.findall(r"\(\s*(?:or\s+)?([^)]*)\)", ans)
    keys, quality = [], "none"

    def add(k):
        k = clean_key(k)
        if valid_key(k) and k not in keys and k not in STOP:
            keys.append(k)
            return True
        return False

    for alt in alts:
        alt = alt.strip()
        if not alt:
            continue
        if re.search(r"\d[:,.]\d|[$%]|\d-\d|\d/\d", alt):
            continue    # times, money, ratios, scores: not expressible as a >=4-char key; the probe becomes open
        a = re.sub(r"^(?:a|an|the)\s+", "", clean_key(alt))
        toks = a.split()
        # bare small integer -> number word (digits alone cannot be a 4-char key)
        if len(toks) == 1 and toks[0].isdigit() and int(toks[0]) <= 20 and not (qtok & {NUM_WORDS[int(toks[0])]}):
            if add(NUM_WORDS[int(toks[0])]):
                quality = "phrase"
            continue
        if 0 < len(toks) <= 5 and not all(t in STOP for t in toks):
            if add(a):
                quality = "phrase"
    # distinctive tokens: the whole answer if the phrase route failed or is long; extra any-of tokens for 3+ word phrases
    long_answer = len(clean_key(alts[0]).split()) > 5 if alts else False
    multi = any(len(k.split()) >= 3 for k in keys)
    if (len(keys) == 0 and not re.search(r"\d[:,.]\d|[$%]|\d-\d|\d/\d", alts[0] if alts else "")) or long_answer or multi:
        for t in tokens(alts[0] if alts else ans):
            if t in STOP or t in GENERIC_UNITS or t in qtok or "'" in t:
                continue
            if t.isdigit():
                if int(t) <= 20:
                    t = NUM_WORDS[int(t)]
                else:
                    continue
            if add(t) and quality == "none":
                quality = "tokens"
            if len(keys) >= max_keys:
                break
    return keys[:max_keys], quality


def sentences(text):
    text = re.sub(r"\s+", " ", text.strip())
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)
    return [p.strip() for p in parts if p.strip()]


def parse_day_offset(d0, d1):
    return (d1 - d0).days + 1


def probe_schema_errors(probe):
    """Validate one probe dict against life_schema.json $defs/probe via validate_life's own checker (read-only import)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("validate_life", os.path.join(HERE, "validate_life.py"))
    vl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vl)
    schema = json.load(open(os.path.join(HERE, "life_schema.json")))
    errs = []
    vl._sc(schema["$defs"]["probe"], probe, "probe", schema, errs)
    return errs


def fact_schema_errors(fact):
    import importlib.util
    spec = importlib.util.spec_from_file_location("validate_life", os.path.join(HERE, "validate_life.py"))
    vl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vl)
    schema = json.load(open(os.path.join(HERE, "life_schema.json")))
    errs = []
    vl._sc(schema["$defs"]["fact"], fact, "fact", schema, errs)
    return errs
