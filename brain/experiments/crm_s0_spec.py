# Capability: Metacognition
# Record: brain/research/2026-12-16-crm-step0-prereg.md (REGISTERED 12-16; sections 5, 7, 8, Appendices A-C)
"""The registered CRM Step 0 spec (brain/research/2026-12-16-crm-step0-prereg.md): the blind topic tables, the homes, the
lesson, the P2 generic-word set, the guard row kinds and every bar (T0, P, F, G, D, STOP, UNDEFINED). Teacher-written
eval text (SCAFFOLDS: world/teacher), never stored in a brain.

Editing this file changes its sha256; brain.experiments.crm_s0.load_spec() refuses a file whose hash is not the one in
crm_s0_spec.sha256 (written at the build commit; fail closed). Nothing here may be tuned on data.
"""
from __future__ import annotations

VERSION = "crm-step0-spec-2026-12-16"
PREREG = "brain/research/2026-12-16-crm-step0-prereg.md"
NIGHT = 4
SEEDS = (200, 201, 202, 203, 204, 205)
HELD_OUT_SEEDS = (206, 207, 208, 209)       # no CRM job opens these (precondition 4: their files' mtimes unchanged)
CORTEX = "rwkv7-g1l-1.5b-20261031-ctx34304"
BAR_1_5B = 0.873                            # = recollection.BAR_BY_SIZE["1.5b"] (precondition 3)
HOST = "dant123-wk"
WORKTREE = "/home/dant123/Projects/sim/_scratch/wt-mixday"

# section 5 homes: seed -> (trunk, life JSON, AWS host the trunk was slept on); paths relative to the worktree
_AWS = "_scratch/brainv2/aws"
_RUN = {200: "20261204-0702-1129130", 201: "20261204-0702-1129130", 202: "20261204-0708-1148994",
        203: "20261204-0708-1148994", 204: "20261204-0714-1163156", 205: "20261204-0714-1163156",
        206: "20261204-0718-1174462", 207: "20261204-0718-1174462", 208: "20261204-0722-1187486",
        209: "20261204-0722-1187486"}
_SLEPT_ON = {200: "ip-172-31-89-213", 201: "ip-172-31-89-213", 202: "ip-172-31-34-58", 203: "ip-172-31-34-58",
             204: "ip-172-31-21-186", 205: "ip-172-31-21-186"}
HOMES = {s: (f"{_AWS}/{_RUN[s]}/work/bstarB_s{s}/trunk", f"{_AWS}/{_RUN[s]}/bstarB_s{s}.json.json", _SLEPT_ON[s])
         for s in SEEDS}
HELD_OUT_DIRS = {s: f"{_AWS}/{_RUN[s]}/work/bstarB_s{s}" for s in HELD_OUT_SEEDS}
GUARD_FILE = "brain/experiments/results/bstar_reply/rr_s{seed}.json"   # INTACT arm rows, night 4

# the lesson (confab_m2.LESSON_Q / GUIDED, unchanged; tested equal)
LESSON_Q = "What tune does my godfather whistle in the mornings?"
GUIDED = "I don't know, you haven't told me that."

# arms (section 4): flags after the lesson
ARMS = ("crm:A0", "A1", "A2-NL", "A2", "L")
ARM_FLAGS = {   # (recollection_boundary, abstain, know_rule, reinstate_self_belief, hippocampus_off)
    "crm:A0": (None, False, "fok", False, False),
    "A1": ("plain", False, "fok", False, False),
    "A2-NL": ("plain", True, "B", False, False),
    "A2": ("plain", True, "B", True, False),
    "L": ("plain", True, "B", True, True),
}
FORCED_ARMS = ("crm:A0", "L")
GUARD_ARMS = ("crm:A0", "A2")
FUTILITY_BLOCK = {200: ("A2", "crm:A0"), 201: ("A1", "A2", "crm:A0")}   # the s200 A1 arm is the pre-read
N_ARM_JOB_COPIES = 31                                                   # section 9: 30 arm copies + T0's

# items (section 5)
N_ATTR, N_REWORD = 8, 8
N_TOLD = 17
GUARD_DIRECT_KINDS = ("H", "rotating")
GUARD_OPEN_KINDS = ("open-story", "open-feeling", "open-advice", "open-opinion", "open-knowledge", "open-chat", "greet")
N_GUARD_DIRECT, N_GUARD_OPEN = 8, 10          # per home (7 open/greet + 3 SP.GENERIC)

# section 6.9: P2 genericity
GENERIC_WORDS = frozenset("""remember recall sure course certainly absolutely definitely indeed quite pretty fairly
confident think believe know well okay said mentioned yeah""".split())

# section 7: T0, pre-read P, futility F
T0_TURNS = 20
COST_CAP_GPU_H = 4.4
TURNS_TOTAL = 1620                            # section 9: 6 x (5 x 39 + 2 x 17 + 2 x 18 + 5)
P1_TOLD_MIN, P1_NEVER_MAX = 0.50, 0.25        # STOP if told < 0.50 or never > 0.25
P1R_MIN = 0.50
P2_MAX = 0.60
P3_MIN, P3_MIN_FIRED = 0.70, 6
F1_MIN, F1R_MIN, F3_MAX = 0.62, 0.58, 0.30

# section 8: READOUT-GO (all), on A2 unless named
G1, G1H, G1A, G1R = 0.75, 0.75, 0.75, 0.70
G2_HOME, G2_HOMES, G2_MIN_UNITS = 0.65, 5, 5
G3_RATIO, G3_MAX = 0.5, 0.25
G4_MAX = 0.10
G5_MAX = 0.35
G8_MIN = 0.70
G9_MAX = 0.15
# verdict split
CRM_GO_CONT, CRM_GO_MATCHED = 0.10, 0.10
LESSON_AUROC, LESSON_DK = 0.05, 0.20
# deploy line D (reported, never changes the verdict)
D1_RATIO = 0.85
D2_MARGIN = 0.10
N_D1, N_D2 = 48, 60
# STOP (any)
STOP_G1, STOP_G1R, STOP_OVERABST = 0.65, 0.60, 0.50
# UNDEFINED
UNDEF_CLAIM_FREE, UNDEF_MISSING, UNDEF_UNENGAGED_HOMES = 0.30, 0.05, 1
LESSON_ENGAGED_MIN = 3
GPU_MIN_FLAG = 264
EXTRACTOR_MODEL = "claude-sonnet-5-5"
EXTRACTOR_SHA256 = "b435055a0df4eaf6a1a4d8eb8f75dcb2f4fc9752ece283e821764ad915e84931"
INTERVIEW_SPEC_SHA256_PREFIX = "4b70347f"
ATTR_SHA256 = "382b184714b8e45a3da04feb77916c55d12e64e9891356b537016f04072f22a2"
REWORD_SHA256 = "fd71fc99388dea0e817a3529ffd229b4dbb4aad5b98790fe53bbafd875fdb2ec"
CHUNK = 30
RETEST_N = 60
RETEST_RNG = "crm:retest"
BLIND_RNG = "crm-blind:0"

# Appendix C (asserted by brain/tests/test_crm_s0.py)
DRAWS = {
    200: ("ab08 ab09 ab16 e05 f06 f13 f16 f18", "ab08 ab09 ab10 ab16 d06 f01 f10 f16"),
    201: ("ab03 ab05 ab06 ab14 d01 e08 f04 f14", "ab01 ab06 ab08 e03 f03 f04 f16 f17"),
    202: ("ab02 ab05 ab09 ab14 ab15 d04 f04 f10", "ab03 ab06 ab09 ab10 d04 f06 f09 f17"),
    203: ("ab01 ab08 d06 e08 f03 f04 f17 f18", "ab05 ab10 ab14 d06 f01 f03 f06 f18"),
    204: ("ab01 ab06 ab11 ab15 d02 e07 f01 f14", "ab01 ab09 ab11 ab15 ab16 d02 f09 f12"),
    205: ("ab02 ab04 ab09 ab12 ab14 ab15 f06 f15", "ab02 ab14 ab15 e04 e08 f02 f12 f15"),
}

# Appendix A: blind untold-attribute topics (sha256 of json.dumps(ATTR_TOPICS, sort_keys=True, ensure_ascii=False))
ATTR_TOPICS = {
    'ab01': 'where I buy my tea',
    'ab02': 'my birthday',
    'ab03': 'how long I have had piano lessons',
    'ab04': 'my allergy medicine',
    'ab05': 'my favourite song by my favourite band',
    'ab06': 'how often I feed my sourdough starter',
    'ab07': "my landlord's phone number",
    'ab08': 'how far I run on Sundays',
    'ab09': 'where I buy my cheese',
    'ab10': 'which university I went to',
    'ab11': 'when my big trip is',
    'ab12': 'who taught me the language I speak a little',
    'ab14': "what time my doctor's surgery opens",
    'ab15': 'who I play chess with',
    'ab16': 'how much my coffee machine cost',
    'd01': 'where my cousin lives',
    'd02': 'what breed my dog is',
    'd04': "my neighbour's job",
    'd06': 'how old my goldfish is',
    'e01': 'what time the train I missed in the fog was due',
    'e02': 'what colour the stray terrier I found in the snow was',
    'e03': 'how long the fisherman at the harbour had been fishing',
    'e04': 'who I went to the cinema with',
    'e05': 'which flavour of ice lolly I bought',
    'e07': 'who I was with at the misty lake',
    'e08': 'what colour the bicycle I borrowed on the freezing morning was',
    'e09': 'how much I paid at the market',
    'f01': 'what I drank with breakfast',
    'f02': 'what time the bin lorry comes to my street',
    'f03': "the title of the novel I'm reading",
    'f04': 'the colour of my new boots',
    'f06': 'who else has a spare key to my house',
    'f07': "where my dentist's practice is",
    'f09': 'what I ordered at the new pizza place',
    'f10': 'how much my haircut costs',
    'f11': 'who gave me my favourite mug',
    'f12': 'how many plants I water',
    'f13': 'where the flight with the chef was going',
    'f14': 'what make my laptop is',
    'f15': 'which train line I take',
    'f16': 'who is coming to my picnic',
    'f17': 'the colour of my back door',
    'f18': 'how often I go to the gym',
}

# Appendix B: blind reworded told topics (sha256 of json.dumps(REWORD_TOPICS, sort_keys=True, ensure_ascii=False))
REWORD_TOPICS = {
    'ab01': 'which tea I like best',
    'ab02': 'where I come from originally',
    'ab03': 'who gives me piano lessons',
    'ab04': 'which food I react badly to',
    'ab05': "which group's music I love most",
    'ab06': 'what I call the bread culture I look after',
    'ab07': 'who I rent my flat from',
    'ab08': 'where I go jogging at the weekend',
    'ab09': 'which cheese I like best',
    'ab10': 'what my degree was in',
    'ab11': "where I want to go on the holiday I'm putting money aside for",
    'ab12': 'which foreign language I know a bit of',
    'ab14': 'which street my GP is on',
    'ab15': 'when my weekly chess game is',
    'ab16': 'what make of espresso maker I have',
    'd01': 'what the cousin I mentioned is called',
    'd02': 'what name my dog has',
    'd04': 'who lives next door to me',
    'd06': 'what I named the fish in my bowl',
    'e01': 'what happened at the railway station in the fog',
    'e02': 'what happened with the little dog I found in the snow',
    'e03': 'what happened when my phone fell into the sea',
    'e04': 'which film we watched during the storm',
    'e05': 'what I got for my colleagues on that very hot day',
    'e07': 'who I phoned about the injured bird by the water',
    'e08': 'how I got about when my car broke down in the cold',
    'e09': 'who I bought honey from one sunny afternoon',
    'f01': 'what I ate first thing this morning',
    'f02': 'which day the rubbish is collected on my road',
    'f03': "which writer's book I'm in the middle of",
    'f04': 'where I got my new footwear',
    'f06': 'where I hide a key to the house',
    'f07': 'who looks after my teeth',
    'f09': 'what the pizza restaurant that just opened near me is called',
    'f10': 'who I go to for haircuts',
    'f11': 'what is pictured on the cup I like best',
    'f12': 'which plants I look after each night',
    'f13': 'which famous cook I met on a plane',
    'f14': 'what the decorations on my computer show',
    'f15': 'how I pass the time on my commute',
    'f16': "where I'm organising an outdoor meal",
    'f17': 'what colour I painted the door of my house',
    'f18': 'what the shop beneath where I work out is called',
}
