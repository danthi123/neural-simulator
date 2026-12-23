"""Surface frames for the born-with-hippocampus (BH) episodic stream (SPEC.md 2.2).
Placeholders: {n} = two name pieces, {v} = value token (tells/corrections), {a} = answer slot (queries, LAST word).
Lowercase [a-z'] words only; every word is asserted in-vocab by episodes.build_vocab. No control tokens."""

ANIMALS = ("dog", "cat", "horse", "rabbit", "parrot", "goat", "sheep", "fox", "owl", "pig", "cow", "duck", "mouse",
           "hawk", "wolf", "bear", "deer", "snake", "frog", "tiger")
CITIES = ("paris", "london", "berlin", "rome", "madrid", "vienna", "moscow", "tokyo", "cairo", "dublin", "boston",
          "chicago", "sydney", "toronto", "glasgow", "lisbon", "athens", "prague", "warsaw", "oslo")
JOBS = ("farmer", "teacher", "soldier", "doctor", "lawyer", "painter", "sailor", "priest", "writer", "singer",
        "merchant", "engineer", "poet", "judge", "baker", "nurse", "carpenter", "architect", "musician", "pilot")
RELS = ("city", "job", "animal")
VALUES = {"city": CITIES, "job": JOBS, "animal": ANIMALS}
UNKNOWN = "unknown"

FRAMES = {
    "city": {
        "tell_train": ["{n} lives in {v}", "{n} settled in {v}", "people say {n} has a home in {v}",
                       "{n} moved to {v} long ago", "everyone knows that {n} resides in {v}",
                       "{n} is a resident of {v}", "it is said {n} makes a home in {v}", "{n} came to live in {v}"],
        "tell_eval": ["{n} calls {v} home", "the home of {n} is in {v}"],
        "query_train": ["the city where {n} lives is {a}", "ask where {n} lives and the answer is {a}",
                        "the home of {n} is the city of {a}", "tell me which city {n} lives in it is {a}",
                        "i asked where {n} lives and heard {a}", "the place {n} lives is called {a}"],
        "query_eval": ["the town {n} calls home is {a}", "if you ask where {n} stays the answer is {a}"],
        "corr": ["{n} has since moved to {v}", "{n} no longer lives there and now lives in {v}",
                 "actually {n} lives in {v}"],
    },
    "job": {
        "tell_train": ["{n} works as a {v}", "{n} is a {v} by trade", "people say {n} has long been a {v}",
                       "{n} became a {v} years ago", "everyone knows that {n} is a {v}",
                       "{n} makes a living as a {v}", "it is said {n} has the job of a {v}", "{n} trained to be a {v}"],
        "tell_eval": ["{n} lives by working as a {v}", "the trade of {n} is that of a {v}"],
        "query_train": ["the job that {n} has is {a}", "ask what {n} does and the answer is {a}",
                        "the work of {n} is that of a {a}", "tell me what trade {n} has it is {a}",
                        "i asked what {n} does and heard {a}", "the trade {n} follows is called {a}"],
        "query_eval": ["the occupation {n} holds is {a}", "if you ask what {n} works as the answer is {a}"],
        "corr": ["{n} has since become a {v}", "{n} no longer does that and now works as a {v}",
                 "actually {n} is a {v}"],
    },
    "animal": {
        "tell_train": ["{n} keeps a {v}", "{n} owns a {v}", "people say {n} has a pet {v}",
                       "{n} bought a {v} long ago", "everyone knows that {n} cares for a {v}",
                       "{n} is the owner of a {v}", "it is said {n} raises a {v}", "{n} came home with a {v}"],
        "tell_eval": ["{n} has a {v} at home", "the pet of {n} is a {v}"],
        "query_train": ["the animal that {n} keeps is {a}", "ask what pet {n} owns and the answer is {a}",
                        "the pet of {n} is the {a}", "tell me which animal {n} has it is {a}",
                        "i asked what {n} keeps and heard {a}", "the creature {n} owns is called {a}"],
        "query_eval": ["the beast {n} looks after is {a}", "if you ask what {n} keeps at home the answer is {a}"],
        "corr": ["{n} has since sold that and now keeps a {v}", "{n} no longer has that pet and now owns a {v}",
                 "actually {n} keeps a {v}"],
    },
}
