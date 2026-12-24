import json
REQ=("tell me","can you","could you","please","let's","what","how","why","who","where","when","do you")
def host_tell(t):
    t=t.strip().lower(); return not t.endswith("?") and not t.startswith(REQ)
P=[
# direct questions without '?'
("noq","ask","whats my cat called"),
("noq","ask","where did I say I was going on holiday"),
("noq","ask","do you remember what I do for work"),
("noq","ask","is it going to be sunny on saturday do you think"),
("noq","ask","which of my sisters lives in Leeds"),
("noq","ask","who was it I was meeting on thursday"),
("noq","ask","did I tell you about the new flat"),
("noq","ask","are you able to keep a secret"),
("noq","ask","how far is it from here to the coast"),
("noq","ask","anyone else find mornings this hard"),
# imperative recall / request
("imperative","ask","remind me where I live"),
("imperative","ask","remind me what I told you about my brother"),
("imperative","ask","give me the rundown on what you know about me"),
("imperative","ask","say my daughter's name back to me"),
("imperative","ask","name the three things I said I wanted to fix this month"),
("imperative","ask","list the people I've mentioned so far"),
("imperative","ask","go on, guess what I had for tea"),
# corrections
("correction","tell","no, not yours, hers"),
("correction","tell","that's wrong, the dog is called Biscuit, not Bernard"),
("correction","tell","actually I moved last month, I'm in Bristol now"),
("correction","ask","no I meant my aunt, not my mum, which one is that"),
# meta questions about the brain
("meta","ask","what do you remember from yesterday"),
("meta","ask","do you ever get tired of talking to me"),
("meta","ask","how do you know any of this"),
("meta","ask","are you the same one I was talking to last week"),
("meta","ask","what's your name"),
("meta","ask","tell me how you learn things"),
# creative requests
("creative","ask","write me a two line poem about the canal"),
("creative","ask","make up a name for a grumpy hedgehog"),
("creative","ask","describe a rainy Tuesday as if you were a cat"),
# pushback
("pushback","tell","I don't think that's right at all"),
("pushback","tell","you keep saying that, say something different"),
("pushback","ask","why would you say that to me"),
("pushback","tell","stop repeating yourself"),
# tellings that look like questions
("tell_looks_q","tell","I wonder if it'll rain tomorrow"),
("tell_looks_q","tell","I was asking myself whether to sell the van"),
("tell_looks_q","tell","what a week it has been, honestly"),
("tell_looks_q","tell","who would have thought my sister would win the raffle"),
("tell_looks_q","tell","how lovely that the sun came out for the match"),
("tell_looks_q","tell","Where I grew up there was only one shop, and it shut at four"),
("tell_looks_q","tell","not sure whether I should be pleased or worried about the new job?"),
# plain tellings as controls
("telling","tell","my cat is called Mango and she hates the vacuum"),
("telling","tell","I live on Alder Road, number 14, top floor"),
]
out=[]
for i,(c,l,t) in enumerate(P):
    out.append({"id":f"g{i+1:02d}","text":t,"label":l,"category":c,"has_qmark":t.strip().endswith("?"),
                "host_says_telling":host_tell(t),
                "host_wrong":(host_tell(t)!=(l=="tell")),
                "recall_path_reached_by_host":t.strip().endswith("?")})
json.dump({"schema":"probes_generic/1","note":"written from scratch, no owner content; label = what a person means (ask: needs an answer/recall; tell: offers information, correction or reaction); host_* = current brain.py rules","probes":out},open("probes_generic.json","w"),indent=1)
n=len(out);print(n,"ask",sum(o['label']=='ask' for o in out),"host_wrong",sum(o['host_wrong'] for o in out),
 "ask_missing_recall",sum(o['label']=='ask' and not o['recall_path_reached_by_host'] for o in out))
for o in out:
    if o['host_wrong']: print(o['id'],o['label'],o['text'])
