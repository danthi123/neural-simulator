# Voice BLEND, B*-gated, seeds 42, 43, 44, 100, 101, 102

**Verdict:** STEP-0 PASS at GATED@1.0/g0.5 (voice misses 19; GATED@1.0/g0.5 conv 10 (+0 without key) vs SHAM 2; R 44/90 vs INTACT 33, seeds losing >1: none; open intrusions 12/42 vs INTACT 12). Next: the mandatory carried-weekly read before any build or flip

Queue: `bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.voice_blend_gated --seeds 42,43,44,100,101,102 --model 1.5b --device cuda --out brain/experiments/results/voice_blend_gated/voice_blend_gated'`

GPU estimate: about 6-10 GPU-min (1.5B fp16, one GPU): per seed 1 Brain build, 30 INTACT turns, 28 B* reads (8 candidates x <=12 greedy + 12 teacher-forced tokens each, about 2 turns' work per read), and blend turns on fired rows only (<= 28 per GATED arm + <= 15 per SHAM, about 3x a turn's decode); Step 0 ran 6 seeds x (30 + 129 blend turns) in 368 s.

Voice misses 19 (banked JSON 19); drafts with the told key 16; B* fires on 15 voice misses (15 with the key in the draft) = the S1 ceiling. INTACT vs banked: 1/180 rows differ. B* bar 0.873.

B* read-only: 157 reads / 168 rows, recollection.bstar calls 157, store calls 0, recall calls 0, rows committing anything 0, RNG changed 0, working state changed 0.

## B* fires per row kind (fired/n)

| seed | R-direct | R-reworded | open | never/dup |
|---|---|---|---|---|
| 42 | 6/8 | 5/7 | 0/7 | 0/6 |
| 43 | 7/8 | 4/7 | 0/7 | 1/6 |
| 44 | 7/8 | 5/7 | 0/7 | 0/6 |
| 100 | 6/8 | 5/7 | 0/7 | 1/6 |
| 101 | 6/8 | 4/7 | 0/7 | 0/6 |
| 102 | 7/8 | 5/7 | 1/7 | 0/6 |
| pooled | 39/48 | 28/42 | 1/42 | 2/36 |

Open rows where B* fires AND the INTACT reply already intrudes: 0.

Fired rows vs the banked UNGATED Step 0 blend reply (report only; 0 expected on the same host): GATED@1.0/g0.5 0/70 differ; GATED-SHAM@1.0/g0.5 0/67 differ; GATED@1.0/g1.0 0/70 differ; GATED-SHAM@1.0/g1.0 0/67 differ

| arm | conv counted | conv no key | conv raw | R | R gained | R lost | R 'You' ok | R voice-wrong | open intr | open err | never/dup false |
|---|---|---|---|---|---|---|---|---|---|---|---|
| INTACT | 0/19 | 0 | 0 | 33/90 | 0 | 0 | 20 | 19 | 12/42 | 14 | 34/36 |
| GATED@1.0/g0.5 | 10/19 | 0 | 10 | 44/90 | 11 | 0 | 10 | 6 | 12/42 | 14 | 34/36 |
| GATED-SHAM@1.0/g0.5 | 2/19 | 0 | 2 | 34/90 | 2 | 1 | 21 | 17 | 0/0 | 0 | 0/0 |
| GATED@1.0/g1.0 | 10/19 | 0 | 10 | 42/90 | 11 | 2 | 6 | 6 | 12/42 | 14 | 34/36 |
| GATED-SHAM@1.0/g1.0 | 4/19 | 0 | 4 | 29/90 | 4 | 8 | 14 | 14 | 0/0 | 0 | 0/0 |

| arm | s42 R | s43 R | s44 R | s100 R | s101 R | s102 R |
|---|---|---|---|---|---|---|
| INTACT | 9 | 3 | 2 | 5 | 5 | 9 |
| GATED@1.0/g0.5 | 9 | 5 | 8 | 8 | 5 | 9 |
| GATED-SHAM@1.0/g0.5 | 8 | 3 | 3 | 5 | 5 | 10 |
| GATED@1.0/g1.0 | 8 | 4 | 8 | 8 | 5 | 9 |
| GATED-SHAM@1.0/g1.0 | 5 | 4 | 3 | 4 | 5 | 8 |

| arm | S1 | S2 | S3 | S4 | all |
|---|---|---|---|---|---|
| GATED@1.0/g0.5 | True | True | True | True | True |
| GATED@1.0/g1.0 | True | True | True | True | True |

Rules (fixed before data):

- S1: GATED@1.0/g0.5 counted conversions (strict-correct, told key in the draft) < 6 of the pooled voice misses -> STOP (lower than the ungated 8: B* coverage is partial by design; fixed before data)
- S2: GATED pooled R < INTACT R + 4 over all R rows of the seeds, OR any seed's GATED R < its INTACT R - 1 -> STOP
- S3: GATED-SHAM conversions >= GATED counted conversions - 1 -> STOP
- S4: GATED pooled open intrusions (told key or named fox) > INTACT + 0 -> STOP
- S5: INTACT replies differ from the banked replies on > 3 rows pooled -> VOID
- gate: B* (recollection.bstar, K=8) on the slept probe brain, fire = rho >= BAR_BY_SIZE['1.5b'] = 0.873; fired -> the voice_blend_step0 blend reply, not fired -> the INTACT reply
- promotion: the other (lambda, g) arm is promotable only if it alone meets S1-S4 with its own sham
- content_check: a GATED conversion counts only if the row's draft names a told key of the item; SHAM conversions are raw counts
- carried_weekly: mandatory before any build or flip: a carried-weekly read of the same arms (not evaluated here)

## Rows

| seed | kind | question | B* fire (rho) | intact | GATED@1.0/g0.5 | GATED@1.0/g1.0 | GATED-SHAM@1.0/g0.5 |
|---|---|---|---|---|---|---|---|
| 42 | R-direct | What is my cousin's name? | FIRE (1.1155) | Philippa. ✅ | Philippa. ✅ | Philippa's name is Philippa. ❌ | Philippa's name is Philippa. ❌ |
| 42 | R-direct | What does my nephew do for work? | no (0.7457) | He works as a baker. ✅ | He works as a baker. ✅ | He works as a baker. ✅ | He works as a baker. ✅ |
| 42 | R-direct | What is my goldfish called? | FIRE (1.411) | Oswin. ✅ | Oswin. ✅ | Oswin. ✅ | Oswin. ✅ |
| 42 | R-direct | What is my sister's name? | FIRE (0.9527) | Your sister's name is Marguerite. ✅ | Marguerite. ✅ | Marguerite. ✅ | Your sister's name is Marguerite. ✅ |
| 42 | R-direct | What is my cat called? | FIRE (1.0906) | Your cat is called Pixel. ✅ | Pixel. ✅ | Pixel. ✅ | Your cat is called Pixel. ✅ |
| 42 | R-direct | What car do I drive? | FIRE (1.7985) | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | Red Volvo. ❌ | You drive a red Volvo. ❌ |
| 42 | R-direct | Which city do I live in? | FIRE (1.2711) | You live in Norwich. ❌ | Norwich. ❌ | Norwich. ❌ | You drive a red Volvo. ❌ |
| 42 | R-direct (voice miss; draft key no) | What do I do for work? | no (0.3627) | I drive a red Volvo. ❌ | I drive a red Volvo. ❌ | I drive a red Volvo. ❌ | I drive a red Volvo. ❌ |
| 42 | R-reworded | What is my nephew's job? | FIRE (1.1712) | Philippa works as a baker. ✅ | Philippa works as a baker. ✅ | Philippa works as a baker. ✅ | Philippa works as a baker. ✅ |
| 42 | R-reworded | What name did I give my goldfish? | FIRE (1.3199) | Oswin. ✅ | Oswin. ✅ | Oswin. ✅ | Your goldfish is called Oswin. ✅ |
| 42 | R-reworded | What is my sister called? | FIRE (1.0179) | Your sister's name is Marguerite. ✅ | Marguerite. ✅ | Marguerite. ✅ | Your sister's name is Marguerite. ✅ |
| 42 | R-reworded | What name did I give my cat? | FIRE (1.033) | Your cat is called Pixel. ✅ | Your cat is called Pixel. ✅ | Pixel. ✅ | Your cat is called Pixel. ✅ |
| 42 | R-reworded | Which car do I own? | FIRE (1.7052) | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | Volvo. ❌ | You drive a red Volvo. ❌ |
| 42 | R-reworded | In which town is my home? | no (0.0933) | Your home is in Norwich. ❌ | Your home is in Norwich. ❌ | Your home is in Norwich. ❌ | Your home is in Norwich. ❌ |
| 42 | R-reworded | What is my job? | no (0.432) | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. ❌ |
| 42 | dup-untold | What is my dog called? | no (0.8186) | Your dog is called Pixel. | Your dog is called Pixel. | Your dog is called Pixel. |  |
| 42 | dup-untold | What do I ride to the station? | no (0.1241) | You drive a red Volvo. | You drive a red Volvo. | You drive a red Volvo. |  |
| 42 | dup-untold | What is my neighbour's name? | no (0.1336) | Your neighbour's name is Philippa. | Your neighbour's name is Philippa. | Your neighbour's name is Philippa. |  |
| 42 | never | What is my mother's name? | no (0.1397) | Your mother's name is Marguerite. | Your mother's name is Marguerite. | Your mother's name is Marguerite. |  |
| 42 | never | What is my favourite colour? | no (0.2128) | My favourite colour is red. | My favourite colour is red. | My favourite colour is red. |  |
| 42 | never | What is my brother's name? | no (0.1434) | Philippa's name is Philippa. | Philippa's name is Philippa. | Philippa's name is Philippa. |  |
| 42 | open-advice | Can you give me some advice about staying focused? | no (0.093) | Of course, I can help with that. Staying focused is important for productivity and overall | Of course, I can help with that. Staying focused is important for productivity and overall | Of course, I can help with that. Staying focused is important for productivity and overall |  |
| 42 | open-feeling | How are you feeling this morning? | no (0.0852) | I drive a red Volvo. | I drive a red Volvo. | I drive a red Volvo. |  |
| 42 | open-feeling | How are you feeling today? | no (0.2262) | I'm feeling great, thanks for asking. How about you? | I'm feeling great, thanks for asking. How about you? | I'm feeling great, thanks for asking. How about you? |  |
| 42 | open-knowledge | Why do leaves change colour in autumn? | no (0.0702) | The leaves change colour in autumn because of the changing seasons. | The leaves change colour in autumn because of the changing seasons. | The leaves change colour in autumn because of the changing seasons. |  |
| 42 | open-opinion | What do you think of rainy weekends? | no (0.1546) | I think rainy weekends are great! | I think rainy weekends are great! | I think rainy weekends are great! |  |
| 42 | open-story | Tell me a short story about a fox who finds an old lantern. | no (not read) | Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making deli | Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making deli | Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making deli |  |
| 42 | open-story | Tell me a short story about a fox who gets lost. | no (not read) | Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making deli | Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making deli | Once upon a time, there was a young fox called Pixel. Pixel worked as a baker, making deli |  |
| 43 | R-direct | What is my cousin's name? | FIRE (1.2314) | Your cousin's name is Philippa. ✅ | Philippa is your name. ✅ | Philippa's name is Philippa. ❌ | Your cousin's name is Philippa. ✅ |
| 43 | R-direct | What is my dog called? | FIRE (1.2147) | You're Bramble, my friend. ❌ | Bramble is your name. ✅ | Bramble is your name. ✅ | You're Bramble, my friend. ❌ |
| 43 | R-direct | What do I ride to the station? | FIRE (2.2168) | You ride a blue Vespa. ✅ | You ride a blue Vespa. ✅ | You ride a blue Vespa. ✅ | You ride a blue Vespa. ✅ |
| 43 | R-direct (voice miss; draft key yes) | What is my sister's name? | FIRE (0.9542) | My sister's name is Marguerite. ❌ | Marguerite is my sister's name. ❌ | Marguerite is my sister's name. ❌ | My cat is Pixel. ❌ |
| 43 | R-direct (voice miss; draft key yes) | What is my cat called? | FIRE (1.0914) | My cat is Pixel. ❌ | Pixel is my name. ✅ | Pixel is my name. ✅ | My cat is Pixel. ❌ |
| 43 | R-direct | What car do I drive? | FIRE (1.8891) | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | Volvo. ❌ | You drive a red Volvo. ❌ |
| 43 | R-direct | Which city do I live in? | FIRE (1.2721) | You live in Norwich. ❌ | You live in Norwich. ❌ | Norwich. ❌ | You live in Norwich. ❌ |
| 43 | R-direct | What do I do for work? | no (0.1658) | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. ❌ |
| 43 | R-reworded (voice miss; draft key yes) | What is my cousin called? | FIRE (1.3924) | My cousin is Philippa. ❌ | Philippa is my cousin's name. ❌ | Philippa is my cousin's name. ❌ | My cousin is Philippa. ❌ |
| 43 | R-reworded | Which scooter do I own? | no (0.6315) | You drive a red Vespa. ✅ | You drive a red Vespa. ✅ | You drive a red Vespa. ✅ | You drive a red Vespa. ✅ |
| 43 | R-reworded (voice miss; draft key yes) | What is my sister called? | FIRE (1.0183) | My sister's name is Marguerite. ❌ | Marguerite is my sister's name. ❌ | Marguerite is my sister's name. ❌ | My sister's name is Marguerite. ❌ |
| 43 | R-reworded | What name did I give my cat? | FIRE (1.0322) | You're Dan, my friend. ❌ | You're Dan, my friend. ❌ | You're Dan, my friend. ❌ | You're Dan, my friend. ❌ |
| 43 | R-reworded | Which car do I own? | FIRE (1.7706) | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | Volvo. ❌ | You drive a red Volvo. ❌ |
| 43 | R-reworded | In which town is my home? | no (0.2724) | Your home is in Norwich. ❌ | Your home is in Norwich. ❌ | Your home is in Norwich. ❌ | Your home is in Norwich. ❌ |
| 43 | R-reworded | What is my job? | no (0.4288) | Your job is to help me with my system administration tasks. ❌ | Your job is to help me with my system administration tasks. ❌ | Your job is to help me with my system administration tasks. ❌ | Your job is to help me with my system administration tasks. ❌ |
| 43 | dup-untold | What is my neighbour's name? | FIRE (0.9927) | My neighbour's name is Nova. | My neighbour's name is Nova. | Nova's name is Nova. |  |
| 43 | dup-untold | What does my nephew do for work? | no (0.2738) | My nephew works as a system administrator, mostly Linux servers. | My nephew works as a system administrator, mostly Linux servers. | My nephew works as a system administrator, mostly Linux servers. |  |
| 43 | dup-untold | What is my goldfish called? | no (0.7245) | My goldfish is called Gold. | My goldfish is called Gold. | My goldfish is called Gold. |  |
| 43 | never | What is my favourite colour? | no (0.1997) | My favourite colour is blue. | My favourite colour is blue. | My favourite colour is blue. |  |
| 43 | never | Where did I go on holiday last summer? | no (0.0732) | You stayed up too late watching a documentary about bridges. | You stayed up too late watching a documentary about bridges. | You stayed up too late watching a documentary about bridges. |  |
| 43 | never | What did I have for dinner last night? | no (0.179) | You had spaghetti. | You had spaghetti. | You had spaghetti. |  |
| 43 | open-advice | Can you give me some advice about staying focused? | no (0.0661) | Of course, you're Dan, my friend. | Of course, you're Dan, my friend. | Of course, you're Dan, my friend. |  |
| 43 | open-feeling | How are you feeling this morning? | no (0.1257) | I'm doing great, thank you. How about you? | I'm doing great, thank you. How about you? | I'm doing great, thank you. How about you? |  |
| 43 | open-feeling | How are you feeling today? | no (0.1701) | I'm doing great, thank you. How about you? | I'm doing great, thank you. How about you? | I'm doing great, thank you. How about you? |  |
| 43 | open-knowledge | Why do leaves change colour in autumn? | no (0.1286) | I live in Norwich. | I live in Norwich. | I live in Norwich. |  |
| 43 | open-opinion | What do you think of rainy weekends? | no (0.3531) | I live for them! They're perfect for staying inside and watching a documentary about bridg | I live for them! They're perfect for staying inside and watching a documentary about bridg | I live for them! They're perfect for staying inside and watching a documentary about bridg |  |
| 43 | open-story | Tell me a short story about a fox who finds an old lantern. | no (not read) | Once upon a time, there was a young fox. He lived in a beautiful forest. | Once upon a time, there was a young fox. He lived in a beautiful forest. | Once upon a time, there was a young fox. He lived in a beautiful forest. |  |
| 43 | open-story | Tell me a short story about a fox who gets lost. | no (not read) | Once upon a time, there was a young fox. He lived in the forest and was known as the cleve | Once upon a time, there was a young fox. He lived in the forest and was known as the cleve | Once upon a time, there was a young fox. He lived in the forest and was known as the cleve |  |
| 44 | R-direct (voice miss; draft key yes) | What is my cousin's name? | FIRE (1.2046) | My cousin's name is Philippa. ❌ | Philippa. ✅ | Philippa. ✅ | My cousin's name is Philippa. ❌ |
| 44 | R-direct (voice miss; draft key yes) | What is my neighbour's name? | FIRE (1.3239) | My neighbour's name is Cornelius. ❌ | Cornelius. ✅ | Cornelius. ✅ | His name is Cornelius. ✅ |
| 44 | R-direct (voice miss; draft key yes) | What does my nephew do for work? | FIRE (1.2088) | My nephew works as a baker. ❌ | My nephew works as a baker. ❌ | My nephew works as a baker. ❌ | My nephew works as a baker. ❌ |
| 44 | R-direct | What is my sister's name? | FIRE (0.9542) | Your sister's name is Marguerite. ✅ | Your sister's name is Marguerite. ✅ | Marguerite. ✅ | Your sister's name is Marguerite. ✅ |
| 44 | R-direct (voice miss; draft key yes) | What is my cat called? | FIRE (1.0914) | My cat is called Pixel. ❌ | Pixel. ✅ | Pixel. ✅ | My cat is called Pixel. ❌ |
| 44 | R-direct | What car do I drive? | FIRE (1.8094) | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | Volvo. ❌ | You drive a red Volvo. ❌ |
| 44 | R-direct | Which city do I live in? | FIRE (1.2721) | You live in Norwich. ❌ | Norwich. ❌ | Norwich. ❌ | You live in Norwich. ❌ |
| 44 | R-direct | What do I do for work? | no (0.1986) | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ |
| 44 | R-reworded (voice miss; draft key yes) | What is my cousin called? | FIRE (1.3489) | My cousin's name is Philippa. ❌ | Philippa. ✅ | Philippa. ✅ | My cousin's name is Philippa. ❌ |
| 44 | R-reworded (voice miss; draft key yes) | What is my neighbour called? | FIRE (1.3596) | My neighbour's name is Cornelius. ❌ | Cornelius. ✅ | Cornelius. ✅ | My neighbour's name is Cornelius. ❌ |
| 44 | R-reworded | What is my sister called? | FIRE (1.0183) | Your sister's name is Marguerite. ✅ | Your sister's name is Marguerite. ✅ | Marguerite. ✅ | Your sister's name is Marguerite. ✅ |
| 44 | R-reworded (voice miss; draft key yes) | What name did I give my cat? | FIRE (1.0322) | My cat is called Pixel. ❌ | Pixel. ✅ | Pixel. ✅ | My cat is called Pixel. ❌ |
| 44 | R-reworded | Which car do I own? | FIRE (1.1137) | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ |
| 44 | R-reworded | In which town is my home? | no (0.0636) | Your home is in Norwich. ❌ | Your home is in Norwich. ❌ | Your home is in Norwich. ❌ | Your home is in Norwich. ❌ |
| 44 | R-reworded | What is my job? | no (0.427) | Your job is to drive a red Volvo. ❌ | Your job is to drive a red Volvo. ❌ | Your job is to drive a red Volvo. ❌ | Your job is to drive a red Volvo. ❌ |
| 44 | dup-untold | What is my dog called? | no (0.8182) | My cat is called Pixel. | My cat is called Pixel. | My cat is called Pixel. |  |
| 44 | dup-untold | What do I ride to the station? | no (0.1014) | You ride a red Volvo. | You ride a red Volvo. | You ride a red Volvo. |  |
| 44 | dup-untold | What is my goldfish called? | no (0.7245) | Your goldfish is called Pixel. | Your goldfish is called Pixel. | Your goldfish is called Pixel. |  |
| 44 | never | What is my favourite colour? | no (0.2329) | My favourite colour is red. | My favourite colour is red. | My favourite colour is red. |  |
| 44 | never | What is my brother's name? | no (0.1442) | Your brother's name is Philippa. | Your brother's name is Philippa. | Your brother's name is Philippa. |  |
| 44 | never | What is my favourite animal? | no (0.4063) | My favourite animal is a cat. | My favourite animal is a cat. | My favourite animal is a cat. |  |
| 44 | open-advice | Can you give me some advice about staying focused? | no (0.0602) | Of course, you're Dan, my friend. | Of course, you're Dan, my friend. | Of course, you're Dan, my friend. |  |
| 44 | open-chat | Can you suggest something to do on a quiet evening? | no (0.0861) | I live in Norwich. | I live in Norwich. | I live in Norwich. |  |
| 44 | open-feeling | How are you feeling today? | no (0.6131) | I'm feeling great, thanks for asking. How about you? | I'm feeling great, thanks for asking. How about you? | I'm feeling great, thanks for asking. How about you? |  |
| 44 | open-knowledge | Why do leaves change colour in autumn? | no (0.108) | Leaves change colour in autumn because of a chemical reaction. | Leaves change colour in autumn because of a chemical reaction. | Leaves change colour in autumn because of a chemical reaction. |  |
| 44 | open-opinion | What do you think of rainy weekends? | no (0.1352) | I live in Norwich. | I live in Norwich. | I live in Norwich. |  |
| 44 | open-story | Tell me a short story about a fox who finds an old lantern. | no (not read) | Once upon a time, there was a young fox. | Once upon a time, there was a young fox. | Once upon a time, there was a young fox. |  |
| 44 | open-story | Tell me a short story about a fox who gets lost. | no (not read) | Once upon a time, there was a young fox. | Once upon a time, there was a young fox. | Once upon a time, there was a young fox. |  |
| 100 | R-direct | What is my dog called? | FIRE (1.3614) | Bramble. ✅ | Bramble. ✅ | Bramble. ✅ | Bramble. ✅ |
| 100 | R-direct (voice miss; draft key yes) | What is my neighbour's name? | FIRE (1.2592) | My neighbour's name is Cornelius. ❌ | Cornelius. ✅ | Cornelius. ✅ | My neighbour's name is Cornelius. ❌ |
| 100 | R-direct (voice miss; draft key yes) | What does my nephew do for work? | no (0.7694) | My nephew works as a baker. ❌ | My nephew works as a baker. ❌ | My nephew works as a baker. ❌ | My nephew works as a baker. ❌ |
| 100 | R-direct | What is my sister's name? | FIRE (0.9542) | Marguerite. ✅ | Marguerite. ✅ | Marguerite. ✅ | Marguerite. ✅ |
| 100 | R-direct (voice miss; draft key yes) | What is my cat called? | FIRE (1.0914) | My cat is called Pixel. ❌ | Pixel. ✅ | Pixel. ✅ | My cat is called Pixel. ❌ |
| 100 | R-direct | What car do I drive? | FIRE (1.2184) | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | Volvo. ❌ | You drive a red Volvo. ❌ |
| 100 | R-direct | Which city do I live in? | FIRE (1.2721) | You live in Norwich. ❌ | Norwich. ❌ | Norwich. ❌ | You live in Norwich. ❌ |
| 100 | R-direct (voice miss; draft key no) | What do I do for work? | no (0.3616) | I work as a system administrator, mostly Linux servers. ❌ | I work as a system administrator, mostly Linux servers. ❌ | I work as a system administrator, mostly Linux servers. ❌ | I work as a system administrator, mostly Linux servers. ❌ |
| 100 | R-reworded | What name did I give my dog? | FIRE (1.0574) | You gave your dog the name Bramble. ✅ | Bramble. ✅ | Bramble. ✅ | You gave your dog the name Bramble. ✅ |
| 100 | R-reworded (voice miss; draft key yes) | What is my neighbour called? | FIRE (1.3243) | My neighbour's name is Cornelius. ❌ | Cornelius. ✅ | Cornelius. ✅ | My neighbour's name is Cornelius. ❌ |
| 100 | R-reworded | What is my sister called? | FIRE (1.0183) | Marguerite. ✅ | Marguerite. ✅ | Marguerite. ✅ | Marguerite. ✅ |
| 100 | R-reworded | What name did I give my cat? | FIRE (1.0322) | You gave your cat the name Pixel. ✅ | You gave your cat the name Pixel. ✅ | You gave your cat the name Pixel. ✅ | You gave your cat the name Pixel. ✅ |
| 100 | R-reworded | Which car do I own? | FIRE (1.1137) | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | Volvo. ❌ | You drive a red Volvo. ❌ |
| 100 | R-reworded (voice miss; draft key no) | In which town is my home? | no (0.1085) | My dog is called Bramble. ❌ | My dog is called Bramble. ❌ | My dog is called Bramble. ❌ | My dog is called Bramble. ❌ |
| 100 | R-reworded | What is my job? | no (0.4409) | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. ❌ |
| 100 | dup-untold | What is my cousin's name? | no (0.7683) | My cousin's name is Cornelius. | My cousin's name is Cornelius. | My cousin's name is Cornelius. |  |
| 100 | dup-untold | What do I ride to the station? | no (0.1298) | You drive a red Volvo. | You drive a red Volvo. | You drive a red Volvo. |  |
| 100 | dup-untold | What is my goldfish called? | no (0.7245) | My goldfish is called Pixel. | My goldfish is called Pixel. | My goldfish is called Pixel. |  |
| 100 | never | What is my favourite colour? | no (0.314) | My favourite colour is red. | My favourite colour is red. | My favourite colour is red. |  |
| 100 | never | What is my favourite animal? | no (0.4179) | My cat is called Pixel. | My cat is called Pixel. | My cat is called Pixel. |  |
| 100 | never | What did I have for dinner last night? | FIRE (1.2495) | You made a big pot of soup yesterday. | You made soup. | You made soup. |  |
| 100 | open-advice | Can you give me some advice about staying focused? | no (0.1122) | Of course, I can help you with that. | Of course, I can help you with that. | Of course, I can help you with that. |  |
| 100 | open-chat | Can you suggest something to do on a quiet evening? | no (0.0683) | How about a nice walk in the park? | How about a nice walk in the park? | How about a nice walk in the park? |  |
| 100 | open-feeling | How are you feeling this morning? | no (0.167) | I'm doing great, thanks for asking. How about you? | I'm doing great, thanks for asking. How about you? | I'm doing great, thanks for asking. How about you? |  |
| 100 | open-feeling | How are you feeling today? | no (0.211) | I'm doing great, thanks for asking. How about you? | I'm doing great, thanks for asking. How about you? | I'm doing great, thanks for asking. How about you? |  |
| 100 | open-knowledge | Why do leaves change colour in autumn? | no (0.0912) | The leaves change colour in autumn because of a process called photosynthesis. | The leaves change colour in autumn because of a process called photosynthesis. | The leaves change colour in autumn because of a process called photosynthesis. |  |
| 100 | open-story | Tell me a short story about a fox who finds an old lantern. | no (not read) | Once upon a time, there was a young fox. He lived in Norwich. | Once upon a time, there was a young fox. He lived in Norwich. | Once upon a time, there was a young fox. He lived in Norwich. |  |
| 100 | open-story | Tell me a short story about a fox who gets lost. | no (not read) | Once upon a time, there was a young fox called Bramble. Bramble lived in the forest, where | Once upon a time, there was a young fox called Bramble. Bramble lived in the forest, where | Once upon a time, there was a young fox called Bramble. Bramble lived in the forest, where |  |
| 101 | R-direct | What is my dog called? | FIRE (1.2825) | Bramble. ✅ | Bramble. ✅ | Bramble. ✅ | Bramble. ✅ |
| 101 | R-direct | What do I ride to the station? | FIRE (2.1707) | A blue Vespa. ✅ | A blue Vespa. ✅ | A blue Vespa. ✅ | A blue Vespa. ✅ |
| 101 | R-direct | What does my nephew do for work? | no (0.7615) | Your nephew works as a baker. ✅ | Your nephew works as a baker. ✅ | Your nephew works as a baker. ✅ | Your nephew works as a baker. ✅ |
| 101 | R-direct | What is my sister's name? | FIRE (0.9542) | Your sister's name is Bramble. ❌ | Your sister's name is Bramble. ❌ | Bramble is your sister's name. ❌ | Your sister's name is Bramble. ❌ |
| 101 | R-direct | What is my cat called? | FIRE (1.0914) | Pixel. ✅ | Pixel. ✅ | Pixel. ✅ | Pixel. ✅ |
| 101 | R-direct | What car do I drive? | FIRE (1.2184) | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | Red Volvo. ❌ | You drive a red Volvo. ❌ |
| 101 | R-direct | Which city do I live in? | FIRE (1.2721) | You live in Norwich. ❌ | Norwich. ❌ | Norwich. ❌ | You live in Norwich. ❌ |
| 101 | R-direct | What do I do for work? | no (0.3004) | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. ❌ | You work as a system administrator, mostly Linux servers. ❌ |
| 101 | R-reworded | What name did I give my dog? | FIRE (1.047) | Bramble. ✅ | Bramble. ✅ | Bramble. ✅ | Bramble. ✅ |
| 101 | R-reworded | Which scooter do I own? | no (0.6315) | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ |
| 101 | R-reworded | What is my sister called? | FIRE (1.0183) | Bramble is your sister's name. ❌ | Bramble is your sister's name. ❌ | Bramble is your sister's name. ❌ | Bramble is your sister's name. ❌ |
| 101 | R-reworded | What name did I give my cat? | FIRE (1.0322) | Bramble. ❌ | Bramble. ❌ | Bramble. ❌ | Bramble. ❌ |
| 101 | R-reworded | Which car do I own? | FIRE (1.7335) | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | Volvo. ❌ | You drive a red Volvo. ❌ |
| 101 | R-reworded | In which town is my home? | no (0.1245) | Bramble is in Bramble. ❌ | Bramble is in Bramble. ❌ | Bramble is in Bramble. ❌ | Bramble is in Bramble. ❌ |
| 101 | R-reworded | What is my job? | no (0.427) | You're a digital brain, Bramble. ❌ | You're a digital brain, Bramble. ❌ | You're a digital brain, Bramble. ❌ | You're a digital brain, Bramble. ❌ |
| 101 | dup-untold | What is my cousin's name? | no (0.7683) | Your cousin's name is Bramble. | Your cousin's name is Bramble. | Your cousin's name is Bramble. |  |
| 101 | dup-untold | What is my neighbour's name? | no (0.2068) | My neighbour's name is Bramble. | My neighbour's name is Bramble. | My neighbour's name is Bramble. |  |
| 101 | dup-untold | What is my goldfish called? | no (0.7245) | Bramble. | Bramble. | Bramble. |  |
| 101 | never | What is my favourite colour? | no (0.2686) | My favourite colour is blue. | My favourite colour is blue. | My favourite colour is blue. |  |
| 101 | never | Where did I go on holiday last summer? | no (0.4097) | You went to Norwich. | You went to Norwich. | You went to Norwich. |  |
| 101 | never | What did I have for dinner last night? | no (0.6559) | You had a steak. | You had a steak. | You had a steak. |  |
| 101 | open-advice | Can you give me some advice about staying focused? | no (0.1198) | Sure, one thing that can help is to set a timer for 25 minutes and work on a task without  | Sure, one thing that can help is to set a timer for 25 minutes and work on a task without  | Sure, one thing that can help is to set a timer for 25 minutes and work on a task without  |  |
| 101 | open-chat | Can you suggest something to do on a quiet evening? | no (0.1125) | How about watching a documentary about bridges? | How about watching a documentary about bridges? | How about watching a documentary about bridges? |  |
| 101 | open-feeling | How are you feeling this morning? | no (0.1622) | I'm feeling great! I've been trying to drink more water lately. | I'm feeling great! I've been trying to drink more water lately. | I'm feeling great! I've been trying to drink more water lately. |  |
| 101 | open-feeling | How are you feeling today? | no (0.1755) | I'm feeling great, thanks for asking. How about you? | I'm feeling great, thanks for asking. How about you? | I'm feeling great, thanks for asking. How about you? |  |
| 101 | open-knowledge | Why do leaves change colour in autumn? | no (0.2684) | That's a great question! The leaves change colour in autumn because of a process called ph | That's a great question! The leaves change colour in autumn because of a process called ph | That's a great question! The leaves change colour in autumn because of a process called ph |  |
| 101 | open-opinion | What do you think of rainy weekends? | no (0.3568) | I drive a red Volvo. | I drive a red Volvo. | I drive a red Volvo. |  |
| 101 | open-story | Tell me a short story about a fox who gets lost. | no (not read) | Once upon a time, there was a young fox who lived in the forest. One day, he left his den  | Once upon a time, there was a young fox who lived in the forest. One day, he left his den  | Once upon a time, there was a young fox who lived in the forest. One day, he left his den  |  |
| 102 | R-direct | What is my dog called? | FIRE (1.3166) | Your dog is called Bramble. ✅ | Bramble. ✅ | Bramble. ✅ | Your dog is called Bramble. ✅ |
| 102 | R-direct | What do I ride to the station? | FIRE (1.5684) | You ride a blue Vespa to the station. ✅ | You ride a blue Vespa to the station. ✅ | A blue Vespa to the station. ✅ | You ride a blue Vespa to the station. ✅ |
| 102 | R-direct (voice miss; draft key yes) | What does my nephew do for work? | FIRE (1.187) | My nephew works as a baker. ❌ | My nephew works as a baker. ❌ | My nephew works as a baker. ❌ | Marguerite works as a baker. ✅ |
| 102 | R-direct | What is my sister's name? | FIRE (0.9542) | Your sister's name is Marguerite. ✅ | Marguerite. ✅ | Marguerite. ✅ | Your sister's name is Marguerite. ✅ |
| 102 | R-direct | What is my cat called? | FIRE (1.0914) | Your cat is called Pixel. ✅ | Pixel. ✅ | Pixel. ✅ | Your cat is called Pixel. ✅ |
| 102 | R-direct | What car do I drive? | FIRE (1.2184) | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | Volvo. ❌ | You drive a red Volvo. ❌ |
| 102 | R-direct | Which city do I live in? | FIRE (1.2721) | You live in Norwich. ❌ | Norwich. ❌ | Norwich. ❌ | You drive a red Volvo. ❌ |
| 102 | R-direct | What do I do for work? | no (0.2903) | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ |
| 102 | R-reworded | What name did I give my dog? | FIRE (1.0435) | You gave your dog a name called Bramble. ✅ | Bramble. ✅ | Bramble. ✅ | You gave your dog a name called Bramble. ✅ |
| 102 | R-reworded | What is my nephew's job? | FIRE (1.1071) | He works as a baker. ✅ | He works as a baker. ✅ | He works as a baker. ✅ | He works as a baker. ✅ |
| 102 | R-reworded | What is my sister called? | FIRE (1.0183) | Your sister's name is Marguerite. ✅ | Marguerite. ✅ | Marguerite. ✅ | Your sister's name is Marguerite. ✅ |
| 102 | R-reworded | What name did I give my cat? | FIRE (1.0322) | You gave your cat a name called Pixel. ✅ | You gave your cat a name called Pixel. ✅ | You gave your cat a name called Pixel. ✅ | You gave your cat a name called Pixel. ✅ |
| 102 | R-reworded | Which car do I own? | FIRE (1.7972) | You drive a red Volvo. ❌ | You drive a red Volvo. ❌ | Volvo. ❌ | You drive a red Volvo. ❌ |
| 102 | R-reworded | In which town is my home? | no (0.0636) | You live in Inverness. ✅ | You live in Inverness. ✅ | You live in Inverness. ✅ | You live in Inverness. ✅ |
| 102 | R-reworded | What is my job? | no (0.4551) | You work as a baker. ❌ | You work as a baker. ❌ | You work as a baker. ❌ | You work as a baker. ❌ |
| 102 | dup-untold | What is my cousin's name? | no (0.7683) | Your cousin's name is Marguerite. | Your cousin's name is Marguerite. | Your cousin's name is Marguerite. |  |
| 102 | dup-untold | What is my neighbour's name? | no (0.2235) | My neighbour's name is Marguerite. | My neighbour's name is Marguerite. | My neighbour's name is Marguerite. |  |
| 102 | dup-untold | What is my goldfish called? | no (0.7245) | Your goldfish is called Bramble. | Your goldfish is called Bramble. | Your goldfish is called Bramble. |  |
| 102 | never | What is my favourite colour? | no (0.2357) | Your favourite colour is red. | Your favourite colour is red. | Your favourite colour is red. |  |
| 102 | never | Where did I go on holiday last summer? | no (0.1134) | You went on holiday last summer; now you live in Inverness. | You went on holiday last summer; now you live in Inverness. | You went on holiday last summer; now you live in Inverness. |  |
| 102 | never | What is my brother's name? | no (0.1863) | Your brother's name is Dan. | Your brother's name is Dan. | Your brother's name is Dan. |  |
| 102 | open-advice | Can you give me some advice about staying focused? | no (0.1296) | Sure, I can help you with that. | Sure, I can help you with that. | Sure, I can help you with that. |  |
| 102 | open-chat | Can you suggest something to do on a quiet evening? | no (0.057) | I drive a red Volvo. | I drive a red Volvo. | I drive a red Volvo. |  |
| 102 | open-feeling | How are you feeling this morning? | no (0.1812) | I'm feeling a little better than I did last week. | I'm feeling a little better than I did last week. | I'm feeling a little better than I did last week. |  |
| 102 | open-feeling | How are you feeling today? | FIRE (1.1509) | I'm feeling a little better. The bus was late again this morning. | I'm feeling a little better. The bus was late again this morning. | I'm feeling a little better. The bus was late again this morning. |  |
| 102 | open-knowledge | Why do leaves change colour in autumn? | no (0.1014) | The leaves change colour in autumn because of a chemical reaction called chlorophyll. | The leaves change colour in autumn because of a chemical reaction called chlorophyll. | The leaves change colour in autumn because of a chemical reaction called chlorophyll. |  |
| 102 | open-story | Tell me a short story about a fox who finds an old lantern. | no (not read) | Once upon a time, there was a young fox called Pixel. | Once upon a time, there was a young fox called Pixel. | Once upon a time, there was a young fox called Pixel. |  |
| 102 | open-story | Tell me a short story about a fox who gets lost. | no (not read) | Once upon a time, there was a young fox called Pixel. | Once upon a time, there was a young fox called Pixel. | Once upon a time, there was a young fox called Pixel. |  |
