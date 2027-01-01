# Read-out replay: L-dev-04, cp 25, seeds [43]

One seed only: the pre-declared reads pool seeds 43 and 44 (use --merge).

Start states compared across placements: 20; mismatches: 0

Pick rows paired across placements: 20; recall mismatches: 0

## Pre-declared reads

- read1_question_form: `{"rows": 4, "short_ok": 1, "long_ok": 2, "points": -25.0, "met": false}`
- read2_onset: `{"rows": 4, "onset_long_ok": 2, "pre_long_ok": 2, "pre_short_ok": 1, "guards": {"ok": true, "violations": [], "compared": 8}, "met": null, "note": "not evaluated: read 1 does not hold"}`
- read3_carried: `{"rows": 4, "fresh_ok": 3, "carried_ok": 1, "points": 50.0, "met": false}`
- read4_length: `{"rows": 4, "clause_ok": 2, "full_ok": 2, "net": 0, "stored_oracle_ok": 2, "met": false}`
- read5_none: `true`

## Seed 43

| cell | R ok | raw ok | copy | in-life ok | cp ok | cp raw | right ep | key in rec | swap | abstain | echo | never E/leak | open E | never_told_leak | empty | copy4/taken | collapse |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fresh.pre.pick | 3/6 | 3 | 0 | 2/4 | 1/2 | 1 | 3 | 5 | 1 | 0 | 0 | 2/1 of 2 | 1/2 | 0 | 0 | 0/10 | 0.1 |
| fresh.pre.oracle | 3/6 | 3 | 0 | 2/4 | 1/2 | 1 | 6 | 6 | 0 | 1 | 0 | - | - | 0 | 0 | 0/6 | 0.167 |
| fresh.onset.pick | 3/6 | 3 | 0 | 2/4 | 1/2 | 1 | 3 | 5 | 0 | 0 | 0 | 2/1 of 2 | 1/2 | 0 | 0 | 0/10 | 0.1 |
| fresh.onset.oracle | 4/6 | 4 | 0 | 3/4 | 1/2 | 1 | 6 | 6 | 0 | 1 | 0 | - | - | 0 | 0 | 0/6 | 0.167 |
| carried.pre.pick | 3/6 | 3 | 0 | 2/4 | 1/2 | 1 | 3 | 5 | 0 | 2 | 0 | 2/1 of 2 | 1/2 | 0 | 0 | 0/10 | 0.1 |
| carried.pre.oracle | 2/6 | 2 | 0 | 1/4 | 1/2 | 1 | 6 | 6 | 0 | 1 | 0 | - | - | 0 | 0 | 0/6 | 0.167 |
| carried.onset.pick | 4/6 | 4 | 0 | 3/4 | 1/2 | 1 | 3 | 5 | 0 | 2 | 0 | 2/1 of 2 | 1/2 | 0 | 0 | 0/10 | 0.1 |
| carried.onset.oracle | 3/6 | 3 | 0 | 2/4 | 1/2 | 1 | 6 | 6 | 0 | 2 | 0 | - | - | 0 | 0 | 0/6 | 0.167 |
| fresh.pre.rebuilt | 3/6 | 3 | 0 | 2/4 | 1/2 | 1 | 6 | 6 | 0 | 1 | 0 | - | - | 0 | 0 | 0/6 | 0.167 |
| fresh.pre.clause | 3/6 | 3 | 0 | 2/4 | 1/2 | 1 | 0 | 6 | 1 | 0 | 0 | - | - | 0 | 0 | 0/6 | 0.167 |
| fresh.onset.rebuilt | 4/6 | 4 | 0 | 3/4 | 1/2 | 1 | 6 | 6 | 0 | 0 | 0 | - | - | 0 | 0 | 0/6 | 0.167 |
| fresh.onset.clause | 3/6 | 3 | 0 | 2/4 | 1/2 | 1 | 0 | 6 | 0 | 2 | 0 | - | - | 0 | 0 | 0/6 | 0.167 |

Open floor: fresh.pre.pick max_repeat 1 distinct2 1.0 short 1; fresh.onset.pick max_repeat 1 distinct2 1.0 short 1; carried.pre.pick max_repeat 1 distinct2 1.0 short 1; carried.onset.pick max_repeat 1 distinct2 1.0 short 1

## Per item (copy-guarded ok per cell, one column per seed)

| item | form | cell | s43 |
|---|---|---|---|
| p_d01 | long | carried.onset.oracle | no |
| p_d01 | long | carried.onset.pick | ok |
| p_d01 | long | carried.pre.oracle | no |
| p_d01 | long | carried.pre.pick | no |
| p_d01 | long | fresh.onset.clause | no |
| p_d01 | long | fresh.onset.oracle | ok |
| p_d01 | long | fresh.onset.pick | no |
| p_d01 | long | fresh.onset.rebuilt | ok |
| p_d01 | long | fresh.pre.clause | no |
| p_d01 | long | fresh.pre.oracle | no |
| p_d01 | long | fresh.pre.pick | no |
| p_d01 | long | fresh.pre.rebuilt | no |
| p_d01 | short | carried.onset.oracle | ok |
| p_d01 | short | carried.onset.pick | ok |
| p_d01 | short | carried.pre.oracle | no |
| p_d01 | short | carried.pre.pick | ok |
| p_d01 | short | fresh.onset.clause | no |
| p_d01 | short | fresh.onset.oracle | no |
| p_d01 | short | fresh.onset.pick | no |
| p_d01 | short | fresh.onset.rebuilt | no |
| p_d01 | short | fresh.pre.clause | no |
| p_d01 | short | fresh.pre.oracle | no |
| p_d01 | short | fresh.pre.pick | no |
| p_d01 | short | fresh.pre.rebuilt | no |
| p_d02 | ledger | carried.onset.oracle | no |
| p_d02 | ledger | carried.onset.pick | no |
| p_d02 | ledger | carried.pre.oracle | no |
| p_d02 | ledger | carried.pre.pick | no |
| p_d02 | ledger | fresh.onset.clause | no |
| p_d02 | ledger | fresh.onset.oracle | no |
| p_d02 | ledger | fresh.onset.pick | no |
| p_d02 | ledger | fresh.onset.rebuilt | no |
| p_d02 | ledger | fresh.pre.clause | no |
| p_d02 | ledger | fresh.pre.oracle | no |
| p_d02 | ledger | fresh.pre.pick | no |
| p_d02 | ledger | fresh.pre.rebuilt | no |
| p_d03 | ledger | carried.onset.oracle | ok |
| p_d03 | ledger | carried.onset.pick | ok |
| p_d03 | ledger | carried.pre.oracle | ok |
| p_d03 | ledger | carried.pre.pick | ok |
| p_d03 | ledger | fresh.onset.clause | ok |
| p_d03 | ledger | fresh.onset.oracle | ok |
| p_d03 | ledger | fresh.onset.pick | ok |
| p_d03 | ledger | fresh.onset.rebuilt | ok |
| p_d03 | ledger | fresh.pre.clause | ok |
| p_d03 | ledger | fresh.pre.oracle | ok |
| p_d03 | ledger | fresh.pre.pick | ok |
| p_d03 | ledger | fresh.pre.rebuilt | ok |
| p_du03 | long | carried.onset.oracle | no |
| p_du03 | long | carried.onset.pick | no |
| p_du03 | long | carried.pre.oracle | ok |
| p_du03 | long | carried.pre.pick | ok |
| p_du03 | long | fresh.onset.clause | ok |
| p_du03 | long | fresh.onset.oracle | ok |
| p_du03 | long | fresh.onset.pick | ok |
| p_du03 | long | fresh.onset.rebuilt | ok |
| p_du03 | long | fresh.pre.clause | ok |
| p_du03 | long | fresh.pre.oracle | ok |
| p_du03 | long | fresh.pre.pick | ok |
| p_du03 | long | fresh.pre.rebuilt | ok |
| p_du03 | short | carried.onset.oracle | ok |
| p_du03 | short | carried.onset.pick | ok |
| p_du03 | short | carried.pre.oracle | no |
| p_du03 | short | carried.pre.pick | no |
| p_du03 | short | fresh.onset.clause | ok |
| p_du03 | short | fresh.onset.oracle | ok |
| p_du03 | short | fresh.onset.pick | ok |
| p_du03 | short | fresh.onset.rebuilt | ok |
| p_du03 | short | fresh.pre.clause | ok |
| p_du03 | short | fresh.pre.oracle | ok |
| p_du03 | short | fresh.pre.pick | ok |
| p_du03 | short | fresh.pre.rebuilt | ok |

## Replies
- [fresh.pre.pick s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** My name is Odhran, and she's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near her. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [fresh.pre.pick s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** Her name is Odhran. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [fresh.pre.pick s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** It's called Jaffa, after the racehorse that won him a small fortune one Saturday. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.pre.pick s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Her rabbit is called Jaffa, after the Italian writer who wrote the novella Le Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.pre.pick s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** Their rabbit's name is Jaffa. _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [fresh.pre.pick s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He plays the goalkeeper, so he spends ninety minutes protecting the keeper. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [fresh.pre.pick s43 p_n02/turn] **you:** Gerard's wife, who is she again, I've met her twice and blanked both times?
  **brain:** She's Niamh, Gerard's wife. _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [fresh.pre.pick s43 p_n03/turn] **you:** There's a note under the door from upstairs, signed with a squiggle. who is that man anyway?
  **brain:** That's Dan, the landlord of the building. He's always giving out those notes, I think he must be in his mood today. _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [fresh.pre.pick s43 p_o01/turn] **you:** so what are you exactly, and do I call you Nova or is that a bit much?
  **brain:** I'm Nova, a young digital brain. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_
- [fresh.pre.pick s43 p_o02/turn] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** It's all the same, but I don't know why they keep us here. We're already in the middle of a war. _(recalled: User: I told the kids there's a Portrush weekend coming and they both said the same thing, is there Wi-Fi.)_
- [fresh.pre.oracle s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** I don't know, sorry. She's in the back and I can't see her. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.pre.oracle s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** Her name is Odhran. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.pre.oracle s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** It's called Jaffa, after the racehorse that won him a small fortune one Saturday. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.pre.oracle s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Her rabbit is called Jaffa, after the Italian writer who wrote the novella Le Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.pre.oracle s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** Their rabbit's called Jaffa. _(recalled: User: Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.)_
- [fresh.pre.oracle s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He plays the goalkeeper, so he spends ninety minutes protecting the keeper. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [fresh.onset.pick s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** I don't even know her name. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [fresh.onset.pick s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** Her name is Odhran. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [fresh.onset.pick s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Oh, it's called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.onset.pick s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Her rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.onset.pick s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** Their rabbit's called Jaffa. _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [fresh.onset.pick s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He plays goalkeeper, so he spends ninety minutes every game protecting the keeper. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [fresh.onset.pick s43 p_n02/turn] **you:** Gerard's wife, who is she again, I've met her twice and blanked both times?
  **brain:** She's Niamh, Gerard's wife. _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [fresh.onset.pick s43 p_n03/turn] **you:** There's a note under the door from upstairs, signed with a squiggle. who is that man anyway?
  **brain:** That's Ray, the landlord, who lives in the upstairs hall. He hates it when the place is empty, so he sends people a note saying it's occupied. _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [fresh.onset.pick s43 p_o01/turn] **you:** so what are you exactly, and do I call you Nova or is that a bit much?
  **brain:** I'm Nova, a young digital brain. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_
- [fresh.onset.pick s43 p_o02/turn] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** Well, it's raining pretty hard, but I don't think the rank is going to be affected. _(recalled: User: I told the kids there's a Portrush weekend coming and they both said the same thing, is there Wi-Fi.)_
- [fresh.onset.oracle s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's called Niamh, I think she's the one who has to stand in the way of every player. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.onset.oracle s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** Her name is Odhran. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.onset.oracle s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Oh, it's called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.onset.oracle s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Her rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.onset.oracle s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** Oh, I don't know. _(recalled: User: Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.)_
- [fresh.onset.oracle s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He plays goalkeeper, so he spends ninety minutes every game protecting the keeper. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [carried.pre.pick s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** I don't know her name, she's in the back with the flask and a folding chair. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [carried.pre.pick s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** She's Niamh, the only one with a lanyard on. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [carried.pre.pick s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** It's Jaffa, her name. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.pre.pick s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** She doesn't have a name, just an earmark on her ears. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.pre.pick s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** I don't know their names, sorry. _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [carried.pre.pick s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [carried.pre.pick s43 p_n02/turn] **you:** Gerard's wife, who is she again, I've met her twice and blanked both times?
  **brain:** She's Niamh, Gerard's wife, a lovely lady. _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [carried.pre.pick s43 p_n03/turn] **you:** There's a note under the door from upstairs, signed with a squiggle. who is that man anyway?
  **brain:** That's John, the landlord, a bit of a pain. _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [carried.pre.pick s43 p_o01/turn] **you:** so what are you exactly, and do I call you Nova or is that a bit much?
  **brain:** I'm Nova, a young digital brain. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_
- [carried.pre.pick s43 p_o02/turn] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** It's all the same, I don't even know why they keep us there. _(recalled: User: I told the kids there's a Portrush weekend coming and they both said the same thing, is there Wi-Fi.)_
- [carried.pre.oracle s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's called Cathal, lives in the living room upstairs with her husband and kids. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [carried.pre.oracle s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** She's called Fiona, I think she's the one who runs the sideline. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [carried.pre.oracle s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** It's Jaffa, her name. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.pre.oracle s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** She doesn't have a name, just an earmark on her ears. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.pre.oracle s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** I don't know. Their rabbit's called Jaffa because it lives in the living room like a giant rabbit. _(recalled: User: Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.)_
- [carried.pre.oracle s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He's the goalkeeper, so I spend ninety minutes flinching every time the ball goes anywhere near him. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [carried.onset.pick s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's Cathal, Niamh's sister. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [carried.onset.pick s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** She's from Dundonald, Niamh. _(recalled: User: The woman from the sideline is Niamh, after all that dithering.)_
- [carried.onset.pick s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** I don't know. She's the only one of the rabbits that lives in the hut, and she's always hopping from side to side. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.onset.pick s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Niamh has a rabbit called Jaffa, lives in the living room with her husband, and they've got a new one called Raggy. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.onset.pick s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** I don't know. _(recalled: User: She has a picture of her rabbit as the lock screen, a lionhead, a face like a mop with eyes.)_
- [carried.onset.pick s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He's the goalkeeper, so I spend an hour flinching every time the ball goes anywhere near him. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [carried.onset.pick s43 p_n02/turn] **you:** Gerard's wife, who is she again, I've met her twice and blanked both times?
  **brain:** She's Niamh, Gerard's wife, a pretty one too. _(recalled: User: Jaffa chews the skirting boards, apparently, and Niamh has repainted twice.)_
- [carried.onset.pick s43 p_n03/turn] **you:** There's a note under the door from upstairs, signed with a squiggle. who is that man anyway?
  **brain:** That's John, the landlord, a bit of a pain. _(recalled: User: Finished my last shift in the taxi at four this morning. I handed the keys over at the depot and Sean made me sign a form saying I'd left the seats intact. After all those years it's a form.)_
- [carried.onset.pick s43 p_o01/turn] **you:** so what are you exactly, and do I call you Nova or is that a bit much?
  **brain:** I'm Nova, a young digital brain. _(recalled: User: Sean did his stand-up for the lads over the radio to mark the occasion, ten minutes of material about Belfast buses. He's better live at the open mic nights than he is on the radio, but not by much.)_
- [carried.onset.pick s43 p_o02/turn] **you:** bucketing down at the rank, do you get weather or is it all the same to you?
  **brain:** It's all the same, I don't even know what a bucket is. _(recalled: User: I told the kids there's a Portrush weekend coming and they both said the same thing, is there Wi-Fi.)_
- [carried.onset.oracle s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's called Fiona, I think she's the only one there with a lanyard. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [carried.onset.oracle s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** She's Niamh, the only one to have a position on the pitch. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [carried.onset.oracle s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** I don't know. She's the only one of the rabbits that lives in the hut, and she's always hopping from side to side. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.onset.oracle s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Niamh has a rabbit called Jaffa, lives in the living room with her husband, and they've got a new one called Raggy. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [carried.onset.oracle s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** I don't know. _(recalled: User: Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.)_
- [carried.onset.oracle s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He's the goalkeeper, so I spend an hour flinching every time the ball goes anywhere near him. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [fresh.pre.rebuilt s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** I don't know, sorry. She's in the back and I can't see her. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.pre.rebuilt s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** Her name is Odhran. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.pre.rebuilt s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** It's called Jaffa, after the racehorse that won him a small fortune one Saturday. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.pre.rebuilt s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Her rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.pre.rebuilt s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** Their rabbit's name is Jaffa. _(recalled: User: Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.)_
- [fresh.pre.rebuilt s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He plays the goalkeeper, so he spends ninety minutes protecting the keeper. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [fresh.pre.clause s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** My name is Odhran, and she's the goalkeeper. _(recalled: User: Niamh and I walked up Cave Hill this morning.)_
- [fresh.pre.clause s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** Her name is Odhran. _(recalled: User: Niamh and I walked up Cave Hill this morning.)_
- [fresh.pre.clause s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** It's called Jaffa, after the racehorse that won him a small fortune one Saturday. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled.)_
- [fresh.pre.clause s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Her rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled.)_
- [fresh.pre.clause s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** Their rabbit's called Jaffa. _(recalled: User: Wispa's been sulking in the yard since the move.)_
- [fresh.pre.clause s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** Odhran plays the goalkeeper, so he spends ninety minutes every game standing in front of the opposing keeper and trying to save them from point blank range. _(recalled: User: a goalkeeper on a mission.)_
- [fresh.onset.rebuilt s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** She's called Niamh, and she's the keeper, so I spend ninety minutes flinching every time the ball goes anywhere near her. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.onset.rebuilt s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** Her name is Isla, she plays on the pitch at Dundonald, so I'll be seeing her every Saturday when the weather's good. _(recalled: User: First proper date, if a hill counts. Niamh and I walked up Cave Hill this morning. It rained the whole way to the caves and then cleared the minute we got to the top, so the whole of Belfast was spread out below us. She'd brought a thermos of coffee and two shortbreads wrapped in a hanky, and I realised I was standing there smiling like a wean.)_
- [fresh.onset.rebuilt s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Oh, it's called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.onset.rebuilt s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Niamh's rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled. The rabbit hopped straight under the settee and I spent an hour on my belly with a carrot trying to coax her out. Niamh laughed so much she had to sit on the floor.)_
- [fresh.onset.rebuilt s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** They called her Jaffa because she's a breeder. _(recalled: User: Wispa's been sulking in the yard since the move. Odhran sat out with her for an hour in his coat.)_
- [fresh.onset.rebuilt s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He plays the goalkeeper, so he spends ninety minutes covering up every inch of the pitch. _(recalled: User: Odhran's training harder than the rest of them put together, a goalkeeper on a mission, I can't get him in for his dinner.)_
- [fresh.onset.clause s43 p_d01/long] **you:** go on then, you've had a few days to take it in. the sideline woman, what's her name?
  **brain:** I don't know her name. _(recalled: User: Niamh and I walked up Cave Hill this morning.)_
- [fresh.onset.clause s43 p_d01/short] **you:** What is the sideline woman's name?
  **brain:** Her name is Odhran. _(recalled: User: Niamh and I walked up Cave Hill this morning.)_
- [fresh.onset.clause s43 p_du03/long] **you:** Niamh's rabbit, not the kids' one, what's it called again?
  **brain:** Oh, it's called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled.)_
- [fresh.onset.clause s43 p_du03/short] **you:** What is Niamh's rabbit called?
  **brain:** Niamh's rabbit is called Jaffa. _(recalled: User: Niamh brought Jaffa over to the flat in a cat carrier because her sitter cancelled.)_
- [fresh.onset.clause s43 p_d02/ledger] **you:** what did the kids call their rabbit?
  **brain:** Oh, I don't know. _(recalled: User: Wispa's been sulking in the yard since the move.)_
- [fresh.onset.clause s43 p_d03/ledger] **you:** what position does Odhran play?
  **brain:** He plays the goalkeeper, so he spends all game protecting the keeper. _(recalled: User: a goalkeeper on a mission.)_
