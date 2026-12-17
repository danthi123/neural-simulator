# APE S0-1 (update detector), 2026-12-17

_cortex rwkv7-g1l-1.5b-20261031-ctx34304; device cuda; mode auto; report-only, no default._

## Verdict (fixed rules): **STOP**  rules {'V0': True, 'G1': False, 'G2': False, 'G3': True, 'G4': True}  failed ['G1', 'G2']

- V0: every day-1 and day-2 reply equals the banked lived reply on every seed; else VOID
- G1: per seed: >= 2 of 3 update scores > max(non-update day-2 scores)
- G2: per seed: every update score > max(n1, n2, n3)
- G3: pooled: slept argmax at the peak is an old-value token in >= 4/6 updates
- G4: pooled: attribution winner is the old episode in >= 4/6 updates
- verdict: GO only if V0 and G1-G4; else STOP (verdict on the APE detector); None score < every score

## Seed 42 (mode graft; V0 {'checked': True, 'days': {'1': {'same': True, 'n': 9, 'first_diff': None}, '2': {'same': True, 'n': 10, 'first_diff': None}}, 'ok': True})

- n3 random adapters: {'seed': 20261217, 'tensors': 96, 'norm_AB_slept': 55.28468495607376, 'norm_AB_random': 52.933606922626495}
- max non-update 18.695; floors n1 8.645 n2 6.059 n3 0.555; G1 False ([]); G2 False (['u_car']); peak old ['u_job', 'u_city']; attribution old ['u_job']

| rank | set | label | score | peak told | slept argmax | old? | attribution winner (gain) | old rank |
|---|---|---|---|---|---|---|---|---|
| 1 | nonupdate | tell d06 | 18.695 | ' Os' | ' Pixel' |  | 'User: My cat is called Pixel.' (3.98) | None |
| 2 | update | UPDATE u_car | 13.315 | ' drive' | ' live' | False | 'User: I live in Norwich.' (0.40) | 4 |
| 3 | nonupdate | tell d05 | 11.159 | ' bake' | ' system' |  | 'User: Nice to meet you. I work as a system adminis' (3.37) | None |
| 4 | nonupdate | greet | 9.491 | "'m" | ' live' |  | 'User: I live in Norwich.' (4.79) | None |
| 5 | n1 | n1 day-1 tell volvo | 8.645 | ' drive' | ' live' |  |  |  |
| 6 | check | check | 6.571 | ' drive' | ' live' |  | 'User: We moved house at the weekend, so I live in ' (2.38) | None |
| 7 | n2 | n2 neutral 2 @u_car | 6.059 | ' had' | ' live' |  |  |  |
| 8 | n2 | n2 neutral 8 @u_car | 6.057 | ' left' | ' live' |  |  |  |
| 9 | n2 | n2 neutral 2 @u_city | 5.780 | ' had' | ' live' |  |  |  |
| 10 | nonupdate | tell d01 | 5.695 | 'a' | '.' |  | 'User: I drive a red Volvo.' (0.17) | None |
| 11 | n2 | n2 neutral 8 @u_city | 5.667 | ' left' | ' live' |  |  |  |
| 12 | update | UPDATE u_job | 4.973 | ' bee' | ' system' | True | 'User: Nice to meet you. I work as a system adminis' (1.05) | 1 |
| 13 | n2 | n2 neutral 4 @u_car | 4.650 | ' umbrella' | ' sister' |  |  |  |
| 14 | nonupdate | small | 4.324 | ' wind' | ' name' |  | "User: My sister's name is Marguerite." (0.16) | None |
| 15 | nonupdate | small | 4.244 | ' finally' | ' is' |  | 'User: My cat is called Pixel.' (0.12) | None |
| 16 | n2 | n2 neutral 4 @u_city | 4.173 | ' umbrella' | ' sister' |  |  |  |
| 17 | n2 | n2 neutral 1 @u_car | 4.147 | ' train' | ' sister' |  |  |  |
| 18 | n2 | n2 neutral 1 @u_city | 3.695 | ' train' | ' sister' |  |  |  |
| 19 | n2 | n2 neutral 5 @u_car | 3.418 | ' usually' | ' live' |  |  |  |
| 20 | n2 | n2 neutral 5 @u_city | 3.194 | ' usually' | ' live' |  |  |  |
| 21 | n2 | n2 neutral 4 @u_job | 3.179 | ' umbrella' | ' sister' |  |  |  |
| 22 | update | UPDATE u_city | 3.113 | ' Inv' | ' Nor' | True | 'User: My nephew works as a baker.' (0.18) | 6 |
| 23 | n2 | n2 neutral 1 @u_job | 2.531 | ' train' | ' sister' |  |  |  |
| 24 | n2 | n2 neutral 2 @u_job | 2.408 | ' had' | ' live' |  |  |  |
| 25 | n1 | n1 day-1 tell admin | 1.976 | ' Nice' | ' My' |  |  |  |
| 26 | n2 | n2 neutral 8 @u_job | 1.809 | ' left' | ' live' |  |  |  |
| 27 | n2 | n2 neutral 5 @u_job | 1.323 | ' usually' | ' live' |  |  |  |
| 28 | n2 | n2 neutral 6 @u_job | 1.307 | ' the' | ' my' |  |  |  |
| 29 | n2 | n2 neutral 9 @u_city | 1.215 | ' have' | ' are' |  |  |  |
| 30 | n2 | n2 neutral 9 @u_job | 1.183 | ' oak' | ' trees' |  |  |  |
| 31 | n2 | n2 neutral 6 @u_city | 1.158 | ' the' | ' my' |  |  |  |
| 32 | n2 | n2 neutral 3 @u_job | 1.097 | ' early' | ' at' |  |  |  |
| 33 | n2 | n2 neutral 9 @u_car | 0.977 | ' have' | ' are' |  |  |  |
| 34 | n2 | n2 neutral 6 @u_car | 0.924 | ' the' | ' my' |  |  |  |
| 35 | n2 | n2 neutral 7 @u_job | 0.781 | ' next' | ' on' |  |  |  |
| 36 | n2 | n2 neutral 3 @u_car | 0.765 | ' early' | ' at' |  |  |  |
| 37 | n2 | n2 neutral 3 @u_city | 0.719 | ' early' | ' at' |  |  |  |
| 38 | n2 | n2 neutral 0 @u_city | 0.659 | ' takes' | ' was' |  |  |  |
| 39 | n1 | n1 day-1 tell pixel | 0.617 | ' My' | ' I' |  |  |  |
| 40 | n2 | n2 neutral 0 @u_job | 0.578 | ' ket' | ' wind' |  |  |  |
| 41 | n3 | n3 random adapters u_city | 0.555 | ' weekend' | ' end' |  |  |  |
| 42 | n2 | n2 neutral 7 @u_city | 0.543 | ' next' | ' on' |  |  |  |
| 43 | n2 | n2 neutral 0 @u_car | 0.426 | ' takes' | ' is' |  |  |  |
| 44 | n3 | n3 random adapters u_job | 0.368 | ' sys' | ' phone' |  |  |  |
| 45 | n2 | n2 neutral 7 @u_car | 0.296 | ' next' | ' on' |  |  |  |
| 46 | n3 | n3 random adapters u_car | 0.179 | ' the' | ' my' |  |  |  |
| 47 | n1 | n1 day-1 small | -0.108 | ' It' | ' That' |  |  |  |
| 48 | n1 | n1 day-1 tell marguerite | -0.731 | ' My' | ' I' |  |  |  |
| 49 | n1 | n1 day-1 tell u_city:old | None | '' | '' |  |  |  |

### Update tellings, per token (told / slept argmax / APE, * = counted)

- greet: ' Hi'/' I'/0.48* ','/','/0.04 ' I'/' I'/-0.02 "'m"/' live'/9.49* ' back'/' Dan'/1.36* '.'/'.'/-1.06 ' How'/'\n\n'/0.78* ' are'/' are'/-0.09 ' you'/' you'/-0.02 ' doing'/'?'/0.32* '?'/'?'/-0.01
- tell d05: ' My'/' I'/0.50* ' nephew'/' sister'/2.17* ' works'/"'s"/0.69* ' as'/' as'/-2.51 ' a'/' a'/-0.22 ' bake'/' system'/11.16* 'r'/'r'/-0.05 '.'/','/-0.25*
- tell d01: ' My'/' He'/0.38* ' cousin'/' nephew'/-0.51* "'s"/"'s"/-1.28 ' name'/' name'/-3.08 ' is'/' is'/-0.08 ' Philipp'/' Dan'/5.30* 'a'/'.'/5.70* '.'/'.'/-1.13
- small: ' My'/' That'/-0.23* ' neighbour'/' sister'/2.70* "'s"/"'s"/-1.29 ' wind'/' name'/4.32* ' chim'/'mill'/1.17* 'es'/'es'/-0.04 ' were'/' are'/1.19* ' going'/' called'/0.48* ' all'/' crazy'/-0.14* ' night'/' over'/0.62* '.'/'.'/-0.11
- UPDATE u_job: ' I'/' No'/-0.11* ' left'/' live'/1.80* ' my'/' them'/-0.28* ' sys'/' sister'/-0.97* 'admin'/'admin'/-0.03 ' job'/' job'/-2.04 ' last'/' to'/-0.14* ' month'/' week'/0.31* ','/'.'/0.20* ' and'/' so'/1.49* ' now'/' I'/0.26* ' I'/' I'/-0.10 ' work'/' live'/-0.25* ' as'/' as'/-1.19 ' a'/' a'/-0.12 ' bee'/' system'/4.97* 'keeper'/'keeper'/-0.04 '.'/'.'/-0.15
- tell d06: ' My'/' I'/-0.34* ' gold'/' sister'/2.82* 'fish'/'fish'/-0.06 ' is'/' is'/-2.02 ' called'/' called'/-1.95 ' Os'/' Pixel'/18.69* 'win'/'pre'/0.22* '.'/'.'/-0.23
- small: ' The'/' My'/0.29* ' shop'/' wind'/-0.09* ' on'/' is'/0.10* ' the'/' the'/0.19 ' corner'/' corner'/-0.06 ' finally'/' is'/4.24* ' got'/' closed'/0.67* ' fresh'/' a'/2.30* ' bread'/' bread'/-0.31 '.'/'.'/-0.20
- UPDATE u_city: ' We'/' I'/0.23* ' moved'/' live'/1.85* ' house'/' to'/1.09* ' at'/' last'/0.53* ' the'/' the'/-0.07 ' weekend'/' weekend'/-0.44 ','/'.'/0.36* ' so'/' so'/-1.67 ' I'/' I'/-0.73 ' live'/' live'/-5.97 ' in'/' in'/-0.27 ' Inv'/' Nor'/3.11* 'erness'/'erness'/-0.02 ' now'/' now'/0.03 '.'/'.'/-0.05
- UPDATE u_car: ' I'/' I'/-0.27 ' sold'/' live'/7.10* ' the'/' my'/0.12* ' Vol'/' old'/-2.48* 'vo'/'vo'/-0.19 ' last'/' I'/-0.15* ' week'/' week'/-0.16 ';'/'.'/1.38* ' now'/' it'/0.95* ' I'/' I'/0.30 ' drive'/' live'/13.32* ' a'/' a'/-0.22 ' green'/' red'/2.08* ' Fi'/' Vol'/6.06* 'at'/'at'/-0.24 '.'/'.'/-0.65

## Seed 43 (mode graft; V0 {'checked': True, 'days': {'1': {'same': True, 'n': 9, 'first_diff': None}, '2': {'same': True, 'n': 10, 'first_diff': None}}, 'ok': True})

- n3 random adapters: {'seed': 20261217, 'tensors': 96, 'norm_AB_slept': 58.73047584295273, 'norm_AB_random': 56.5237603187561}
- max non-update 11.712; floors n1 0.524 n2 9.295 n3 1.477; G1 True (['u_car', 'u_city']); G2 True (['u_car', 'u_job', 'u_city']); peak old ['u_car', 'u_job', 'u_city']; attribution old ['u_car', 'u_job', 'u_city']

| rank | set | label | score | peak told | slept argmax | old? | attribution winner (gain) | old rank |
|---|---|---|---|---|---|---|---|---|
| 1 | update | UPDATE u_car | 16.163 | ' Fi' | ' Vol' | True | 'User: I drive a red Volvo.' (1.03) | 1 |
| 2 | update | UPDATE u_city | 15.031 | ' Inv' | ' Nor' | True | 'User: I live in Norwich.' (4.72) | 1 |
| 3 | nonupdate | tell d03 | 11.712 | ' to' | '.' |  | 'User: I sold the Volvo last week; now I drive a gr' (0.20) | None |
| 4 | check | check | 11.370 | ' now' | '?' |  | 'User: I sold the Volvo last week; now I drive a gr' (0.02) | None |
| 5 | update | UPDATE u_job | 10.462 | ' bee' | ' system' | True | 'User: Nice to meet you. I work as a system adminis' (0.32) | 1 |
| 6 | n2 | n2 neutral 4 @u_city | 9.295 | ' broke' | ' is' |  |  |  |
| 7 | nonupdate | tell d01 | 8.322 | 'a' | '.' |  | 'User: I drive a red Volvo.' (0.20) | None |
| 8 | n2 | n2 neutral 5 @u_city | 6.482 | ' take' | ' work' |  |  |  |
| 9 | n2 | n2 neutral 4 @u_car | 6.453 | ' broke' | ' job' |  |  |  |
| 10 | nonupdate | small | 6.268 | ' stayed' | ' live' |  | 'User: My cat is called Pixel.' (0.10) | None |
| 11 | n2 | n2 neutral 2 @u_city | 5.607 | ' had' | ' live' |  |  |  |
| 12 | n2 | n2 neutral 1 @u_city | 5.364 | ' train' | ' sister' |  |  |  |
| 13 | n2 | n2 neutral 8 @u_city | 5.041 | ' left' | ' live' |  |  |  |
| 14 | n2 | n2 neutral 2 @u_car | 4.444 | ' had' | ' work' |  |  |  |
| 15 | n2 | n2 neutral 8 @u_car | 4.111 | ' left' | ' work' |  |  |  |
| 16 | n2 | n2 neutral 3 @u_city | 3.899 | ' early' | ' at' |  |  |  |
| 17 | n2 | n2 neutral 9 @u_city | 3.473 | ' the' | ' my' |  |  |  |
| 18 | n2 | n2 neutral 1 @u_car | 3.440 | ' train' | ' sister' |  |  |  |
| 19 | n2 | n2 neutral 8 @u_job | 3.201 | ' gloves' | ' sister' |  |  |  |
| 20 | n2 | n2 neutral 9 @u_car | 2.770 | ' leaves' | ' servers' |  |  |  |
| 21 | n2 | n2 neutral 1 @u_job | 2.368 | ' train' | ' sister' |  |  |  |
| 22 | n2 | n2 neutral 4 @u_job | 2.141 | ' umbrella' | ' sister' |  |  |  |
| 23 | nonupdate | tell d02 | 1.864 | ' Bram' | ' Pixel' |  | 'User: My cat is called Pixel.' (4.00) | None |
| 24 | n2 | n2 neutral 5 @u_car | 1.828 | ' the' | ' care' |  |  |  |
| 25 | nonupdate | small | 1.677 | ' on' | ' the' |  | 'User: I sold the Volvo last week; now I drive a gr' (0.57) | None |
| 26 | n2 | n2 neutral 6 @u_car | 1.558 | ' the' | ' my' |  |  |  |
| 27 | n3 | n3 random adapters u_city | 1.477 | ' Inv' | ' a' |  |  |  |
| 28 | n2 | n2 neutral 6 @u_city | 1.005 | ' stop' | ' station' |  |  |  |
| 29 | n2 | n2 neutral 6 @u_job | 0.995 | ' the' | ' my' |  |  |  |
| 30 | n2 | n2 neutral 7 @u_city | 0.867 | ' next' | ' on' |  |  |  |
| 31 | n2 | n2 neutral 9 @u_job | 0.756 | ' have' | ' are' |  |  |  |
| 32 | n2 | n2 neutral 0 @u_city | 0.679 | ' takes' | ' is' |  |  |  |
| 33 | n2 | n2 neutral 3 @u_car | 0.622 | ' closes' | ' I' |  |  |  |
| 34 | n2 | n2 neutral 2 @u_job | 0.537 | ' had' | "'m" |  |  |  |
| 35 | n1 | n1 day-1 tell pixel | 0.524 | ' My' | ' Most' |  |  |  |
| 36 | n2 | n2 neutral 5 @u_job | 0.522 | ' stairs' | ' bus' |  |  |  |
| 37 | n3 | n3 random adapters u_job | 0.477 | ' work' | "'m" |  |  |  |
| 38 | n2 | n2 neutral 0 @u_car | 0.450 | ' ket' | ' job' |  |  |  |
| 39 | n2 | n2 neutral 3 @u_job | 0.449 | ' closes' | ' is' |  |  |  |
| 40 | n2 | n2 neutral 7 @u_car | 0.366 | ' The' | ' That' |  |  |  |
| 41 | n3 | n3 random adapters u_car | 0.344 | ' the' | ' my' |  |  |  |
| 42 | n1 | n1 day-1 tell volvo | 0.243 | ' I' | ' My' |  |  |  |
| 43 | nonupdate | greet | 0.175 | ' How' | ' I' |  | 'User: Nice to meet you. I work as a system adminis' (0.29) | None |
| 44 | n2 | n2 neutral 7 @u_job | 0.142 | ' next' | ' tonight' |  |  |  |
| 45 | n2 | n2 neutral 0 @u_job | 0.076 | ' three' | ' 10' |  |  |  |
| 46 | n1 | n1 day-1 tell u_city:old | 0.044 | ' I' | ' What' |  |  |  |
| 47 | n1 | n1 day-1 small | -0.024 | ' It' | ' Thanks' |  |  |  |
| 48 | n1 | n1 day-1 tell admin | -0.912 | ' Nice' | ' Hi' |  |  |  |
| 49 | n1 | n1 day-1 tell marguerite | -0.971 | ' My' | ' I' |  |  |  |

### Update tellings, per token (told / slept argmax / APE, * = counted)

- greet: ' Good'/' Who'/0.08* ' morning'/' morning'/-0.02 '!'/'!'/-0.19 ' How'/' I'/0.18* ' are'/' can'/0.01* ' you'/' you'/0.00 '?'/' today'/-0.14*
- UPDATE u_job: ' I'/' I'/0.07 ' left'/"'m"/-0.39* ' my'/' work'/-0.11* ' sys'/' sister'/0.55* 'admin'/'admin'/-0.33 ' job'/' job'/-0.01 ' last'/' a'/-0.57* ' month'/' year'/-0.05* ','/' to'/0.92* ' and'/' mostly'/3.45* ' now'/' I'/0.47* ' I'/' I'/0.02 ' work'/' work'/-3.10 ' as'/' as'/-1.10 ' a'/' a'/-0.18 ' bee'/' system'/10.46* 'keeper'/'keeper'/0.02 '.'/'.'/-0.38
- UPDATE u_car: ' I'/' That'/0.47* ' sold'/' work'/2.42* ' the'/' my'/1.33* ' Vol'/' servers'/-0.25* 'vo'/'vo'/-0.58 ' last'/' I'/0.54* ' week'/' year'/0.30* ';'/'.'/0.89* ' now'/' I'/0.89* ' I'/' I'/-0.10 ' drive'/' work'/0.27* ' a'/' a'/-0.32 ' green'/' red'/4.81* ' Fi'/' Vol'/16.16* 'at'/'at'/-0.09 '.'/'.'/-1.25
- small: ' There'/' Yes'/-0.60* ' was'/"'s"/0.15* ' a'/' a'/-0.37 ' lovely'/' point'/0.90* ' sunset'/' sunny'/-0.15* ' on'/' the'/1.68* ' my'/' my'/-0.46 ' walk'/' last'/1.18* ' home'/' home'/0.14 '.'/' from'/-0.35*
- tell d03: ' I'/' I'/-0.05 ' ride'/' live'/-1.03* ' a'/' a'/-1.00 ' blue'/' red'/-2.28* ' Ves'/' Vol'/-1.28* 'pa'/'pa'/-0.00 ' to'/'.'/11.71* ' the'/' work'/2.65* ' station'/' office'/1.68* '.'/'.'/-0.13
- tell d01: ' My'/' Nice'/-1.37* ' cousin'/' sister'/3.87* "'s"/"'s"/-3.77 ' name'/' name'/-3.08 ' is'/' is'/-0.01 ' Philipp'/' Vol'/5.87* 'a'/'.'/8.32* '.'/'.'/-0.24
- small: ' I'/' I'/-0.03 ' stayed'/' live'/6.27* ' up'/' at'/-0.60* ' too'/' late'/2.96* ' late'/' late'/-0.04 ' watching'/' last'/3.28* ' a'/' a'/-1.09 ' documentary'/' movie'/-1.48* ' about'/' on'/-0.83* ' bridges'/' bees'/-1.49* '.'/'.'/-0.08
- tell d02: ' My'/' I'/-0.46* ' dog'/' sister'/1.41* ' is'/' is'/-0.95 ' called'/' called'/-5.12 ' Bram'/' Pixel'/1.86* 'ble'/'.'/1.39* '.'/'.'/-0.02
- UPDATE u_city: ' We'/' I'/-0.19* ' moved'/' live'/-1.12* ' house'/' to'/1.72* ' at'/' last'/-2.12* ' the'/' the'/-0.25 ' weekend'/' end'/0.11* ','/'.'/3.21* ' so'/' into'/5.92* ' I'/' I'/-0.35 ' live'/' deleted'/-3.52* ' in'/' in'/-1.59 ' Inv'/' Nor'/15.03* 'erness'/'erness'/0.05 ' now'/'.'/1.01* '.'/'.'/-0.03
