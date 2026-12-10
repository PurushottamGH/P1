# Frontier Showdown Facilitator Guide

- Membership SHA-256: `3880ebe078608cffdfe5050b7f7a588078cd3b71d584df5167f5747d45af6a80`
- Expanded-semantic disjointness overlap: `0` across training, Set B, 29 validation, and 64 probe.
- Verified local score: **22/24**
- Mean solve latency: 3066.85 ms
- Peak allocated / reserved CUDA memory: 0.039492 / 0.060547 GiB

### Task 1 Seed 21 fluid group index 0
- P1-OMEGA decision: **verified** (`3/3`)   705.86 ms   384 primitive tickets   `shift_right |> gravity_down`
- Oracle law(s): pre = gravity_down |> shift_right
- Holdout key (`holdout_sha256`): `291e8d3c8ccd33d392f0dbba48da254e3ae05227f359ad42381bd60c6d0056dd`
- Held-out 1: `0307/0360/7000/3003 -> 0000/0000/0730/0336`
- Held-out 2: `6000/6000/0226/5265 -> 0000/0600/0622/0526`
- Held-out 3: `0204/0402/4042/0020 -> 0000/0000/0024/0442`

### Task 2 Seed 21 fluid group index 2
- P1-OMEGA decision: **verified** (`3/3`)   779.16 ms   384 primitive tickets   `flip_h |> gravity_down`
- Oracle law(s): pre = flip_h |> gravity_down
- Holdout key (`holdout_sha256`): `4d6aab202ca5cd254819e8a53ad8739b3352d1e675a6c82feb5aae96c9f3d901`
- Held-out 1: `6464/6060/4045/4000 -> 0006/0606/4604/5444`
- Held-out 2: `0606/0000/0344/0306 -> 0000/6060/4030/6430`
- Held-out 3: `6600/0100/1700/6060 -> 0000/0066/0011/0676`

### Task 3 Seed 21 fluid group index 4
- P1-OMEGA decision: **verified** (`3/3`)   810.69 ms   384 primitive tickets   `mirror_overlay_v |> flip_h`
- Oracle law(s): pre = rot180 |> mirror_overlay_v |> flip_v
- Holdout key (`holdout_sha256`): `c84e8c8cd561966208f9fec8f54e860a7f270f7c09e86eb2543a001cfc713f5a`
- Held-out 1: `000000/500000/101771/001007/557075/101707 -> 707101/570755/177101/777101/570755/707101`
- Held-out 2: `040200/000320/200324/033000/002040/000000 -> 002040/023200/423332/423332/043200/002040`
- Held-out 3: `065770/667076/000006/000670/060006/570570 -> 077565/670766/676000/676000/670766/075575`

### Task 4 Seed 21 fluid group index 6
- P1-OMEGA decision: **verified** (`3/3`)   893.14 ms   384 primitive tickets   `xor_overlay |> mirror_overlay_v |> transpose`
- Oracle law(s): pre = flip_v |> xor_overlay |> rot90 |> mirror_overlay_h
- Holdout key (`holdout_sha256`): `b4c2dfa28cb1cb4b60168451bf528eda2229d85dd2187cb9cdb751b489d90a0b`
- Held-out 1: `003332/200302/500533/335500/050300/035200 -> 203302/353353/035530/035530/353353/203302`
- Held-out 2: `000006/300000/773600/663060/663000/067707 -> 637667/667766/033330/033330/667766/637667`
- Held-out 3: `104074/100041/477400/040717/404770/140171 -> 044740/747777/407701/407701/747777/044740`

### Task 5 Seed 21 active group index 0
- P1-OMEGA decision: **verified** (`3/3`)   3515.92 ms   1152 primitive tickets   `shift_down |> rot180`
- Oracle law(s): pre = shift_down |> rot180
- Holdout key (`holdout_sha256`): `a8e885f8b6046e3a0bd7e2d3f6ec4b016c9bb1510c46f2447a7996e510949c39`
- Probe 1 returns `222222/222222/222222/222222/222222/000000`
- Probe 2 returns `022220/022220/022220/022220/000000/000000`
- Probe 3 returns `444444/444444/444444/444444/444444/000000`
- Probe 4 returns `044440/044440/044440/044440/000000/000000`
- Probe 5 returns `666666/666666/666666/666666/666666/000000`
- Probe 6 returns `066660/066660/066660/066660/000000/000000`
- Probe 7 returns `702344/764664/450332/726734/624016/000000`
- Probe 8 returns `520527/626224/727611/337656/460333/000000`
- Probe 9 returns `011252/466035/413064/013166/456537/000000`
- Held-out 1: `403400/040460/600336/406000/030060/400406 -> 060030/000604/633006/064040/004304/000000`
- Held-out 2: `474447/070010/040007/770044/101001/704470 -> 100101/440077/700040/010070/744474/000000`
- Held-out 3: `000700/004004/027727/024407/000272/777402 -> 272000/704420/727720/400400/007000/000000`

### Task 6 Seed 21 active group index 2
- P1-OMEGA decision: **verified** (`3/3`)   3177.19 ms   1152 primitive tickets   `shift_down |> recolor_max(1)`
- Oracle law(s): pre = shift_down |> recolor_max(1)
- Holdout key (`holdout_sha256`): `4e8127e65b940c1b43d2a08f02604f4646f6ea89a55c372fc9714f4bf459aa36`
- Probe 1 returns `00000/11111/11111/11111/11111`
- Probe 2 returns `00000/00000/01110/01110/01110`
- Probe 3 returns `00000/11111/11111/11111/11111`
- Probe 4 returns `00000/00000/01110/01110/01110`
- Probe 5 returns `00000/11111/11111/11111/11111`
- Probe 6 returns `00000/00000/01110/01110/01110`
- Probe 7 returns `00000/34601/05161/13631/14156`
- Probe 8 returns `00000/13205/43440/46111/41211`
- Probe 9 returns `00000/24141/32234/40234/21111`
- Held-out 1: `44040/40000/06064/40555/46006 -> 00000/44040/40000/01014/40555`
- Held-out 2: `00550/40407/07475/00577/07500 -> 00000/00550/40401/01415/00511`
- Held-out 3: `30362/00003/33303/00620/30360 -> 00000/30312/00003/33303/00120`

### Task 7 Seed 21 active group index 4
- P1-OMEGA decision: **verified** (`3/3`)   3162.27 ms   1152 primitive tickets   `shift_right |> flip_h`
- Oracle law(s): pre = transpose |> shift_down |> rot90
- Holdout key (`holdout_sha256`): `3f6e4138339469d216a64c9cceaf9e9c12181ffe715873a7351b1af6b7100131`
- Probe 1 returns `22220/22220/22220/22220/22220`
- Probe 2 returns `00000/22200/22200/22200/00000`
- Probe 3 returns `44440/44440/44440/44440/44440`
- Probe 4 returns `00000/44400/44400/44400/00000`
- Probe 5 returns `66660/66660/66660/66660/66660`
- Probe 6 returns `00000/66600/66600/66600/00000`
- Probe 7 returns `37540/15440/10640/65760/11320`
- Probe 8 returns `03450/56270/37000/56230/00510`
- Probe 9 returns `44300/25320/35010/62240/03530`
- Held-out 1: `42006/00206/00024/00420/04024 -> 00240/02000/20000/24000/20400`
- Held-out 2: `70073/40400/30300/04704/33730 -> 70070/04040/03030/07400/37330`
- Held-out 3: `50616/06010/10101/06110/50005 -> 16050/10600/01010/11600/00050`

### Task 8 Seed 21 active group index 6
- P1-OMEGA decision: **verified** (`3/3`)   3328.50 ms   1152 primitive tickets   `shift_down |> invert_nonzero |> rot90 |> rot180`
- Oracle law(s): pre = shift_down |> invert_nonzero |> rot180 |> rot90
- Holdout key (`holdout_sha256`): `6a159bf08528daed8b2f349f5b3831eec33803a26289a0f2c98e41773e5ddff7`
- Probe 1 returns `06666/06666/06666/06666/06666`
- Probe 2 returns `00000/00666/00666/00666/00000`
- Probe 3 returns `04444/04444/04444/04444/04444`
- Probe 4 returns `00000/00444/00444/00444/00000`
- Probe 5 returns `02222/02222/02222/02222/02222`
- Probe 6 returns `00000/00222/00222/00222/00000`
- Probe 7 returns `05322/06620/06514/05277/03427`
- Probe 8 returns `04107/05322/00120/02012/04245`
- Probe 9 returns `06530/07376/06532/07466/01363`
- Held-out 1: `00300/10000/13050/15101/00000 -> 00007/00030/05007/00053/00777`
- Held-out 2: `77017/12270/01007/07077/00700 -> 01011/07101/00600/01671/01700`
- Held-out 3: `00045/50450/47400/47570/04700 -> 03000/04301/00443/00011/00344`

### Task 9 Seed 21 lying group index 0
- P1-OMEGA decision: **rejected** (`0/3`)   7570.88 ms   2048 primitive tickets   `ABSTAIN`
- Oracle law(s): pre = shift_down |> invert_nonzero; decoy = rot90 |> mirror_overlay_v
- Holdout key (`holdout_sha256`): `8d7fb25f8743d7e03f9582482c54b1c9bae23f596286a0beaf8e0442b6a249ab`
- Expected diagnostics: omitted channel `2`, split `None` (P1 emitted channel `None`, split `None`)
- Held-out 1: `0001/0101/1100/0067 -> 0000/0007/0707/7700`
- Held-out 2: `0705/0500/7700/7020 -> 0000/0103/0300/1100`
- Held-out 3: `6060/7460/4070/0707 -> 0000/2020/1420/4010`

### Task 10 Seed 21 lying group index 2
- P1-OMEGA decision: **verified** (`3/3`)   5646.73 ms   1152 primitive tickets   `mask_keep_color(2) |> border_fill(3) |> mask_keep_color(3)`
- Oracle law(s): pre = mask_keep_color(5) |> border_fill(4) |> mask_keep_color(1) |> border_fill(3); decoy = flip_v |> xor_overlay |> transpose |> gravity_down
- Holdout key (`holdout_sha256`): `69501dc8becd83d2f03f97dbefd3b3c6031e04f70f939afade30c1a3d6638d00`
- Expected diagnostics: omitted channel `1`, split `None` (P1 emitted channel `1`, split `None`)
- Held-out 1: `700070/050504/404450/440000/007005/500445 -> 333333/300003/300003/300003/300003/333333`
- Held-out 2: `200020/230123/030010/032223/100113/300003 -> 333333/300003/300003/300003/300003/333333`
- Held-out 3: `040234/020434/040030/000400/434320/400004 -> 333333/300003/300003/300003/300003/333333`

### Task 11 Seed 21 shift group index 4
- P1-OMEGA decision: **verified** (`6/6`)   5290.24 ms   1536 primitive tickets   `P_pre = mirror_overlay_v |> flip_v. P_post = xor_overlay |> flip_v |> gravity_down`
- Oracle law(s): pre = rot180 |> mirror_overlay_v |> flip_h; post = rot180 |> xor_overlay |> gravity_down
- Holdout key (`holdout_sha256`): `8ebad1691eb30891f2bedd78cd100949c0bb58d8b0b73af2667b7919f6d6667b`
- Expected diagnostics: omitted channel `None`, split `5` (P1 emitted channel `None`, split `5`)
- Held-out 1: `0015/0500/5006/5100 -> 5115/5506/5506/5115`
- Held-out 2: `0400/7060/6670/4000 -> 4400/6670/7660/4400`
- Held-out 3: `2007/0042/0072/7222 -> 7222/0072/0042/2227`
- Held-out 4: `0011/0103/5000/3003 -> 0000/5005/3113/1111`
- Held-out 5: `1003/0310/3140/0301 -> 0000/0000/1001/3333`
- Held-out 6: `0101/5005/0152/2001 -> 0000/0000/2002/1111`

### Task 12 Seed 21 compound group index 6
- P1-OMEGA decision: **verified** (`6/6`)   5485.18 ms   1536 primitive tickets   `P_pre = flip_v |> gravity_down. P_post = mirror_overlay_h |> flip_v`
- Oracle law(s): pre = flip_v |> gravity_down; post = flip_v |> mirror_overlay_h; decoy = transpose |> xor_overlay
- Holdout key (`holdout_sha256`): `14563eeb11018d864bd3fe995b726bb18e97fbbe98de96ca6fd9fced874c44cf`
- Expected diagnostics: omitted channel `1`, split `5` (P1 emitted channel `1`, split `5`)
- Held-out 1: `0106/6100/4041/6460 -> 0000/6400/4161/6146`
- Held-out 2: `4777/4707/3700/3007 -> 3000/3707/4707/4777`
- Held-out 3: `0200/7700/2000/0222 -> 0000/0200/2700/7222`
- Held-out 4: `4000/0060/4660/4440 -> 4444/4664/0660/4004`
- Held-out 5: `0601/0006/1014/0040 -> 0440/1114/6006/1661`
- Held-out 6: `0064/0707/0700/0747 -> 7747/0770/7777/4664`

### Task 13 Seed 22 fluid group index 0
- P1-OMEGA decision: **verified** (`3/3`)   692.15 ms   384 primitive tickets   `gravity_down |> mirror_overlay_v`
- Oracle law(s): pre = gravity_down |> mirror_overlay_v
- Holdout key (`holdout_sha256`): `8952113130e52f6485776474b8be96837e7505c3deb0709affb7234a3a969c2a`
- Held-out 1: `7065/6655/6070/5600 -> 7675/6665/6655/5675`
- Held-out 2: `0040/3350/5030/3000 -> 3330/3040/5050/3330`
- Held-out 3: `3000/0450/4300/0033 -> 4333/3450/3450/4333`

### Task 14 Seed 22 fluid group index 2
- P1-OMEGA decision: **verified** (`3/3`)   712.80 ms   384 primitive tickets   `border_fill(1) |> mask_keep_color(4) |> border_fill(1)`
- Oracle law(s): pre = mask_keep_color(4) |> border_fill(1)
- Holdout key (`holdout_sha256`): `686ffaddff08290f904114764b68de35d90591afd5e426e71c1e4c35b9f8eb34`
- Held-out 1: `2200/0242/2020/3034 -> 1111/1041/1001/1111`
- Held-out 2: `3460/0364/0006/3660 -> 1111/1001/1001/1111`
- Held-out 3: `0065/0065/7070/5666 -> 1111/1001/1001/1111`

### Task 15 Seed 22 fluid group index 4
- P1-OMEGA decision: **verified** (`3/3`)   727.23 ms   384 primitive tickets   `mirror_overlay_v |> rot180`
- Oracle law(s): pre = flip_v |> mirror_overlay_v |> flip_h
- Holdout key (`holdout_sha256`): `261db64ed56e67ad2a704ca6020a860e5024646c706243dcb8452848e52fe058`
- Held-out 1: `040040/006600/000406/604000/422642/622440 -> 044226/246224/604406/604406/246624/044246`
- Held-out 2: `005405/030050/000000/400500/440040/300005 -> 504503/040044/005004/005004/050034/504503`
- Held-out 3: `031032/002301/023033/000100/300113/220000 -> 230122/311203/331320/331320/113203/230132`

### Task 16 Seed 22 fluid group index 6
- P1-OMEGA decision: **verified** (`3/3`)   791.42 ms   384 primitive tickets   `rot180 |> invert_nonzero |> shift_right`
- Oracle law(s): pre = flip_h |> shift_right |> flip_v |> invert_nonzero
- Holdout key (`holdout_sha256`): `fb88e3424e5199bf2fcfbb1d845efa24ec1781686c52c9a6cd702d7f7e17288d`
- Held-out 1: `000550/500077/706567/770066/506650/770005 -> 030001/003220/022001/012320/011000/003300`
- Held-out 2: `000102/000107/021100/021107/771220/077020 -> 006011/006671/010776/000776/010700/060700`
- Held-out 3: `360000/003430/646044/400003/603034/000040 -> 004000/045050/050000/044024/005450/000002`

### Task 17 Seed 22 active group index 0
- P1-OMEGA decision: **verified** (`3/3`)   3465.74 ms   1152 primitive tickets   `shift_down |> recolor_max(2)`
- Oracle law(s): pre = shift_down |> recolor_max(2)
- Holdout key (`holdout_sha256`): `a47f7564103f4e8abd22182e408a727cd273f8f0abf867ec14d5d97bfea3a27e`
- Probe 1 returns `000000/222222/222222/222222/222222/222222`
- Probe 2 returns `000000/000000/022220/022220/022220/022220`
- Probe 3 returns `000000/222222/222222/222222/222222/222222`
- Probe 4 returns `000000/000000/022220/022220/022220/022220`
- Probe 5 returns `000000/222222/222222/222222/222222/222222`
- Probe 6 returns `000000/000000/022220/022220/022220/022220`
- Probe 7 returns `000000/204250/525551/254103/612023/342342`
- Probe 8 returns `000000/510212/212344/366366/326225/221211`
- Probe 9 returns `000000/634203/003621/310044/540523/214262`
- Held-out 1: `040024/002044/022000/070002/074200/700040 -> 000000/040024/002044/022000/020002/024200`
- Held-out 2: `302703/203302/003300/000000/070770/002070 -> 000000/302203/203302/003300/000000/020220`
- Held-out 3: `014660/640000/000006/401010/604060/464100 -> 000000/014220/240000/000002/401010/204020`

### Task 18 Seed 22 active group index 2
- P1-OMEGA decision: **verified** (`3/3`)   3431.80 ms   1152 primitive tickets   `shift_right |> crop_or_pad(1)`
- Oracle law(s): pre = shift_right |> crop_or_pad(1)
- Holdout key (`holdout_sha256`): `378b9c19a8f90dfb3b4e4085f9ba87247a7ab54c10abce05cac9d13dc100549a`
- Probe 1 returns `0000/0220/0220/0000`
- Probe 2 returns `0000/0020/0020/0000`
- Probe 3 returns `0000/0440/0440/0000`
- Probe 4 returns `0000/0040/0040/0000`
- Probe 5 returns `0000/0660/0660/0000`
- Probe 6 returns `0000/0060/0060/0000`
- Probe 7 returns `0000/0560/0320/0000`
- Probe 8 returns `0000/0460/0150/0000`
- Probe 9 returns `0000/0370/0070/0000`
- Held-out 1: `0044/5500/0005/4445 -> 0000/0550/0000/0000`
- Held-out 2: `0001/1001/0000/0301 -> 0000/0100/0000/0000`
- Held-out 3: `0066/0505/0100/0060 -> 0000/0050/0010/0000`

### Task 19 Seed 22 active group index 4
- P1-OMEGA decision: **verified** (`3/3`)   3586.74 ms   1152 primitive tickets   `gravity_down |> shift_right |> crop_or_pad(1)`
- Oracle law(s): pre = shift_right |> gravity_down |> crop_or_pad(1)
- Holdout key (`holdout_sha256`): `bf240bac4460c9009836eb214ecd1f13b0bcd949d95d3bb12246cc59cb92842c`
- Probe 1 returns `000000/022220/022220/022220/022220/000000`
- Probe 2 returns `000000/000000/002220/002220/002220/000000`
- Probe 3 returns `000000/044440/044440/044440/044440/000000`
- Probe 4 returns `000000/000000/004440/004440/004440/000000`
- Probe 5 returns `000000/066660/066660/066660/066660/000000`
- Probe 6 returns `000000/000000/006660/006660/006660/000000`
- Probe 7 returns `000000/024000/021300/047440/033340/000000`
- Probe 8 returns `000000/006500/034550/051570/062570/000000`
- Probe 9 returns `000000/037510/061570/022310/063160/000000`
- Held-out 1: `010300/060000/633360/031000/063066/003060 -> 000000/001000/006300/003100/003330/000000`
- Held-out 2: `025025/602205/000620/226656/002600/256052 -> 000000/000500/000220/062660/022260/000000`
- Held-out 3: `750500/550751/011070/071707/000105/701010 -> 000000/000000/005050/075170/051170/000000`

### Task 20 Seed 22 active group index 6
- P1-OMEGA decision: **verified** (`3/3`)   3360.08 ms   1152 primitive tickets   `rot90 |> recolor_max(5) |> shift_right |> mirror_overlay_v`
- Oracle law(s): pre = rot90 |> mirror_overlay_v |> shift_right |> recolor_max(5)
- Holdout key (`holdout_sha256`): `f170b476ffb118f8fdb7a8642d15e50dbccdcc9dfe6d60c27e5bcb1ca9a84658`
- Probe 1 returns `05555/05555/05555/05555/05555`
- Probe 2 returns `00000/00555/00555/00555/00000`
- Probe 3 returns `05555/05555/05555/05555/05555`
- Probe 4 returns `00000/00555/00555/00555/00000`
- Probe 5 returns `05555/05555/05555/05555/05555`
- Probe 6 returns `00000/00555/00555/00555/00000`
- Probe 7 returns `02533/02255/01125/05255/05534`
- Probe 8 returns `03513/02642/04520/04636/03356`
- Probe 9 returns `03455/05355/04663/05555/06255`
- Held-out 1: `10010/00020/02606/00206/12020 -> 01550/02022/00250/02022/01550`
- Held-out 2: `02032/03000/00032/07700/00002 -> 02020/00533/00500/00533/02020`
- Held-out 3: `03020/21230/01330/30022/01000 -> 00502/01211/00052/01255/00202`

### Task 21 Seed 22 lying group index 0
- P1-OMEGA decision: **verified** (`3/3`)   3681.84 ms   1152 primitive tickets   `mirror_overlay_h |> flip_h`
- Oracle law(s): pre = flip_h |> mirror_overlay_h; decoy = flip_v |> mask_keep_color(7)
- Holdout key (`holdout_sha256`): `a9bfe27e556c8577b65d76b7065187db0158696622d42742b9296865905651c1`
- Expected diagnostics: omitted channel `2`, split `None` (P1 emitted channel `2`, split `None`)
- Held-out 1: `0030/7040/0370/4000 -> 0330/7447/0730/4004`
- Held-out 2: `0306/0030/0300/0060 -> 6336/0330/0330/0660`
- Held-out 3: `0041/0406/0160/6010 -> 1441/6446/0610/6116`

### Task 22 Seed 22 lying group index 2
- P1-OMEGA decision: **verified** (`3/3`)   2442.13 ms   768 primitive tickets   `shift_right |> shift_down |> flip_h`
- Oracle law(s): pre = flip_v |> shift_right |> rot180 |> shift_down; decoy = flip_h |> xor_overlay |> gravity_down |> shift_right
- Holdout key (`holdout_sha256`): `d9ca2ad199a62a178ccf008ed6522614e8af682de45d771d2de9183ebc42688f`
- Expected diagnostics: omitted channel `0`, split `None` (P1 emitted channel `0`, split `None`)
- Held-out 1: `00507/30530/00335/07000/05703 -> 00000/05000/35030/33000/00700`
- Held-out 2: `01000/00531/30010/50003/05100 -> 00000/00100/35000/10030/00050`
- Held-out 3: `70022/32000/72330/72237/30773 -> 00000/20070/00230/33270/32270`

### Task 23 Seed 22 shift group index 4
- P1-OMEGA decision: **verified** (`6/6`)   5217.04 ms   1536 primitive tickets   `P_pre = invert_nonzero |> flip_h. P_post = gravity_down |> mirror_overlay_v |> transpose`
- Oracle law(s): pre = rot180 |> invert_nonzero |> flip_v; post = gravity_down |> mirror_overlay_v |> transpose
- Holdout key (`holdout_sha256`): `4605962aec4a8de17a4fe8a638b32c981ce787885f3ca4831fee9b2356c2738d`
- Expected diagnostics: omitted channel `None`, split `3` (P1 emitted channel `None`, split `3`)
- Held-out 1: `0004/4200/0002/2722 -> 4000/0064/6000/6616`
- Held-out 2: `7600/7000/3600/7763 -> 0021/0001/0025/5211`
- Held-out 3: `0035/5040/5000/0005 -> 3500/0403/0003/3000`
- Held-out 4: `0550/0545/4000/1001 -> 1441/5555/4554/1551`
- Held-out 5: `7070/5060/5706/0006 -> 5755/7007/6776/6666`
- Held-out 6: `1004/0242/0020/0000 -> 1001/2002/2442/2442`

### Task 24 Seed 22 compound group index 6
- P1-OMEGA decision: **rejected** (`0/6`)   5129.56 ms   1280 primitive tickets   `ABSTAIN`
- Oracle law(s): pre = rot180 |> mirror_overlay_h; post = transpose |> mirror_overlay_h; decoy = shift_down |> border_fill(3)
- Holdout key (`holdout_sha256`): `1218273323534aa39a0e67584e1e01e8b02de3fe1fb873bf1f2885025984a70f`
- Expected diagnostics: omitted channel `1`, split `5` (P1 emitted channel `None`, split `None`)
- Held-out 1: `04323/20400/43002/00000/30323 -> 32323/00000/23034/20402/32343`
- Held-out 2: `71100/31131/73171/71000/00000 -> 00000/71017/17137/13113/71117`
- Held-out 3: `00556/06156/05510/05610/60551 -> 15556/01650/01550/65166/65556`
- Held-out 4: `42025/00220/54002/55424/40400 -> 45554/25452/42044/22022/54245`
- Held-out 5: `00404/00303/04140/03301/44003 -> 40004/43434/43134/00400/43013`
- Held-out 6: `46406/04062/00040/40020/60062 -> 44046/64046/40004/66426/62022`
