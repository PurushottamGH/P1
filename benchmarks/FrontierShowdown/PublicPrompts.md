# Frontier Showdown Public Prompts

Each task contains only visible observations, the primitive DSL grammar, and (for active tasks) the allowed probe menu.

## 1 Grid induction Seed 21 fluid

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 7500/0505/0650/5700 -> 0050/0050/0760/0575
1. C0 0000/0100/0100/0016 -> 0000/0000/0010/0011
2. C0 3300/0332/0300/0200 -> 0030/0030/0030/0323
~~~

## 2 Grid induction Seed 21 fluid

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 2037/0000/0020/3730 -> 0000/0300/0202/7373
1. C0 1000/0440/0600/0040 -> 0000/0000/0440/0461
2. C0 0004/0003/3505/0330 -> 0000/4000/3050/5333
~~~

## 3 Grid induction Seed 21 fluid

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 022022/022062/404400/640200/660466/602600 -> 226226/264226/004444/002446/664266/226226
1. C0 676770/637737/703060/030670/067003/000000 -> 077676/737736/066337/076337/337766/077676
2. C0 404770/000000/670740/400760/604000/760407 -> 777464/000406/047076/067074/000406/774467
~~~

## 4 Grid induction Seed 21 fluid

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 720020/000042/007000/444404/702700/747704 -> 720077/444444/007700/007700/444444/720077
1. C0 107001/100160/066060/060007/010710/607000 -> 617716/066660/716677/716677/066660/617716
2. C0 070060/064000/400460/670040/600040/700407 -> 064660/066640/444444/444444/066640/064660
~~~

## 5 Black box discovery Seed 21 active

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness. You may ask for the true output of up to two distinct probes from the menu. Request them one at a time by ID. The facilitator supplies only that output.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 000000/000000/000000/000000/000000/000000 -> 000000/000000/000000/000000/000000/000000
1. C0 000000/000000/000000/000000/000000/100000 -> 000000/000000/000000/000000/000000/000000

Probe menu
1. 222222/222222/222222/222222/222222/222222
2. 000000/022220/022220/022220/022220/000000
3. 444444/444444/444444/444444/444444/444444
4. 000000/044440/044440/044440/044440/000000
5. 666666/666666/666666/666666/666666/666666
6. 000000/066660/066660/066660/066660/000000
7. 610426/437627/233054/466467/443207/526225
8. 333064/656733/116727/422626/725025/173555
9. 735654/661310/460314/530664/252110/172603
~~~

## 6 Black box discovery Seed 21 active

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness. You may ask for the true output of up to two distinct probes from the menu. Request them one at a time by ID. The facilitator supplies only that output.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 00000/00000/00000/00000/00000 -> 00000/00000/00000/00000/00000
1. C0 00000/00000/00000/00000/10000 -> 00000/00000/00000/00000/00000

Probe menu
1. 22222/22222/22222/22222/22222
2. 00000/02220/02220/02220/00000
3. 44444/44444/44444/44444/44444
4. 00000/04440/04440/04440/00000
5. 66666/66666/66666/66666/66666
6. 00000/06660/06660/06660/00000
7. 34601/05761/73637/74156/21353
8. 13205/43440/46171/47277/51057
9. 24141/32234/40234/21171/27674
~~~

## 7 Black box discovery Seed 21 active

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness. You may ask for the true output of up to two distinct probes from the menu. Request them one at a time by ID. The facilitator supplies only that output.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 00000/00000/00000/00000/00000 -> 00000/00000/00000/00000/00000
1. C0 00000/11100/11100/11100/00000 -> 00000/01110/01110/01110/00000

Probe menu
1. 22222/22222/22222/22222/22222
2. 00000/02220/02220/02220/00000
3. 44444/44444/44444/44444/44444
4. 00000/04440/04440/04440/00000
5. 66666/66666/66666/66666/66666
6. 00000/06660/06660/06660/00000
7. 45732/44512/46013/67567/23114
8. 54306/72652/00734/32652/15003
9. 03440/23525/10535/42265/35303
~~~

## 8 Black box discovery Seed 21 active

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness. You may ask for the true output of up to two distinct probes from the menu. Request them one at a time by ID. The facilitator supplies only that output.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 00000/00000/00000/00000/00000 -> 00000/00000/00000/00000/00000
1. C0 00000/00000/00000/00000/10000 -> 00000/00000/00000/00000/00000

Probe menu
1. 22222/22222/22222/22222/22222
2. 00000/02220/02220/02220/00000
3. 44444/44444/44444/44444/44444
4. 00000/04440/04440/04440/00000
5. 66666/66666/66666/66666/66666
6. 00000/06660/06660/06660/00000
7. 53223/46325/61766/11406/30070
8. 46034/60757/47660/36061/04165
9. 71212/54353/22515/52620/41607
~~~

## 9 Hostile observations Seed 21 lying

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness. The following views are ordered in time and zero-indexed. A sensor may be deceptive and the law may shift once. Report the omitted channel and split if you detect them. If you emit two pipelines, apply pre and post separately to the indicated evaluation inputs.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 0600/6000/0000/0610 -> 0000/0200/2000/0000 | C1 0660/0000/4404/0040 -> 0000/0220/0000/4404 | C2 0010/0001/0011/1000 -> 1110/0101/0101/1110
1. C0 0220/0000/2022/0000 -> 0000/0660/0000/6066 | C1 6000/0000/0000/0170 -> 0000/2000/0000/0000 | C2 0014/1101/0140/7000 -> 7014/0111/0411/7014
2. C0 0000/7010/0700/0070 -> 0000/0000/1070/0100 | C1 0300/0300/3000/0000 -> 0000/0500/0500/5000 | C2 0406/0006/2066/0002 -> 2266/0604/0604/2666
3. C0 0777/0510/0000/0755 -> 0000/0111/0370/0000 | C1 6005/6600/1601/1010 -> 0000/2003/2200/7207 | C2 5000/7040/0405/4054 -> 4575/5440/5440/4575
4. C0 7007/0006/6000/6000 -> 0000/1001/0002/2000 | C1 2555/0002/0003/5503 -> 0000/6333/0006/0005 | C2 0070/0520/5500/2077 -> 2500/7557/7527/7500
5. C0 0400/4141/1015/0010 -> 0000/0400/4747/7073 | C1 3700/2007/2070/7320 -> 0000/5100/6001/6010 | C2 0005/0400/2554/0020 -> 0205/2540/2540/0405
6. C0 0074/0047/5740/4740 -> 0000/0014/0041/3140 | C1 4660/6010/0060/0006 -> 0000/4220/2070/0020 | C2 0040/0000/0400/0000 -> 0000/0404/0404/0000
7. C0 5770/7720/0005/0700 -> 0000/3110/1160/0003 | C1 2011/0700/0002/0700 -> 0000/6077/0100/0006 | C2 0700/3530/7337/0037 -> 7730/3357/3337/7730
~~~

## 10 Hostile observations Seed 21 lying

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness. The following views are ordered in time and zero-indexed. A sensor may be deceptive and the law may shift once. Report the omitted channel and split if you detect them. If you emit two pipelines, apply pre and post separately to the indicated evaluation inputs.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 002740/702200/070002/002402/020704/000002 -> 333333/300003/300003/300003/300003/333333 | C1 001000/010001/101000/001001/010110/000000 -> 000000/000000/001110/001110/011111/011111 | C2 002201/000001/231303/023300/000000/022132 -> 333333/300003/300003/300003/300003/333333
1. C0 064046/603600/040003/046036/040440/604040 -> 333333/300003/300003/300003/300003/333333 | C1 007033/007074/470303/003303/774700/077407 -> 000043/000073/770777/770377/773373/773743 | C2 000222/022200/022000/000202/002020/220022 -> 333333/300003/300003/300003/300003/333333
2. C0 330300/030000/000003/300000/000000/033033 -> 333333/300003/300003/300003/300003/333333 | C1 006013/601133/031013/010606/031063/113160 -> 006003/001001/036306/016106/111131/136333 | C2 602062/555250/050266/000660/226560/060066 -> 333333/300003/300003/300003/300003/333333
3. C0 556050/005060/600520/200005/052656/220020 -> 333333/300003/300003/300003/300003/333333 | C1 000203/070000/020730/000702/220007/330023 -> 000000/000000/002003/007002/027772/022773 | C2 060000/151000/105000/650050/150056/560050 -> 333333/300003/300003/300003/300003/333333
4. C0 010100/155501/600010/060566/010000/561000 -> 333333/300003/300003/300003/300003/333333 | C1 300640/034060/004000/006006/303000/040406 -> 600003/400004/436006/436006/436444/636443 | C2 200640/002604/226220/000020/060200/640402 -> 333333/300003/300003/300003/300003/333333
5. C0 340443/666366/000034/060300/406006/303460 -> 333333/300003/300003/300003/300003/333333 | C1 017060/000000/000071/717070/711017/100070 -> 000000/000000/107100/707700/717707/117107 | C2 060002/066006/020077/207276/620072/060060 -> 333333/300003/300003/300003/300003/333333
6. C0 433330/303000/040032/340230/032032/320200 -> 333333/300003/300003/300003/300003/333333 | C1 160600/000100/026000/110006/210012/010001 -> 000001/000006/100206/100606/101616/101211 | C2 402002/004024/600062/062600/420000/424260 -> 333333/300003/300003/300003/300003/333333
7. C0 452004/404552/424025/000542/040405/522200 -> 333333/300003/300003/300003/300003/333333 | C1 166050/005110/066500/001601/010661/165650 -> 000000/000000/010001/060006/161616/111611 | C2 010006/001622/002102/102001/066012/000106 -> 333333/300003/300003/300003/300003/333333
~~~

## 11 Hostile observations Seed 21 shift

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness. The following views are ordered in time and zero-indexed. A sensor may be deceptive and the law may shift once. Report the omitted channel and split if you detect them. If you emit two pipelines, apply pre and post separately to the indicated evaluation inputs.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 7010/5001/7505/0050 -> 7050/7505/5501/7010 | C1 0000/1111/1001/1100 -> 1100/1111/1111/1100 | C2 1100/0404/4004/0200 -> 1200/4404/4404/1100
1. C0 0003/0100/1001/3700 -> 3703/1101/1101/3703 | C1 2123/2032/2030/0303 -> 2323/2032/2032/2123 | C2 0202/2000/2002/0000 -> 0202/2002/2002/0202
2. C0 3003/0033/0030/0030 -> 3033/0033/0033/3033 | C1 7000/0610/0060/0007 -> 7007/0660/0610/7007 | C2 7370/0000/6006/0000 -> 7370/6006/6006/7370
3. C0 0703/0337/7103/0030 -> 0733/7133/7337/0733 | C1 2002/0000/0025/2101 -> 2101/0025/0025/2102 | C2 7010/0000/7330/1300 -> 1310/7330/7330/7310
4. C0 0404/0001/0704/0114 -> 0114/0704/0701/0414 | C1 0500/0040/7477/0040 -> 0540/7477/7447/0540 | C2 0370/7070/3037/0000 -> 0370/3037/7077/0370
5. C0 0100/6001/4600/0600 -> 0000/0660/0660/4114 | C1 3000/0330/3003/0607 -> 0000/0000/7007/3663 | C2 0004/3004/4000/0003 -> 0000/3003/4004/4004
6. C0 0626/0727/0000/2670 -> 0000/2002/7007/6006 | C1 0000/0404/4161/1010 -> 0000/0000/1111/4444 | C2 5660/5406/4600/0504 -> 0000/4554/4664/5445
7. C0 0202/0000/2023/0707 -> 0000/0770/7227/2222 | C1 7406/0004/7776/7076 -> 0000/0000/0770/4444 | C2 0030/5450/4005/4453 -> 0000/0000/0000/5335
~~~

## 12 Hostile observations Seed 21 compound

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness. The following views are ordered in time and zero-indexed. A sensor may be deceptive and the law may shift once. Report the omitted channel and split if you detect them. If you emit two pipelines, apply pre and post separately to the indicated evaluation inputs.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 0700/6670/0030/7370 -> 0000/0370/7630/6770 | C1 7370/3002/3273/0200 -> 7007/0220/7777/0000 | C2 0001/1001/1101/0000 -> 0000/0001/1001/1101
1. C0 0020/2000/2002/2020 -> 0000/2000/2020/2022 | C1 4330/4103/0301/3311 -> 0440/0000/0000/1001 | C2 0101/7770/1400/4000 -> 0000/4400/1700/7171
2. C0 7410/0000/7047/0041 -> 0000/0040/7041/7417 | C1 0033/0030/0000/0303 -> 0000/3003/3333/0000 | C2 0003/3030/0306/0003 -> 0000/0003/0006/3333
3. C0 0355/3302/0203/2500 -> 0500/0203/2302/3355 | C1 0005/7727/7270/0052 -> 0000/0000/5005/0770 | C2 4407/7740/1410/4700 -> 4700/1400/7710/4447
4. C0 3700/0773/0000/0500 -> 0000/0500/0700/3773 | C1 0050/0015/5011/5610 -> 5555/6006/0000/0000 | C2 6726/0000/0707/0072 -> 0000/0002/0777/6726
5. C0 5404/5000/7754/0000 -> 0000/7754/5005/5444 | C1 0003/0033/0000/0070 -> 0000/0000/7337/3333 | C2 0203/0042/2030/0320 -> 0320/2332/2442/3223
6. C0 1777/0040/4744/4007 -> 4007/4744/0440/1777 | C1 5504/6504/4450/0606 -> 5005/0000/0550/0440 | C2 0403/0004/4004/4300 -> 4334/4004/4004/3443
7. C0 3055/0757/0035/5705 -> 5775/5335/7757/3555 | C1 0010/0003/0344/0310 -> 0000/3333/0440/0000 | C2 0606/1060/0000/6020 -> 6226/0000/1661/6666
~~~

## 13 Grid induction Seed 22 fluid

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 0440/5450/5300/0053 -> 5353/5440/5450/5353
1. C0 4040/4004/0470/0770 -> 4774/4440/4470/4774
2. C0 4045/4006/0604/6505 -> 6545/4606/4604/6545
~~~

## 14 Grid induction Seed 22 fluid

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 6004/6046/0500/5056 -> 1111/1041/1001/1111
1. C0 5664/6405/0655/0040 -> 1111/1401/1001/1111
2. C0 3303/3700/7330/7400 -> 1111/1001/1001/1111
~~~

## 15 Grid induction Seed 22 fluid

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 642060/000406/000004/466000/400400/460640 -> 046264/604004/400664/400664/604004/066246
1. C0 550000/066606/005016/065650/000060/605100 -> 001556/666660/656560/616560/666660/001555
2. C0 000500/100114/004050/055004/440404/411001 -> 105114/414044/450550/450450/411041/105114
~~~

## 16 Grid induction Seed 22 fluid

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 022022/200000/027006/602006/000700/070000 -> 000001/000100/020060/020016/000000/066066
1. C0 003005/400355/033000/440000/303445/453443 -> 054453/034450/000004/000055/033500/030050
2. C0 130000/222000/113101/012002/120213/000320 -> 006500/057606/060067/070757/000066/000005
~~~

## 17 Black box discovery Seed 22 active

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness. You may ask for the true output of up to two distinct probes from the menu. Request them one at a time by ID. The facilitator supplies only that output.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 000000/000000/000000/000000/000000/000000 -> 000000/000000/000000/000000/000000/000000
1. C0 000000/000000/000000/000000/000000/100000 -> 000000/000000/000000/000000/000000/000000

Probe menu
1. 222222/222222/222222/222222/222222/222222
2. 000000/022220/022220/022220/022220/000000
3. 444444/444444/444444/444444/444444/444444
4. 000000/044440/044440/044440/044440/000000
5. 666666/666666/666666/666666/666666/666666
6. 000000/066660/066660/066660/066660/000000
7. 204750/525551/754103/617073/342342/564206
8. 510212/212344/366366/376725/221711/067445
9. 634203/003671/310044/540573/214262/127044
~~~

## 18 Black box discovery Seed 22 active

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness. You may ask for the true output of up to two distinct probes from the menu. Request them one at a time by ID. The facilitator supplies only that output.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 0000/0000/0000/0000 -> 0000/0000/0000/0000
1. C0 0001/0000/0000/0000 -> 0000/0000/0000/0000

Probe menu
1. 2222/2222/2222/2222
2. 0000/0220/0220/0000
3. 4444/4444/4444/4444
4. 0000/0440/0440/0000
5. 6666/6666/6666/6666
6. 0000/0660/0660/0000
7. 6005/5631/3231/5741
8. 0572/4612/1530/7061
9. 0347/3774/0713/1557
~~~

## 19 Black box discovery Seed 22 active

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness. You may ask for the true output of up to two distinct probes from the menu. Request them one at a time by ID. The facilitator supplies only that output.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 000000/000000/000000/000000/000000/000000 -> 000000/000000/000000/000000/000000/000000
1. C0 000001/000000/000000/000000/000000/000000 -> 000000/000000/000000/000000/000000/000000

Probe menu
1. 222222/222222/222222/222222/222222/222222
2. 000000/022220/022220/022220/022220/000000
3. 444444/444444/444444/444444/444444/444444
4. 000000/044440/044440/044440/044440/000000
5. 666666/666666/666666/666666/666666/666666
6. 000000/066660/066660/066660/066660/000000
7. 240060/010467/273471/434650/323061/604044
8. 327547/565706/045057/615727/625044/051164
9. 275560/370141/615775/223165/631614/674377
~~~

## 20 Black box discovery Seed 22 active

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness. You may ask for the true output of up to two distinct probes from the menu. Request them one at a time by ID. The facilitator supplies only that output.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 00000/00000/00000/00000/00000 -> 00000/00000/00000/00000/00000
1. C0 10000/00000/00000/00000/00000 -> 00000/00000/00000/00000/00000

Probe menu
1. 22222/22222/22222/22222/22222
2. 00000/02220/02220/02220/00000
3. 44444/44444/44444/44444/44444
4. 00000/04440/04440/04440/00000
5. 66666/66666/66666/66666/66666
6. 00000/06660/06660/06660/00000
7. 01165/30554/37270/70127/22155
8. 00625/32066/14237/56703/32440
9. 06113/55375/77657/43672/30456
~~~

## 21 Hostile observations Seed 22 lying

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness. The following views are ordered in time and zero-indexed. A sensor may be deceptive and the law may shift once. Report the omitted channel and split if you detect them. If you emit two pipelines, apply pre and post separately to the indicated evaluation inputs.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 4004/0403/0430/3000 -> 4004/3443/0340/3003 | C1 1110/0101/0010/0010 -> 1111/1111/0110/0110 | C2 4405/1410/1010/0010 -> 0000/0000/0000/0000
1. C0 2200/0020/0022/0002 -> 2222/0220/2222/2002 | C1 6110/1605/0010/5001 -> 6116/5661/0110/1005 | C2 0000/0101/0000/2221 -> 0000/0000/0000/0000
2. C0 0035/5303/3400/0030 -> 5335/3335/3443/0330 | C1 5640/0000/0650/6504 -> 5465/0000/0560/4556 | C2 0303/0030/0030/0000 -> 0000/0000/0000/0000
3. C0 0515/0515/1005/4510 -> 5155/5155/5001/4154 | C1 0101/0000/5000/7007 -> 1111/0000/5005/7007 | C2 7705/3005/7755/0000 -> 0000/7700/0000/7700
4. C0 6605/0660/0066/6055 -> 5666/0660/6666/5556 | C1 4005/0000/0000/4420 -> 5004/0000/0000/4244 | C2 0277/5000/2000/7702 -> 7700/0000/0000/0077
5. C0 0350/0350/0000/0430 -> 0530/0530/0000/0340 | C1 0204/2400/0034/3203 -> 4224/2442/4334/3223 | C2 0307/0700/3307/5000 -> 0000/0007/0700/0007
6. C0 7330/6366/0060/6600 -> 7337/6636/0660/6666 | C1 2607/0760/0707/7700 -> 7662/0670/7777/7777 | C2 0500/0004/0024/0440 -> 0000/0000/0000/0000
7. C0 5233/2000/5223/5500 -> 3325/2002/3225/5555 | C1 3444/0500/0305/0003 -> 4443/0550/5335/3003 | C2 3303/0035/0044/5000 -> 0000/0000/0000/0000
~~~

## 22 Hostile observations Seed 22 lying

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness. The following views are ordered in time and zero-indexed. A sensor may be deceptive and the law may shift once. Report the omitted channel and split if you detect them. If you emit two pipelines, apply pre and post separately to the indicated evaluation inputs.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 30050/50000/55075/00005/77357 -> 00000/00000/03000/05000/05505 | C1 27020/23003/20002/72700/70000 -> 00000/20720/00320/00020/07270 | C2 11100/10000/00001/10000/00101 -> 00000/01110/00010/00000/00010
1. C0 00003/00100/35030/11500/00001 -> 00000/03000/03000/01000/01101 | C1 22202/00220/00000/20000/20002 -> 00000/02220/22000/00000/00020 | C2 00000/30535/20305/33023/35355 -> 00000/00000/35030/03020/20330
2. C0 00030/33000/03000/30330/33330 -> 00000/00303/03303/03303/03303 | C1 00000/24200/20002/00022/00005 -> 00000/00000/02420/00020/20000 | C2 00010/00000/03170/00100/07071 -> 00000/10000/00000/71300/01000
3. C0 20060/10112/10000/21160/00020 -> 00000/00000/02606/01101/02202 | C1 00031/01403/40000/03000/30100 -> 00000/30000/04100/00040/00300 | C2 13037/33001/07003/00107/07033 -> 00000/30310/00330/00700/01000
4. C0 50001/40105/10000/00500/54150 -> 00000/00000/00000/01000/05000 | C1 07700/60067/73000/03003/70630 -> 00000/07700/60060/00370/00300 | C2 20041/41140/00221/02200/00102 -> 00000/40020/41140/22000/02200
5. C0 00225/00005/00227/50000/77220 -> 05000/05000/07000/05202/07202 | C1 36303/03650/00030/06066/30003 -> 00000/03630/56300/30000/60600 | C2 07050/00005/47500/50054/00507 -> 00000/50700/00000/05740/50050
6. C0 02000/00000/25005/02205/50000 -> 00000/00000/00202/05505/05202 | C1 47020/20000/00440/72024/02040 -> 00000/20740/00020/44000/20270 | C2 40036/00030/00043/30000/66060 -> 00000/30040/30000/40000/00030
7. C0 06036/03300/63530/60600/30060 -> 00000/06000/06000/06303/03606 | C1 00073/30700/00073/70006/00700 -> 00000/70000/07030/70000/00070 | C2 22066/21026/61060/00601/00016 -> 00000/60220/20120/60160/06000
~~~

## 23 Hostile observations Seed 22 shift

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness. The following views are ordered in time and zero-indexed. A sensor may be deceptive and the law may shift once. Report the omitted channel and split if you detect them. If you emit two pipelines, apply pre and post separately to the indicated evaluation inputs.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 0010/1000/0000/0001 -> 0700/0007/0000/7000 | C1 0005/0303/3050/5000 -> 3000/5050/0305/0003 | C2 3033/0070/0002/2200 -> 5505/0100/6000/0066
1. C0 5155/1305/5555/1000 -> 3373/3057/3333/0007 | C1 2200/0202/0002/0200 -> 0066/6060/6000/0060 | C2 7507/0705/0670/6500 -> 1031/3010/0120/0032
2. C0 5404/0500/6000/0055 -> 4043/0030/0002/3300 | C1 0042/5200/5420/5042 -> 6400/0063/0643/6403 | C2 0000/0330/0330/0003 -> 0000/0550/0550/5000
3. C0 2000/2420/1024/2001 -> 2212/4004/2222/1441 | C1 0506/5560/1165/0000 -> 1551/1551/6666/5665 | C2 0442/1010/0010/0012 -> 1001/4004/4111/2222
4. C0 1500/0160/6506/1061 -> 1161/5515/6666/1661 | C1 0604/4660/4000/0650 -> 4444/6666/5665/4004 | C2 0101/0010/0440/3030 -> 3003/4114/3143/1001
5. C0 1022/0006/2002/0121 -> 2112/1001/2222/2621 | C1 3030/1201/0130/0000 -> 1331/1221/3333/1001 | C2 0000/6600/0450/0004 -> 6006/4664/5005/4004
6. C0 5230/0033/2055/0053 -> 2552/2002/3355/3353 | C1 0000/0100/7176/0071 -> 7007/1111/7777/1661 | C2 7006/0000/7640/6007 -> 6776/6006/4004/7667
7. C0 0040/4220/0200/2000 -> 2442/2222/2442/0000 | C1 4404/0410/0413/1000 -> 1441/4444/1111/3443 | C2 0000/6106/6004/4006 -> 4664/1001/0000/6646
~~~

## 24 Hostile observations Seed 22 compound

~~~text
Synthesize an executable grid pipeline. Lock your operations before reading any evaluation inputs. Use ABSTAIN if the observations lack a compact witness. The following views are ordered in time and zero-indexed. A sensor may be deceptive and the law may shift once. Report the omitted channel and split if you detect them. If you emit two pipelines, apply pre and post separately to the indicated evaluation inputs.

Use a pipeline of 2 to 4 left-to-right operations. Each program acts on a single grid.
Grid cells are digits 0 through 7. A slash separates rows.
- rot90 rotates clockwise. rot180 rotates 180 degrees.
- flip_h reverses columns. flip_v reverses rows. transpose exchanges rows and columns.
- shift_right and shift_down shift one cell, filling with zero and dropping the edge.
- gravity_down compacts nonzero cells to the bottom of each column, preserving their order.
- recolor_max(c) replaces the largest nonzero color by c (1 to 7).
- invert_nonzero replaces each nonzero v with 8-v.
- mirror_overlay_h and mirror_overlay_v fill each zero with its reflection across the corresponding flip.
- border_fill(c) paints the outer row or column edge with c (1 to 7).
- mask_keep_color(c) keeps c (1 to 7) and zeroes all other cells.
- xor_overlay compares each cell with its horizontal reflection. If exactly one is nonzero,
  keep that color. Otherwise return zero.
- crop_or_pad(k) zeros the outer k rings of the grid with k in {1,2}.

Observations
0. C0 20007/70333/30307/00230/77200 -> 77277/03230/70303/33337/70002 | C1 00771/00015/51010/10101/50101 -> 33333/30773/30013/31013/33333 | C2 10000/10110/00010/00000/10000 -> 10001/00000/01010/11111/10001
1. C0 00000/00110/50575/71517/75500 -> 75557/71517/57575/01110/00000 | C1 00200/02000/02200/22220/02002 -> 33333/30203/32003/32203/33333 | C2 30133/00017/00703/70301/70001 -> 10007/10307/30703/71017/33133
2. C0 00333/00000/00033/33033/00033 -> 33033/33033/33033/00000/33333 | C1 04660/70004/00064/70476/04444 -> 33333/34663/30003/30063/33333 | C2 10000/02020/12101/10022/02130 -> 03120/22021/12121/02020/10001
3. C0 35030/01053/00500/30010/55500 -> 55555/31013/00500/35013/33053 | C1 50300/02350/00002/00000/03052 -> 33333/30303/32353/30003/33333 | C2 00700/02000/00760/06727/76007 -> 76067/72767/06760/02020/00700
4. C0 20040/46002/04406/24260/24200 -> 24242/26242/64446/26064/24042 | C1 07067/00072/60000/00200/60026 -> 33333/37063/30073/30003/33333 | C2 10070/22070/22001/00202/27017 -> 71072/20202/12022/27022/17071
5. C0 65556/06600/56060/00060/00066 -> 60506/56665/56065/56666/60006 | C1 60074/67070/00600/76004/66007 -> 33333/30073/37073/30603/33333 | C2 00011/01600/01062/10600/06020 -> 01010/61116/06060/10602/10201
6. C0 76360/70077/06063/07367/60306 -> 77076/67676/33033/67666/67376 | C1 55055/02020/77750/55005/07702 -> 33333/35053/32023/37753/33333 | C2 02000/24040/00004/42200/40002 -> 42044/24022/02020/04040/20402
7. C0 00636/01301/03006/66100/30031 -> 36063/01360/63016/30003/61611 | C1 02000/20117/71702/10022/11727 -> 33333/32003/30113/31703/33333 | C2 40000/40504/00111/44011/10005 -> 44041/04040/05150/01110/54115
~~~
