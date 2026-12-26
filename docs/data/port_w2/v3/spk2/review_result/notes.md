review started Sat Dec 26 00:46:29 EET 2026
A. No diff in DESIGN, score2, spk2.py, net.py, spk2_main, build2, surr2, modal_spk2.py since 03361b5. Trainer sha afb482ce ok, listener shas ok. 16 runs, one container start each, SHA 9651162 in provenance.
 Early stop 4/4 (.529 .704 .618 .610) before wave 2 (21:15:27 -> 21:16:02 UTC). Predictions 279-283 logged 22:28 before launch 23:04 EET.
Replay prediction (before run, key set 90, 32 worlds, laptop): fresh codes rand:60-79 mean .44-.54, learned .58-.70, gap .08-.20 (p .85); gap <= .03 would sink reading 2
a.txt/b.txt: npz hashes match both scorings; P_next = net(eye) to 1e-15 (scored table is a function of sight only). Box key sets 40-43 = toy listener. Exact p: r1 1/12870=.000078; r2 .0000322 (S13), .0000099 (S11); r3 .000078/.0000313.
 joint bootstrap worlds+seeds+codes gap S13 +.144 CI [.097,.191], S11 +.114 [.082,.145]. survives per key set, hits/world, mean world rate. Word-count-stratified gap +.051/+.042.
 food/world: learned 34.02 rand 33.85 perm 33.84 (nearly no difference in total food; S11 v random p .06)
E: 15/15, 25/50, 65/220 reproduced; line i,i+1 are 45 deg apart (verified, incl 7-0). Speaker-level permutation learned p .00005, dealt 25/50 v null 14.3 p .0005 (smooth sight alone tilts dealt too). untrained nets 1214/2722=.45.
 residual CI words+pairs S13 +.009 [-.004,.021], S11 +.003 [-.010,.015]; only 3 random codes have all-adjacent sharing (.635 .719 .617 like learned).
 SPK-1b tables: I count 5 of 10, not 5 of 9 as the entry says.
 surrogate w/o listener geometry (surr_adj.txt): eye 18/19 adjacent; line-indicator sight 9/15 (rechecking with more seeds)
F replay: key set 90, laptop, 8 learned v 20 FRESH codes rand:60-79, 32 worlds: .642 v .510, gap +.133, exact p .0028, joint CI [.056,.212]; unif .167 perm:0 .759. Prediction hit.
Surrogate with no neighbour geometry: smooth eye 63/67 adjacent (150 seeds), line-indicator sight 24/75 (250 seeds, chance .286) -> smooth sight is SUFFICIENT for neighbour sharing.
VERDICT DRAFT: STANDS WITH CORRECTIONS (wording only). Corrections: 5 of 10 not 5 of 9; swap=nodir one control on one key set; 7 and 10 are in-between places 1-2 cells away; total food unchanged; reading 2 = more distinct words + neighbour sharing.
