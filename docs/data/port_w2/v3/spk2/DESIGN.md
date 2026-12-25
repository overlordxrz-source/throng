# SPK-2: a speaker with a small brain that sees the food and picks the word (registered in RESEARCH_PROTOCOL.md, Dec 25)

**Question.** Can the young's own drive reduction teach a small network, which only SEES where the food is, to call in a way a frozen young can use,
including at distances it was never trained on?

**What is new against SPK-1.** SPK-1's table was handed the true direction. Here the direction label is never used. The speaker receives a blurred but noiseless map of the food's exact position relative to itself; the trainer's
baseline knows the exact place. So the task is "map a clean picture of a position to a word", not "find food in a scene".

## Step 0, measured first (laptop, nothing trained; oracle.py, a*.json, b*.json)
One-to-one code by nearest line, frozen S13, 24 worlds, nd reach:
| world | one-to-one | uniform | random codes 0 / 1 |
|---|---|---|---|
| on the 8 lines, distance 12 | .826 | .104 | .550 / .596 |
| on the 8 lines, distances 4, 6, 8, 12 | .861 | .070 | .561 / .586 |
| any angle, distance 12 | **.340** | .069 | .223 / .199 |
| any angle, distances 4, 6, 8, 12 | .518 | .097 | .381 / .427 |
S11: lines .650, any angle .465 (mixed distances). So at any angle even a perfect 8-word code fails the plan's O-pair bar (.9 of the on-line value):
the young sees food only when next to it and was raised on the lines. (One code, 24 worlds. At distance 12 reach falls from .65 near a line to about .1 midway between two.) **In-between angles are therefore not in the registered test.** Distance is what
makes sight non-trivial: 32 training places (8 lines x 4, 6, 8, 12), 16 held-out places (8 lines x 7, 10; none shared).

## The speaker
- Sight (net.py, `eye`): 49 blurred receptors on a square 7 x 7 grid over +-12 cells. Nothing is binned by angle or direction, but the picture
  is clean enough that a linear readout names the line perfectly (reviewer). It sees ONLY the called
  food: no world food, no obstacles, no noise. This sight is an inborn trait and is named to the owner as one.
- Network: 49 -> 32 tanh -> 8 words (1,864 weights), drawn at random per seed. The word is sampled.
- Reward: .5 x the young's own drive reduction over the bout (as SPK-1). Nothing about words, directions or correctness. REINFORCE; credit centred per PLACE;
  Adam lr .03, entropy .03, 600 updates of 128 lives x 3000 steps; the parent leads the first 16 bouts of a life; led bouts give no credit.
- lr and entropy were chosen on a free simulated listener (surr2.py, surr_grid*.txt), before any real training run.
- Listener: frozen S13. Trainer `spk2.py` sha256 afb482ce..., built by build2.py from the frozen SPK-1b trainer.

- Learning risk (reviewer's measurement in the real world): credit per hit about .6 sd (surrogate assumed .47). In the surrogate learning fails below about .20. Nobody has run
  more than 3 real updates at these settings; the reviewer puts failure of reading 2 at about 10%.

## Arms
- **Learned:** 8 speakers, seeds 20-27. **Dealt credit (null):** 8 speakers, seeds 30-37 (separate seeds): credit dealt at random among bouts whose food was at the very
  same place. Same credit sizes, no word signal.
- **Already-decided control:** 60 random committed codes (one word per line at every distance; words may repeat). These get direction for free, so they are a hard control.

## Registered readings (score2.py; unit = training seed; key sets 40-45, never used before)
1. **Reward:** learned > dealt, nd reach, training distances, exact one-sided rank-sum p < .05. A low bar: dealt networks stay undecided. It shows only that a word signal is needed.
   The size of this gap is not quoted as the effect.
2. **Beyond deciding (carries the claim):** learned > the 60 random committed codes, one-sided rank-sum p < .05. The gap to these codes is the effect size.
3. **New distances:** 1 and 2 again on the bouts at 7 and 10, in lives where 4 bouts in 5 are at trained distances. So the word at a new distance must agree with the trained code.
   It shows only that the code carries to places 1-2 cells from trained ones; it excludes a table with one entry per exact cell.
4. **Sanity check of sight:** true sight beats another bout's sight AND direction-hidden sight in at least 7 of 8 learned speakers each. Any speaker that passes 2 should pass this.
- **SEEING SPEAKER** = 1, 2, 3 and 4. **CODE ONLY** = 1 and 2 without 3 or 4. Otherwise **NOT SHOWN**.
- Secondary, no claim rests on them: distinct words, one word per line across distances, speakers above random p95 and at the .9 bar, favourite-word score,
  distance-hidden sight, shuffled calls, transfer to S11. The SPK-1b reviewer asked for distinct words in the bar; they stay secondary because word count explained 82-87% of
  reach over random codes, so reading 2 mostly covers them.

## Changed after the pre-registration review (review_prereg_dec25.json: GO AFTER FIXES)
Reading 3 as first written used lives with ONLY distances 7 and 10. The young learns the words afresh in each life, so a speaker with wrong words there passed too (reviewer: .788
against .804 for the right code). Repaired as above and replayed by the lead (S13, 32 worlds, key set 74; fake_*.json), bouts at 7 and 10: right code .846, neighbour's word at 7 and 10
only .219, uniform .186, random codes .467 / .604.

## Order, early stop, incomplete sets
- **First wave: the four learned runs S13L20-L23.** Early stop: if fewer than 2 of the 4 end with nd (last 20 updates, run.out) of at least .30, nothing more is launched and the
  result is NOT SHOWN (stopped early). Otherwise the other 12 are launched. Nothing is changed between the waves. The wave's runs count in the final test.
- A run that crashes may resume within its own cap. If any run does not reach 600 updates within its cap there is no verdict unless the owner approves more money.
- Before scoring, read the account meter. A scoring is repeated only if SPK-2's metered spend plus its cap stays at or below $6.

## What a pass would NOT show
Sight among clutter, food off the lines, distances outside 4-12, places far from trained ones, learned timing, no scripted parent, speaker and young learning together, culture. The young is frozen and
was raised on scripted one-to-one codes.

## Money (owner's yes, Dec 25: up to $6)
16 runs x cap $.30 + 2 scorings x cap $.45 = $5.70 at most. Expected about $3.2. At most 4 containers. Item watch: runs rate 4.212 cap 3.84 (stops at 4.80); scoring rate 2.106
cap .72 (stops at .90).

## Checks done before review
Same numbers as SPK-1b at one distance, exactly. Scrambled direction label (--audit 1 v 2): network after 2 updates bit-identical. Gradient against finite
differences 3e-12. Dealt credit: mean gradient zero within error. Stop and resume = straight run, exactly. Scorer: 10 fake sets behave as intended.
