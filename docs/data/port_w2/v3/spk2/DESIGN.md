# SPK-2: a speaker with a small brain that sees the food and picks the word (DRAFT until registered in RESEARCH_PROTOCOL.md)

**Question.** Can the young's own drive reduction teach a small network, which only SEES where the food is, to call in a way a frozen young can use,
including for places it was never trained on?

**What is new against SPK-1.** SPK-1's table was handed the true direction. Here the direction is never given to the speaker or to its trainer.

## Step 0, measured first (laptop, nothing trained; oracle.py, a*.json, b*.json)
One-to-one code by nearest line, frozen S13, 24 worlds, nd reach:
| world | one-to-one | uniform | random codes 0 / 1 |
|---|---|---|---|
| on the 8 lines, distance 12 | .826 | .104 | .550 / .596 |
| on the 8 lines, distances 4, 6, 8, 12 | .861 | .070 | .561 / .586 |
| any angle, distance 12 | **.340** | .069 | .223 / .199 |
| any angle, distances 4, 6, 8, 12 | .518 | .097 | .381 / .427 |
S11: lines .650, any angle .465 (mixed distances). So at any angle even a perfect 8-word code fails the plan's O-pair bar (.9 of the on-line value):
the young sees food only when next to it and was raised on the lines. **In-between angles are therefore not in the registered test.** Distance is what
makes sight non-trivial: 32 training places (8 lines x 4, 6, 8, 12), 16 held-out places (8 lines x 7, 10; none shared).

## The speaker
- Sight (net.py, `eye`): 49 blurred receptors on a square 7 x 7 grid over +-12 cells. No angle, direction or distance is computed. It sees ONLY the called
  food: no world food, no obstacles, no noise. This sight is an inborn trait and is named to the owner as one.
- Network: 49 -> 32 tanh -> 8 words (1,864 weights), drawn at random per seed. The word is sampled.
- Reward: .5 x the young's own drive reduction over the bout (as SPK-1). Nothing about words, directions or correctness. REINFORCE; credit centred per PLACE;
  Adam lr .03, entropy .03, 600 updates of 128 lives x 3000 steps; the parent leads the first 16 bouts of a life; led bouts give no credit.
- lr and entropy were chosen on a free simulated listener (surr2.py, surr_grid*.txt), before any real training run.
- Listener: frozen S13. Trainer `spk2.py` sha256 afb482ce..., built by build2.py from the frozen SPK-1b trainer.

## Arms
- **Learned:** 8 speakers, seeds 20-27. **Dealt credit (null):** 8 speakers, seeds 30-37 (separate seeds): credit dealt at random among bouts whose food was at the very
  same place. Same credit sizes, no word signal.
- **Already-decided control:** 60 random committed codes (one word per line at every distance; words may repeat). These get direction for free, so they are a hard control.

## Registered readings (score2.py; unit = training seed; key sets 40-45, never used before)
1. **Reward:** learned > dealt, nd reach, training distances, exact one-sided rank-sum p < .05.
2. **Beyond deciding:** learned > the 60 random committed codes, one-sided rank-sum p < .05.
3. **New distances:** both 1 and 2 again at distances 7 and 10.
4. **Uses direction in sight:** true sight beats another bout's sight AND direction-hidden sight in at least 7 of 8 learned speakers each.
- **SEEING SPEAKER** = 1, 2, 3 and 4. **CODE ONLY** = 1 and 2 without 3 or 4. Otherwise **NOT SHOWN**.
- Secondary, no claim rests on them: distinct words, one word per line across distances, speakers above random p95 and at the .9 bar, favourite-word score,
  distance-hidden sight, shuffled calls, transfer to S11.

## What a pass would NOT show
Sight among clutter, food off the lines, distances outside 4-12, learned timing, no scripted parent, speaker and young learning together, culture. The young is frozen and
was raised on scripted one-to-one codes. A small smooth network on a few places generalises easily, so reading 3 is a check against a lookup table, not a feat.

## Money (owner's yes, Dec 25: up to $6)
16 runs x cap $.30 + 2 scorings x cap $.45 = $5.70 at most. Expected about $3.2. At most 4 containers. Item watch: runs rate 4.212 cap 3.84 (stops at 4.80); scoring rate 2.106
cap .72 (stops at .90).

## Checks done before review
Same numbers as SPK-1b at one distance, exactly. Scrambled direction label (--audit 1 v 2): network after 2 updates bit-identical. Gradient against finite
differences 3e-12. Dealt credit: mean gradient zero within error. Stop and resume = straight run, exactly. Scorer: 10 fake sets behave as intended.
