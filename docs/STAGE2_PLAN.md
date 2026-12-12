# Stage 2 plan (Cam Dec 12 ~00:45Z item 2; docs only, no runs)

Dec 12 2026, Will. A proposal for Cam and M. Nothing here is registered or launched. It supersedes the stage-2 half of
`docs/STAGE2_STAGE3_DESIGN.md` (Nov 12) where the two differ. The differences are marked **[supersedes Nov 12]**.

## 0. Where stage 1 left us

- **Stage 1 is CONFIRMED.** A scripted parent calls the item's direction with a random code per life and leads the young
  on the first two hearings of each word. A newborn with the inborn episodic memory and three stage-1-only helpers
  learns the code within one life. It reaches .932 / .984 of the oracle on non-demonstrated bouts (2 of 3 seeds), and
  lives 1.63x as long as a deaf twin in the same world.
- **Open: late instability.** Seed 12 lost its diagonal headings after 8e7.
  - The rescue test (item 1, Dec 12) re-ran 8e7 -> 1e8 from seed 12's own checkpoint. Neither arm collapsed: constant
    LR .956, anneal .977 (seed 12 originally .761). The constant-LR re-run diverged from seed 12's log at its second
    update, so the collapse is a chance event under float noise, not a property of the 8e7 state.
  - Cam's reading: uninformative about the anneal; Cam rules. Until then every stage-2 run reads 8e7 / 9e7 / 1e8 and
    reports drift (section 4).
- **Seed costs:** a learner seed to 1e8 costs $5.1-5.5 on L4 (17.4k-18.8k s), and the deaf twin $1.2. About $8 of the
  $41 remains after the rescue.

## 1. Rung order (2a)

**Recommendation: keep Cam's order (2.0 before 2.1), with one change. Strip all three helpers in one seed first, and
go one at a time only if that seed fails.**

- **Why 2.0 comes first.** 2.1 removes the scripted speaker, so "called food" and "success" stop existing (section 2).
  A stage-1 learner that needs them cannot be the listener of 2.1. Stripping them under the scripted parent keeps
  everything else fixed, so a failure has one cause. Going to 2.1 first would mix two changes, the speaker and the
  helpers, and a failure would not say which one broke it.
- **Why all at once first.** Each strip is one learner seed (~$5.5). One at a time costs 3 seeds ($16.5) even when all
  three turn out unnecessary.
  - All at once costs 1 seed. If it passes, two more seeds confirm it ($16.5 in total, and the work is done).
  - If it fails, the one-at-a-time order below finds the culprit, which costs one extra seed over Cam's plan.
  - My p that the all-stripped learner passes: .35. The relabel was introduced to break a label bootstrap loop (Nov 16)
    that K = 2 demonstrations may now break on their own. The D4 tie fixed private side-path locks (Nov 18).
- **One-at-a-time order (Cam's): D4 tie -> memory label "any meal" -> relabel.** I agree with the order. The relabel
  propagates solved-record labels, so it is stripped last: after the memory label changes, a "solved" record means
  something different (section 2), and the relabel should be judged on the new labels.
- **2.1 = learned speaker, both gain.** 2.1 starts only after 2.0 passes. It keeps the 2.0 listener recipe unchanged.

## 2. The helpers under a learned speaker (2b)

Rule A5 (Nov 15): every training input and target must come from what the agent perceived in its own life. Measuring
may use world state; training may not. Once the speaker is learned, the world no longer knows what a call refers to.
"The called item" and "success at the called item" are undefined.

| helper | what it does now | legal under a learned speaker? | replacement |
|---|---|---|---|
| D4 side tie (`--d4-side`) | Inborn wiring: the policy's side path is equivariant to the 8 rotations and reflections of the grid, so no heading gets a private bias | **Yes.** No referent information. It assumes only that the world has no preferred direction, which stays true | Keep it as inborn wiring if its strip fails. M's card (section 6) |
| Called-food tie (memory record closes on the CALLED item) | The record of a hearing is completed by where the young ate the item that call named | **No.** It needs to know which item the call named | Close the record at the young's next meal of ANY food, or at T_max / death. M's stated stage-2 default (Nov 15) |
| Relabel (`--head-relabel-token`) | The head's target for a hearing = the sector of the most recent SOLVED record of the same token | **Only in the "any meal" form.** "Solved" must become "this record of the token ended in a meal" (own perception) | The any-meal relabel. Or drop it if 2.0 shows it is unnecessary. Flag dropped at stage 2 (M, Nov 16) |
| Own-meal head label (`--head-own-meal`) | The head learns only from bouts the young ended by eating | Yes, once "eating" means any meal | Same any-meal change. An approved drive, not a helper |
| Scripted parent: demonstrations (K = 2), waiting, hunger-gated calls | The world's scaffold | Replaced by the learned parent in 2.1 | Leading, waiting and when to call become the parent's own behaviour (section 3) |

## 3. The learned speaker, rung 2.1 (2c)

- **Who calls.** The young's own parent, a member of the same lineage (one set of slow weights per lineage; role by age).
  The young hears only its own parent, as in stage 1.
- **When it calls.**
  - **2.1a (first): scripted timing, learned content.** The world opens a bout exactly as in stage 1: the young is hungry,
    and an item appears at distance d in sector s. At that moment the parent emits one token from its speak head, or
    silence.
  - **2.1b: learned timing.** The parent can speak at any step. 2.1b starts only after 2.1a passes.
- **What the parent perceives.** The parent sees the item through its own sight: an adult view large enough to cover
  the curriculum's distances. The young keeps the 7x7 view. The parent never receives the code or the sector as a label.
  - The young's hunger must also be perceivable to the parent: either the bout-open timing of 2.1a, or a begging
    action the young can take in 2.1b. A5 audit required before any run.
- **Where the code comes from.** It is emergent: the parent's speak head maps what it sees to tokens. No random code is
  assigned per life.
  - A fixed lineage code could be learned into the young's weights, which would no longer test in-life learning.
  - **Proposal:** 4-8 lineages with separate speaker weights, and each newborn fostered to a random lineage's parent.
    The young then still has to learn its foster parent's code within its life.
  - Inborn versus learned listening is then measured by cross-fostering. Stage 3's instrument exists only in the old
    harness (`learnability.py --crossfoster`, Nov 12). It is clean but uncalibrated (perfect listeners ~70% at 16 probes)
    and would need porting to W2 v3.
- **The speaker's learning signal.** Homeostatic only. There is no term for correct calls, or for calls at all.
  - The parent gains through its offspring:
    - **reproduction paid from gathered energy:** an energy threshold or cost per offspring, so food intake drives
      fitness (Cam, Nov 13);
    - **inherited slow weights with lineage selection:** lineages whose young survive and breed more are copied, with
      mutation. Both are M-approved.
  - **Gradient path, needs a ruling.** Within one lineage, PPO credits the speak head only with the parent's OWN reward,
    which the call barely changes. Selection over 4-8 lineages alone is a very slow optimiser for a speak head.
    - The Nov 12 draft used an inclusive-fitness reward: own drive reduction + 0.5 x the young's (Cam, Nov 9, W2 v1:
      "nothing is rewarded for messages").
    - That term is homeostatic (it is the young's drive reduction) and names no call. But it is a reward on another
      agent's state, so **Cam/M must rule whether it counts as "homeostatic only" [supersedes Nov 12, which assumed it].**
    - My recommendation: allow it, k = 0.5, with a k = 0 arm as the control, because the parent's speak head then gets a
      gradient through the young's meals.
- **The oracle for a speaker rung (oracle before learner).** Two oracles, both run before any learned speaker:
  - **(O-pair) the world still allows listening.** A scripted parent with a consistent code, plus the CONFIRMED stage-2.0
    listener, in the 2.1 world (adult sight, lineages, reproduction). It must reach >= .9 x the perfect-input oracle on
    non-demonstrated bouts. Otherwise the 2.1 world changes broke the listener, and nothing is learned about speakers.
  - **(O-decode) how much the calls say.** For a learned speaker, an ideal decoder reads that life's realized call ->
    sector table, fitted on held-out bouts, and follows it perfectly. Its reach is the most a perfect listener could get
    from these calls. The deaf twin is the floor.

## 4. Registered measures per rung (2d)

| rung | primary | controls | speaker-side test | seeds / stop |
|---|---|---|---|---|
| 2.0 (each strip, or all at once) | v3: nd reach, d12, 24k, 2nd half, hungry, mean of 8e7 / 9e7 / 1e8 >= .9 x reference (.8938) | shuffled <= 30% of true; wiped; life vs the same-world deaf twin (LB > 1) | n/a (scripted) | 1 seed per strip; the final config 2 of 3. Early stops A (3e7) / B (5e7) as in stage 1 |
| 2.1a | young's nd reach on bouts with the parent frozen in place (call-only probe), vs the twin | wire-off arm (young hears zeros); O-pair; O-decode | (i) ablate: silence the parent; (ii) swap: calls from another bout; (iii) foster swap: another lineage's parent. Each must drop reach >= 30% with paired > 2 SE. Call-sector MI, shuffle-corrected | 3 seeds, 2 of 3. Stop at 5e7 if call-sector MI < .1 bit AND young reach <= twin + .05 |
| 2.1b | as 2.1a, at learned call times | as 2.1a | as 2.1a, plus the call-timing profile (when the parent speaks) | as 2.1a |

- **The non-demonstrated population.** Under a learned parent, the parent may lead the young (its own behaviour). The
  primary reading therefore uses the call-only probe, where the parent calls but cannot move. Free-parent reach is
  reported alongside it.
- **Late stability (Cam's stage-2 prerequisite):** every 2.x verdict reports the 1e8 reading against the 8e7-9e7 mean
  and flags a drop > .03. The anneal is standard only if Cam rules so after the rescue (both arms held; section 0).
  Recommendation: make the anneal standard anyway, as a cheap precaution rather than a proven fix. In R1 it cost
  nothing (.977 at 1e8), and its late updates were 7x smaller (step size 23 vs 177). One draw per arm cannot show that it
  prevents collapses.

## 5. Cost (2e)

| item | estimate (L4) |
|---|---|
| 2.0 all-stripped, 1 seed + a new twin without D4 | $5.5 + $1.2 = $6.7 |
| 2.0 pass branch: 2 confirming seeds | +$11 |
| 2.0 fail branch: bisect, 2-3 one-at-a-time seeds, then 2 confirming seeds | +$11-28 |
| 2.1 build checks + O-pair + O-decode | ~$2-4 |
| 2.1a: 3 seeds, 2 learning agents per lineage, ~2-3e8 steps each | $30-50 |
| 2.1b | $30-50 |
| **Total, stage 2** | **~$80-150** (2.0 alone: $18-35) |

- About $8 remains after the rescue. That covers the 2.0 all-stripped seed and nothing more.
- **Everything beyond needs new budget, which is M's call.** The guard is re-based Jan 1.

## 6. Decisions for M (2f), each with a recommendation

1. **Inborn wiring: keep the inborn episodic memory through stage 2.** Recommend YES. It is M-approved (Nov 15) and
   carries no referent information. A learned write replaces it later.
2. **Stage-1-only helpers: strip all three at stage 2 (2.0, all at once first).** Recommend YES. The called-food tie
   cannot exist under a learned speaker. The relabel survives only in its any-meal form.
3. **D4 tie at stage 2: if its strip fails, keep it as permanent inborn wiring.** Recommend YES. It encodes only "no
   preferred direction", which the world satisfies, and passes A5.
4. **Speaker gradient: inclusive-fitness homeostatic reward (k = 0.5, with a k = 0 control).** Recommend YES, ruled by
   Cam/M as "homeostatic". The alternative is selection only, with a much slower speaker.
5. **Lineages with fostering in 2.1, so in-life learning stays tested.** Recommend YES.
6. **Budget:** $18-35 for 2.0 and $60-100 more for 2.1. Recommend approving 2.0's all-stripped seed now (fits in the
   $8), and deciding 2.0's remainder plus 2.1 after its result.
