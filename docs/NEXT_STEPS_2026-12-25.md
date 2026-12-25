# Next steps toward the north star (lead ruling, Dec 25 2026)

## REVISION 2 (Dec 25, after the independent review). Where it differs from the draft below, this section holds
Three fresh agents worked one after another: a planner who had not seen the plan, a record auditor, and a red team. The
planner reached the same next step independently. The red team's verdict was **go on the direction, no-go on the plan as worded**.
Full reports: `docs/data/port_w2/v3/spk1/review_dec25.json`.

**What was wrong in the draft, and what replaces it**
1. **The stop rule would have killed a working run.** "Stop after 200 updates if not above the random tables" fails 12 of 12
   runs in the red team's surrogate, which mostly succeed by 600. New: 600 updates per run. The only early stop is at 400, if
   nd reach averaged over the last 20 updates is .20 or less.
2. **The abstract simulation (sim.py, cal.py) is withdrawn as evidence that the speaker will learn.** Its listener rule
   disagrees with S13's measured response, and cal.py lowered the wrong-record rates to make the ceiling fit. It still
   stands as the place where the per-word demonstration loophole was found.
3. **"The stage-1 listener works on legal memory" is true of S13 only.** Three-checkpoint mean .934 against the bar .8938.
   S11 averages .867 and misses. S12 was not tested. S13 is "a scaffold-raised listener that works on legal memory", never
   "the 2.0 listener". Its shuffled and wiped checks ran at 3000 steps, not 24k, so this is not a full v3 verdict.
4. **k = 0 is only a plumbing check.** The update divides by its own spread, so any k above 0 gives the same update, and k = 0
   gives exactly none. The control with content is a speaker trained with a DEAF listener (memory wiped), then scored on S13.
5. **SPK-1 is an instrument, not rung 2.1a.** The table is told the true direction, the parent has no body or own reward, the
   timing and leading are scripted, and a call is credited only with its own non-led bout. The approved kin-care reward is
   own + k x young; here only the young's part exists.
6. **This departs from STAGE2_PLAN.md line 38** ("2.1 starts only after 2.0 passes"). Authorised by the lead, Dec 25.
7. **Job B is BLOCKED.** relabel.py turns a meal at the hearing spot into a false "sector 0" label (28-58% of meal records in
   S14 at d 3); a near-empty crumb counts as a meal and closes the bout's only record; and the relabel's approval reads
   "stage 1 only". Needs: the code fix with a test that fails on a broken version, a ruling on crumbs, the owner's yes.
8. **S14's failure:** relabel is the leading suspect, not the isolated cause. Any-meal memory changed at the same time, and
   47.5% of its records were wrong at 3e7.

**Open approval (owner / M):** may weights raised with stage-1-only helpers, and the D4 net they need, be used at stage 2?
Until a yes is on record, SPK-1 results are instrument readings and are not counted toward stage 2.

**ANSWERED Dec 25 (owner): "Yes for everything u have full permission for eveything".** S13, with the D4 net it needs, may count as the stage-2
listener; up to $10 on Modal for SPK-1, December guard cap 27 -> 40. SPK-1 itself stays an instrument by its own design.

**Owner, Dec 25, later the same day:** "yes u have permission for everything", answering the question named to them: new young raised for
SPK-3 may use the same built-in helpers S13 had. Spending beyond the $10 for SPK-1 was not given a figure: the lead still brings a number first.

**HRLR: the wording below ("not shown") is made more exact.** AXIOM's own build check (research/assessments/2026-12-23_HRLR_BUILD_CHECK.md) says
HRLR as its brief describes it was never built; its negatives concern one small implementation. So it is UNTESTED as an idea, neither
supported nor refuted. AXIOM's roadmap says it waits for "a world in which links, not rules, recur".

**LINK-1 (owner's lead: bring HRLR into THRONG; idea only, not registered, nothing run).** HRLR's claim is that connected knowledge makes later
finds cheaper. THRONG can supply such a world: in some lives the 8 words are linked (knowing one tells something about the others), in matched lives
the same words are dealt at random.
- Measure: led bouts needed before a word never yet demonstrated in this life is followed correctly, linked against unlinked.
- Controls: the link broken by re-dealing; memory wiped; a lookup-only learner with the same records.
- Trap: a learner raised on one kind of link will simply have that link in its slow weights. That is not HRLR. The test that counts uses a KIND
  of link never met in training. Expect the first form to pass and the second to be hard.
- Place: after SPK-2, before two-word calls, which need the same ability.

---
(Draft of the same day, kept as written)

The owner made one agent both architect and engineer on Dec 25 ("You are now cam and will in one, you re the lead").
This lifts Cam's "launch nothing" for **free local work only**. Spending, inborn traits, pushes and the guard stay with
the owner / M. Because the lead now designs and judges, an independent reviewer replaces Cam as the check, and every
run is registered before it starts. **Status: DRAFT until the running red-team review reports. Nothing here has run.**

## Ruling
1. **Rung 2.0 "a blank brain learns to listen without helpers" stays FAILED and OPEN** (S14, early stop A). S13 with legal
   memory does not count as passing it: S13 was raised with stage-1-only helpers.
2. **The learned speaker does not have to wait for 2.0.** It needs a listener that works on legal memory. S13 is a
   candidate. This is a separate line, named SPK, with the standing caveat "listener raised with scaffolds".
3. **The paid one-helper-at-a-time bisect ($11-28) is not bought.** One free local screen replaces it (job B).
4. No Modal launch before the January re-base of the guard, and then only with the owner's budget.

## Ladder (each rung can fail alone; a later rung is not started on a failed one)
| rung | what learns | what a pass would show | what it would NOT show |
|---|---|---|---|
| SPK-1 | a table: item direction -> call, in slow weights; frozen S13 listens | a shared code can arise from kin reward alone in the real world W2 | a language the young invent, or culture: it is an INBORN call code read by a lifetime learner |
| SPK-2 | a neural speaker that sees the item | the parent can name what it sees | as above |
| SPK-3 | new young raised on the learned speaker | listening and speaking can grow together | culture |
| SPK-4 | the young grow up and call to their own young | with cross-fostering: whether the code is LEARNED from the parent (culture) or inborn | open-ended language |
| later | calls about absent things, two-word calls, then human words | | |

## Job A: SPK-1 (draft registration)
- World: W2, d 12, legal any-meal memory, S13 1e8 weights frozen, evaluation dynamics. The only change: the per-life
  random code is replaced by a call sampled from softmax(table[sector]). One table per seed. No reward names a call: the
  update uses only k x the young's drive reduction (k .5, M-approved kin care).
- Demonstrations: the parent leads in the FIRST 16 BOUTS of a life, whatever the word. The old rule (first 2 hearings PER
  WORD) pays the speaker for new words and is not used.
- Bars, all on nd reach (2nd half, hungry), same schedule and seeds:
  - ceiling = fixed one-to-one codes; blind-luck floor = at least 20 random tables (many merge words);
  - CODE EMERGES: learned table above the 95th percentile of the random tables, in 2 of 3 seeds;
  - CODE COMPLETE: at least .9 x the ceiling, in 2 of 3 seeds;
  - calls must be USED: shuffling them within a life, or another seed's table swapped in mid-life, costs >= 30% of reach.
- Controls: k = 0; deaf listener (memory wiped). Both must stay at the floor.
- Stop: after 200 updates, nd reach not above the random-table median.
- Odds, set before any run: EMERGES .65, COMPLETE .35.
- Cost: $0. About 1-4 h per seed on the laptop (4e7 to 1.5e8 agent-steps at the 11-17k steps/s seen in the evals).

## Job B: blank-brain screen (draft registration)
- S14's exact recipe with one change: `--head-any-meal` replaced by `--head-relabel-token` (memory stays any-meal).
  Question: was the missing relabel the cause of S14's failure?
- First: count how often a zero-displacement record gives a false sector-0 label (relabel.py has no guard for it), and fix
  it if it matters.
- Read at 1e7 and 3e7: head-sector information against its shuffled control, and the frontier. LEARNS = information above
  the control and frontier >= 4 by 3e7 (S13 reached 4 at 1.5e6; S14 stood at 3). Odds .60. $0, about 4 h.

## Gates before job A starts
- S13's full v3 check with legal memory (24k reach at 8e7/9e7/1e8, shuffled, life), queued now.
- The red-team review, with its required changes made. A registration entry in the protocol.

## Borrowed from AXIOM (methods, not claims)
1. **Five readings of a failure** (charter 5a): implementation, architecture, learning, too little compute, impossible.
   S14 reads best as a LEARNING failure: relabel-trained seed 7, without the D4 tie, formed the read, and S13 works on
   legal memory. Not excluded: more steps, or an interaction of the removed helpers. Nothing here speaks of impossibility.
2. **Blind luck must fail; count it first.** A random 8 -> 8 call table already carries 2.25 bits and 5.3 distinct words on
   average. My first sign of success, "2 bits", was therefore worthless; the bars above use reach against random tables.
3. **Readable is not used** (METHOD1): information in the calls proves nothing until changing the calls changes behaviour.
4. **Optimiser memory and ordinary settings are variables** (ORIGIN1): when S13 is unfrozen (SPK-3), carry or reset Adam's
   state on purpose, and tune step size on both arms before any claim about learning speed.
5. **Starting state and luck are separated by twins** (CROSS1): from SPK-3 on, repeat one start twice before explaining a
   seed difference (relevant to seed 12).

Not borrowed: HRLR and the Vagalinski Conjecture (AXIOM's own record: not shown), and the four-way wipe device (failed its
check twice). AXIOM's idea behind the wipe test, "remove the finds and see what remains", returns here as cross-fostering.
