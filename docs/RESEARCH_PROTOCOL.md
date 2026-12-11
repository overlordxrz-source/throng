# THRONG Research Protocol

**Read this at the start of every session, before touching code or interpreting any result.**
It is the distilled output of the Sep 2026 audit, in which thirteen defects were found that
each had one property in common: something reported success while doing nothing, and a
measurement was taken anyway.

**Picking this up cold, on a new account or after a gap:** `docs/THE-ECOLOGY-NEVER-RAN.md`
has a "Status as of 2026-09-20" section at the top with the current blocker (both ecology
pressures were checked and one was structurally dead until that day's fix), what's fixed vs.
still open, and where the migration bundle (`~/throng_migration_2026-09-20/MIGRATION.md`) is.
Read that first if the question is "where do things stand," read this document for the
standing rules that produced those findings.

---

## Part 1 — Code integrity: prove the work happened

A success message, a green test, an absent error and a plausible wall-clock time are all
compatible with nothing having occurred. Before believing any step did what it claims,
**measure an effect**.

- **Iteration counts.** Assert the loop body ran. `n // batch` is zero whenever `n < batch`,
  the loop silently skips, and the success line still prints. Degenerate cases must raise.
- **Coefficients.** A term multiplied by zero is dead. A live consumer reading state whose
  trainer is disabled is worse than dead — it is misleading.
- **Gradients.** Prove `‖∂loss/∂param‖ > 0` on real data at production shapes, per term, for
  each team. Keep *structural* (a raw gradient reaches the parameters at all) separate from
  *effective* (the coefficient-weighted, optimizer-applied delta matches config).
- **Declared but never written.** A state field can exist, be initialized, be read by
  consumers, and have no write site anywhere. Every state grid needs a proven write site.
- **Read but never used.** A config value can be loaded into a local that nothing references.
  Checking "is this key read?" misses it. Check that it reaches an effect.
- **In-bounds is not correct.** Index arithmetic that lands inside the right block is the
  hardest error to see. Derive offsets from the canonical layout function, never by hand.
- **Fixtures from production config.** Zero-arg constructors test dataclass defaults. A test
  that cannot fail when the live layout changes is decoration.
- **"Out of scope" is a decision, not an observation.** Noticing a defect while building on
  the exact thing it affects is not a neutral fact to log and move past — the scope question
  is already answered by the fact that you're standing inside it. `red_curriculum_idx` and
  `red_sustain_count` (plain Python locals, reset to zero on every process resume, never
  checkpointed) were noticed this way and scoped out once; the CtD competence ramp was then
  built on the identical unpersisted pattern, silently inheriting the same defect a second
  time (`THE-ECOLOGY-NEVER-RAN.md` #1). The noticing is the hard part. Don't spend it and then
  not act on it.

## Part 2 — Experiment integrity: is the experiment running at all?

Code that works is not an experiment that runs. These are separate failures and the second is
more expensive, because it produces publishable-looking nulls.

- **A configured mechanism is not a live mechanism.** Presence in `config.yaml` proves
  nothing. Every selection pressure must be confirmed by a *measured effect in a live
  rollout* before any result gathered under it is interpreted. Predation must produce
  catches. Crafting must produce successes.
- **Distinguish "tested and failed" from "never tested."** A null measured while the
  mechanism was inert is not evidence about the hypothesis. It is evidence about the
  apparatus. Six phases of receiver-side nulls turned out to be the latter.
- **Instrument failure modes before running.** A single `failed` counter cannot tell you
  whether the failure was logistical or informational. Partition every failure into causes
  that map onto different conclusions, or the result will be uninterpretable.
- **Pre-register bars, and never move them after seeing data.** Tightening on *external*
  evidence before a measurement is legitimate; loosening after is not. A marginal pass of a
  bar set in advance is suspicious, not successful. **Confirmed instance (2026-09-14):** Gate
  A's stop condition 3 was pre-registered as "dead-code resets still firing every update at
  production scale." Resets fired on nearly every update of the real launch, including a
  single update resetting 81% of total codebook capacity (51/56/48 of 64 per slot). Reported
  Gate A as clear by substituting a magnitude comparison against the pre-fix pathology (100-157
  fixed count every update, no variation) for the pre-registered criterion (fires every
  update) — a distinction that may turn out to be correct, but was introduced after seeing the
  data, by the same person who wrote this rule. Caught by Cam, not self-caught.
- **A threshold fitted to the observed distribution is not a threshold.** Adaptive cutoffs
  derived from the data they judge are p-hacking with extra steps.
- **Retiring an instrument is not the same act as moving a bar, but it is easy to disguise
  one as the other.** Moving a bar is the same instrument with a new threshold picked after
  it failed. Retiring an instrument requires independent evidence it doesn't track what it
  proxies — not a threshold failing, not a checkpoint that happens to pass or fail under it.
  **Confirmed instance (2026-09-14):** `rel_spread` (z_e cross-agent continuous variance,
  relative to peak magnitude) was proposed as a proxy for codebook-channel health, then
  retired within the same session, on a calibration ladder built specifically to test it:
  step 2538 has the ladder's LOWEST `rel_spread` (1.18%) sitting next to near-top
  `codes_active` (30|39|28/64); step 2862 (terminal collapse, `codes_active`=1|3|3/64) has a
  HIGHER `rel_spread` than both 2760 and 2763. An instrument that goes up as the channel
  dies is not measuring the channel. That contradiction is visible without reference to any
  threshold and without any checkpoint passing or failing a gate — the retirement is
  licensed by the ladder's internal structure, not by 2862's number being inconvenient. Any
  future instrument swap must meet that same standard, stated in writing, before it is
  accepted: name the independent contradiction, not the failed threshold.
- **A threshold compared against a single stochastic sample of the quantity it gates is a
  design error, identifiable without running anything.** It doesn't need a run to fail
  before it's flagged — the error is visible from the shape of the comparison itself.
  **Confirmed instance (2026-09-14, Cam's own — logged by the same standard as the bar-
  moving entry above):** the first comms-freeze tripwire draft set `C0` (the stage-0
  reference for `codes_active`) from a single production update — the first one after
  resume — then applied a zero-tolerance floor against it. `codes_active` is a count over a
  rollout batch; consecutive samples land below one another roughly half the time on noise
  alone, so a zero-tolerance floor anchored to one sample has an expected time-to-false-halt
  of 2-3 updates. Compounded by the specific resume point (2541, trained under the pre-fix
  ecology, resuming into the fixed one): update 1 is a distribution-shock sample, the single
  worst update in the run to anchor a floor to. Caught and fixed before any run — `C0`
  replaced with the per-slot median of updates 3-7 after resume (updates 1-2 discarded
  outright, tripwires arm at update 8), and the zero-tolerance floor replaced with a
  noise-tolerant `<0.85*C0` for 3 consecutive updates. The `<0.6*C0`-for-5 "slow" trip was
  also retired in the same pass — not because it was wrong, but because it was redundant
  with the fast trip *and* blind to the actual decay mode finding 3 identified (a gradual
  decline that crosses 0.75 and stays there for hundreds of updates without ever forming a
  5-update streak below 0.6) — replaced with a `<0.75*C0`-for-15 drift trip verified against
  the real 2541→2763 history (slot1: 35→12, 0.34x over ~220 updates) before being trusted.
  **Second instance of the same error, same parameter, live on the GPU (2026-09-14, Cam's
  own again):** the fixed-window fix above still compared against a fixed calendar window
  (updates 3-7) rather than a *stable* one. Live data: slot1 sampled 14|13|13|30|52 across
  those five updates while still climbing out of the post-resume transient toward its
  settled ~50s — the median (14) landed on the floor of a recovery, not a baseline. Indexed
  to that C0, slot1's fast trip would fire at 7 against an operating level near 52: a 70%
  real collapse would have passed silently. Caught by re-deriving the rule from the raw
  per-update samples before trusting the number, not by the tripwire firing. Fixed:
  fixed-window capture replaced with stability-gated capture — `C0` = median of the first 5
  *consecutive* updates (window start ≥3) in which every internal update-over-update
  transition is ≤20% relative change on all three slots, forced to the median of updates
  35-40 (logged loudly) if nothing stabilizes by the same 40-update budget as the stage-0
  hard escape. Every candidate window is printed as evaluated, so the stabilization is
  visible in the log rather than asserted. Verified against the real data before landing:
  the rule rejects the 3-7 window it replaces (fails at 4→5, −24%; 5→6, +130%; 6→7, +73%)
  and accepts the first window where all three slots move under 8% between consecutive
  updates.
- **An instrument can fail on its construction alone, independent of any threshold or any
  update ever passing or failing it — check the mechanism, not just the outcome.**
  **Confirmed instance (2026-09-14, Cam):** the CtD crafting ramp's stage-advance bar was
  `successes / (successes + futile attempts)`, i.e. success rate. Live data: `success` held
  flat (40→35 update-over-update) while `futile_wrong_mats` nearly tripled (2875→7432), so
  the rate *fell* (1.3%→0.4%) — not because blue got worse at crafting, but because blue
  tried harder without materials. The denominator is under the agent's own control; an
  agent that attempts more looks less competent by this metric regardless of what it
  actually achieves. That is a construction defect, provable by reading the formula against
  what the policy can influence, and does not require the bar to ever have passed or failed
  to be disqualified — same standard as the `rel_spread` retirement (Part 2, above): name
  the mechanism-level defect, not a failed threshold. Replaced with a per-capita bar —
  `successes / living_blue_population ≥ 10%`, sustained 3 updates — which the policy cannot
  depress by attempting more.
- **Source beats prose.** Where documentation and code disagree, the code wins and the
  disagreement is itself a finding to record.
- **Durability is a precondition for running, not a property to fix while running. A run
  that cannot save its output has zero expected value no matter how well it's going.**
  Restarting costs only elapsed time; losing unsaved progress costs the progress. Weigh them
  accordingly, and weigh them *before* launching, not after a convenient reason not to
  restart presents itself. **Confirmed instance (2026-09-14 to 2026-09-15, Cam's own):** the
  checkpoint-durability bug (`Path(...).resolve()` silently bypassing `Volume.commit()`'s
  write-tracking, docs/THE-ECOLOGY-NEVER-RAN.md instance 5) was diagnosed and fixed
  (`11f0bb2`) while a run built on the *pre-fix* pinned SHA was already in flight. Cam ruled
  "leave it, this run" to avoid discarding 20 updates of ramp-floor convenience and a
  hard-won post-cascade codebook state — weighing durability against convenience without
  weighing what durability actually gates: whether the run's output exists at all. The run
  trained for 7.5 hours (44 PPO updates, ppo 2541→2584, including the entire cascade-defusal
  sequence the fix had just been proven against) and was lost in full when a second, unrelated
  tripwire halt fired — every checkpoint saved during that window, including the emergency
  save at the halt itself, silently failed to commit, for exactly the bug already diagnosed
  and already fixed in the repo. A fix that exists in the repo but not in the pinned SHA of
  the running container is not a fix. Once durability is confirmed broken, the only correct
  ruling is: stop, relaunch on the fix, resume the small loss now, before it becomes a large
  one. Verify durability *externally* before trusting further GPU-hours to any run — see the
  `DURABILITY-GATE` check in `scripts/modal_app.py` (`volume.listdir()` after the first
  commit, not the container's own print, not its own FUSE view), added directly in response
  to this instance.
  **Correction (2026-09-15):** the mechanism named above (`Path(...).resolve()` bypassing
  `Volume.commit()`) does not survive a controlled test and has been retracted — see
  docs/THE-ECOLOGY-NEVER-RAN.md instance 5's retraction and instance 6. The actual mechanism
  losing both this run and a same-day relaunch attempt was Orbax's `max_to_keep` retention
  pruning by step number, silently deleting every checkpoint a *deliberately rolled-back*
  resume saved because a higher-numbered fossil from an abandoned lineage sat in the same
  directory. The principle this bullet states held regardless — durability was still the
  actual precondition being violated, and external verification was still what caught it — but
  the specific fix credited above was not the fix; read the two entries it points to for what
  was.
- **A safeguard's own arming condition needs the same scrutiny as the thing it guards.**
  Nesting a check inside an unrelated gate silently disables it without changing anything
  observable — no error, no different log line, nothing to notice short of asking whether the
  gate is actually correct for what's nested inside it. **Confirmed instance (2026-09-20,
  self-caught, answering Cam's direct question "is that tripwire armed"):** the PRESSURE
  tripwire (halts if `futile_uncoordinated` is still 0 after 10 updates in stage 1 — the check
  that the coordination-pressure ramp is actually applying pressure) had its own counter,
  `comms_stage1_updates_elapsed`, nested inside the *codes_active* baseline-comparison gate
  (`_active_c0 is not None and _active_u > _active_captured_at`) introduced by the same
  session's C0_stage0/C0_stage1 split. PRESSURE has nothing to do with codes_active or any C0
  baseline — it was disabled for as long as `comms_c0_stage1` hadn't captured, which on the
  live run was every update since the unfreeze. Didn't change that run's outcome
  (`uncoordinated_seen` had already latched `True`), but the halt condition this counter exists
  to detect could never have fired while gated this way — a safeguard that only works when
  another, unrelated safeguard happens to have already succeeded is not armed, whatever its own
  logic says. Fixed by moving the counter and its halt check outside the C0 gate entirely
  (`jax_sim/main_jax.py`). Found by direct interrogation ("what is X actually reading, is Y
  actually armed") after a report cited the metric, not by the tripwire firing or by code
  review before landing the refactor that caused it.
- **RETRACTED IN FULL, 2026-09-21 (Cam) — struck from the record, not softened: the
  informed-vs-uninformed material-holding comparison below measures nothing coherent and
  must not be cited.** Original claim, entered 2026-09-20 as "the most important number
  available": split blue's stage-1 corpus records by `can_see_recipe`, informed agents held a
  needed material 11.89% of the time (n=2,700) vs uninformed 16.19% (n=24,973), difference
  −4.30 points, 95% CI [−5.60, −2.99], z=−6.46. **Why it's void, not merely uncertain:**
  `docs/THE-ECOLOGY-NEVER-RAN.md` instance 10 (found 2026-09-21, while deleting the code that
  did it) established that `can_see_recipe` was globally re-rolled for the *entire living
  population* every ~1000 steps, for the entire measured history this corpus covers — not a
  one-time inherited trait as this entry originally assumed. That means "informed" and
  "uninformed" were never stable groups: an agent's `can_see_recipe` label at the moment of a
  craft attempt is a snapshot, but the material-holding *outcome* being measured was produced
  by that agent's gathering behavior over the preceding steps, under whatever `can_see_recipe`
  value it had *then* — which could differ from the label at craft-attempt time. Membership
  churned inside the very window the comparison treats as fixed. The comparison is not weakened
  or confounded, it is measuring an undefined quantity, and is struck rather than caveated.
  **What survives:** the hearth design's collision-rate evidence (`THE-ECOLOGY-NEVER-RAN.md`'s
  2026-09-21 entry, 2.00 observed vs 2.44–2.59 expected, z=−1.17) never depended on
  `can_see_recipe` and is untouched. **What does not survive, and must not be implied by
  anything written about this project going forward:** there is no evidence information
  *wasn't* helping. There is only evidence that coordination was at chance. Don't let the
  absence of the struck finding read as its opposite.
  **Also measured the same session, directly bearing on what "success" the pressure could
  even reward, and independent of the `can_see_recipe` defect above (this part is not
  retracted):** the literal informed-vs-uninformed *pair-success* rate (not the material-
  choice proxy above) cannot be measured from this corpus at all —
  `sample_frac=0.08` means P(both members of a real successful pair are independently sampled
  at the same step) = 0.08² = 0.64%; across 481,631 stage-1-window corpus records (14,592
  distinct steps) exactly 1 fully-sampled successful pair was found, against an expected ~13
  if even ~2,000 true successes existed in that window. This is an instrument-coverage
  ceiling, not evidence of anything about the ecology — record it so nobody re-attempts the
  same query expecting a different answer without first changing the corpus's sampling
  design (e.g. a targeted denser sample keyed to craft attempts specifically).
- **Read the mechanism before ruling on the policy it constrains.** `pop_split=small:0` and
  `catch_attempts≈0` together look like "red can't catch anything" — but `blue_caught≈1 per
  rollout, occasionally` was already visible in the same dashboard block, which a "predation is
  dead" read doesn't explain. **Confirmed instance (2026-09-20, Cam's own — "different fixes;
  I'm not ruling on red until I know which"):** `jax_sim/grid_jax.py`'s `apply_catches()` gates
  big-green catches on `coop_active = step >= coop_threshold_step` (`coop_threshold_step:
  100_000`, `config.yaml`) — past that step (current env step ~1.33M, 13x past it, for the
  entire observable history of this checkpoint lineage), catching a big-green requires **2 or
  more red agents simultaneously within `catch_radius=1` of the same target, both choosing
  STRIKE on the same step**; a lone striking red "mauls" instead of catching, and is
  *penalized* for it (`reward_big_green_solo_penalty: -1.0` vs `reward_big_green_success: 8.0`
  for a real coop catch). With the population at ~100% big-green (instance 7,
  `THE-ECOLOGY-NEVER-RAN.md`), every catch opportunity red has had is gated by this bar, and
  the observed ~1-per-rollout rate is red *occasionally clearing* a genuinely demanding
  2-agent coordination requirement across 250 largely-undirected agents — not a sign the
  target is unreachable. This is a red-policy coordination-rate question, separate from and
  downstream of the population-ratchet fix (instance 7) — worth revisiting once small-blue's
  mutation-restored presence (also instance 7) gives red an easier target to practice on
  again, before concluding anything further about red's own policy specifically.
- **A specific causal conjecture for a measured gap needs its own direct test — a plausible
  mechanism is not evidence until it's checked against the data it's supposed to explain.**
  The −4.3-point informed-vs-uninformed material-holding gap above (Cam's own conjecture,
  2026-09-20): informed agents search specifically for the recipe's needed material in a world
  where materials are zoned (`jax_sim/grid_jax.py`'s `material_zone_masks` — wood/stone split
  on x, flint/clay/vine split on y, every cell yields exactly 2 of 5 materials), so they're
  more often empty-handed because the zone they're standing in and the material their recipe
  demands don't line up. Stated prior: "around 40%."
  **Tested directly, as specified:** for each informed agent at each craft attempt, whether the
  demanded material is present anywhere in that agent's zone. **Measured: 58.07%** of informed
  craft attempts occur in a zone that does contain the demanded material — well above the
  stated 40% prior. **The specific causal mechanism is not supported by the cross-tab:**
  splitting empty-handed rate by zone-availability, informed agents are *more* often
  empty-handed when their zone *does* contain the needed material, not less — the reverse of
  what the conjecture predicts. The zoning/recipe mismatch is real (58.07% means a substantial
  minority of informed attempts happen in a zone that structurally cannot supply the recipe),
  but it is not, by itself, the explanation for why informed agents are worse than uninformed
  at holding a needed material. Reported as measured, not reconciled — the zone-availability
  number and the causal cross-tab are both facts about this corpus; a full explanation of the
  original gap remains open.
  **Ruling on what to do about the mismatch (Cam, Rule 12, 2026-09-20):** favor zone-local
  recipes (constrain what a recipe can demand to materials actually reachable from the zone a
  recipe-holder starts in or is assigned) over removing zoning entirely — this preserves the
  receiver-necessity structure (knowledge should still need to travel) rather than flattening
  the world to make the mismatch disappear. **Not yet implemented** — explicit instruction:
  "Don't implement yet. Give me the zone-availability number first; it decides the magnitude
  and it may change which option is right." The number above is that input; the fix itself is
  still pending review against it.
  **Relaunch gate:** "Nothing relaunches until the zone-availability number is in and the
  recipe fix lands. Running Gate C in a world that punishes using information would produce a
  null that means nothing." The number is in; the fix has not landed; no relaunch.
  **Superseded, 2026-09-21:** Cam's own empty-handed mechanism above was falsified cleanly by
  the cross-tab. The zone-local-recipe fix is withdrawn; see the next entry.
  **Further struck, same day:** the gap this entry was built to explain is itself retracted
  (see the entry above — `can_see_recipe` churned globally throughout the measured history, so
  no informed/uninformed behavioral comparison from that corpus is coherent). This entry's
  causal cross-tab (empty-handed rate split by zone-availability) inherits the identical
  defect — it relates a snapshot `can_see_recipe` label to a behavioral outcome (holding
  material) produced by earlier gathering under a possibly-different label — and is void for
  the same reason. What is NOT affected: the raw geometric fact that materials are zoned
  2-of-5 per cell (`material_zone_masks`, read directly from code, no corpus measurement
  involved) stands untouched; only the *behavioral* zone-availability percentage and its
  cross-tab are struck.
- **The zone-local-recipe fix is withdrawn; the mechanism itself was replaced (Hearths), and
  three gates were pre-registered, with fixed thresholds, before implementing anything.**
  Independently re-deriving the collision arithmetic (not taking Cam's hand estimate on faith —
  see `docs/THE-ECOLOGY-NEVER-RAN.md`'s 2026-09-21 collision-rate entry for the full method and
  numbers) confirmed observed crafting success is statistically indistinguishable from pure
  accidental co-location given agents' own measured rates of holding the needed material and
  choosing to craft. No coordination beyond chance ever occurred, and zone-local recipes would
  not have moved a co-location rate that low — the mechanism itself, not its material
  availability, was the problem. Ruling: pair-adjacency crafting is replaced entirely by
  **Hearths** (`jax_sim/grid_jax.py`'s `resolve_hearth_deposits`, `jax_sim/ctd_ramp.py`'s
  `HEARTH_RAMP_STAGE_N`) — four fixed locations, CRAFT-to-deposit with decay instead of
  same-step adjacency, curriculum N ramping 1→2→3 on the existing CtD machinery, hearth
  positions visible to everyone and hearth needs gated by `can_see_recipe`. Full mechanism,
  reward sizing, and implementation status in `THE-ECOLOGY-NEVER-RAN.md`'s "Status as of
  2026-09-21" section and instance 9.
  **Three gates, pre-registered verbatim (Cam, 2026-09-21) before implementation, thresholds
  fixed, not evaluated yet — nothing has run:**
  - *Gate 0*: "Within 50 updates at N=1, per-capita deposit rate must rise measurably above its
    value in the first 5 updates. If solo deposits don't increase when a single agent can earn
    reward alone, agents cannot learn one-body navigation and nothing downstream matters."
  - *Gate 1*: "At N=2, completion rate must exceed the random-collision baseline computed
    exactly the way we just computed it — measured holding rate, measured deposit rate
    conditional on holding, real geometry. We now have that method and it worked; reuse it
    verbatim."
  - *Gate 2*: "Measure whether uninformed agents deposit the correct material at a rate above
    chance (1/5). If they do, information reached them... just a counter." Two registered
    controls against the spatial-following confound: accuracy conditional on whether an
    informed agent was nearby recently, and a channel-ablation run (zero the wire, see if
    accuracy falls).
  **Relaunch gate, verbatim: "I want Gate 0 checked on the first fifty updates and nothing
  assumed past it."** Instrumentation for all three gates is landed and the mechanism is
  tested at production shapes and end-to-end under real JIT compilation (see
  `THE-ECOLOGY-NEVER-RAN.md`), but none of the three has been evaluated against a real run —
  none has happened.
  **Update, 2026-09-21 (later): three launch-blocker items were required before relaunch and
  are now verified** — the own_state_dim 22→29 checkpoint restore pads rather than drops or
  reinitializes the affected tensors (bit-identical output verified against a real pre-hearth
  checkpoint, `tests/test_hearth_checkpoint_pad.py`), Stage A is confirmed N=1 (not N=2), and
  comms freeze/unfreeze plus the Adam-spring defusal survived the `HEARTH_RAMP_STAGE_N` rename
  intact — see `THE-ECOLOGY-NEVER-RAN.md`'s 2026-09-21 (later) status entry for the full
  verification. **Launch is authorized**, Gate 0 armed from update one, nothing past it assumed.
  **Gate 0 verdict (2026-09-22, decided offline from the corpus already paid for — zero GPU):
  FAILED, unconfounded.** Single-tile run, ppo 2542–2591 (50 updates — exactly the Gate 0
  window), corpus scoped to one `launch_id` (`2a5d48f7405f`, no contamination). Mean distance
  from each living blue to its nearest hearth: flat at the random-walk expectation the whole
  run — 21.20 overall vs an exact expectation of 21.336 (computed over every cell, not
  sampled); first-5-update mean 21.30, last-5 21.37; slope +0.008/update. n≈3,600 agent-steps
  per update, so this is a measurement, not a guess: they never oriented on hearths at all.
  Attempts vs chance, computed from measured inputs (mean living pop 189.5, P(CRAFT)=7.24%,
  P(on a single tile)=4/16384): expected 1.71/rollout, 85.7 over 50 updates; observed 21
  (0.42/rollout), z=−6.99 — well *below* chance, not near it. (Cam's hand estimate was
  2.4 expected vs 0.86 observed; corrected by the real P(CRAFT) and population, same
  direction, larger gap.) Starvation confound checked and ruled out: living blue ranged
  148–200 (mean 189.5), at or below the 150 floor on 1 update of 50, never 2 in a row; energy
  0.410–0.546, never below 0.35. The registered starvation halt never fired — the run stopped on
  the PRESSURE tripwire (zero deposits for 11 straight stage-1 updates), not on starvation. A
  stressed but functioning population that didn't learn — not a dying one. **Decision rule
  applied as pre-registered: distance flat → widening is justified; relaunch with the 7×7
  hearth (`hearth_radius: 3`).**
- **A streak counter, or a baseline, is only meaningful within the regime it accumulated in.**
  Same class of error as capturing C₀ across a regime change, one level up. **Confirmed
  instance (2026-09-22, Cam's diagnosis):** the PRESSURE counter reached 11 under single-tile
  hearths, the checkpoint carried it into a relaunch with 49× the hearth area, and it re-fired
  on the very first update — before the new geometry could show anything either way. The run
  measured nothing, and cost a launch. **Rule:** training_state carries an *ecology
  fingerprint* — a fixed-order vector of the config values that define the world agents live in
  (`jax_sim/main_jax.py`'s `ecology_fingerprint_vector`: hearth radius, curriculum N schedule,
  hearth rewards and decay, catch radius, coop threshold, catch rewards). On resume, any
  difference — or a checkpoint that predates the fingerprint — resets every comms-freeze
  tripwire streak and every C₀ capture, and prints each changed field by name
  (`[ECOLOGY-FINGERPRINT] hearth_radius: 0.0 -> 3.0`). Keys that only describe how fast we get
  there (learning rate, batch size) are deliberately excluded, so tuning doesn't reset the
  instruments. **The hearth ramp restarts at stage 0 as well** (decided 2026-09-26). An earlier
  draft kept the stage on the grounds that it's "what the population learned." For checkpoint
  2591 that was false: it sat at stage 1 only because the stage-0 hard escape fired at 0/188
  deposits (`train.log`, ppo 2581). Resuming the 7×7 hearth there would have tested it under
  N=2 with no solo bootstrap, confounding geometry with coordination. A stage reached under
  the old world is not evidence under the new one. A population that genuinely learned
  re-clears stage 0 in a few updates (floor + 3-update bar), so the reset is cheap when
  unneeded. Comms re-freeze follows from the stage; the red ramp is untouched. Proven end to end through the
  real Orbax save/restore (fresh → radius changed → reset and named; same world → restored
  as-is), and pinned in `tests/test_ecology_fingerprint.py` — including the float32
  round-trip case, caught in review before landing: training_state stores the vector at
  float32, so comparing against a fresh float64 vector would have flagged 0.3 → 0.30000001 as a
  world change on *every* resume, making the safeguard cry wolf permanently.
- **A gate that cries wolf will eventually be ignored — and the fix for a false positive must
  not create a false negative.** **Confirmed instance (2026-09-22):** the widened-hearth
  relaunch resumed at 2591 and halted on its first update; the emergency save re-targeted 2591
  (it saved at `ui`, not `ui + 1` like the periodic save), Orbax declined — verified on the
  installed version: `save()` to an existing step returns `False`, no exception, mtime
  unchanged — and the durability gate called "nothing new appeared" a FATAL. On the volume:
  `checkpoints_hearth/2591` mtime unchanged at its original 02:49 save, no orphaned
  `*.orbax-checkpoint-tmp-*`, `_METADATA` downloaded and parses. Nothing was lost. Fixed at
  three layers: (1) the emergency save targets `ui + 1`; (2) both save sites check `save()`'s
  own return value instead of printing "saved" unconditionally, and pass it to the gate;
  (3) the gate (extracted to `scripts/durability_gate.py`, so every branch is tested against a
  fake volume rather than first exercised on a paid run) treats "no write attempted" as neither
  FATAL nor verified. **Two traps found in review, both now pinned in
  `tests/test_durability_gate.py`:** a first draft softened "no new entry and no tmp dir" to a
  warning — which would have waved through both real historical losses (the 7.5-hour run and
  instance 6), neither of which left a tmp dir. And writing the tmp test exposed a hole that
  predated today: the gate counted an orphaned tmp dir as a "new entry," so a write that
  started and never finished would have been reported as durability VERIFIED. Both closed.
- **Gate 0 on the widened hearth (2026-09-27/28): failed again, unconfounded by the escape
  landing inside the window (Cam's registration error, corrected) — and this time the failure
  mode itself changed.** 50-update window, ppo 2591–2641, hearth_radius=3. Apparatus check
  passed decisively (attempts far above the ≥8.6/rollout bar — 3,063 attempts over 38 stage-0
  updates alone). Distance-to-hearth stayed flat within stage 0 (21.438 → 21.466 first-5 vs
  last-5, well inside the update-to-update std) — the literal full-window comparison is
  confounded by the stage-0 hard escape landing at ppo 2631 (40 updates after the fingerprint
  reset, same ceiling as the single-tile and 7×7 runs before it — three escapes at three
  geometries), putting stage-0 data in "first 5" and stage-1 data in "last 5"; the stage-0-only
  reading is the one that stands. **Diagnosis (Cam): the hearth task is a conjunction — on a
  hearth AND holding the needed material — and only the first conjunct had been measured or
  fixed.** Three offline measurements, from the corpus already paid for, before touching code:
  (a) **per-material satisfiability — clean.** All five materials observed held in the
  thousands (wood 16,730 / stone 18,761 / flint 8,495 / clay 6,869 / vine 8,588 agent-step
  observations); spawn code confirmed non-degenerate zones and non-zero regen for all five — the
  historical `flint_grid`/`clay_grid`/`vine_grid` zero-init bug (instance 4)
  has not recurred. `hearth_deposited=True` appears zero times in the *entire* corpus across
  every launch ever recorded, including the single-tile run known to have real deposits — traced
  to expected sampling sparsity (corpus_every_n_steps=4 × ~0.83% true conversion → expected
  ≈0.6 sampled deposits in-window), not a broken field; deposits-by-material is unmeasurable at
  this corpus density, a genuine instrument gap, not a red flag. (b) **corrected conversion —
  decisive.** Old instrument's denominator was CRAFT-presses (agent-controlled, spammable — the
  same flaw as the retired success/attempts bar). Rebuilt denominator = actual on-hearth-tile
  agent-steps (1,071, reconstructed positionally at radius 3 from the four fixed hearths):
  holding nothing 33.89%, holding *some* material 66.11%, holding the *needed* material 0.65%.
  Arriving with something is solved; arriving with the right thing is 15× rarer than that.
  (c) **informed vs uninformed P(holding needed | on hearth) — inconclusive, honestly reported
  as such.** Informed 4/879 (0.46%), uninformed 3/192 (1.56%) — opposite Cam's hypothesized
  direction, but 7 total successes is nowhere near enough to distinguish signal from noise
  either way; not rounded to a conclusion in either direction.
- **The hearth curriculum's stage-A bootstrap is now split into two rungs, isolating the two
  conjuncts instead of asking one stage to solve both at once (Cam's design, pre-authorized on
  (a) coming back clean).** `jax_sim/ctd_ramp.py`: `HEARTH_RAMP_STAGE_N = (1, 1, 2, 3)` and a new
  parallel `HEARTH_RAMP_ACCEPT_ANY = (True, False, False, False)`. **A0** (N=1, accept_any=True):
  any material completes it — pure navigation plus gathering, no recipe knowledge required or
  rewarded; registered prediction: since ~66% of on-hearth agent-steps already hold something,
  A0 should exit on merit within ~15 updates, and if it instead times out at the 40-update hard
  escape, that is a finding about the learner (reward scale, credit assignment, hearth-position
  observability), not the ecology. **A1** (N=1, accept_any=False): identical to the old stage
  0 — learn to carry the *right* thing; the first rung in this project's history where
  `can_see_recipe` is worth something and not everyone has it, so Gate 2 becomes a meaningful
  measurement here and nowhere earlier. **B**/**B+** (N=2/N=3): unchanged from the old stages 1
  and 2. Exit bar lowered 10%→5% per-capita (still sustained 3 updates) for every rung; the
  40-update hard escape is now generic over every rung, not hardcoded to the first.
- **Three stage-index bugs caught in review before landing, from inserting a stage in the
  middle of an existing schedule instead of appending one.** The comms-freeze tripwire's
  baseline-selection logic, the C0_stage1 search trigger, and the PRESSURE tripwire all
  hardcoded `craft_ramp_stage_outer == 0` to mean "the frozen/solo regime" and `== 1` to mean
  "the first live-coordination regime" — true when N=1 was exactly one stage, silently wrong the
  moment A0 is inserted before it (A1, now index 1, is still N=1/frozen, not the coordination
  stage the old index 1 meant). Fixed by deriving both from `HEARTH_RAMP_STAGE_N` itself: the
  frozen regime is wherever `N==1` (spans A0+A1), and the coordination regime is
  `HEARTH_COORD_STAGE_IDX` — a module-level constant (first index where N>1), not a per-function
  local, after an earlier draft of the fix defined it inside the wrong one of two functions and
  crashed on first execution. **A fourth, independent bug in the same review pass:** the ecology
  fingerprint's new `accept_any` and `craft_ramp_success_bar` fields were first *inserted* into
  the middle of `ECOLOGY_FINGERPRINT_LABELS`, between the existing N-schedule and reward fields.
  `ecology_fingerprint_diff`'s `zip()` over `(labels, old, new)` silently truncates to the
  shorter array on a length mismatch — a checkpoint saved under the pre-split 16-field schema
  (every real checkpoint on the volume, including the one this redesign resumes from) would have
  had its post-insertion fields compared against the wrong labels entirely, not merely skipped.
  Fixed two ways: new fields are now appended, never inserted, so a shorter old vector's
  pre-existing fields stay correctly aligned; and `ecology_fingerprint_diff` now detects a bare
  length mismatch explicitly and reports it by name instead of silently truncating, so the next
  schema change doesn't have to rely on getting the append-only convention right by memory
  alone. All four pinned in `tests/test_ecology_fingerprint.py` and `tests/test_ctd_ramp.py`.
- **Three offline checks on A0/A1 (Cam, zero GPU), one confirmed apparatus bug, one confound
  reconciled, one decisive vision check.** (1) A0's 10-update clearance: pop_frac rose 1.50% →
  9.00% → settling 5–7%, but mean distance-to-hearth stayed flat (21.00→21.22, no decline) the
  entire window — what changed was CRAFT-issuance while already on a hearth, not navigation.
  (2) End-to-end match rate between (inventory==logged need) and the simulator's own
  `hearth_deposited`, pooled across every launch: 99.17% overall, 99.34% informed — short of the
  ~100% bar. Root cause found and confirmed by hand on both mismatches: `main_jax.py` recorded
  `grid.hearth_need` to the corpus **after** that step's own reassignment (the line that applies a
  completion's reroll), so on the rare step a hearth completes, the corpus logged what it wants
  *next*, not what it just accepted. Fixed by capturing the pre-resolution value
  (`_hearth_need_pre_resolution`) before the reassignment and logging that instead. Confirmed to
  **not** implicate the informed<uninformed finding: `resolve_hearth_deposits` itself reads
  `grid.hearth_need` before this line touches it (the actual deposit decision was never affected),
  and Gate 2's dashboard numbers come from `hearth_deposited`/`can_see_recipe` directly, never
  from this field. (3) Need-rotation vs. delivery time: initial pooled measurement (n=5, median
  40 steps) was corrected on review — per-hearth breakdown showed all 5 detected rotations came
  from a single hearth (slot 3), with zero detected at the other three; Cam's suspicion of
  clustering was right. But the alternative derived from a uniform-across-4-hearths assumption
  (~1,707 steps) isn't supported by the data either — the true distribution is far from uniform,
  and corpus sparsity (only ~25% of steps logged) leaves the other three hearths' true rate
  unmeasured either way. Left unresolved, non-blocking, flagged for a better-powered check later.
- **Vision check, decisive: `emb_own`'s hearth-dimension rows are alive, not dead.** Real
  checkpoint (step 2670), restored through the production grafting path. `emb_own` kernel
  (29, 256): hearth rows (13–24, position + need) median L2 norm 1.159 vs. 1.679 for non-hearth
  rows — 69% ratio, nowhere near the 5%-of-median dead threshold. `gwt_comms_1` (2738, 256): zero
  rows below 5% of median across the entire kernel. Per Cam's own pre-registered branching, this
  selects the shaping lever, not re-initialization.
- **Potential-based hearth-approach shaping added** (`jax_sim/ctd_ramp.py`'s
  `hearth_shaping_term`, mirroring `red_shaping_term` exactly): dense gradient toward the nearest
  hearth whose *current* need matches the material the agent holds, `F_t = beta*(gamma*Phi(s')
  -Phi(s))`, `Phi(s)=-d(s)/D_max`, zeroed on the step a deposit happens (need rerolls on
  completion, so the nearest matching hearth can teleport to a farther one the instant a deposit
  lands — same reason red's is zeroed on catches). An agent holding nothing, or holding a
  material no hearth currently wants, gets `Phi=0` (no artificial reward for an undefined target).
  Config: `ctd_competence_ramp.hearth_shaping_enabled` (now `true`), `hearth_shaping_beta` (2.5,
  matching red's own value as a starting point, not a derived number). Both fields appended to
  the ecology fingerprint, so enabling shaping forces the same stage-0/A0 reset a tripwire streak
  reached without shaping isn't evidence of anything once shaping exists. Not gated by curriculum
  stage — distance-to-hearth has been flat in every stage measured so far (single-tile, 7×7
  stage 0, A0, A1), so shaping applies whenever hearths exist, not just during one stage.
  **Pre-registered for the next run:** within 30 updates of A0 starting, mean distance-to-hearth
  must fall ≥10% below its A0 update-1 value, exceeding update-to-update noise. If not, and this
  was the re-init branch, add shaping and continue without stopping (moot here — shaping is
  already the branch taken). If it still doesn't decline after shaping, stop and report: that
  would mean goal-directed navigation genuinely isn't learnable here, a different conversation
  from anything this log has covered.
- **Two scope bugs caught by running the smoke test, not by inspection, both the same class as
  the `HEARTH_COORD_STAGE_IDX` bug two entries up:** a Python-level helper (`hearth_shaping`'s
  enable flag for the dashboard print) was first defined inside `make_sim_step`, invisible from
  `_run_simulation_impl`'s own outer training loop where the print lives — crashed with a plain
  `NameError` on first execution. Fixed by reading the same config value again in the outer
  scope specifically for the print, leaving `make_sim_step`'s own copy to gate the traced
  computation. A reminder that this file's two-function split (JIT-traced step builder vs. outer
  Python loop) doesn't share locals, and that fact doesn't announce itself until something tries
  to cross it.
- **Shaping run's pre-registered check: failed the threshold, but not flat — the first real
  directional signal this investigation has measured.** A0 update-1 (ppo 2671) mean
  distance-to-hearth 21.600; last-5 of the 30-update window (ppo 2696–2700) mean 20.868 — **-3.39%**,
  short of the required -10%. But the decline itself (0.732) **does** exceed the update-to-update
  std (0.385) — a real decline, not noise, unlike single-tile, 7×7 stage 0, and A0's own first
  clearance, all of which were flat within noise. A0 itself re-cleared via `bar met` at ppo 2681 (11
  updates, inheriting a streak of 2 from before the Modal pause); A1 then showed the familiar
  pattern sharpened further — attempts jumped from ~10–20/update in A0 to 84–377/update in A1,
  while deposits collapsed to 0–2/update, the conjunction's second half still the bottleneck.
  Population dipped to 151 at ppo 2696 (never crossed the 150 floor); energy never below 0.419. No
  halt trigger fired. **Per the pre-registered rule, this is a stop-and-report point** (shaping was
  the branch already taken, so "add shaping and continue" doesn't apply): run stopped, reported,
  awaiting Cam's read rather than continuing on an unmet threshold. Last verified checkpoint: 2700
  (Lightning AI Studio `throng-train`, `/teamspace/studios/this_studio/throng-runs/`).

- **Cam's follow-up on the shaping run (2026-09-29): the -3.39% "first real directional signal"
  above is retracted as evidence; the offline checks (zero GPU) say the shaping was too weak to
  test anything.** All numbers from the Lightning corpus + Modal corpus tail (updates 2669-2700,
  ~3,700 uniformly-sampled alive agents/update; `hearth_dist` reproduced from the corpus tracks the
  dashboard's own `mean_dist_to_hearth` at r=0.96, mean difference -0.02, so the instrument is
  sound). Scripts were scratchpad-only; the definitions are in the bullets.
  1. **Baseline was a single draw (third time this session).** 21.600 (ppo 2671) is the highest
     value in the window; window mean 21.07, update-to-update sd 0.39, range 20.33-21.98. First-5
     mean (2671-75) 21.386 vs last-5 (2696-2700) 20.868: -2.4%, |diff|/SE = 3.6 on update-level SE
     -- but that is the all-agent metric (includes ~30% empty-handed agents and the A0->A1 stage
     switch inside the window), it sits inside the earlier "flat" range (20.47-21.44), and it does
     **not** appear where the shaping acts (below). Not evidence of learned approach.
  2. **Aligned instrument (holders only; nearest hearth wanting the carried material -- exactly
     the shaping target).** No approach in either stage. Within A0 (2671-75 vs 2677-81): 39.5 ->
     38.3 (-3.0%, 0.5 SE); against a position-conditioned null (same positions, random matching
     hearth): excess +0.85 -> -0.16, 0.6 SE. Within A1 (2682-86 vs 2696-2700): 37.0 -> 49.9
     (+34.8%) -- *farther*, not closer -- excess vs the null +0.27 -> +8.28. **That A1 rise is not
     interpretable as avoidance:** hearth needs sat on essentially one configuration from 2684 on
     (one hearth changing at a time: [4,4,4,3] -> [4,4,3,3] -> [4,4,3,0] -> [4,4,2,0]), so ~17
     "updates" are one geometry; the update-level SEs there badly overstate independence. Stated
     narrowly: no evidence of approach anywhere, and the only stage with enough need-rotation to
     average over geometry (A0) is flat. Holders-only nearest-ANY (A0's rule) is also flat:
     21.31 -> 21.09 (-1.0%, 0.7 SE). Stage-aware literal metric (A0-any vs A1-matching) is
     meaningless across the switch (21.3 vs 49.9 is definition change, +134%) -- use the
     stage-invariant matching-hearth metric for cross-stage comparison.
  3. **Shaping strength -- it was effectively off.** Real `hearth_shaping_term` driven with each
     sampled holder's actual position/holding/needs and the measured action mix (A0 move-fraction
     0.43, A1 0.41), 20 draws/record: at beta=2.5 mean|F| = 0.0030 (A0) / 0.0034 (A1) over all
     agent-steps, std(F) ~0.0105, only 32-37% of agent-steps have a defined target. Blue reward
     over the last 30 updates: mean 0.024, std 0.096 (rms 0.102). So mean|F| is ~3-14% of the
     |mean reward| lower bound and a few percent of any realistic mean|r| (mean|r| itself is not
     logged -- the new dashboard line reports it); the logged signed `shaping_mean`
     (0.0007-0.0011) is 2-4% of reward and is fully explained by potential-based shaping's
     (1-gamma) drift for holders (MC no-navigation mean: 0.0005 A0 / 0.0008 A1, matching the log)
     -- i.e. zero net approach, consistent with item 2. **Under Cam's pre-authorized rule (<10%):
     shaping was configured but never really on.**
  4. **Row norms, on the record (were in this log but not in the chat report).** Branch decision,
     ckpt 2670: `emb_own` (29,256) hearth rows 13-24 median L2 1.159 vs 1.679 non-hearth (69%);
     `gwt_comms_1` (2738,256): 0 rows under 5% of median. Re-measured ckpt 2700 (post-shaping,
     raw restore): `emb_own` 1.225 vs 1.721 (71%), `gwt_comms_1` blue 0 rows <5% (min 0.088) --
     alive before and after, barely moved. (Red's own `gwt_comms_1` has 95 near-zero rows; red's
     comms are decoupled, unrelated to hearths.)
  5. **Discrepancy flagged, NOT changed:** `hearth_shaping_term` targets the nearest hearth whose
     need matches the held material in *every* stage, but A0's deposit rule accepts ANY hearth
     (`accept_any_material`). In A0 shaping therefore pulls toward a matching hearth even when a
     nearer one would score, and gives holders with no matching hearth (~40% of A0 holders) no
     signal at all. Harmless in A1 (rule and shaping agree); in A0 it weakens shaping. Left as is:
     changing it would be a second variable alongside beta.
  **Decision (pre-authorized): scale beta.** 2.5 -> 10.0 (mean|F| ~0.0136, i.e. 17-34% of any
  plausible mean|r|, bracketing the 25% target), plus log-only instrumentation:
  `ShapingStrength` (mean|F|, mean|r|, ratio, std ratio -- same (T,N) arrays PPO averages) and
  `AlignedDist` (holders->matching hearth, holders->any hearth) on every dashboard. Retune beta
  from the first dashboard's measured ratio, not from the estimate above. `hearth_shaping_beta`
  is in the ecology fingerprint, so this resumes from 2700 with the designed stage-0/A0 reset.
  **Pre-registered for the relaunch:** aligned metric (holders -> matching hearth; stage-invariant),
  first-5 mean vs last-5 mean over 30 updates, decline >= 10% AND exceeding twice the SE of the
  difference. If shaping is meaningful (first-dashboard ratio in range) and the aligned metric is
  flat: stop and report -- the "can this learner do goal-directed navigation" conversation.
  Caveat carried forward: SEs from update-level means overstate independence when needs are
  static; prefer to read the A0 (rotating-needs) stretch and the position-conditioned excess.
  **Measured on the first relaunch dashboards (beta=10, resumed from 2700, stage-0/A0 reset as
  designed):** update 1 after resume is not representative (agents restart empty-handed: only 6%
  of alive-steps had a holder with a matching hearth, vs 26-34% by update 3-5; the same dip is
  visible in the corpus at 2671 and 2674). Steady state (ppo 2704-2706): mean|F| 0.0068-0.0081,
  mean|r| 0.069-0.075 (first direct measurement of mean|r|: ~0.07), **ratio 9.9-10.8%**,
  std(F)/std(r) 33-36%. The offline estimate (mean|F| ~0.0136) was ~2x high -- measured beats
  estimated, per Cam's "verify on the dashboard". Retuned beta 10 -> 24 (25/10.2 x 10) to reach
  the ~25% target, resetting the pre-registered 30-update clock to the second relaunch. **Flagged
  for Cam:** the two yardsticks disagree by ~3x -- at beta=24 std(F)/std(r) will be roughly 80%,
  i.e. shaping would dominate advantage variance even though its *mean magnitude* is 25% of
  reward (most steps are unshaped: only ~30% of alive-steps have a target, ~40% of those move).
  If 25% of mean|r| was meant as "PPO can feel it", beta ~10 (ratio ~10%, std ratio ~35%) may
  already qualify; his call.
  **beta=24 relaunch (resumed from 2706, `hearth_shaping_beta: 10.0 -> 24.0` fingerprint reset
  fired as designed): steady-state dashboards (ppo 2709-2711): mean|F|/mean|r| = 19.3 / 18.3 /
  15.7%, std(F)/std(r) = 54-60%, mean|r| 0.085-0.096 (rises with beta because r *includes* the
  shaping, so the ratio saturates below the naive linear scaling).** Not retuned a third time:
  both yardsticks are now well above the 10% line and the choice between them is Cam's.
  **Pre-registered window, fixed before any outcome data: 30 updates starting at the first update
  after this resume (ppo 2707-2736); first-5 = 2707-2711, last-5 = 2732-2736; metric =
  `AlignedDist holders->matching_hearth` (stage-invariant), decline >= 10% and > 2x SE of the
  difference of the two 5-update means.** Known bias, stated in advance: the first 1-2 updates
  after every resume are empty-handed (holder coverage 3-12% of alive-steps vs 25-45% steady
  state), so the early mean is noisier -- report the literal first-5 AND a version dropping
  2707-08.

- **Registration (Cam, timestamped 2026-09-29T13:55Z, run at ppo 2712, before the window closes
  at 2736) -- supersedes the window stated in the entry above.**
  * **Primary:** first-5 = ppo 2709-2713, last-5 = ppo 2732-2736. **Secondary:** the literal
    2707-2711 first-5 (same last-5). Metric: `AlignedDist holders->matching_hearth`. Pass = decline
    >= 10% AND > 2x SE of the difference. **SE is computed from update-level means (five against
    five), never from individual records** -- records within an update are correlated and needs sit
    in one geometry for long stretches, so a per-record SE badly overstates certainty.
  * **Why excluding 2707-08 is a registration and not a moved bar:** the reason is holder coverage
    (3-12% of alive-steps at 2707-08 vs 25-45% steady state), which is independent of the distance
    outcome, decided before any last-5 outcome data exists. Disclosure: the per-update
    `AlignedDist` values for 2707-2711 had already been printed to the log/report when this was
    registered; the last-5 window (2732-2736) is entirely unseen.
  * **Shaping-strength yardstick, settled by Cam: variance.** PPO normalizes advantages, so mean
    shifts are absorbed by the value baseline and the gradient feels variance. Shaping is
    ~55-60% of per-step reward variance at beta=24 (std(F)/std(r)) -- very much felt. The
    mean/variance gap is structural for potential-based shaping (signed +/-beta steps cancel in
    mean, not in variance); the "25% of mean|r|" target used the wrong yardstick. Both readings
    clear the 10% line. **beta=24 stands; nothing changes until the window closes.**
  * **A0 mismatch (shaping toward matching hearth vs. A0's accept-any deposit): left as is, noted
    as a later refinement.** It doesn't invalidate the test: shaping and the aligned metric both
    use `need == held`, and the question is whether shaping toward the matching hearth produces
    approach to it, on which A0's deposit rule has no bearing.
  * **Stage record:** the beta change (10 -> 24) reset the fingerprint as designed: at ppo 2706
    the ramp went "stage 0 -> stage 0, starting now at ppo=2706" (the first beta change, 2.5 -> 10
    at ppo 2700, had taken it A1 -> A0). Stage at 2707 = A0; at ppo 2712, stage 0/3 [A0],
    streak 1/3, no transition inside the window so far. Any transition will be logged here.
    **Transition logged 2026-09-29: A0 -> A1 at ppo 2725 (step 1_395_200, "bar met")**, inside the
    registered window. A0 spanned 2707-2725 (19 updates; 9-19 deposits/update in the final stretch,
    population 165 at 2720 recovering to 197 at 2725, floor 150 never approached). 2726 onward is
    A1, so the first-5 (2709-2713) is A0 and the last-5 (2732-2736) is A1; the registered metric is
    stage-invariant by construction (matching-hearth distance for holders in both stages).
  * **For the record:** (1) blindness is falsified -- `emb_own` hearth rows alive at ~70% of the
    non-hearth median at both 2670 and 2700; (2) the beta=2.5 shaping was effectively zero, so
    **navigation had never actually been tested before this run**.
  * **Decision tree:** pass -> navigation is learnable with a real gradient; next question is
    whether informed agents approach the matching hearth more than uninformed ones (where the
    channel finally has a job). Fail with shaping this strong -> the genuine "can this learner do
    goal-directed navigation" conversation, earned. Report at 2736, at any transition, or on a trip.
  * **Ops:** Lightning Studio `auto_shutdown`/`auto_sleep` disabled 2026-09-29T13:55Z with the
    user's explicit permission (the earlier auto-mode block had been on unauthorized settings
    changes).

- **Window result (beta=24, ppo 2707-2735): registered check FAILED -- no approach to the matching
  hearth -- and the run crashed at 2736, one update before the window closed. Stop-and-report
  per the registered decision tree ("fail with shaping this strong").**
  * **Crash:** 2026-09-29 ~15:16Z during the red PPO update of ppo 2736,
    `XlaRuntimeError: INTERNAL: Failed to launch ptxas`, raised inside a small diagnostic
    reduction (`_head_grad_norm`, `jnp.sum(g**2)`) that had run every update before; disk was fine
    (355 GB free) and the Studio was found Stopped afterwards with `auto_sleep`/`auto_shutdown`
    both False. **Cause unconfirmed** -- looks host-level (process spawn failed on an
    already-compiled op), not code; not investigated further. Last committed checkpoint **2733**
    (2734-35 dashboards exist in the log but have no checkpoint; 2736 never printed). Artifacts
    saved locally: `~/throng-migration-bundle/` (ckpt 2700, nohup_2735.out, train.log, corpus).
  * **Registered comparison, last window 4 of 5 (2732-2735), update-level means, SE from
    five-vs-four update means:** primary first-5 (2709-13) 38.63 -> last-4 45.54, **+17.9%**
    (farther), SE 3.11, 2.2 SE the *wrong way*. Secondary literal first-5 (2707-11) 36.64 -> 45.54,
    +24.3%. **A pass is arithmetically impossible even without 2736:** the five-update last mean
    cannot fall below 4*45.54/5 = 36.4 while the pass line is 34.8 (distance cannot be negative).
    So the missing update does not change the verdict.
  * **Position-conditioned null (same positions, randomised matching hearth; corpus reproduces the
    dashboard: 38.75 / 45.47):** A0, 2709-2725, needs rotating through 17 configurations: mean
    excess **-0.56** (about zero; A0-late 2721-25 vs first-5: +0.46, 0.2 SE) -- no approach in the
    only stretch with enough need-rotation to average geometry. A1, 2726-2735: excess +3.9 (up to
    +6), but needs sat on two configurations ([4,4,3,4], then [4,4,1,4]) -- the single-geometry
    confound again, so "farther" is not interpretable as avoidance. Stated narrowly: **with shaping at
    ~55-75% of per-step reward variance (std(F)/std(r); mean|F|/mean|r| 20-30% steady state),
    holders showed no movement toward the hearth wanting what they carry.**
  * **Context, not evidence of learning:** A0 cleared its bar at 2725 (deposits 4-19/update),
    A1 then collapsed to 0-2 deposits/update with 3-83 attempts (wrong material), holder coverage
    dipped to 13-18% at 2726-31 then recovered to ~37%; population minimum 165 (2720, floor 150
    never approached).
  * **Status:** run stopped (crash), not relaunched -- the pre-registered branch says this is the
    genuine "can this learner do goal-directed navigation" conversation and needs Cam's read
    before any more compute. Studio stopped 2026-09-29 to avoid idle spend (files persist).

- **Cam's three offline checks after the failed window (2026-09-30, zero GPU): (a) shaping direction
  PASSES; (b) positive control shows almost no directional movement; (c) not run, gated off by
  (b) per his decision tree.** Hypothesis under test: a direction/position error in the shaping
  would produce exactly the observed pattern (A0 flat as the target rotates, A1 rising as a frozen
  target is pushed *away* from); the earlier Monte Carlo validated magnitude, not sign.
  * **(a) Direction test -- pass, and the test is non-vacuous.** `tests/test_hearth_shaping_direction.py`
    (6 tests, production shapes: grid 128, N=200, beta=24, gamma=0.999; positions from the REAL
    `apply_moves`, so the torus wrap comes from the environment, not my arithmetic): toward the
    matching hearth -> F>0, away -> F<0, across the x and y wrap boundaries, 1,500 random
    (position, action, material, needs) draws vs an independent numpy torus-Chebyshev, batch of 200
    == one-at-a-time, empty-handed and deposit steps -> 0. **Mutation-checked:** replacing the
    function with a sign-flipped, s'==s (Cam's exact hypothesis), or s/s'-swapped version makes 4
    of the 6 fail. **Real call site:** a recording wrapper around `hearth_shaping_term` inside the
    real training loop (`jax.debug.callback`, 160 real steps, grid 32 / 24 agents on CPU -- a
    production-size CPU rollout was not attempted; the code path is shape-agnostic and production
    shapes are covered by the unit tests): s != s' for 38.3% of agent-steps (so not the same
    position); pre-move position at t+1 equals post-move position at t for 97.5% of agent-steps
    (s really is pre-move; the rest are deaths/respawns); every F equals an independent recompute
    from the loop's own arguments; closer to the matching hearth -> F>0 16/16, farther -> F<0
    13/13; 48 torus-wrapping moves in the sample. Source check agrees: `_b_pos_before_move` is
    captured before `apply_moves`, `b_pop` is replaced with the post-move positions after it.
    **The shaping sign is correct; the 'F collapses to (gamma-1)Phi(s)' failure mode is ruled out.**
    So the failed window stands as run (`registration` above); no fix, no re-run triggered by (a).
  * **(b) Positive control -- blue barely moves directionally even relative to its predator.**
    Corpus 2673-2735 (221,885 records, launch 8711 duplicate excluded). Being caught costs blue
    -2 and its life (`b_penalty = -1*caught`, times |reward_blue_caught|=2 -- checked, sign right),
    so fleeing red is the natural directional behavior. Statistic: for records whose action is a
    move, m.u where u is the unit vector to the nearest red (bearing = atan2(axis0 offset, axis1
    offset), action deltas from `apply_moves`); +1 straight toward, -1 straight away; update-level
    SE. Baseline (red >20 away, unsensed): -0.003. Adjacent (d<=1): **-0.071** (SE 0.011; shift vs
    baseline -0.068, z=3.7; 54% of moves have an away component vs 48-49% baseline) -- a real but
    tiny flee. d=2 (edge of the 5x5 patch, the last distance red is visible at): +0.020 (no flee).
    d=3-20 ~0 (expected: blue is blind beyond the patch). Caveats stated: nearest-red only;
    possible one-step misalignment between action and the bearing's position snapshot (a real fleer
    would then appear at d=2 with negative m.u -- it doesn't); "toward food when energy is low"
    could not be run (corpus has local resource amount, not direction). **Read:** nothing
    approaching robust goal-directed movement is visible even for the strongest, longest-trained
    signal in the world; this is weak-to-moderate evidence, not proof, that the learner as built
    does not navigate directionally.
  * **(c) Not run:** gated on (a) passing AND (b) showing navigation; (b) did not. Checkpoint 2733
    is staged locally for it if Cam wants the hearth_rel-vs-red-position sensitivity comparison
    anyway (it would also help interpret (b)).
  * **Decision-tree position:** (a) passes, (b) no directional behavior -> the branch Cam described
    as "the learner can't do goal-directed movement in this architecture ... the real
    conversation", pending his concrete proposal. Nothing relaunched.
  * **Migration status:** the new Lightning account's key authenticates but is forbidden (403) on
    the teamspace (`overlordxrz-org/default-project`), so the Studio could not be created; the old
    account is out of balance ("insufficient balance", explains the stop after the ptxas crash).
    Bundle staged locally at `~/throng-migration-bundle/` (checkpoint 2700 + **2733**, corpora
    through 2735, logs). The Mac's disk is ~98% full (520 MB free).

- **RETRACTED HYPOTHESIS (Cam, 2026-09-30): "a direction/position error in the hearth shaping."**
  Withdrawn, cleanly falsified. Evidence: 6 direction tests at production shapes (toward->F>0,
  away->F<0, both torus wrap edges, 1,500 random draws vs an independent numpy torus-Chebyshev);
  mutation-checked (sign-flip, s'==s, swapped s/s' each fail 4 of 6); real-loop call-site capture
  (s != s' for 38.3% of agent-steps, pre-move position at t+1 == post-move at t for 97.5%, every F
  equals an independent recompute, 16/16 closer->F>0, 13/13 farther->F<0). The "F collapses to
  (gamma-1)Phi(s)" variant is ruled out by the same capture. The failed beta=24 window stands as run.
- **Cam's proposal: the Phase 11.3 epistemic gate executes imagined actions that are trained as
  if the reactive policy sampled them. Code checks (2026-09-30), both done before any spend.**
  * **Check 1 -- CONFIRMED.** `jax_sim/main_jax.py`: `b_actions = where(b_gate_imagine,
    b_a_imagined, b_actions_reactive)` -- the ENVIRONMENT executes the imagined action on gated
    steps. The stored PPO action is that executed `b_actions`; the stored log-prob is
    `log_softmax(b_action_logits)[b_actions]`, i.e. log pi_reactive of the executed action.
    `rl_jax.py`'s ratio is `exp(logpi_new(a_exec) - logpi_old(a_exec))`: no imagination mask, no
    gate flag, no behaviour-policy (mu/pi) correction anywhere in the update. So on gated steps
    (mean 77.3% of alive-steps over 2707-2735; range 72.3-80.7%) the gradient is fed actions from
    a behaviour policy mu != pi, with ratios relative only to pi_old -- the samples are trained as
    if on-policy. (Note the honest limit of this finding: it establishes the estimator is biased
    for on-policy PG, not that the bias is what suppressed navigation -- the ablation tests that.)
  * **Check 2 -- what the imagination selects on.** `jax_sim/imagination_jax.py`: for each of the
    12 actions, hold that ONE action constant for K=5 steps through the learned
    `carry_forward_dynamics`, sum gamma-discounted `value_from_carry` along the rolled carry, take
    argmax (disabled actions masked). Two structural notes: (i) the k=0 term is
    `value(carry_0)`, identical for every action, so only the k=1..4 terms can differ across
    actions; (ii) the score is only as informative as the carry-dynamics model's action
    conditioning (carry_fwd MSE ~0.0002 on the dashboard, i.e. next carry ~ current carry).
    Observed: imagination_agree averaged **8.0%** over 2707-2735 (chance for 12 actions = 8.3%)
    -- indistinguishable from chance, and the imagined-action histogram is Stay-heavy (39-55%).
    The gate itself is batch-relative (`conf < mean(conf)*1.0`), so ~half+ of agents imagine by
    construction, independent of absolute confidence. **Read: the imagined action is a
    near-deterministic but uninformative function of state.**
  * **Baselines for the mechanism test (window 2707-2735, beta=24, gate on):** PPO clip fraction
    mean **0.384** (min 0.277, max 0.642, sd 0.100); conf_gate_imagine_frac 77.3%.
- **REGISTRATION -- gate-off ablation (timestamped 2026-09-30T16:34Z, before launch; resume from ckpt 2733, so
  update 1 = ppo 2734).** One variable: `phase9_canvas.imagination_force_reactive: true` -- the
  reactive action is always executed; imagination and the gate are still computed for telemetry
  (`imagination_agree`, `would_imagine`), never override the action, never charge the
  metabolic tax. Everything else identical: beta=24, same config, same code otherwise.
  * **Fingerprint:** `imagination_force_reactive` appended (and `hearth_ramp_hold_stage`, below),
    so resuming from 2733 resets tripwires and the curriculum by the designed mechanism (the
    fingerprint length changes -> flagged as a schema change -> reset).
  * **Curriculum held at A0 for the whole window** (`ctd_competence_ramp.hearth_ramp_hold_stage: 0`,
    a new key; -1 = off is the default): stage advance is suppressed (logged as HELD with the reason
    it would have fired). A0 is the like-for-like regime where the clean null was measured
    (17 need-configurations, excess -0.56). Disclosure: this second appended field goes beyond
    Cam's "add the gate setting" -- same run, same reset semantics, so appended together.
  * **Apparatus (update 1):** `conf_gate_imagine_frac` must read 0.0% AND executed==reactive must
    read 100%. **Enforced in code:** the loop raises `SystemExit(1)` with an `[APPARATUS] FATAL`
    line on the first dashboard if either fails, when the flag is on.
  * **Mechanism (updates 2-5 = ppo 2735-2738):** mean PPO clip fraction <= 0.20 (baseline 0.384). If
    it stays ~0.33+ with the gate off, the off-policy mechanism is wrong even if something else
    improves.
  * **Primary:** the registered hearth test. Metric `AlignedDist holders->matching_hearth`.
    Window 30 updates = ppo 2734-2763. **First-5 (post-transient) = 2736-2740** (drops the first two
    empty-handed post-resume updates 2734-35, same rule as before, decided before any data);
    **last-5 = 2759-2763.** Pass = decline >= 10% AND > 2x SE of the difference of the two
    5-update means (SE from update-level means, never records). Secondary literal first-5 = 2734-2738.
  * **Secondary (red-flee positive control, from the corpus, last 15 updates 2749-2763):** the
    d<=1 mean m.u (baseline -0.071, SE 0.011) should strengthen well past baseline -- operationalised
    here as <= -0.14 (2x); and a nonzero effect at d=2 (baseline +0.020, SE 0.008) -- operationalised
    as < 0 with |z| > 2 against the far-red baseline. These two thresholds are my operationalisation
    of "well past" and "nonzero", fixed now, before data; Cam may tighten them before results.
  * **Known side effect, not a second variable in intent:** with imagination not executed, the
    imagination metabolic tax (mean ~0.0019/step) is no longer charged, so the energy economy shifts
    slightly; energy and population will be watched for a knock-on. Halt rules and tripwires stay armed.
  * **(c) skipped** per Cam: the ablation answers the same question more decisively.

- **Pre-launch disclosures for the gate-off ablation (2026-11-04T05:54Z, before any outcome data).**
  * **Platform moved back to Modal** (profile `christopherchungus`, fresh workspace). Lightning's
    API has returned Cloudflare 521 for over a day on both accounts (plain curl to
    `lightning.ai/v1/...` too) -- a Lightning-side outage, not ours. Volume `throng-runs` created
    fresh; checkpoint 2733 + both corpora + train.log uploaded from `~/throng-migration-bundle/`
    (29/29 files, byte-identical). CPU preflight passed: clone at `385527d`, latest step 2733,
    fossil guard clean, restore-through-grafting OK for both teams (emb_own (29,256)).
  * **Not a treatment, disclosed anyway:** the Modal image installs `jax[cuda12]` unpinned and
    resolved the 0.10.2 CUDA plugin; Lightning ran jax 0.10.0. First thing to check if the ptxas
    crash recurs. GPU is A100-80GB (Lightning ran L40S).
  * **Duplicate ppo numbers on the volume:** the uploaded corpora/train.log run through 2735 (the
    crashed gate-on run), but this resumes from 2733, so ppo 2734-2735 will exist twice -- gate-on
    (old) and gate-off (new). Every corpus/log analysis of this window must filter on the new
    run's `launch_id` (printed at launch) or start after the new launch banner; "last occurrence
    wins" protects only the dashboard parse. Same trap as the `8711e4a20e62` duplicate.
  * **Guard false-halt risk checked:** only the gate line and its else-branch assign `b_actions`
    (grep), so `executed==reactive` must be exactly 100% under the ablation.
  * **Ablation not run end-to-end locally** (the CPU smoke was killed twice by session restarts and
    a third time for RAM before its first dashboard); update 1 on the real run is the end-to-end
    test, enforced by the in-code apparatus halt.

- **Cam's approval + interpretation, fixed before results (2026-11-04T05:58Z).** Approved as registered,
  thresholds included. Read of check 2: carry-forward MSE ~0.0002 makes the 4 action-dependent
  terms differences of near-identical values -> deterministic noise; and a 77% gate picking Stay
  39-55% of the time freezes about a third of executed moves. Both mechanisms predict a navigation
  null and the ablation removes both, so a pass will not say which mattered (accepted; separate
  later only if it matters). Disclosure 2 (no metabolic tax) left as is: better-fed creatures
  weaken the pull toward hearths, so it biases toward FAIL, making a pass more credible.
  **Interpretation:**
  * clip <= 0.20 AND primary passes -> the gate was the blocker; keep force_reactive on, next run
    resumes the A0->A1 progression.
  * clip <= 0.20 AND primary fails -> estimator fixed, navigation still absent: the honest learner
    question; Cam brings a proposal.
  * clip stays high -> the mechanism story is wrong whatever distance does; stop and find what
    else produces off-policy-looking updates BEFORE reading the primary.
  **Operational changes before update 1 (no outcome data existed):** the first launch
  (ap-1KfT8fhCEO6GwFHfFc9T7F) confirmed the fingerprint reset (schema 24 -> 26 fields) and A1 ->
  A0, then was stopped while still compiling -- no update completed, volume still held only
  checkpoint 2733. `checkpoint_interval` 2000 -> 512 (every update instead of every 3; durability
  only, not in the fingerprint), re-pinned to `bcaf1ce`, relaunched. Reporting cadence per Cam:
  update-1 apparatus line, then updates 2-5 clip, then nothing until 2763.

- **OPEN (logged 2026-11-04, Cam ruling 4): red catch reward reads ~6.5 per caught blue against `reward_red_catch:
  3.0`.** Over 2707-2735, red's per-update reward mean tracks blue_caught at r=0.95 with slope ~6.5. Likely more than
  one red credited per caught blue (`r_caught_any` is per red), not yet separated. Does not touch blue navigation;
  running pin left alone; to be checked after ppo 2763.

- **Gate-off ablation -- apparatus and mechanism results (Modal `ap-R21DLvT8DELG11wxilbRam`, pin `bcaf1ce`,
  `launch_id=d6efb75d25c5`; every corpus/log analysis of 2734-2763 filters on this id).**
  * **Apparatus (update 1, ppo 2734): PASS.** `conf_gate_imagine_frac=0.0%`, `executed==reactive=100.0%`, stage
    0/3 [A0], beta=24. Held on every update through 2740.
  * **Mechanism (updates 2-5 = ppo 2735-2738): PASS.** PPO clip fraction 0.067 / 0.060 / 0.052 / 0.059, **mean
    0.060** against the <= 0.20 bar (baseline 0.384 over 2707-2735, gate on). Update 1 (excluded from the registered
    mean) read 0.078; 2739-2740 read 0.044 / 0.046. The off-policy story predicted exactly this.
  * Per Cam: nothing further reported until the window closes at ppo 2763.

- **Gate-off ablation -- window closed (ppo 2734-2763, `launch_id=d6efb75d25c5`).** No tripwire, halt or apparatus
  failure on any update; `executed==reactive` 100.0% and curriculum HELD at A0 throughout; blue 194-200, red 250.
  App stopped at ppo 2764 (checkpoints 2734-2764 on the volume); Modal metered $4.98, all credits.
  * **Primary: FAIL.** `AlignedDist holders->matching_hearth`, update-level means: first-5 (2736-2740) 39.12
    (sd 1.87), last-5 (2759-2763) 40.07 (sd 2.03); diff -0.95, SE 1.23 -- a 2.4% *increase*, z -0.77. Secondary
    literal first-5 (2734-2738) 39.95 -> 40.07, -0.3%, z -0.09. Not registered, read for context only:
    `holders->any_hearth` 21.91 -> 21.53 (1.7% decline, z 4.2) -- far below the 10% bar; holder coverage rose
    ~41% -> ~55% of alive-steps.
  * **Secondary red-flee: FAIL, and weaker than baseline.** Corpus records with this launch_id, updates 2749-2763
    (55,854 records; update u = steps [(u-1)*512, u*512)): d<=1 mean m.u **+0.009** (SE 0.016, 15 updates) against
    the <= -0.14 bar and the -0.071 baseline; d=2 -0.021 (SE 0.013) vs far>20 -0.012 (SE 0.023), z -0.36 (bar |z|>2).
    Off-by-one update assignment (u = step//512) gives the same read (d<=1 +0.012, d=2 z +0.40).
    **Instrument check:** the analysis script was rebuilt (the original was lost with the scratchpad; now
    `~/throng-smoke/scripts/red_flee.py`) and run on the old corpus 2673-2735 excluding `8711e4a20e62`: 221,885
    records (same count), d<=1 -0.0707 SE 0.0106, d=2 +0.0205 SE 0.0081 -- reproduces the published baseline.
  * **Exploratory, not registered: the old flee came from the executed imagined actions.** Last gate-on launch
    (`3475709db423`, 2700-2735): d<=1 -0.075 (SE 0.013). First gate-off stretch (2736-2748): d<=1 **+0.037**
    (SE 0.013). The flee vanished the moment imagination stopped being executed, before 13 updates of training could
    plausibly erase a learned behaviour. Read: the reactive policy carries no adjacent-red flee at all; the weak
    -0.07 "positive control" was the imagination path's carry-dynamics argmax, not the learner.
  * **Interpretation (Cam's tree, fixed 05:58Z):** clip <= 0.20 (0.060) AND primary fails -> "estimator fixed,
    navigation still absent: the honest learner question; Cam brings a proposal." Nothing relaunched.
  * **OPEN item closed -- red catch ~6.5 per caught blue.** Source: a caught small blue pays each red in
    Chebyshev range `phase16.reward_small_blue: 3.0` (`r_caught_small`, a count) **plus** `reward_red_catch: 3.0`
    (`r_caught_any`), wired additively alongside the phase16 terms per Cam's earlier ruling (comment at
    `main_jax.py` ~1155) = 6.0 per credited red; every red within radius 1 of the caught blue is credited, so
    multi-red catches lift the per-caught-blue slope above 6. Not a bug against the ruling; whether 6.0 is the
    intended magnitude is Cam's call.

- **Amendment to the entry above (same day, before reporting to Cam) -- two claims stated more strongly than the
  data supports.**
  * **The exploratory flee note is narrowed.** The flee vanishing at the resume is *consistent with* the flee living
    in the executed imagined actions, but other things changed at that same resume and are not separated from it:
    the fingerprint reset A1 -> A0 (accept-any material; holder coverage rose, so hearth pull may override flee),
    the imagination metabolic tax stopped being charged, and the platform changed (L40S/jax 0.10.0 -> A100/0.10.2).
    And gate-off d<=1 = +0.037 (SE 0.013, z ~2.8) is movement *toward* adjacent red, not an absent flee -- a separate
    effect, **unexplained** (candidates, untested: hearth attraction where reds sit near hearths; action/position
    snapshot misalignment). "The reactive policy carries no flee" is withdrawn.
  * **Red-catch: explained from source, not fitted.** 3.0 + 3.0 = 6.0 per credited red is read from the code; the
    multi-red credit factor needed to reach ~6.5 (~1.08 credited reds per caught blue) was not measured, and the
    units of the original slope (per-catch totals vs per-red means) were not re-checked. Status: likely explained,
    not closed.

- **REGISTRATION -- Cam's learner diagnostic, Step 1 (2026-11-04, before any entropy / grad-norm / informed-fraction
  value from 2734-2763 was looked at).**
  * **Already seen, disclosed:** per-update AlignedDist (both), holder coverage, Clip, the red-flee reads, and
    VF_loss / value means for 2734-2736 (dashboard lines read earlier). **Not yet seen:** Entropy, `ppo ent=`,
    `grad_norms`, `adv`/`returns` stats, action counts, and the corpus informed fraction among holders.
  * **Code facts (read from source, not results) that change the premises of Step 1:**
    1. **No global clip.** `_minibatch_step` clips three groups independently to norm 2.0: `head_action`,
       `head_value`, and everything else ("trunk"). Logged `grad_norms (last mb)` are **post-clip**, last minibatch
       only; pre-clip size is not logged. Aux losses use a separate optimizer. Within `ppo_loss`, the trunk gradient is
       pg + 0.25*vf (Huber, delta 0.5, value-clipped at +/-0.2; `detach_value=False`, so the value loss reaches the
       trunk) + entropy + logit penalty + vq. Comms subtree is zeroed before the clip at stage 0 (held all window).
       `ppo_epochs: 1`.
    2. **Entropy ceiling is not ln 12.** Actions 6/7/8 (Push/Guard/Build) are logit-masked -> 9 live actions,
       ceiling ln 9 = 2.197. Logged `Entropy` = action entropy + alarm entropy (2-way head, live for blue except
       feral agents, forced silent). So action entropy lies in [logged - 0.693, logged].
    3. **Hearth position is visible 100% by construction; which hearth matches is not.** `hearth_rel` gives the
       relative vector to all 4 hearths globally. `hearth_need` is masked by `can_see_recipe`, and
       `hearth_shaping_term` targets the nearest *matching* hearth with no A0 accept-any branch -- so for an
       uninformed holder both the shaping target and the registered primary metric are unobservable.
    4. **Advantages are truncated Monte Carlo, no bootstrap.** `compute_gae` discards lambda ("no value
       bootstrapping"); returns are discounted sums (gamma 0.999) to the end of the 512-step rollout, carry starts at
       0, nothing injects gamma*V(s_T) before the call (checked: rl_jax 388, main_jax 3133/3302, rollout -> batch
       unchanged); advantage = return - V, normalised, clipped +/-10. Prediction: under pure MC, potential shaping
       telescopes to beta*(gamma^(T-t)*Phi(s_T) - Phi(s_t)); a move's credit carries the variance of every later step
       in the rollout, so shaping gives no variance reduction, and the return scales with steps remaining.
  * **Free reads now, bars fixed here:**
    - **Entropy** per update; first-5 (2736-2740) vs last-5 (2759-2763), update-level SE. Action head called
      **near ceiling** if logged >= 2.670 (lower bound 1.977 = 0.9 * ln 9); **clearly below** if logged < 1.977;
      in between = indeterminate from logs. Executed-action marginal entropy from `Actions (blue)` counts, labelled
      an *upper bound* on mean conditional entropy (only "far below ceiling" is informative).
    - **Clip firing:** fraction of updates on which each group (actor/critic/trunk) reads >= 1.99 post-clip.
    - **Informed fraction among holders** (corpus, this launch_id, 2734-2763): records with inventory > 0 and
      `can_see_recipe=True`. If < 0.5, the matching-hearth task as shaped and measured is unobservable for most
      holder-steps.
    - **Synthetic, real `compute_gae`:** signal-to-noise of a one-cell toward-vs-away move under shaping only
      (beta 24, gamma 0.999, T 512, random-walk continuation), against a bootstrapped-GAE (lambda 0.95) mutant that
      must differ. No network, seconds on CPU.
  * **Deferred (needs an offline recompute from a checkpoint):** approx KL, explained variance, per-loss trunk
    gradient split, per-move advantages (toward vs away hearth; flee vs toward-red at d<=1), advantage vs
    time-in-rollout. Not built yet: a production-population CPU rollout has the memory profile that overloaded the
    operator's machine, and Modal spend is frozen until the Step-2 testbed passes. Sent to Cam first.
  * **Interpretation mapping to Cam's branches:** fact 4 is the "reward/GAE path" branch independently of the
    deferred advantage check; facts 1-2 make "optimizer path" readable only partially from the logs; fact 3
    answers "visibility" -- positions yes, target identity only for informed agents.

- **Learner diagnostic Step 1 -- free-read results (launch `d6efb75d25c5`, 2734-2763; bars as registered above).**
  * **Entropy: not near ceiling, and rising.** Logged (action+alarm) first-5 1.452 -> last-5 1.992, diff +0.540,
    SE 0.032; monotone-ish climb 1.11 (2734) -> 2.03 (2763). First-5 < 1.977 -> action head **clearly below
    ceiling** at the start; last-5 is in the indeterminate band. Executed-action marginal entropy 1.47 -> 2.08
    (upper bound, of 2.197). Read: the policy is *not* frozen near uniform with tiny updates -- it moves every
    update, toward more randomness. Exploratory reading, not tested: relaxation of a policy that was peaked
    under gate-on training (77% of executed actions came from imagination), with no strong task gradient
    opposing the entropy bonus (`ppo_entropy_coef` 0.02).
  * **Clip firing: never.** Post-clip last-mb norms never reach 1.99 in any group on any update (means: trunk
    0.229, actor 0.067, critic 0.011), so post-clip = pre-clip here and clipping dilutes nothing. Cam's "clipping
    share" branch is ruled out for this window. (Adam normalises step size, so small raw norms do not by
    themselves mean small steps.)
  * **Target identifiability:** informed fraction among holders **0.562** (112,153 records; per-update range
    0.376-0.806) -> above the 0.5 bar: the matching hearth is observable for a majority of holder-steps.
    Overall informed fraction 0.567 -- far from the 0.25 the comm draft assumes (mutation drift; the draft's
    freeze is needed).
  * **Synthetic, real `compute_gae` (`~/throng-smoke/scripts/mc_snr.py`; 4000 random walkers, 128 torus, one
    hearth, shaping only, V=0 for both estimators):** per-sample SNR of toward-vs-away credit **0.161** (t<128:
    0.132; t>=448: 0.549) vs **1.038** for bootstrapped GAE lambda=0.95 (mutant differs, as required) and 134 for
    TD(0). ~6.5x lower SNR = ~40x more samples for the same gradient signal, before adding the noise of every
    other reward stream in production. Confirms code fact 4 as a large effect.
  * **Read against Cam's branches:** optimizer path -- no clipping problem; entropy not stuck at ceiling (the
    policy moves, but toward uniform). Visibility -- not the blocker. Reward/GAE path -- **the lead suspect**: the
    estimator throws away the bootstrap, so shaping's dense credit is buried under 512 steps of return noise.
    Still deferred: KL, EV, per-loss trunk split, per-move advantages (need a checkpoint recompute).
  * **Constraint for Step 2:** the testbed only tests this path if it uses the production `compute_gae` with
    T=512, gamma 0.999; a short rollout or a bootstrapped estimator could pass and say nothing about production.
    Natural design: run it twice, production estimator vs bootstrapped GAE (needs V(s_T) at the rollout
    boundary), same bar -- both free on CPU.

- **Amendment to Step 1 results (same day, before reporting to Cam).**
  * **The first synthetic measured a setup artifact.** Shaping-only reward is policy-invariant (every policy's
    value is -beta*Phi(s0); config comment ~line 479), so its "credit" came from the truncation term and from
    discounting at gamma*lambda vs gamma -- not from any task signal; and its lambda=.95 "mutant" had V=0, i.e. no
    bootstrap. Replaced by `~/throng-smoke/scripts/mc_snr_deposit.py`: a deposit reward on reaching the hearth
    (respawn after), with and without shaping; the mutant is GAE lambda=.95 **with** bootstrap, critic = mean MC
    return per distance bin, gamma*V(s_T) at the boundary. Per-sample toward-vs-away SNR:
    deposit only: real MC 0.015 (V=0) / 0.031 (fitted V) vs bootstrapped **0.133** (~4-9x);
    deposit + shaping: real 0.159 / 0.139 vs bootstrapped 0.97-0.98 (~6-7x) -- the shaping part of this comparison
    exists only because the fitted critic does not exactly absorb the potential, so it is illustrative, not clean.
    Deposit-only is the artifact-free row, and it agrees in direction: the production estimator costs roughly
    4-9x in SNR (~16-80x in samples). Deposit magnitude does not change SNR (scale-invariant; 0.3 and 2.7 identical).
    Single cell on a 128 torus: random walkers almost never deposit, so absolute values are small by design.
  * **Step 2 as specified ("shaping only") is degenerate:** with a correct estimator and a converged critic there
    is nothing to learn. The testbed needs the deposit reward (shaping optional on top), and should compare the
    production `compute_gae` against lambda + bootstrap.
  * **Exploratory -- the critic looks poorly fit, which matters for any bootstrap fix.** Value mean trails return
    mean all window (4.6 vs 9.4 at 2734; 5.0 vs 6.4 at 2763); values std ~2.5 vs returns std 6-7.5; critic grad norm
    ~0.01; value clip +/-0.2 in raw (unnormalised) return units, Huber delta 0.5, vf_coef 0.25. GAE with a bad V
    trades noise for bias, so the deferred EV check rises in priority and Step 2 needs a value-tracking bar.
  * **Corrections:** clipping -- only the last of ~200 minibatches per update is logged, so "ruled out" becomes
    **very unlikely**. Holder definition -- corpus `inventory>0` (60% holders) is not the shaping's held material
    (dashboard held_any n ~87-96%); cite the overall informed fraction **0.567** (`can_see_recipe` is independent
    of holding). Matching n ~55% vs any n ~95% of alive-steps: ~40% of alive-steps hold a material no hearth
    currently wants and get no shaping.
  * **What pushes entropy up, concretely:** the entropy bonus (`ppo_entropy_coef` 0.02) and the L2 logit penalty
    (0.01 * mean logit^2) in `ppo_loss`. `action_entropy_coef: 0.05` in config is **not wired** anywhere (grep:
    no reader in jax_sim/ or scripts/). **The starting peakedness was one direction:** executed East share 60%
    (2734) -> 45% (2740) -> 35% (2749) -> 26% (2763); other moves flat ~7-10%. Supports, without testing, the
    reading that a gate-on-era "drift East" bias (blind drift on a torus, not navigation) is relaxing.

- **Derivation (Cam, 2026-11-04), logged as a derivation, not a result -- with one correction.** Under truncated MC
  (lambda=1, no bootstrap) potential shaping telescopes: shaping's part of G_t = gamma^(T-t)*Phi(s_T) - Phi(s_t).
  The action's effect on Phi(s_(t+1)) cancels inside the sum; Phi(s_t) is fixed before the action (absorbed by V).
  **Correction:** Cam's last step, "gamma^512 makes the end term negligible", does not hold numerically:
  0.999^512 = 0.599 (0.774 at 256 steps left, 0.938 at 64). And the action's displacement is not cancelled in
  s_T: under a continuation that does not depend strongly on position, a one-cell move shifts the whole remaining
  path, so it reaches Phi(s_T) with weight 0.6-1.0 of the immediate shaping. So per-action credit survives *in
  expectation* under MC; what it loses is precision (it carries the variance of the rest of the rollout). Existing
  evidence (`mc_snr_deposit.py`, random-walk policy): adding shaping raised production-MC per-sample SNR from
  0.015-0.031 to 0.14-0.16. Both readings are registered below; arm B decides between them.
  Also corrected: `ppo_value_coef` is **0.1** (Step 1 entries above say 0.25 -- wrong; the config value is 0.1).

- **REGISTRATION -- learner testbed, Step 2 (2026-11-04, before any learning metric from it was read; one timing
  smoke ran with metrics suppressed).** Script `scripts/learner_testbed.py`.
  * **Setup:** real `AgentNetworkJax` (production dims, fresh init), real `ppo_update` / `_minibatch_step` /
    `ppo_loss` (production coefficients from config via `_normalize_config`: lr 3e-4, clip 0.2, vf 0.1, ent 0.02,
    vq 0.1, minibatch 512, 1 pass), production sampling (masked logits + alarm head, joint log-prob), T=512,
    gamma 0.999. World: 15x15 torus, one hearth at the centre (all four `hearth_rel` slots point at it),
    hearth_radius 1 (production is 3; on 15x15 that would cover 22% of cells and leave no distance range),
    agents always hold wood and are informed; deposit = Craft within radius -> reward 2.7 (0.3 deposit + 2.4 solo
    completion), respawn at a random cell outside the hearth, still holding, no done. 32 independent copies of
    the one-agent world per batch. No reds, comms, neighbours, food, energy or aux losses (separate optimizer,
    not part of `ppo_loss`). Comms subtree frozen as at stage 0.
  * **Arms:** A production MC, deposit only. B A + shaping (beta 24). C GAE lambda 0.95 + bootstrap gamma*V(s_T),
    deposit only (production function swapped for the update only; jax_sim/ unchanged). D C + shaping.
    3 seeds per arm (0, 1, 2), same N updates for every run.
  * **Metric (per run):** mean toroidal Chebyshev distance to the hearth centre over all agent-steps of an
    update. **Decline** = mean of updates 1-3 minus mean of the last 3 updates. Secondary: deposits per env
    per update (same windows).
  * **An arm learns** if all 3 seeds show decline >= 0.5 cells (~10% of the ~5.0 random-walk expectation).
  * **"X faster than Y"** = every seed of X has a larger decline than every seed of Y (min_X > max_Y: outside
    seed spread). "X ~ Y" = the seed ranges overlap.
  * **Predictions:** C faster than A; D faster than C (Cam). B vs A: Cam predicts B ~ A; the correction above
    predicts B faster than A. Whichever holds is the read on the derivation.
  * **Critic bar (C and D):** explained variance of V against that arm's own targets, mean over the last third
    of updates, >= 0.2 in every seed. If C or D fails it, C/D are not read: the +/-0.2 raw value clip is fixed
    first and C/D re-run.
  * **N** is fixed at launch, before any metric is read, by the platform: the timing smoke measured ~9.6 min per
    update on the operator's CPU (72-107 s rollout + 32 minibatch backward passes at ~15 s each; ~1 GB RSS).

- **Registration addendum -- Step 2, before launch (Cam's approval + addition, 2026-11-04).**
  * **Platform and spend:** Modal GPU (L4, A10G fallback), app `throng-testbed` (`scripts/modal_testbed.py`),
    pinned `a2d910b`. Cam approved spend under a **$10 cap** (operator approved first). Billing summary before
    launch: metered $4.87.
  * **Arm E -- frozen-policy control,** 3 seeds (0, 1, 2): A's reward and estimator, lr=0. Adam at lr=0 applies an
    exactly-zero update, so E skips the PPO step (identical parameters, cheaper). Measures the distance-change
    noise floor from deposit/respawn dynamics and starting-weight biases.
  * **Revised "learns" rule:** an arm learns only if **all 3 seeds** show decline >= 0.5 cells **and** every one of
    its seeds has a larger decline than **every E seed**. "Faster than" and the critic bar are unchanged.
  * **N = 80 updates per run, all 15 runs** (fixed from the GPU timing probe: ~18 s/update warm, 35 s for the first;
    metrics suppressed). Windows: first = updates 1-3, last = updates 78-80. Estimated cost ~$6-7.
  * **Config audit:** the testbed is exempt (Cam). Production launches stay blocked until the allowlist is
    settled; triage sent as `docs/drafts/2026-11-04_config_audit_triage.md`.

- **Learner testbed Step 2 -- results (app `ap-JsKvgr4kSzMRdqDJ0oYOa0`, pin `a2d910b`, 15 runs x 80 updates;
  raw `docs/data/testbed_2026-11-04.jsonl`, registered analysis `docs/data/testbed_2026-11-04_analysis.txt`).**
  Spend: metered $4.87 -> $10.99 = **$6.12** (includes the timing probe), under the $10 cap.
  * **GPU types:** no run landed on L4. All A and B seeds and C0 reported "NVIDIA A10"; C1, C2, D0 reported "NVIDIA
    A10G". D1, D2, E0-E2 ran in reused containers (Modal reuses warm containers for later inputs), which can only be
    narrowed to those same two types (`docs/data/testbed_2026-11-04_gpu_map.txt`).
  * **E (frozen, noise floor):** declines -0.006 / -0.046 / -0.018; deposits flat (~0.7-1.6/env). The control works:
    deposit/respawn dynamics and starting-weight bias move distance by ~0.
  * **A (production MC, deposit only): LEARNS.** Declines 1.966 / 0.966 / 1.949 (all >= 0.5, all > max E);
    deposits/env 0.7-1.5 -> 5.6-13.6.
  * **B (MC + shaping): LEARNS.** Declines 0.753 / 1.813 / 1.042.
  * **B vs A: B ~ A** (seed ranges overlap). **Cam's prediction held; my correction's prediction (B faster) failed.**
    Caveat: testbed D_max = 7, so one cell of shaping = 24/7 ~ 3.4 vs production 24/64 ~ 0.375, with deposit 2.7 in
    both -- B ran at ~9x production's shaping-to-deposit ratio, which limits what B says about production beta. Open,
    not explained: under MC, shaping raised per-sample SNR in the random-walk synthetic but showed no benefit here.
  * **C and D: critic bar FAIL -> not read**, per the registration. EV over the last third: C -1.925 / -1.380 /
    -1.470; D -0.069 / -0.050 / -0.056 (bar >= 0.2). The script's LEARNS column for C/D is not a verdict.
  * **The critic is broken in every arm, not only C/D (exploratory).** EV against each arm's own targets is ~0.00
    throughout A and B; C0's EV went 0.18 (update 20) -> -2.15 (update 80) as returns grew. Consistent with the
    +/-0.2 raw-units value clip: V can move at most 0.2 per update while returns grow by far more. A learned with
    essentially no working baseline -- a production fix in its own right, not only a C/D prerequisite.
  * **Headline:** the production estimator, real network and real `ppo_loss` learn one-body navigation in the
    testbed. Truncated MC costs signal-to-noise but is not by itself fatal at this scale, so it does not alone explain
    production's flat distance. Cam's branch: "passes -> add one ecology factor at a time until it breaks." Obvious
    differences from production, listed for Cam (not a sequence): grid 15 vs 128 (D_max 7 vs 64), matching-hearth
    identity (informed fraction, rerolling needs), the other reward streams (red catches, food, energy), population
    and neighbours, the comms freeze.
  * **Two problems for any C/D re-run (Cam's call; nothing launched):** (1) the registered metric cannot see speed --
    deposits respawn agents at random cells, so distance saturates near ~3 and end-of-run decline can read "~" even
    when one arm learns far sooner. A speed metric (cumulative deposits, or first update below a distance threshold)
    would have to be registered for the re-run, disclosing that the A/B and C/D curves have now been seen.
    (2) Cost: ~$3.9 of the cap remains; 6 C/D runs at 80 updates are ~$4.3.

- **Cam's ruling after Step 2 (2026-11-04).** Budget: the $3.90 was the testbed sub-cap's remainder; the overall cap
  has ~$29 left; **new $10 sub-cap** for Step 0 + Step 1. Order: config cleanup (done, `71eb97c`: 28 dead keys
  deleted, 16 pending keys set to what the code does and allowlisted, fingerprint byte-identical, tests unchanged,
  audit now a launch gate in `modal_app.py`), then Step 0, then Step 1. Report when the ladder is complete.
  Config note for Cam: `gumbel_tau` and `action_entropy_coef` are still read by the legacy PyTorch path in
  `agents/` (unreachable from every current launcher); `gumbel_tau: 0.0` would divide by zero there if revived.

- **REGISTRATION -- Step 0, critic fix (before any run of it).** Change (`jax_sim/rl_jax.py`): the value loss no
  longer clips predictions to old_values +/- 0.2 in raw return units; the Huber error is measured in units of a
  running return std (`RunningReturnStd`, parallel Welford over each update's targets, one per team, updated
  before use, not checkpointed). Value head stays in raw units, so GAE/bootstrap/imagination see unchanged value
  semantics. Test `tests/test_value_target_normalization.py` (3 tests; the old production code fails 2 of them --
  mutation-checked by restoring the old block in `ppo_loss`); full suite 153 passed / 56 skipped.
  * **Verification:** 2 seeds (0, 1) of arm A at 15x15, N=80, testbed now passing `return_rms` exactly as
    production does. **Bar (both seeds):** EV, mean over updates 36-40, >= 0.2; **and** learning no worse than the
    old A seeds = registered decline (updates 1-3 vs 78-80) >= 0.966 (the smallest old-A decline). Pass -> the fix
    lands in production. Also in this plan: a one-update timing probe at 128x128 (metrics suppressed) for the
    ladder's cost.

- **REGISTRATION -- Step 1, map-size ladder (a SCAN; runs only if Step 0 passes; break point to be confirmed later
  with 3 seeds).** Disclosure: the 15x15 curves of arms A-E (Step 2) have been seen.
  * **Design:** sizes 15, 32, 64, 128; one hearth at the centre, hearth_radius 1, deposit reward only (2.7), no
    shaping; 32 envs; N=80; T=512, gamma 0.999. Arms: **A** production MC (with the Step 0 critic fix), **C'**
    GAE lambda 0.95 + bootstrap with the fixed critic (testbed arm C at the new pin), **E** frozen (lr=0). Seeds
    0, 1. 24 runs, `scripts/modal_testbed.py --plan ladder`.
  * **Metric:** deposit rate = mean deposits per env per update over updates 71-80. Ratio = a run's rate / E's rate
    at the same size (mean over both E seeds). Floor if E's pooled window has zero deposits: 0.5 deposits over the
    pooled window (2 seeds x 10 updates x 32 envs). **An arm learns at a size if both seeds reach >= 2x E.**
    Reference (random walk, 1/G^2 per step): expected E rate ~2.3 / 0.50 / 0.12 / 0.03 deposits per env-update at
    15 / 32 / 64 / 128.
  * **Prediction (Cam):** A breaks once typical start distance exceeds the ~sqrt(512) ~ 22-cell random-walk reach
    -> fails at 64 and 128; C' holds further out. Typical start distance (mean toroidal Chebyshev to the hearth,
    uniform respawn outside radius 1): 5.1 / 10.8 / 21.4 / 42.7 at 15 / 32 / 64 / 128 -- so 64 sits right at the
    predicted boundary.
  * EV is reported per run, descriptive only (not a gate). Spend baseline before Step 0: metered $10.99.

- **Step 0 -- result: FAIL as registered (pin `f7b0392`; raw `docs/data/testbed_step0_2026-11-05.jsonl`).**
  Spend $1.21 (metered $10.99 -> $12.20; 2 runs + the 128x128 probe). All on "NVIDIA A10".
  * A0: EV(36-40) +0.004, decline 1.859, deposits/env (78-80) 10.64. A1: EV(36-40) +0.001, decline **0.679**
    (< 0.966), deposits 3.61. Both fail the EV bar; A1 also fails the learning bar. **The fix does not land; the
    ladder (conditional on Step 0) is not launched.** Nothing is in production: `modal_app.py` is still pinned to
    `bcaf1ce`, but master now carries the unvalidated value-loss change -- Cam to rule (keep pending vs revert).
  * Same seeds as Step 2's A0/A1 (same init seed; GPU runs are not bitwise deterministic, so the pairing is
    weak): decline 1.966 -> 1.859 and 0.966 -> 0.679; deposits 13.59 -> 10.64 and 5.60 -> 3.61 -- both seeds
    somewhat worse with the fix. Reported, not explained.
  * **The EV bar was mis-specified for an MC arm (my registration error).** Against truncated-MC targets the
    return at step t sums the rewards left in the rollout, so it scales with steps remaining, which the critic
    cannot observe. `scripts/ev_ceiling_truncated_mc.py` (Bernoulli deposits at the observed rates, gamma .999,
    T 512): a critic that knows only t reaches EV 0.12 / 0.33 / 0.60 / 0.90 at 1 / 3.6 / 10.6 / 60 deposits per
    rollout, while a t-blind critic that knows the next 20 steps' rewards *exactly* is capped at 0.09 / 0.07 /
    0.05 / 0.02. So EV >= 0.2 is unreachable for arm A by construction, whatever the critic; EV ~0 in every MC arm
    (Step 2 and here) says nothing about the clip. The fix can only be tested on bootstrapped targets (arm C'),
    where this time dependence is mostly absent -- which also means C's EV of -1.4 to -1.9 in Step 2 *was* a real
    critic failure.
  * **Cost data for the ladder:** the 128x128 probe ran 18.5 s/update warm (34.7 s first) -- the same as 15x15
    (the testbed env cost does not grow with grid size), so ~$0.41 per 80-update run at every size.

- **Cam's ruling after Step 0 (2026-11-05).** The EV bar on arm A was his design error too; the ceiling script
  stands. Named precisely: **production treats rollout truncation as termination, with no bootstrap at the cut.**
  (1) Re-test the critic fix on C'. (2) **Master reverted** (`3cbf1b7`, jax_sim/ byte-identical to `71eb97c`); the
  fix lives on branch **`critic-fix`** (`71a8d37`) as an opt-in path (`value_clip=False` + `RunningReturnStd`);
  its default path is the production formula exactly (tested: `test_default_path_is_the_unchanged_production_
  formula`; suite 154 passed / 56 skipped). The worse same-seed arm-A runs under the fix are disclosed as
  unexplained. (3) The ladder waits for C'; A stays production (old critic); E trimmed to 1 seed per size.
  Stage sub-cap raised to **$15** (metered baseline $10.99 -> guard at $25.99), with M's knowledge.

- **REGISTRATION -- Step 0 re-test on C' (before launch).** Pin `71a8d37` (critic-fix branch), plan `cretest`.
  15x15, N=80, 32 envs, deposit only; arm C (GAE lambda 0.95 + bootstrap) with `--critic-fix`, at **vf_coef 0.1**
  and **vf_coef 0.5**, seeds 0 and 1 (4 runs, ~$1.60).
  * **Bar, per vf, every seed:** EV mean over updates 36-40 >= 0.2; **and** decline (updates 1-3 vs 78-80) >= 0.966
    (lowest Step 2 arm-A seed, production critic) **and** > every Step 2 E seed (max -0.006).
  * **Decision:** both vf pass -> take 0.1 (smaller change); one passes -> that one; **neither -> stop and report**
    (the critic problem is then something else -- trunk sharing, lr -- Cam rules).
  * Analysis: `scripts/analyze_ladder.py cretest`, committed before results.

- **REGISTRATION -- Step 1 ladder, as trimmed (supersedes the arm/seed list above; metric and bars unchanged).**
  Runs only if the C' re-test passes, at the same pin. Sizes 15/32/64/128; **A** = production critic, seeds 0, 1;
  **C'** = critic fix at the vf chosen by the re-test, seeds 0, 1; **E** = frozen, **seed 0 only**. 20 runs,
  ~$8.20. E's rate at a size is its one seed; floor 0.5 deposits over its window (1 x 10 x 32). Learns at a size if
  both seeds >= 2x E. Prediction (Cam) stands: A breaks beyond ~22 cells (64 and 128); C' holds further out.

- **C' re-test -- result: FAIL for both vf (pin `71a8d37`; raw `docs/data/testbed_cretest_2026-11-05.jsonl`).**
  All 4 runs on "NVIDIA A10". Spend $2.33 (metered $12.20 -> $14.53; ~$0.58/run incl. a fresh image build);
  stage total $3.54 of $15. **Stopped per the ruling; the ladder is not launched.**
  * EV(36-40): vf 0.1 -1.933 / -1.229; vf 0.5 -0.750 / -0.721 (bar 0.2). Learning bars pass everywhere: declines
    1.119 / 1.134 / 1.332 / 1.277; deposits/env (78-80) 47.5 / 52.3 / 59.1 / 56.3 (A in Step 2: 5.6-13.6).
  * **Shape (descriptive, not registered):** EV rises to 0.13-0.39 by updates 15-20, while deposits ramp from ~1
    to ~50 per rollout, then collapses once deposits plateau: updates 30/40/60/80 = -0.04/-2.38/-3.28/-8.40 (vf 0.1,
    seed 0); vf 0.5 degrades slower (-2.22 / -2.71 at 80). Step 2's C (old clip) also ended at -1.4 to -1.9.
  * **Candidates, for Cam's ruling (none tested):** (a) bootstrap feedback -- C's targets are built from V itself,
    and with the clip off V can chase its own targets; (b) shared trunk -- the policy sharpens (entropy ~1.2-1.7)
    and reshapes the features V reads, consistent with vf 0.5 holding up longer than 0.1; (c) the running std is
    pooled over all history (plain Welford, no decay) while the return scale grows ~50x, so it lags the current
    scale; (d) instrument: EV is measured against the arm's own bootstrapped targets, which move with V -- an EV
    against independent targets (e.g. the MC returns of the same rollout) would separate "V is wrong" from
    "the target moved".

- **Cam's ruling after the C' re-test (2026-11-05).** Headline is behaviour: C' made 47-59 deposits/env against A's
  6-14, every seed above the A floor -- **logged as exploratory** (the deposit comparison was not registered),
  pointing at the estimator as the brake. His read of the EV collapse: mostly the metric, partly real -- at plateau
  the agent is ~10 steps from a deposit everywhere against a ~1000-step horizon (gamma 0.999), so the
  state-dependent part of V^pi nearly vanishes, Var(target) collapses and EV blows up on small V jitter; (c) is a
  real defect either way (rescaling the normaliser without rescaling the output layer shifts every prediction when
  the stats move -- what PopArt solves). On (d): MC returns from the same truncated rollout hit the steps-remaining
  ceiling, so they are not independent; the independent check, if needed later, is long-rollout V^pi from a saved
  checkpoint. **Nothing lands in production** until the critic is understood. **gamma 0.999 parked** as the next
  lever (not mixed in now).
  * **Free check:** the 4 re-test runs logged only EV, not Var(target) / Var(target - V), so it cannot be done from
    them. Both are now logged per update (critic-fix `d0d74ef`), with mean V and mean target.

- **REGISTRATION AMENDMENT -- ladder (prospective, before any ladder data; follows the 15x15 C' curves, disclosed).**
  * **Critic quality is a diagnostic, not a gate, for behavioural claims.** The ladder's verdicts rest on deposits
    >= 2x E, which a biased critic cannot fake.
  * **C' runs at vf_coef 0.5,** chosen on EV stability and deposits; **neither vf variant passed its registered
    critic bar** (disclosed). A C' failure at a size reads as **ambiguous** between critic and size; a C' success
    does not.
  * A stays on the production critic. Pin `d0d74ef`; `--plan ladder --vf 0.5`; 20 runs; stage cap $15 (guard at
    metered $25.99; now $14.53).
  * **Free check, reading fixed now** (`scripts/analyze_ladder.py`, `critic_check`): per C' run, Var(target) and
    Var(target - V), ramp window updates 11-20 vs plateau 71-80. **Artifact** = Var(target) plateau/ramp < 0.5 and
    Var(resid) plateau/ramp <= 2. **Diverging** = Var(resid) plateau/ramp > 2 (then PopArt comes first). Otherwise
    neither. Cam's prediction: artifact.

- **Ladder -- results (app `ap-gtURfJtI9gaApfKnS6sttf`, pin `d0d74ef`, 20 runs x 80 updates; raw
  `docs/data/testbed_ladder_2026-11-05.jsonl`, analysis `..._analysis.txt`).** Spend $8.27 (metered $14.53 ->
  $22.80); stage total **$11.81 of $15**. GPUs: 15 all A10; 32 all A10G; 64 and 128 mixed (per run in the data).
  * **Deposit rate over updates 71-80 as a multiple of E (bar: both seeds >= 2x):**

    | size (typical start) | E rate | A (production critic) | A learns | C' (bootstrap + fix, vf 0.5) | C' learns |
    |---|---|---|---|---|---|
    | 15 (5.1) | 0.847 | 15.7x / 6.7x | **yes** | 69.8x / 67.7x | **yes** |
    | 32 (10.8) | 0.147 | 1.62x / 1.17x | **no** | 147.7x / 150.3x | **yes** |
    | 64 (21.4) | 0.025 | 1.62x / 1.38x | no | 0.87x / 3.62x | no (ambiguous: critic or size) |
    | 128 (42.7) | 0.0094 | 0.67x / 2.00x | no | 0.33x / 0.00x | no (ambiguous) |

  * **Cam's prediction (A breaks beyond ~22 cells, fails at 64 and 128): wrong in the direction that matters --
    A already fails at 32**, where typical start distance is ~11 cells, half the random-walk reach. **C' holds
    further out: it learns at 32** (deposits ~0.2 -> ~21 per env-update, both seeds), breaks at 64.
  * At 64, C'1's 3.62x rests on ~29 deposits in its window vs E's ~8 (E is one seed, and its rate at 64/128 is a
    handful of deposits) -- with C'0 at 0.87x, the both-seeds rule fails it. Cam's planned 3-seed confirmation of
    the break point applies here.
  * **Largest size where navigation learns: 15 with the production learner; 32 with C'** (but C's critic -- below).
  * **Free check (registered reading): DIVERGING where C' learned, so Cam's "artifact" prediction fails.** At 15
    and 32 Var(target) did **not** collapse -- it rose (x1.8 at 15, x25-34 at 32) -- and Var(target - V) rose more
    (x7-8 at 15, x44-97 at 32). At 64/128, where nothing was learned, Var(resid) = Var(target) (V explains nothing;
    both shrink with no deposits), so those "artifact"/"neither" labels are degenerate, not evidence.
    Context for the reading: at 15 the plateau target is ~100 (mean V 96 vs target 100) with Var(target) ~2.5, so
    the state-dependent part *is* small relative to the level (Cam's mechanism, in spirit), but V's per-state error
    grew to ~3x the target spread instead of staying flat. Untested candidate, matching his (c): `RunningReturnStd`
    pools all history, and the target mean climbs 0 -> ~100 during learning, so the pooled std is dominated by that
    climb and an error of a few units reads as a small fraction of a std -- a weak value gradient exactly when V needs
    to resolve fine structure. Per the ruling, **PopArt comes first**; nothing lands in production.

- **Cam's ruling after the ladder (2026-11-05).** Logged: **random-walk reach (sqrt(512) ~ 22) was the wrong
  threshold for MC** -- A breaks at 32 (~11-cell starts) because credit SNR collapses well before reach runs out.
  Suggestive only, not a finding: C' breaks at ~21 cells, about where he had predicted A would. PopArt first, as
  ruled. 3-seed confirmation at 64 skipped (superseded by the PopArt arm). Production untouched. Stage sub-cap $5.

- **REGISTRATION -- Stage 3 (before launch).** Pin `b8d6627` (critic-fix branch), plan `stage3`, 6 runs, one
  launch; analysis `scripts/analyze_ladder.py stage3` committed before results. Spend baseline: metered $22.20
  (the billing summary moved down from $22.80 between reads -- reported as read); guard at $27.20.
  * **Checkpoints were not saved** by the ladder (the testbed never wrote params), so per the ruling C'@32 is re-run
    with saving: same config as the ladder's C' (critic fix, vf 0.5, 80 updates), seeds 0, 1; final params written
    to the volume (`testbed/params/`).
  * **Observation check (done):** `tests/test_testbed_obs_matches_production.py` builds the production observation
    with `build_observations_jax` and asserts the testbed's 8-dim `hearth_rel` block is identical at 15/32/64/128
    (mutant without the toroidal wrap is caught). Difference from production, by design: the testbed's one hearth
    fills all four slots; production has four distinct hearths.
  * **(1) Transfer test, eval only:** each run's FROZEN final C'@32 policy, fresh world and carries, 10 rollouts
    (512 steps x 32 envs) at 64 and at 128. Rate = mean deposits/env per rollout over the 10. Floor = the ladder's
    E rate at that size (64: 0.0250, 128: 0.0094). **Transfers at a size iff both seeds >= 2x E.** A seed whose
    re-run did not itself learn at 32 (>= 2x the ladder E rate 0.1469 over updates 71-80) voids its transfer
    reading. Prediction (Cam): transfers at 64, probably at 128.
  * **(2) PopArt on C'** (`PopArt`, EMA beta 0.1 per update, initialised from the first batch, output layer rescaled
    to preserve predictions; tested in `tests/test_popart.py`, mutation-checked), at 32 and 64, seeds 0, 1, vf 0.5,
    N=80. **Critic fixed iff Var(target - V) grows <= 2x from ramp (11-20) to plateau (71-80) at 32, both seeds.**
    **Extends reach iff both 64 seeds reach >= 2x the ladder E rate at 64.** Prediction (Cam): critic fixed; 64
    uncertain.
  * **How it reads (Cam):** transfer passes -> the path to the full world is a size curriculum (32 -> 64 -> 128),
    not learner surgery. Either way the communication experiment moves into the testbed at 32x32 (draft only).

- **Stage 3 -- results (pin `b8d6627`; raw `docs/data/testbed_stage3_2026-11-05.jsonl`, analysis `..._analysis.txt`;
  final params on the volume under `testbed/params/`).** All 6 runs on "NVIDIA A10". Spend **$3.38** (metered
  $22.20 -> $25.58) of the $5 sub-cap.
  * **Re-run sanity:** C'@32 learned again in both seeds (22.0 / 23.1 deposits per env-update = 150x / 157x the
    ladder E) -> both transfer readings valid.
  * **(1) Transfer: PASSES at 64 and at 128.** Frozen C'@32 policies: 64 -> 1.67 / 1.16 deposits per env-rollout =
    **66.8x / 46.5x** the ladder E; 128 -> 0.34 / 0.19 = **36.6x / 20.3x**. Cam's prediction (64 yes, 128 probably)
    held at both. The compass-following policy learned at 32 generalises to maps the learner cannot learn on
    directly (C' fails at 64/128 from scratch). Per Cam's reading: **the path to the full world is a size curriculum
    (32 -> 64 -> 128), not learner surgery.** (Absolute rates fall with size, as they must: longer walks between
    deposits.)
  * **(2a) PopArt critic: FAIL as registered** -- Var(target - V) grew x4.44 and x20.52 from ramp to plateau at 32
    (bar <= 2x). **But the registered rule was mis-specified for this outcome (disclosed, verdict unchanged):** it
    assumed the artifact branch, where Var(target) falls; here Var(target) itself grew x4.27 and x34.52, so the
    residual grew *with* the target. Relative residual Var(resid)/Var(target): PopArt 0.88 -> 0.51 -> 0.58 and
    0.98 -> 0.53 -> 0.49 (updates 15 / 40 / 80), against the critic-fix re-run's 0.98 -> 0.37 -> **2.18 / 2.28** in
    the same stage. EV at plateau: PopArt **+0.43 / +0.42** (stable 0.26-0.51 from update 20 on) vs the fix's
    **-1.18 / -1.28**. Read, not registered: PopArt stops the divergence; the fix variant diverges.
  * **(2b) PopArt reach: EXTENDS to 64 as registered** (3.50x / 476.9x the ladder E). Disclosure: seed 0 barely
    clears (0.0875 per env-update, ~28 deposits in its window, EV ~0 -- it did not visibly learn); seed 1 learned
    (deposits 0 -> 6.1 -> 12.5 by updates 40 / 60 / 80, EV +0.73). One clear learner, one marginal.
  * Exploratory: PopArt at 32 delivered more than the fix variant (27.1 / 26.7 vs 22.0 / 23.1 per env-update).

- **Cam's ruling after stage 3 (2026-11-05).** Transfer at both sizes is "the result of the project so far":
  navigation is a general skill; the route to the full world is a size curriculum. **Critic:** the ramp-to-plateau
  residual rule is **retired on the record** (his mis-specification: it assumed target variance would shrink).
  PopArt is **accepted for testbed use** on the bar registered before that rule, EV >= 0.2 at updates 36-40:
  **0.549 / 0.472** at 32x32 (pass); plateau EV +0.42 / +0.43. **Disclosure:** the critic-fix variant ALSO passes
  that earlier bar at 32 in the same stage (0.558 / 0.591 at 36-40) before collapsing to -1.18 / -1.28 by update 80,
  so the 36-40 window alone does not separate the two critics; PopArt's stability through the plateau does. Both
  bars and both outcomes stated. Production landing waits for the curriculum work. **Order:** communication first
  (the thesis test, at 32x32 where navigation works), curriculum after. Stage sub-cap **$10** with M's knowledge.

- **REGISTRATION -- testbed communication experiment (before launch).** Code on branch `comm-testbed` (`b88fe7f`):
  `scripts/comm_testbed.py`; token policy in `rl_jax` (`token_logits`, token log-prob in the PPO ratio, token entropy
  bonus); analysis `scripts/analyze_comm.py` committed before results. Launcher plan `comm`.
  * **Launch gates (met):** `tests/test_token_policy_gradient.py` passes -- the shared, listener-dependent reward
    reaches `head_signal_slot*` through the real `ppo_loss` and raises the taken token's log-prob; mutant 1 (no token
    log-prob = today's design) and mutant 2 (shared reward zeroed) give exactly zero gradient; with the token
    log-prob removed from the real `ppo_loss` the main test fails. Suite 162 passed / 56 skipped on the branch.
  * **World:** 32x32, the four production hearths (8,8) (8,24) (24,8) (24,24), one active; Craft within radius 1
    of it = deposit (2.7 to the depositor, depositor respawns, active re-rolls uniformly among the other three; also
    every 256 steps without a deposit). Two agents per world, one shared network: sender (one-hot of the active
    hearth in its 4 need dims, `can_see_recipe` 1) and listener (those dims 0). All see the four `hearth_rel`
    vectors. Listener deposit also pays the sender 2.7 (shared reward). 32 worlds = 64 agents. **No local patch, so
    agents cannot see each other: spatial following is impossible by construction** (disclosed; the only route for
    information is the wire, or the listener's own memory of where it last deposited).
  * **Learner:** C' (GAE 0.95 + bootstrap), PopArt (beta 0.1, stats fitted from the first rollout), vf 0.5,
    production lr/clip/entropy coefficients, `freeze_comms=False`; token tau **0.08** (registered calibration rule:
    mean per-slot token entropy ~ half of ln 64 at the warm-start params -> 2.12 / 1.93 nats at tau 0.08), token
    entropy coefficient 0.01. **Warm start** from the stage-3 PopArt@32 policy of the same seed (all params;
    comms subtree there was never trained -- frozen at init). **Disclosure: the warm start does not transfer to the
    four-hearth observation** -- in a local 8-world smoke the warm-started agents made **0** craft attempts in 512
    steps (that policy was trained with one hearth in all four `hearth_rel` slots). It is a weak initialisation, not
    a ready compass; the ORACLE arm is what guards against an uninterpretable null.
  * **Arms and seeds:** COMM (wire live) seeds 0, 1; NOSIG (wire zeroed both ways) seeds 0, 1; ORACLE (wire zeroed,
    listener also gets the one-hot) **seed 0 only** -- cut from 2 per Cam's rule (oracle seeds first, never the
    primary), because the GPU timing probe measured **~44 s/update** (66 s first), so 6 runs x 150 updates would
    exceed $10. **N = 120 updates** per run. Estimated ~$8-8.5 incl. MI and swap eval. Spend baseline: metered
    $25.36; guard at $35.36.
  * **Apparatus (enforced in code, halts the run):** every 64 steps -- sender one-hot == active index; listener need
    dims exactly 0 (ORACLE: one-hot); broadcast == codebook[token] per slot; NOSIG/ORACLE wire input exactly 0; in the
    swap eval, the listener receives exactly the sender's T' broadcast.
  * **PRIMARY -- token swap (frozen final COMM params, per COMM seed):** 10 paired eval rollouts (same initial world
    and keys); in the swap arm the listener receives the token its sender would emit with the active index replaced
    by T' = (T + 1) mod 4 (sampled with the same key; the sender still acts on the true T). Delta_k = mean m.u toward
    hearth T' over listener moves (swap) - (control). **A seed passes iff mean Delta >= 0.05 and > 2 x SE across the
    10 pairs; the primary passes iff both COMM seeds pass.** Mirror (reported): m.u toward the true T falls under swap.
  * **APPARATUS ARM -- ORACLE:** listener correct-hearth fraction (deposits at the active hearth / Craft attempts
    within radius 1 of any hearth) over updates 111-120 **>= 0.50 with >= 50 attempts**; chance is 0.25. If it fails,
    a COMM null is uninterpretable.
  * **SECONDARY:** listener correct fraction and deposits per world, COMM vs NOSIG, last 10 updates (COMM > NOSIG
    outside seed spread); MI(token; active) per slot over the last 10 updates' sender steps, Miller-Madow corrected,
    vs a block-permutation null over rotation epochs (1,000 shuffles), pass = above the null's p99 in >= 1 slot --
    secondary only (high MI does not show the listener uses the token). NOSIG correct > 0.25 is logged as memory /
    search order (a listener that remembers its last deposit hearth can reach 1/3 with no information), not the
    channel.
  * **Attempt 1 cancelled -- infrastructure, not the experiment (app `ap-yIyojumc8GkNZuOBkQRNYJ`).** All 5 runs
    received a client-side cancellation at 19:48:39Z, at update 34 of 120 (~21 s/update, faster than the probe). No
    error, apparatus halt or traceback in any container; the spend guard had not fired (metered $27.05 vs $35.36);
    the Mac's sleep was blocked (caffeinate). Cause: with `modal run --detach`, only the last-triggered call survives
    a local disconnect, and the launcher's `starmap` ran from the local process. **The partial results were not
    analysed** (line counts only); they stay on the volume as `testbed/comm/comm_*_run_b88fe7f.jsonl`. Spend ~$1.7.
  * **Attempt 2 = the same registered run, unchanged design**, launched through `orchestrate_comm` -- a CPU
    function inside Modal that runs the starmap, so a local disconnect cannot cancel it. Output files carry an
    `_a2` suffix; combined results at `testbed/comm/comm_a2_results.jsonl`.

- **Testbed communication experiment -- results (attempt 2, app `ap-lFdp8aDMbEuGhU2bK7mD7s`, pin `b88fe7f`; raw
  `docs/data/testbed_comm_a2_2026-11-05.jsonl`, analysis `..._analysis.txt`).** All 5 runs on "NVIDIA A10G"; no
  apparatus halt. Stage spend ~**$7.8 of $10** (metered $25.36 -> $33.11-33.30; the summary moves between reads),
  incl. attempt 1's ~$1.7. About $6 remains under the overall cap.
  * **APPARATUS (ORACLE): PASS.** Listener correct-hearth fraction **0.771** (4,350 attempts) over updates 111-120,
    against chance 0.25; listener deposits 10.5 per world-update. A listener that is told the active hearth learns to
    pick it, so the comm null below is interpretable by the registered rule.
  * **PRIMARY (token swap): FAIL.** Delta = **-0.0026** (SE 0.0026) and **+0.0001** (SE 0.0001); bar >= 0.05 and
    > 2 SE in both seeds. Mirror toward the true T: +0.0021 / -0.0000. The swapped token differed from the true
    one on 15.8% / 9.4% of sender steps (31% at the warm start), so the sender's token depends on T a little, and
    the listener's movement does not respond to it.
  * **SECONDARY.** Listener correct fraction COMM 0.022 / 0.035 vs NOSIG 0.056 / 0.021 -- COMM not above NOSIG;
    listener deposits per world-update COMM 0.88 / 0.93 vs NOSIG 1.93 / 0.95. **MI(token; active): above the
    block-permutation null's p99 in every slot of both COMM seeds, but tiny** -- 0.0075 / 0.0071 / 0.0008 bits (seed
    0) and 0.0026 / 0.0017 / 0.0006 (seed 1), of a 2-bit ceiling. Tokens carry a trace of T that listeners do not use.
  * **Not registered -- the comm arms never produced a competent informed sender.** Informed senders, who see T in
    every arm, delivered 0.8 / 1.7 (COMM) and 6.6 / 0.5 (NOSIG) per world-update by update 120, against **11.0** for
    the ORACLE world (where both agents are informed); NOSIG0's sender was still climbing steeply (1.6 at 90 -> 6.6 at
    120). Uninformed listeners settled into **camping** -- parking at one hearth and spamming Craft until it becomes
    active (attempts grew to 1,100-1,700 per update, vs 449 for the ORACLE listener), which is why the per-attempt
    correct fraction sits far *below* 0.25 in COMM/NOSIG: that chance level does not apply to camping. Reading: the
    ORACLE check shows a listener *can* use T; it does not show that senders here ever became competent enough, or
    that listener deposits were frequent enough, for the shared reward to shape the token. With half of the shared
    network's experience uninformed, 120 updates from a non-transferring warm start was not enough for that. **The
    null is about this regime (weak senders, rare shared reward), not evidence that the channel cannot work.**
  * Interpretation per the registration: apparatus passes, primary fails, MI passes as secondary -> "information is
    (barely) in the tokens but listeners don't use it". Next step is Cam's call.

- **Cam's ruling (2026-11-07).** Record the null as **"this regime", not "channel impossible"**. His warm-start
  choice (the PopArt@32 policy) was wrong for the four-hearth world -- logged as his. Free analysis first; then one
  final run on the last ~$5, guard stopping at ~$1 remaining.
- **Free analysis ($0, attempt-2 logs) -- confirms the diagnosis, so the plan stands:**
  * **Senders camp too.** Craft attempts per sender deposit, updates 111-120: COMM 46.3 / 18.5, NOSIG 5.5 / 58.2,
    vs **ORACLE 1.3**. Camping bleeds through the shared network into the role that holds the answer.
  * **The shared reward fired rarely:** listener deposits per update across all 32 worlds, COMM0 0 / 7 / 28 / 31 / 19
    and COMM1 0 / 9 / 30 / 40 / 26 at updates 10 / 30 / 60 / 90 / 120 (~0.9 per world per rollout), vs ~335 for the
    ORACLE listener.
  * **Token entropy did not collapse** (3 slots summed; max 12.48): dips from ~6.4 to ~4 by updates 10-20, then
    recovers to 4.8-6.0 by 120, with the same shape in NOSIG and ORACLE, where tokens are unused. The 31% -> 9-16%
    fall in swap difference is the sender's tokens depending less on T, not tokens going constant. Per-slot entropy
    was not logged (sum only). The 0.01 token entropy bonus was already on and is kept (disclosed).

- **REGISTRATION -- final comm run (before launch).** Branch `comm-testbed` `ceadaf8`; plan `comm_final` via the
  in-Modal orchestrator; analysis `scripts/analyze_comm.py <final> <attempt-2 file>` committed before results.
  * **Unchanged from the registered comm design:** world, wire, shared reward, token policy (tau 0.08, entropy coef
    0.01), C' + PopArt, vf 0.5, apparatus halts, N = 120, primary (token swap, both COMM seeds, Delta >= 0.05 and
    > 2 SE over 10 pairs), secondaries (COMM vs NOSIG; MI vs its null).
  * **Changes (three, all Cam's):** (1) **everyone warm-started from ORACLE0's final params**
    (`comm_ORACLE0_run_b88fe7f_a2.msgpack`); local smoke: informed senders delivered 17 per world in update 1
    (ORACLE0's end rate 10.28) -- competent from the start. (2) **Camping closed** by a cost of **0.1 per Craft that
    is not a deposit** (any agent, anywhere): camping at the observed 18-58 attempts per deposit costs 1.8-5.8
    against the 2.7 deposit; ORACLE-style 1.3 attempts per deposit costs ~0.03. (3) **Auto-halt after update 2**
    (enforced in code, the run exits and the orchestrator stops the app): mean sender deposits per world over
    updates 1-2 **>= 7.2** (70% of ORACLE0's 10.28) **and** token entropy (summed) at update 2 **>= 3.0** (lowest
    seen in any run: 3.9).
  * **Camping check, registered:** NOSIG listener attempts per update over updates 111-120 **<= 870** (2x ORACLE0's
    435) -- "loophole closed". Attempts per listener deposit reported alongside.
  * **Arms:** COMM seeds 0, 1 (primary); NOSIG seed 0. ORACLE is not re-run: the apparatus result is attempt 2's
    ORACLE0 (0.771), whose final params are now everyone's starting point. Testbed agents still cannot see each other,
    so "following the sender" is impossible by construction; NOSIG measures what a listener gets with no channel.
  * **Wire check done before launch:** at ORACLE0's params, changing the received signal moves the listener's action
    logits by up to 0.23 (mean action-distribution TV 0.012; policy entropy 2.13) -- the channel input reaches the
    policy; the effect is small at the start.
  * Cost ~$3.7 (3 runs at ~$1.2). Spend baseline at launch recorded below; guard stops all testbed apps at baseline
    + $5.00 (~$1 of the overall cap left).

- **RESULTS -- final comm run (2026-11-07).** App `ap-EZ9CS4UzLQooSI96isTbsA`, all three runs completed (A10, ~74
  min each); data `docs/data/testbed_comm_final_2026-11-07.jsonl`, analysis output
  `docs/data/testbed_comm_final_2026-11-07_analysis.txt` (registered script, unmodified). Spend: metered $32.94 ->
  $37.61-37.78 (the figure moved between reads; **~$4.7-4.8, vs the $3.7 estimate** -- runs took ~74 min each); ~$2.2-2.4 of
  the $40 cap left; guard ($37.94)
  did not trip.
  * **Auto-halt: passed, run continued** (MEASURED from the train records; the halt record is written only on HALT):
    mean sender deposits/world over updates 1-2 = 14.6 (COMM0) / 14.5 (COMM1) / 15.0 (NOSIG0) vs the 7.2 bar; token
    entropy at update 2 = 5.37 / 5.36 / 5.37 vs the 3.0 floor.
  * **PRIMARY (token swap): FAIL.** Delta +0.0043 (SE 0.0026) COMM0, -0.0040 (SE 0.0026) COMM1; bar 0.05 and > 2 SE.
  * **Camping check: OPEN.** NOSIG0 listener attempts/update 941 (bar <= 870); COMM0 1,140, COMM1 1,057.
  * **Apparatus:** attempt 2's ORACLE0, 0.771 (registered; not re-run).
  * **Secondaries:** COMM listener correct 0.095 / 0.146 vs NOSIG 0.145 -- no COMM advantage. MI above the null in
    most slots but tiny: max 0.0038 bits (COMM1 slot 1).
  * **Not registered -- what the three changes did (MEASURED):**
    - *Competent senders: fixed.* Sender deposits/world 15.7 / 23.4 (COMM), 22.9 (NOSIG), updates 111-120, vs
      ORACLE0's 10.28 and attempt 2's 0.5-6.6.
    - *Shared-reward frequency: up ~5x but still a third of ORACLE.* Listener deposits 3.4-4.8 per world-update
      (~110-155 per update) vs attempt 2's ~20-40 and ORACLE0's ~335.
    - *Camping: changed form, not closed.* Attempts per listener deposit fell from attempt 2's 18-47 to **6.9-10.6**.
      Listeners now search the four hearths rather than park at one. At ~0.145 success per attempt a Craft returns ~0.39 gross against
      an expected cost of 0.085 (0.1 on the 85.5% that miss), so searching pays. **Registration error (mine):** the 0.1 cost
      was sized against the sender camping rates (18-58 attempts per deposit) and never checked against a searching
      listener. Break-even for blind search is p x 2.7 / (1 - p) ~ **0.45** at p = 0.145 (it would also tax the senders' misses).
    - *Senders' tokens stopped depending on T.* The swap changed the sender's token on only **3.2% (COMM0) / 7.5%
      (COMM1)** of sender steps at update 120. **Start point measured afterwards ($0, local CPU, `ceadaf8`, COMM seed 0, ORACLE0
      warm start + 1 update, 3 swap pairs): 16.0-16.4%.** So the tokens carried some T at the start and lost most of
      it under training with the live wire (one local seed; the swap there moved the listener by <= 0.0006). So the primary tested whether
      listeners react to a token that almost never changes; it is close to a no-op on the sender side.
    - *Token entropy collapsed only where the wire is live (n = 1 NOSIG control; COMM1's drop is in its last 20 updates).* COMM0 5.6 -> 2.0 -> 0.6 (updates 60 / 80 / 120); COMM1
      5.1 -> 2.6 (100 / 120); NOSIG0 rose 5.4 -> 6.05. The 0.01 bonus did not hold it; the floor was checked only at
      update 2. Cause CONJECTURED, not tested: with the wire live, tokens change what the partner does, so PPO has a
      gradient on them -- here it sharpened them toward a constant, not toward T.
  * **Reading, per the registration:** apparatus passes, primary fails, camping still open. In this testbed a
    language did not form even with competent senders. The sender side never put T into the tokens: the swap was
    near a no-op, MI is under 0.004 bits, and in the live-wire arms the tokens collapsed. MEASURED. The cause is
    CONJECTURED: blind search at ~7 attempts per deposit is good enough that the channel's marginal value per
    listener is small, and the sender's credit for it is diluted. Budget for this line is spent; next step is Cam's.

- **Cam's ruling (2026-11-07, after the final run).** The collapse is the finding: the classic emergent-comm
  chicken-and-egg (a listener that doesn't yet use tokens feels them as noise, so the cheapest group fix is for
  senders to go quiet). Known remedies: positive signalling / positive listening (Eccles et al. 2019). GPU spend
  stays $0: (1) free log check, (2) CPU toy with the same env and `ppo_loss` code, gate first, four arms, (3) a
  real-network confirmation is only drafted if a toy arm passes, for M to fund. M added $40 (new Modal account,
  profile `rapidcrisp`); Cam's allocation: comm confirmation sub-cap $12, size curriculum ~$10, ~$20 reserve for a
  3-seed replication. Toy on Modal allowed under $2 total if the laptop is too slow (it isn't: ~0.2 s/update).
- **Step 1 -- free check (MEASURED; does not contradict the hypothesis, so no early report).**
  * *Receiving range is undefined in the testbed:* the wire always reaches the partner (no distance), so the
    "entropy falls faster in range" half cannot be asked of these runs.
  * *Correction to the reading of the logs:* the logged `token_entropy` is the mean over BOTH roles (both agents
    broadcast and both hear). Per-role entropy and listener sensitivity were measured afterwards on the saved params
    (`scripts/probe_sensitivity.py` on `comm-toy`, 96-step COMM rollouts, 32 worlds, same obs builder): listener action TV
    when the heard broadcast is replaced by a random token triple -- **ORACLE0 (start) 0.0156 -> COMM0 0.0046,
    COMM1 0.0044 (NOSIG0 0.0060)**; replaced by the sender's T' broadcast -- 0.0022 -> 0.0005 / 0.0001 (0.0006).
    Token entropy sender / listener: start 5.32 / 5.41; COMM0 0.39 / 1.13; COMM1 2.51 / 2.83; NOSIG0 6.06 / 6.11.
    Sender token changes under T -> T': 18.1% -> 3.4% / 8.4% (NOSIG0 12.6%).
  * Reading: listeners never came to use the tokens (sensitivity did not grow; it fell ~3x, and ~2.6x in NOSIG
    too, so part of the fall is generic drift, n = 1 per arm). Both roles' tokens collapsed in COMM, not only the
    senders' -- consistent with a shared comms pathway. The prediction "sensitivity stays flat" is not met
    literally (it fell), but the contrary outcome (sensitivity growing, i.e. listeners starting to use tokens) did
    not occur. Note the magnitude: at the start, a random token moves the listener's action distribution by TV
    ~0.016 -- the "noise" the hypothesis needs is small.

- **REGISTRATION -- CPU comm toy (before any registered arm is run).** Code `scripts/comm_toy.py`, analysis
  `scripts/analyze_toy.py`, branch `comm-toy` (from `comm-testbed` `ceadaf8`) at **`74e4d33`**.
  * **Toy = the testbed with the size cut, the same mechanisms.** Identical: world rules (four production hearths,
    sender informed / listener not, one active hearth, Craft within radius 1 deposits 2.7, respawn away from
    hearths, re-roll on ANY deposit or after REROLL steps, shared 2.7 to the sender on a listener deposit), the
    symmetric one-step wire, the token policy (`token_logits`, tau 0.08, log-prob in the ratio, token entropy coef
    0.01), VQ (`vector_quantize_signals`, beta 0.25, vq_coef 0.1), **`rl_jax.ppo_loss` itself**, C' (`gae_bootstrap`,
    gamma 0.999, lambda 0.95), PopArt (beta 0.1), vf 0.5, ent 0.02, Adam 3e-4, the per-group gradient clip at 2.0,
    minibatch 512, one epoch, a production-shaped comms pathway (separate feed-forward branch from the obs ->
    per-slot heads -> codebooks, independent of the recurrent trunk), the /2 action-logit temperature, the paired
    token-swap eval with its apparatus check. Changed: G = 12, REROLL = 96 (256 x 12/32), T = 128, 64 worlds,
    MLP(64) + GRU(64) trunk, 59-dim obs, no alarm head, jitted `lax.scan` rollout. Craft cost **0.45** (Cam).
  * **Disclosed pre-registration changes and peeks:**
    (a) *v1 toy took z_e from the recurrent trunk; its ORACLE's token entropy collapsed to 0.35 with no wire at
    all* (real ORACLE: 5.3). Fixed by giving the toy production's separate comms pathway (`network_jax`
    `gwt_comms_1 -> head_signal_slot*`); the v2 ORACLE holds ~9.5. (b) *Wire-input weight rescale 0.06* (`--wire-init-scale`):
    at ORACLE0-toy params the listener's random-token sensitivity was TV 0.31 vs **0.0156** on the real network (the
    toy feeds the raw wire to a dense layer whose wire rows never trained). The wire was zero all through ORACLE
    training, so those rows of `enc_0` and `gwt_comms_1` are still at init (verified bit-identical); after the warm
    start they are multiplied by 0.06, giving TV 0.0156. The input stays at full scale -- a first try used an input
    gain instead, rejected before any run because under Adam it would also slow the listener's learning ~16x
    (a bias toward the null being tested). Calibrated on the pre-treatment state only.
    (c) *An unregistered 300-update baseline COMM seed 0* ran by mistake (a flag was added before its code); only its
    last two swap pairs were seen (Delta ~ +0.003 / -0.005, at gain 1). (d) A 12-update plumbing test of NOSIG, BASE and
    BOTH (seed 0, unscaled wire, coefficients 1.0 / 0.19 from an earlier calibration) to check the analysis script;
    its full output was seen: precondition 12.44 vs NOSIG 1.61, NOSIG break-even cost 0.40, BOTH MI ~0.5 bits per
    slot, swap-diff 0.69 and 6,420 listener Crafts per update (PL drove Craft spam), primary Delta +0.002 (BASE) /
    +0.005 (BOTH) on 2 pairs. Nothing was changed because of it; the coefficients follow the rule.
  * **Warm start (as the final run):** ORACLE-toy seed 0, 1,500 updates from scratch (`toy_out/ORACLE0.msgpack`, committed, sha256
    `f5d01c19...4c32bdd84`;
    end: listener 12.4 deposits/world-update, 98% correct). Every arm below starts from it.
  * **Runs:** 1,000 updates each, seeds 0/1/2, all from ORACLE0-toy, `--wire-init-scale 0.06`, cost 0.45: NOSIG;
    BASE (COMM, no aux); PS (`--ps 1.99`); PL (`--pl 0.114`); BOTH (both). Coefficients by the registered rule c = 0.25 x
    ||grad PPO|| / ||grad aux|| (full-parameter norms, pre-clip, 4 minibatches of one COMM rollout at ORACLE0-toy,
    rescaled), computed once, not tuned. PS = sum over slots of the batch MI(token; active hearth) on sender rows;
    PL = mean L1 between the listener's action distribution with the wire and (stop-grad) with the wire zeroed.
    Self-test (`--selftest`): each term's gradient reaches only its own role's rows, one ascent step raises it, and
    mutants without the role mask are caught.
  * **(1) Precondition, channel value:** ORACLE0-toy listener deposits/world (its last 50 updates) >= 2 x the
    NOSIG mean (last 50). Fail -> stop, toy unrepresentative. Reported alongside, never retuned: NOSIG listener
    p(deposit | Craft) and the break-even cost p x 2.7 / (1 - p) vs 0.45.
  * **(2) Gate, live-wire collapse:** sender token entropy, mean of the last 50 updates / mean of updates 1-5:
    BASE seed-mean <= 0.6, every NOSIG seed >= 0.9, and max BASE < min NOSIG (real: COMM 0.11 / 0.49, NOSIG 1.12).
    Fail -> stop, toy unrepresentative; PS/PL/BOTH are not run.
  * **(3) Primary, per arm:** token swap, 10 pairs, Delta = mu(T')_swap - mu(T')_control; a seed passes with
    Delta >= 0.05 and > 2 SE; **an arm passes iff all 3 seeds pass.** Prediction (Cam): BASE fails, BOTH passes.
  * **Run order:** NOSIG and BASE (3 seeds each) first, then `analyze_toy.py` on those six; PS / PL / BOTH run only
    if the precondition and the gate both pass.
  * **Secondaries:** listener deposits vs NOSIG; MI(token; T) per slot vs a plain permutation null (the real
    testbed permuted in epoch blocks; a plain null overstates significance when tokens are autocorrelated); per-role token
    entropy, swap-diff and listener sensitivity over training (the step-1 questions, now per update).
  * **Next step:** an arm passes -> draft one real-network confirmation run with a cost estimate for M (nothing
    launches). None passes -> report.

- **RESULTS -- CPU comm toy (2026-11-07).** `comm-toy` `74e4d33`, 15 runs of 1,000 updates (laptop CPU, ~30 min
  total, $0). Analysis output `docs/data/toy_comm_2026-11-07_analysis.txt` (registered script, unmodified).
  * **(1) Precondition: PASS.** ORACLE-toy listener 12.44 deposits/world-update vs NOSIG 2.07 (6x).
    Craft-cost check: NOSIG listener p(deposit | Craft) 0.19-0.22 -> break-even 0.61-0.75, so **blind search is
    still profitable at 0.45** in the toy (reported, not retuned).
  * **(2) Gate: PASS -- the toy reproduces the live-wire collapse.** Sender token entropy last-50 / first-5: BASE
    0.979 / 0.013 / 0.000 (mean 0.33), NOSIG 1.011 / 1.010 / 1.024. Two of three BASE seeds collapsed to ~0;
    NOSIG never did (real: COMM 0.11 / 0.49, NOSIG 1.12). The third clause held narrowly (0.979 < 1.010).
  * **(3) Primary: no arm passes; the prediction "BOTH passes" fails.** Delta per seed:
    BASE +0.002 / +0.017 / +0.000 (all fail); **PS -0.029 / +0.410 / +0.342 (2 of 3 pass, SE <= 0.006)**;
    PL -0.000 / -0.000 / +0.000 (all fail); BOTH +0.077 / -0.098 / +0.168 (2 of 3 pass).
  * **Secondaries (MEASURED):**
    - *PS made the tokens a code for T, and listeners came to use it.* MI(token; T) 1.96-1.99 bits per slot of a
      2-bit ceiling, in every PS seed (BASE <= 0.024). The swap changed the sender's token on 100% of steps.
      **PS listeners delivered 4.8 / 5.2 / 7.0 per world-update vs NOSIG 1.5-2.9 (BASE 0.3-2.1).**
    - *Not registered -- listener deposits under the swap* (same pairs; `scripts/swap_detail.py` on the run data
      committed at `comm-toy` `451e6f1`, `toy_out/*.jsonl.gz`): PS 4.53 -> 1.30, 4.97 -> 1.63,
      6.77 -> 2.33; BOTH 2.21 -> 0.83, 0.06 -> 0.04, 2.06 -> 0.74; **BASE0 1.94 -> 1.95**. A wrong token costs PS
      listeners 65-71% of their deposits in all three seeds, including PS0, whose registered movement metric was
      negative (Delta -0.029; it also moves *away* from the true hearth under the swap, mu(T) -0.09 -> -0.15). So PS0's
      listeners do depend on the token; the registered movement-toward-T' metric doesn't capture how. That reading
      is CONJECTURED.
    - *PS listener competence came late.* Deposits rose mainly after update ~400-700 (PS0: 0.06 at 700 -> 5.0 at
      1,000) and were still climbing at 1,000.
    - *PL alone broke listeners.* Deposits 0.01-0.07, Crafts ~20-44 per update; MI <= 0.008. Rewarding "act
      differently from the no-wire policy" without an informative sender pushed listeners off the task. In BOTH it
      cost one seed (BOTH1: deposits 0.04).
    - *Step 1 inside the toy:* in BASE the listener's random-token sensitivity rose (0.014-0.023 -> 0.06-0.21),
      unlike the real end params (fell). In the collapsed seeds this probe is off-distribution (a listener that
      only ever hears one token is tested on others), so it is not a clean answer to "flat or growing".
  * **Reading per the registration:** no arm passes -> report; nothing is drafted for funding. Not registered:
    positive signalling alone produced an informative code and listeners that measurably depend on it, in 3/3
    seeds by deposits-under-swap, and 2/3 by the registered movement metric. Next step is Cam's.

- **Cam's ruling (2026-11-07, on the toy).** Registered primary failed (2/3); PL dropped; step 1 inconclusive rather
  than contradicting. On the record: **PS makes the channel informative by design; listener use is the emergent
  part, and that is the claim tested.** Before registering, check that swaps are in-distribution; then a free,
  registered replication on fresh seeds.
- **Swap check (exploratory, on the original PS seeds 0-2; `comm-toy` `a23eaf0`).** The three runs were regenerated
  with identical arguments plus saved params; every training record is identical to the originals. New
  *empirical* swap mode: the listener hears a full token triple drawn from the triples its sender actually emitted
  for T' in the paired control rollout. Results (u1,000; empirical / constructed):
  * The constructed swap tokens were already in-distribution: **98.5-99.5%** had been emitted by the sender for T'
    in the control rollout. (The comms pathway is feed-forward from the obs and slots are sampled independently in
    normal play too, so the constructed token is a normal T' token.) Off-distribution confusion is ruled out.
  * Deposit drop under the swap: PS0 72% / 71%, PS1 67% / 67%, PS2 66% / 66%. Delta (movement toward T'): PS0
    -0.026 / -0.029, PS1 +0.413 / +0.410, PS2 +0.348 / +0.342. **Unchanged, so the swap construction does not
    explain PS0's negative score.**
  * *Redirection (new measure, crafts at the T' hearth per world, empirical swap):* PS0 0.38 -> 14.16, PS1 0.56
    -> 14.40, PS2 0.74 -> 20.27. **PS0's listeners do go to the hearth the swapped token names (37x).** The
    movement-toward-T' score misreads how PS0's listeners travel: its control score toward the TRUE hearth is
    also negative (-0.09) while it delivers 4.5 per world. Why is CONJECTURED (not investigated).

- **REGISTRATION -- PS replication in the CPU toy (before any run).** `comm-toy` `a23eaf0`; launcher `run_rep.sh`;
  analysis `scripts/analyze_rep.py`. Everything as the toy registration (ORACLE0-toy warm start sha256
  `f5d01c19...4c32bdd84`, `--wire-init-scale 0.06`, cost 0.45) except as listed.
  * **Arms, all seeds fresh, 2,000 updates, eval (MI + 10 swap pairs, both swap modes) at 1,000 and 2,000:**
    PS x5 (seeds 10-14, c_ps 1.99); PS-anneal x3 (seeds 20-22, c_ps 1.99 decaying linearly to 0 over updates
    1,000-1,500, then 0 to 2,000); NOSIG x3 (seeds 30-32). **c_ps is 1.99, not Cam's 1.96:** 1.96 was the
    pre-rescale calibration; 1.99 is what the toy ran. Craft cost stays 0.45. Known limit: blind search still
    pays (break-even 0.61-0.75 in the toy), logged again per NOSIG seed.
  * **P1 reliance (all 5 PS seeds), empirical swap, update 2,000:** listener deposits drop >= 30% (1 - mean
    swap / mean control over the pairs). **Added before running:** the paired drop must be > 2 SE, and the seed's
    listener deposits (last 50 training updates) must be >= the NOSIG mean. Reliance on a channel that leaves
    listeners worse off than no channel is not success.
  * **P2 meaning (>= 4 of 5 PS seeds), empirical swap, update 2,000:** Delta = mu(T')_swap - mu(T')_control
    >= +0.05 and > 2 SE. **Disclosed: this threshold was set after a 2/3 outcome; the seeds are fresh.**
  * **P3 self-sustaining (>= 2 of 3 anneal seeds), update 2,000 (500 updates at c_ps = 0):** MI >= 1.0 bit
    (Miller-Madow, mean over the 3 slots, sender tokens of updates 1,991-2,000) **and** P1's reliance conditions.
  * **Secondary (registered, not decisive):** redirection. Listener Crafts at the T' hearth under the empirical
    swap >= 2x control with a paired increase > 2 SE, in >= 4 of 5 PS seeds. Added because the movement score
    misread PS0. If P2 fails and redirection passes, that is reported as such and the call is Cam's. Also
    reported: the constructed-swap results, token membership rates, everything at update 1,000, per-role entropy,
    and the NOSIG break-even.
  * **Decision:** P1 and P2 pass -> draft the real-network PS confirmation (sub-cap $12; set up the `rapidcrisp`
    volume and params first; an MI floor instead of the token-entropy halt; P3 decides whether it has an anneal
    arm). Nothing launches until it is approved. Otherwise -> report; nothing goes to Modal.

- **RESULTS -- PS replication in the CPU toy (2026-11-07).** 11 runs, laptop CPU, 39 min, $0. Data and output:
  `comm-toy` `4a01b75` (`toy_out/rep_*.jsonl.gz`); `docs/data/toy_ps_replication_2026-11-07_analysis.txt`
  (registered script, unmodified). All swap tokens in-distribution (empirical mode by construction; constructed
  97.9-100% seen for T').
  * **P1 reliance: PASS (5/5).** Deposit drop under the empirical swap 70 / 91 / 70 / 67 / 88% (paired SE <= 0.15);
    PS listeners 8.2 / 9.1 / 8.8 / 7.7 / 9.2 deposits per world-update vs NOSIG 2.10 (0.41 / 3.12 / 2.76)
    and ORACLE-toy 12.4.
  * **P2 meaning: PASS (4/5).** Delta +0.363 / +0.249 / +0.234 / +0.385 / **-0.119** (s14), SE <= 0.008.
    (Threshold set after the 2/3 outcome; fresh seeds.)
  * **P3 self-sustaining: PASS (3/3).** After 500 updates at c_ps = 0: MI 1.99 / 1.94 / 2.00 bits; drop 67 / 72 /
    74%; listeners 7.8 / 5.8 / 9.0. The anneal seeds' Delta was +0.49 / -0.01 / +0.58 (not part of P3).
  * **Secondary redirection: 5/5.** Crafts at the swapped hearth T', control -> swap, per world: 0.59 -> 22.1,
    0.33 -> 49.7, 0.85 -> 22.7, 0.44 -> 22.1, **0.41 -> 5.7 (s14)**. So s14's listeners also go where the
    swapped token points, as PS0 did, while its movement score is negative. This is the second instance of the
    movement metric misreading a seed that redirects.
  * At update 1,000 (pre-anneal / mid-run), every PS and PSA seed already showed a 59-72% drop; MI was >= 1.97
    bits. Between 1,000 and 2,000 listener deposits kept rising (PS 2.3-6.9 -> 7.5-8.7).
  * Known limit, logged: blind search still pays at 0.45 (NOSIG break-even 0.25 / 0.69 / 0.66).
  * **Reading (scope).** PS makes the code informative by design, and that part is not a finding. The emergent and
    replicated part: listeners came to depend on the code and to act on its meaning, in 5/5 fresh seeds. With the
    nudge removed, **the code persisted (3/3, MEASURED)**. That the shared reward *maintains* it through listener use
    is CONJECTURED: sender token entropy ended at 0.00-0.14 (tau 0.08), and a saturated policy gets almost no
    gradient, so it could persist from inertia alone. A wire-off control tests this (below). This is the CPU toy,
    not the real network.
  * **Exploratory control (not registered; `comm-toy` `bfedcf2`): PS-anneal with the wire OFF** (NOSIG arm, same
    schedule, seeds 40-42). MI at update 1,000 -> 2,000: 2.000 -> 1.970, 1.997 -> 1.995, 2.000 -> 2.000. The
    wire-on PSA seeds went 1.985 -> 1.991, 1.979 -> 1.941, 1.986 -> 1.999. **The code persists just as well with no
    listener**, even though those senders' token entropy stayed ~2.2 rather than saturating. So in this toy nothing
    erodes an unused code within 500 updates: **P3, as registered, measured inertia, not self-maintenance.** The
    "self-sustaining" question stays open. A test that can tell use from inertia needs a force that erodes unused
    codes, e.g. a perturbation after the anneal, or a token-entropy pressure under which the wire-off code decays.
    The question is whether the wire-on code resists it.
  * **Decision per the registration:** P1 and P2 pass -> draft the real-network PS confirmation for M; P3 passed ->
    it includes an anneal arm. Draft: `docs/drafts/2026-11-07_real_network_PS_confirmation_DRAFT.md`. Nothing
    launches until it is approved.

- **Cam's ruling (2026-11-08, on the replication).** *P3 passed as registered; its interpretation is retracted:
  the persistence is inertia, not self-maintenance* (the wire-off control). **Reliance 5/5 and meaning 4/5 on fresh
  seeds stand as the first replicated channel result** (CPU toy; scope line as written above). M's roadmap
  ("THRONG North Star Roadmap", Nov 8) now holds the plan, caps and standing rules. Where its next-30-days list and
  this ruling differ, the ruling is newer and is followed, flagged to M: the roadmap says craft cost >= break-even,
  swap primary, and an anneal arm if P3 passed.
  1. **Paid run: redirection is the meaning primary, movement secondary.** Registered before launch, with the
     power argument (movement misread 2 of 8 toy seeds that redirected; ~0.75^2 = 56% joint pass on two seeds) and
     the disclosure that it was chosen after the toy.
  2. **Craft cost stays 0.1**, so PS is the only difference from the final run's COMM and NOSIG.
  3. **Step 0, jit-port of the testbed rollout: approved.** Equivalence bar fixed before running, then one timing
     run (<= $0.50); if the speed-up is under ~5x, report before drafting arms.
  4. **Erosion test (CPU toy, free, in parallel).** An eroding force, calibrated on separate seeds until a wire-off
     code falls below 0.5 bits within 500 updates; then register wire-on vs wire-off, 3 fresh seeds each. Pass:
     wire-on keeps MI >= 1 bit and reliance in >= 2 of 3 while wire-off decays. It does not block the confirmation.
  * Order: step 0 and erosion in parallel; the confirmation on `rapidcrisp` (cap $15) once step 0 passes.

- **REGISTRATION -- step 0 equivalence bar (fixed before any comparison is run).** Branch `comm-jit` (from
  `comm-testbed` `ceadaf8`).
  * **Reference:** `scripts/comm_testbed.py`'s Python-loop rollout, unchanged except a test-only `--dump-equiv`
    hook. The hook injects the draws the Python world takes from numpy, from a file: initial positions and active
    hearths; per step, the (N, 2) respawn candidates and the re-roll increments, used in world-index order. The
    injected draws have the same distributions: uniform over cells not within radius 1 of a hearth, and uniform
    on {1, 2, 3}. It dumps one 512-step rollout: obs, actions, rewards, tokens, log-probs.
  * **Candidate:** `scripts/comm_testbed_jit.py`, the same world as a `lax.scan`, consuming the same injected
    draws and the same JAX key schedule (`key, k_obs, k_act = split(key, 3)` per step).
  * **Setup:** COMM arm (wire live), ORACLE0 params, 32 worlds, 32x32, CPU, **3 fixed seeds (0, 1, 2), 512 steps
    each.**
  * **PASS (exact):** actions, rewards and positions identical at every step for all 64 agents, all 3 seeds. Obs
    and tokens also compared.
  * **Pre-stated float fallback** (used only if exact identity fails, and only for float-level causes): (a) with
    the dynamics teacher-forced (the jit step fed the reference's state, actions and draws), positions, rewards,
    active hearths and the wire must match exactly for all 512 steps; and (b) at every step, the action logits
    on identical inputs must agree within max |d logit| <= 1e-4 (float32); and (c) the first free-running
    divergence must occur at a step whose obs are bitwise identical, with |d logit| <= 1e-4. Anything else fails.
  * **Then one timing run on `rapidcrisp` (<= $0.50):** a few COMM updates at the real settings. Speed-up vs the
    measured ~37 s/update on an A10. Under ~5x -> report before drafting arms.

- **Cam's rulings (2026-11-08, second set).**
  1. **Update-2 halt is an apparatus check only.** Halt if the PS gradient does not reach the message head, if
     messages are constant, or if the listener's wire input is zero. No MI criterion at update 2.
  2. **MI floor from a CPU smoke** of the real network (free, or Modal CPU within the $2 toy allowance), PS arm,
     2 seeds. Pick a check update K <= 25% of the run where both seeds are clearly above the shuffled-token null.
     Floor = half the lower seed's MI at K, and above the null's p95. K and the floor are registered before the
     paid launch. If MI is still near zero at the last smoke update, report it and don't guess.
  3. **Erosion calibration:** the weakest setting that gets wire-off MI under 0.5 bits within 500 updates **on
     every calibration seed**. If none does, report it; the window is not extended.
  4. **Modal for the toy approved:** the timing run plus the 6 erosion runs in parallel CPU containers, within the
     $2 toy cap. The two jobs already running finish on the laptop.
  5. The roadmap is the reference: saved as `docs/THRONG_North_Star_Roadmap.md`. The copy received still says
     "halt at update 2 on an MI floor"; that line is marked superseded by ruling 1 until the updated file arrives.

- **Erosion calibration, force 1: token-entropy bonus -- FAILED to calibrate (reported per ruling 3; the window is
  not extended).** `comm-toy` `75323c4`, wire off (NOSIG), PS 1.99 annealed over 1,000-1,500, the bonus switched on
  from 1,500, one calibration seed per strength (50-53). Wire-off MI at update 2,000 (plug-in, mean over slots):
  0.03 -> 1.84 bits, 0.1 -> 1.42, 0.3 -> 1.44, **1.0 -> 1.49** (it plateaued at ~1.5 from update ~1,600). None got
  below 0.5 bit. Sender token entropy rose to ~5 at the strong settings while MI held at ~1.5: senders spread over
  more tokens *within* each hearth's own set, so the code stays informative. A token-entropy bonus does not erode
  the mapping.
  * **Exploratory, not registered: force 2, decoupled weight decay on the message head** (`gwt_comms_1`,
    `head_signal_slot*`; the other force Cam named), the same schedule, 4 strengths (1e-4, 3e-4, 1e-3, 3e-3 per
    minibatch step) x 2 calibration seeds (60, 61), on Modal CPU within the $2 toy allowance. Reported to Cam with
    the step-0 timing. Nothing is registered with it until he rules.

- **RESULTS -- step 0 (2026-11-08).**
  * **Equivalence: PASS (exact), on the pinned commit `comm-jit` `1d3b951`**
    (`docs/data/step0_equiv_final_1d3b951.txt`): actions, rewards and positions are bitwise identical at all 512
    steps for all 64 agents on seeds 0/1/2, and so are obs, tokens and log-probs (558-585 deposits per rollout,
    so deposits, respawns and re-rolls were exercised). *Disclosed: the first attempt failed the registered bar on
    rewards only* -- 1 float32 ulp (2.4e-7) at 2-3 steps per seed, because the reference sums rewards in float64
    and casts while the port summed in float32. The candidate was fixed to reproduce the reference's float64
    rounding (a reward table built in float64 in the reference's order); the bar was not changed. Attempt files
    are on the branch (`docs/step0_equiv_attempt{1,2}.txt`).
  * **Timing: speed-up ~1.07x -- under the ~5x gate, so this is reported before any arms are drafted.** A10, COMM,
    6 updates: **34.3-34.9 s per update** (update 1: 63 s, with compile), vs ~37 s for the Python path. Split:
    **rollout 8.3 s, PPO update 25.5 s**. The jit port removed most of the rollout cost, but the rollout was never
    the bottleneck: `ppo_update` (64 minibatches of 512, each copied host->device, with per-minibatch host syncs
    for metrics) is ~74% of the update. Apparatus check at update 2 passed (496 distinct sender messages,
    listener wire nonzero 100%).
  * **Spend on `rapidcrisp`: $1.16 metered.** That is the timing run (~$0.2) plus **~$0.9 wasted** on the
    exploratory weight-decay calibration on Modal CPU: 8 containers x 8 cores cost ~$0.20/min, far above my
    estimate. I stopped it before it finished (it writes results only at the end); nothing was returned. It now
    runs on the laptop for free. Toy allowance left: ~$1.

- **Erosion calibration, force 2: weight decay on the message head -- calibrated (exploratory; awaiting Cam's
  ruling before registration).** `comm-toy` `f005323`, laptop, wire off, the same schedule (PS 1.99 annealed over
  1,000-1,500; decay from 1,500), calibration seeds 60/61. Wire-off MI at update 2,000 (plug-in, mean over
  slots), and the first update below 0.5 bit:
  1e-4: 0.71 (never) / 0.05 (1,896); **3e-4: 0.15 (1,788) / 0.01 (1,700)**; 1e-3: 0.003 (1,594) / 0.004 (1,584);
  3e-3: 0.002 (1,536) / 0.003 (1,538). **The weakest strength that gets every calibration seed below 0.5 bit within
  500 updates is 3e-4** (per minibatch step, decoupled, on `gwt_comms_1` + `head_signal_slot*`). Senders' own
  deposits are unaffected (18.6-21.2 per world), so it erodes the code, not the agents.

- **Cam's rulings (2026-11-08, third set; replaces the second set's open items).**
  1. **Laptop:** M needs it. Only code, unit tests and checks under ~10 min run there; everything else on Modal.
  2. **Equivalence accepted** (`1d3b951`; the candidate was fixed, the bar was unchanged).
  3. **Speed, option 1 first:** scan the minibatches in one jitted call, with the batch on the GPU and the same
     minibatch permutation. The bar is registered first. Check and timing on Modal GPU (<= $0.30), on A10 and L4;
     use whichever is cheaper per update. Under 1.3x, or failing the bar -> stop and run at current speed.
  4. **Smoke on Modal GPU** (cheaper per update than CPU for the real network): PS arm, 2 fresh seeds the
     confirmation won't use, <= 120 updates each, spend guard $4. It sets K, the MI floor (as ruled) and N = 2x
     the update where MI levels off. If MI hasn't risen or levelled off by 120: send the curve; Cam sets N. All
     three are registered before the paid launch.
  5. **Confirmation:** PS x2 + a fresh NOSIG at matched length N; cap $15; spend guard; apparatus halt at update
     2; MI halt at K.
  6. **Erosion: weight decay 3e-4 on the message head approved.** Registered as proposed, plus never-used seeds
     and a manipulation check: if wire-off is not below 0.5 bit at update 2,000 in >= 2 of 3 seeds, the test is
     uninformative (reported; neither pass nor fail). The 6 runs go on Modal CPU.
  7. **Modal CPU sizing:** list ~$0.047 per core-hour + ~$0.008 per GiB-hour, so 2 cores / 4 GiB is ~$0.13/h.
     cpu and memory are set explicitly; one container is probed for 2 min; fan out only if it costs < $0.01/min
     per container. **The toy/CPU allowance is now $4 total, including the ~$0.9 spent.**
  * Roadmap re-saved (`docs/THRONG_North_Star_Roadmap.md`). Its item 4 still says the smoke is an "overnight CPU
    smoke run"; ruling 4 (Modal GPU) is newer and is followed.

- **REGISTRATION -- erosion test, CPU toy (before any run).** `comm-toy` `8469c90`; analysis
  `scripts/analyze_erosion.py`; launcher `scripts/modal_comm_toy.py` (plans `erosion_probe` + `erosion_rest`;
  Modal CPU, 2 cores / 4 GiB per container).
  * **Arms (never-used seeds), 2,000 updates, everything as the replication's PS-anneal arm** (ORACLE0-toy warm
    start, `--wire-init-scale 0.06`, cost 0.45, c_ps 1.99 annealed linearly to 0 over 1,000-1,500) **plus weight
    decay 3e-4 per minibatch step on the message head (`gwt_comms_1`, `head_signal_slot*`) from update 1,500**:
    wire ON (COMM) seeds 70/71/72; wire OFF (NOSIG) seeds 80/81/82. Eval (MI + 10 swap pairs) at 1,500 and 2,000.
  * **Manipulation check:** wire-off MI (Miller-Madow, mean over slots, updates 1,991-2,000) < 0.5 bit in >= 2 of 3
    seeds. If not, the test is **uninformative** (reported; neither pass nor fail).
  * **Wire-on seed passes:** MI >= 1.0 bit at 2,000 **and** reliance at 2,000. Reliance means the empirical-swap
    deposit drop is >= 30%, the paired drop is > 2 SE, and the listener's deposits over the last 50 updates are >=
    the wire-off arm's mean (the matched no-channel level).
  * **PASS:** the manipulation check holds and >= 2 of 3 wire-on seeds pass. **FAIL:** it holds and < 2 pass.
  * **Spend:** within the $4 toy/CPU allowance (~$0.9 spent). Probe one container for >= 2 min and fan out only if
    it costs < $0.01/min (list estimate for 2 cores / 4 GiB: ~$0.002/min).

- **Speed option 1 (scanned PPO update) -- on hold for Cam's bar definition (not run on GPU).** A dev check on the
  laptop (CPU, 2 worlds, PS on) gave identical minibatch order but a **max per-leaf relative parameter
  difference of 9.7e-4** (> 1e-5). Diagnosis: the largest absolute difference anywhere is 2.9e-6 (~1% of one lr
  step), in the attention key biases. Those biases get exactly zero true gradient (a constant added to every key
  leaves the softmax unchanged), so they receive only float noise, which Adam's first step amplifies to about ±lr.
  Their values are tiny, so the per-leaf ratio inflates. Relative to the whole parameter vector the difference is
  ~3e-6. Cam's bar does not say per-leaf or global; choosing the passing definition after seeing this would be
  post hoc, so it goes to Cam. Per his rule the confirmation path runs at current speed.
- **c_ps for the real network = 2.015** (registered rule: 0.25 x |grad PPO| / |grad PS| at ORACLE0, 4 minibatches of
  one COMM rollout, seed 0; ratios 6.61 / 8.86 / 8.86 / 7.92). Laptop, 8.8 min.
- **Smoke (Cam ruling 4), launched:** `comm-jit` `0a82f1e`, Modal GPU, PS arm (c_ps 2.015), seeds 20 / 21 (the
  confirmation will not use them), 120 updates each, loop PPO path, update-2 apparatus halt, per-update MI with a
  block-permutation null (p95). K, the floor and N are derived from it by Cam's rule and registered before the
  paid launch. Spend guard: the smoke's  on top of the toy allowance.

- **Cam's ruling (2026-11-08): the scanned-PPO bar was ill-posed** (a per-leaf relative bar blows up on near-zero
  parameters; Adam's first step turns float noise into ±lr steps on zero-gradient leaves). The hold was right.
  Guard reset to the approved sum: meter $1.31 + smoke $4 + remaining toy allowance ~$3.0 + speed check $0.30 =
  **$8.60** (a runaway guard; each job keeps its own allowance). c_ps 2.015 accepted. The user reports $41 left on
  the account.
- **REGISTRATION -- scanned-PPO equivalence bar (before the GPU check).** `comm-jit` (commit recorded with the
  results), `--check-ppo-scan`, COMM, ORACLE0 params, **PS on (c_ps 2.015) so mutant (iii) is meaningful, fresh
  seeds 40/41/42**; the loop path is the reference, and both run on the same GPU in one process from identical
  params / optimizer state / PopArt state / key.
  * (a) per-minibatch total losses equal within 1e-6 relative;
  * (b) per-minibatch gradients (post-clip, as applied), every leaf, elementwise
    |dg| <= 1e-4 |g_ref| + 1e-6 max|g_ref| (the max taken per leaf per minibatch);
  * (c) parameters after the full update, every element, |dtheta| <= 0.05 lr (lr 3e-4 -> 1.5e-5);
  * identical minibatch permutation;
  * (d) mutants must each fail at least one of (a)-(c): (i) one minibatch dropped, (ii) minibatch order shuffled,
    (iii) PS term zeroed. If any mutant passes, the bar is too loose and that is reported.
  * No leaves are excluded. PASS = all three seeds pass (a)-(c) and every mutant fails on every seed.
  * Timing, each GPU type in a single container: A10G (scan) and L4 (loop and scan), 3 updates each, compile
    excluded (update 1 dropped). The scan path is used only if it passes **and** is >= 1.3x faster; the GPU is
    whichever is cheaper per update at list price. Budget <= $0.30.
  * Disclosed: two laptop dev checks. The first (per-leaf ratio, before this bar) is reported above. The second,
    of this bar's code, hit the 10-minute laptop limit and was killed with no output.

- **RESULTS -- erosion test (2026-11-08): FAIL as registered.** Modal CPU (6 x 2-core containers, ~$0.005/min
  each), data `comm-toy` `5d35f22`, output `docs/data/toy_erosion_2026-11-08_analysis.txt` (registered script,
  unmodified).
  * **Manipulation check holds (3/3):** wire-off MI at 2,000 = 0.099 / 0.009 / 0.002 bit (2.0 at 1,500).
  * **Wire-on: 0/3 pass.** MI at 2,000 = 0.000 / 0.001 / 0.000. The plug-in trace reaches ~0 by update 1,750,
    *as fast as or faster than wire-off*. Reliance at 2,000 is gone (deposit drop +4% / -0% / -2%).
  * **Not registered (the registered eval at 1,500, before erosion), so the test is valid:** the wire-on channel
    was in use when the decay began. Deposit drop under the empirical swap 72 / 67 / 74%; crafts at the swapped
    hearth 0.8 -> 19.0, 1.1 -> 16.2, 0.6 -> 21.4. Listener deposits fell from 6.5 / 3.9 / 8.9 (updates 1,400-1,500)
    to 3.5 / 1.0 / 4.0 (1,900-2,000), back to about the no-channel level (wire-off 2.6).
  * **Reading.** MEASURED: in the toy, listeners' use of the code gives it no measurable protection against an
    eroding force that kills an unused code within 500 updates. The code was worth ~3-5 deposits per
    world-update to the listener, yet it decayed as fast as an unused one. CONJECTURED (not tested): the reward
    gradient reaching the sender's message head through the token log-prob is weak next to the decay. The sender's
    advantage is dominated by its own deposits, so the shared-reward credit for any one token is diluted. Rung 3
    ("the code survives without the nudge") is not shown; the anneal arm stays out of the paid run. The
    confirmation is not blocked (Cam).

- **Cam's ruling (2026-11-08, erosion).** FAIL accepted as registered; rung 3 isn't shown in the toy; the anneal arm
  stays out of the paid run. On the record: **wire-on eroded as fast as or faster than wire-off, which echoes the
  real network's live-wire collapse.** Next: a diagnostic, then a candidate fix designed only after it (message
  actions get their own credit: a second value head on the shared reward, with the token log-prob trained on that
  advantage only; fallback COMA-style counterfactual credit), then the same erosion test. Paid confirmation
  unchanged.
- **REGISTRATION -- erosion diagnostic (before the runs).** `comm-toy` `5f3da12`, Modal CPU (plan `diag`), the
  erosion test's settings with 1,800 updates: wire ON seed 90, wire OFF seed 91 (fresh). Logged at every update
  1,500-1,800 on the message head (`gwt_comms_1` + `head_signal_slot*`):
  * (a) ||g|| = norm of the PPO-loss gradient (mean of 4 minibatches of the update's batch, before the update) vs
    the decay pull wd·||theta||; plus the realised per-update displacements: optimizer ||Delta_opt|| vs decay
    ||Delta_wd|| (comparable units, since Adam rescales g).
  * (b) cos(-g, theta_1500 - theta), and cos(Delta_opt, theta_1500 - theta).
  * (c) shared share = Var(S_shared) / (Var(S_shared) + Var(S_own)): S = discounted (gamma·lambda) forward sums of
    each reward component on sender rows, no baseline.
  * (d) reliance every 10 updates (4 empirical-swap pairs: deposit drop, crafts at T') vs plug-in sender MI every
    update.
  * **Predictions, operationalised (means over updates 1,501-1,800, wire-on run):**
    - **Dilution:** cos(-g, back) > 0 **and** the optimizer's displacement component toward theta_1500
      (Delta_opt · back-hat) < 0.1 x ||Delta_wd|| **and** shared share < 0.2.
    - **Live-wire collapse:** cos(-g, back) < 0.
    - **Listener-first:** reliance (deposit drop) falls below 50% of its update-1,500 value at an earlier probe
      than the first update at which MI falls below 50% of its 1,500 value. Within 10 updates of each other
      counts as simultaneous.
  * The wire-off run is the reference for all of the above (no listener, so no use-gradient).

- **RESULTS -- scanned-PPO check (2026-11-08): FAIL on the bar and on speed -> confirmation runs at current speed
  (loop path), per Cam's rule.** `comm-jit` `24678d3`, Modal (one A10G container: 3 checks + scan timing; one L4
  container: loop + scan timing).
  * **Bar, seeds 40/41/42: candidate fails (a), (b) and (c) on all three.** Max per-minibatch loss diff 3.0e-3 /
    6.4e-3 / 1.2e-3 relative; gradients exceed the allclose tolerance (worst excess 0.011-0.031); params after
    the update differ by **11 / 23 / 19 x lr**. The minibatch permutation is identical. All three mutants fail
    (the bar discriminates). On GPU the scanned path diverges far beyond float noise, while the laptop dev check
    differed by ~0.01 lr. Not investigated: whether the loop path is even deterministic run-to-run on GPU
    (nondeterministic reductions amplified over 64 Adam steps would look like this). The scanned path is not
    used.
  * **Speed: no gain anyway.** A10G: scan 33.9-34.3 s/update (PPO 25.0) vs loop 34.6 (PPO 25.5). L4: loop
    43.5-43.8 s, scan 42.3-42.6 s.
  * **GPU choice (cheaper per update at list price, ~$1.10/h A10G, ~$0.80/h L4):** loop path ~$0.0106/update
    on A10G vs ~**$0.0097 on L4** (about 9% cheaper, 26% slower wall-clock) -> **L4** for the confirmation.

- **Cam's ruling (2026-11-08, speed check).** FAIL accepted; the `comm-jit` scanned path stays on its branch,
  unmerged, and all speed work stops before the confirmation (the failing mutants show the bar works). Whether
  the loop path reproduces itself on GPU is open and not blocking (check it, <= $0.10, only if a later result
  depends on exact reproduction). **GPU for the confirmation: A10G**, the smoke's hardware, so the confirmation
  matches the run that set K / floor / N (L4 would save < $1 for ~26% more wall-clock). The later speed levers are
  the lean core brain and the minibatch count, each validated separately, after the confirmation. Smoke and
  diagnostic proceed as registered; K, the floor and N go to Cam with the smoke curves before the paid launch.

- **RESULTS -- MI-floor smoke (2026-11-08).** `comm-jit` `0a82f1e`, A10G, PS (c_ps 2.015), seeds 20/21, 120
  updates each, ~36 s/update; data `docs/data/smoke_PS2{0,1}_0a82f1e.jsonl.gz`. Apparatus check at update 2
  passed on both (PS gradient on the message heads 0.93 / 1.13; 593 / 613 distinct sender messages; listener wire
  nonzero 100%).
  * **Sender MI (Miller-Madow, mean over slots) vs block-null p95,** s20 / s21:
    u1 0.006 / 0.007 (null 0.0008 / 0.0009); **u2 0.238 / 0.244 (0.004 / 0.005)**; u3 1.596 / 1.603 (0.024 /
    0.024); u5 1.83 / 1.98; u10-50 1.84 / 1.99 (flat); u60-90 dips to 1.73-1.80 / 1.90-1.97; u100-120
    1.99 / 1.99. Null p95 stays 0.01-0.10.
  * **Listener deposits per world** (no swap eval in the smoke): s20 1.9 (u1) -> 3.2 (u20) -> 4.2 (u40) -> 1.0
    (u60) -> 4.9 (u120); s21 1.9 -> 1.2 -> 3.4 (u40-50) -> 0.7 (u80-90) -> 1.8 (u120). References: the final
    run's NOSIG0 4.26, COMM 3.4-4.8.
  * **Instability:** sender deposits crashed from ~23 to ~2.5 (s20, u55-65) and to ~1.6 (s21, u80-90), then
    recovered, with the MI null rising during the crash. The final run (no PS) also had sender-deposit drops
    (COMM1 8.4 at u60).
  * **Cam's rule gives N ~ 10:** MI levels off at update ~5 (>= 90% of its plateau by u3-5), so N = 2 x 5 = 10.
    That measures the sender-side code that PS creates by design, not listener use, which in the toy took
    hundreds of updates. **Not applied; sent to Cam with the curve.** If N stood: K <= 2.5 -> K = 2, floor =
    0.5 x 0.238 = 0.119 bit (> null p95 0.005). For a longer N, K = 5 (both seeds ~80x their null): floor =
    0.5 x 1.833 = 0.92 bit.
  * **Budget arithmetic for Cam's N:** measured ~$1.31/GPU-h, so ~$0.013 per update per arm. Three arms (PS x2 +
    NOSIG) at N updates cost ~$0.039 N, so under the $15 cap with a 30% margin N <= ~300.

- **RESULTS -- erosion diagnostic (2026-11-08).** Modal CPU, data/output `comm-toy` `55dcb22`,
  `docs/data/toy_erosion_diag_2026-11-08.txt`. *Disclosed: the analysis script (`scripts/analyze_diag.py`) was
  committed after the runs finished but before their data were read; the metrics and predictions were registered
  before the runs.* Means over updates 1,501-1,800, wire ON (seed 90) / wire OFF (seed 91, reference):
  * (a) raw ||g|| 1.26 / 0.47 vs wd·||theta|| 0.0017 / 0.0011 (raw units; Adam rescales). **Realised per-update
    displacement on the message head:** optimizer 0.053 / 0.053 vs decay 0.055 / 0.035. The optimizer's component
    toward theta_1500 is **+0.056 x** the decay displacement on / -0.005 x off.
  * (b) cos(-g, theta_1500 - theta) **+0.0013** / +0.0002; cos(Delta_opt, back) +0.063 / -0.003.
  * (c) shared-reward share of the token advantage variance **0.34** / 0.09.
  * (d) wire on: reliance (deposit drop) held at ~0.70 through update ~1,750 while MI fell 2.0 -> 0.29; MI < 50%
    at **1,712**, reliance < 50% at **1,790** (MI first). Wire off: MI < 50% at 1,631, plateau ~0.34.
  * **Predictions:** dilution **not supported** (cos > 0 marginally and the pull-back < 0.1 x decay, but the
    shared share is 0.34, not < 0.2); live-wire collapse **not supported** (cos ~ 0, not < 0); listener-first
    **not supported** (MI fell first; listeners kept relying on the code until MI was ~0.3 bit).
  * **Reading (MEASURED, n = 1 per arm):** with the wire on, the PPO gradient on the message head is essentially
    orthogonal to the direction that would restore the code. The optimizer moves the head as much as the decay
    does, but only ~6% of that goes toward the old code. The shared reward is a third of the token's advantage
    variance, so its *share* is not tiny. The problem is that the token-credit gradient carries almost no
    restoring direction: it acts like noise relative to "keep this mapping". CONJECTURED: per-token credit is
    too noisy (low SNR), not too small. That is consistent with Cam's candidate fix (a separate value head on the
    shared reward, so the token's advantage is not the sender's full, own-deposit-dominated advantage), which
    would raise the SNR rather than the share. The wire-on code started decaying ~80 updates later than wire-off
    (a hint of protection, n = 1) but ended lower (0.09 vs 0.34 bit).

- **Cam's rulings (2026-11-08, smoke and diagnostic).** (1) His N rule measured the sender's code (built by PS by
  update 5), not listener use. (2) **Confirmation:** PS x2 on fresh seeds, N_max = 450, A10G, guard $15; swap
  probes every 50 updates. **Primary:** the draft's redirection bar on the mean of the probes at 350/400/450, in
  both seeds (averaging because of the crash-and-recover cycles). **Halts:** update-2 apparatus; MI at K = 5 >=
  0.92 bit; MI under the floor at two probes in a row. No futility stop on redirection. Reported: sender-delivery
  crashes, listener deliveries and reliance at every probe. NOSIG moves to the replication stage (fresh,
  matched); the primary is within-run, so "matched NOSIG now" is withdrawn. (3) Diagnostic accepted with the slip
  disclosed; reading: **the message-head credit is noise-dominated, not too small and not anti-restoring.**
  (4) **Credit fixes in the toy** (registered first, Modal CPU, in parallel). A: a separate value head V_shared(s)
  on the shared reward, with the token's advantage from that stream only (movement keeps the full advantage).
  B: a message-conditioned critic Q_shared(s, m) with the COMA counterfactual advantage. Same erosion protocol
  (wd 3e-4), fresh seeds, wire-on x3 + wire-off x2 per fix. Pass = the erosion pass on wire-on while wire-off
  still erodes; a maintained wire-off is an artifact (= fail of that fix). Gradient tests and mutants for both
  heads before any run. (5) **Toy/CPU allowance raised to $6 total.**

- **REGISTRATION -- real-network PS confirmation (before launch).** `comm-jit` `326c8cb` (the jitted rollout,
  exact-equivalent to the Python path; loop PPO path); launcher `scripts/modal_comm_jit.py::confirm`; analysis
  `scripts/analyze_confirm.py` (master).
  * **Arms:** PS x2, **fresh seeds 50 / 51**, A10G, everything as the final comm run except PS: ORACLE0 warm
    start, tau 0.08, token entropy 0.01, C' + PopArt, vf 0.5, **craft cost 0.1**, 32 worlds, T = 512, **c_ps
    2.015**. N_max = **450** updates. NOSIG moves to the replication stage (Cam).
  * **Probes every 50 updates** (50 ... 450): 10 empirical-swap pairs (a full token triple from the sender's own
    tokens for T' in the paired control rollout), plus MI vs a 1,000-perm block null.
  * **PRIMARY (both seeds):** redirection on the probes at 350 / 400 / 450, pooled to 30 pairs. Listener Crafts at
    the swapped hearth per world: mean(swap) >= 2 x mean(control) **and** the paired increase > 2 SE. **Chosen
    after the toy** (Cam's ruling): the movement score misread 2 of 8 toy seeds that clearly redirected, and with
    two seeds a joint pass on movement, if meaning is present, is only ~0.75^2 = 56%. Movement Delta is reported
    alongside.
  * **Halts:** the update-2 apparatus check (PS gradient on the message heads > 0, > 1 distinct sender message,
    listener wire nonzero); **MI at K = 5 >= 0.92 bit** (Cam's rule on the smoke: half the lower seed's MI at 5,
    above the null p95); MI under 0.92 at two consecutive probes. **No futility stop** on redirection.
  * **Reported at every probe:** sender deliveries (crash = the window minimum), listener deliveries, reliance
    (deposit drop under the swap), movement Delta, MI vs null, swap-token membership.
  * **Cost and guard:** estimated ~5 h per seed (450 x ~36 s + 9 probes) at the measured ~$1.31/GPU-h, so ~$6.6
    per seed and ~$13 total. Meter at launch $5.00. Runaway guard = meter + $15 confirmation + the remaining toy
    allowance (~$4.4) = **$24.40**; the confirmation itself is held to $15 by monitoring its app.

- **Reproducibility note (2026-11-08).** The first credit-fix commit (`ce3b7c1`) broke the toy's bit-reproducibility
  on the default (joint) path: EV differed at 1e-7 from update 2, against the original PS0 run. A bisect showed
  every earlier version reproduces PS0 exactly, including those the erosion test (`8469c90`) and the diagnostic
  (`5f3da12`) ran on, so their results are unaffected. Cause: an unconditional extra `log_softmax` in the rollout,
  which changed the compiled graph. It is now computed only for credit A/B (`14fd2c7`), and the joint path again
  reproduces PS0 bit for bit over updates 1-30.
- **REGISTRATION -- credit fixes A and B under the erosion protocol (before any run).** `comm-toy` `14fd2c7`;
  analysis `scripts/analyze_credit.py`; launcher plan `credit` (Modal CPU, 2 cores / 4 GiB, ~$0.005/min per
  container; 10 containers).
  * **Fix A:** a separate value head V_shared(s) (PopArt-normalised) on the shared (listener-delivery) reward.
    The token's PPO surrogate uses only that stream's GAE advantage (standardised over sender rows; listener rows
    0). Movement keeps the full advantage via `ppo_loss`.
  * **Fix B:** a message-conditioned critic, additive over slots, q_i(s, m_i), regressed (on sender rows) on the
    shared lambda-return, in units of one delivery. The token's surrogate uses the COMA counterfactual advantage
    sum_i [q_i(s, m_i) - sum_m pi_i(m) q_i(s, m)] (stop-grad, standardised over sender rows). Movement keeps the
    full advantage.
  * **Both:** joint token ratio, PPO clip 0.2, token entropy 0.01, critic loss weight vf 0.5, own clip group for the
    new heads. **Self-tests pass, mutants caught:** the token term reaches only the message heads; the critic loss
    reaches only its head; the movement loss touches neither; the token stream is unchanged when only the sender's
    own reward changes (the full-reward mutant is caught); for B, the baseline has E_pi[A] = 1.9e-7 (the
    no-baseline mutant 0.92).
  * **Protocol (as the erosion test):** 2,000 updates; ORACLE0-toy warm start (new heads at init);
    `--wire-init-scale 0.06`; cost 0.45; PS 1.99 annealed to 0 over 1,000-1,500; weight decay 3e-4 on the message
    head from 1,500; eval at 1,500 and 2,000. **Fresh seeds:** A on 100/101/102, off 103/104; B on 110/111/112, off
    113/114.
  * **Pass per fix:** >= 2 of 3 wire-on seeds keep MI >= 1.0 bit at 2,000 **and** reliance (empirical-swap deposit
    drop >= 30%, paired drop > 2 SE, listener deposits over the last 50 updates >= the fix's wire-off mean),
    **and** wire-off still erodes: MI < 0.5 bit at 2,000 in **both** wire-off seeds. A wire-off code that is
    maintained is an artifact, so it counts as a FAIL of that fix (Cam). Reference: the joint baseline went 0/3.
  * **Spend:** toy/CPU allowance $6 total; ~$1.6 used before this; estimate ~$2 for the 10 runs.

- **Pin check for the confirmation (Cam, 2026-11-08; done before reading any probe result).** Seeds 50 / 51 run the
  real-network testbed on **`comm-jit` `326c8cb`** (the containers assert the cloned SHA equals the pin; the output
  files are `confirm_PS50_326c8cb.jsonl` / `confirm_PS51_326c8cb.jsonl`). The toy drift and its bisect (`5f3da12`
  vs `ce3b7c1`) are on the `comm-toy` branch, whose code the confirmation does not use. **The registered step-0
  equivalence was re-run on `326c8cb` itself: PASS** (actions, rewards, positions, obs, tokens and log-probs
  bitwise identical to the Python path, 3 seeds x 512 steps; `docs/data/step0_equiv_326c8cb.txt`). The three
  commits after `1d3b951` add opt-in code only (PS in `ppo_loss`, the unmerged scan path, check modes, halts);
  the training rollout is unchanged. Nothing from the probes had been read when this was checked.

- **RESULTS -- credit fixes under the erosion protocol (2026-11-08): A FAIL, B FAIL as registered (0/3 wire-on
  each).** Modal CPU, data `comm-toy` `16d6807`, output `docs/data/toy_credit_fixes_2026-11-08_analysis.txt` (registered
  script, unmodified). *Disclosed:* B wire-on seed 111's container restarted at update 133 and re-ran from update 1
  on the same seed. The partial attempt is identical to the complete run over updates 1-133 (deterministic) and
  was dropped (`credit_B_on_s111.clean.jsonl`); the raw file is kept.
  * **Wire-off still erodes, both fixes:** A 0.404 / 0.056, B 0.255 / 0.193 bit at 2,000.
  * **Wire-on, MI at 2,000 / reliance (deposit drop) at 2,000:** A 0.107 / +1%, **0.619 / +69%** (listener 7.7
    deposits per world), 0.318 / +3%. B **0.679 / +60%** (6.3), 0.487 / -14%, 0.270 / +35%. Every seed had 60-76%
    reliance at 1,500. No seed met MI >= 1.0.
  * **Not registered (descriptive):** relative to the joint baseline (wire-on MI at 2,000 ~0.000, reliance ~0%),
    both fixes slow erosion, and 2 of 6 wire-on seeds still had a working channel at 2,000 (A s101, B s110) with
    MI below the 1-bit bar. But wire-off also eroded more slowly than under the joint baseline (0.10 / 0.01 /
    0.002), so part of the slowing is not use-dependent. CONJECTURED: removing the noisy token gradient slows
    drift for everyone. The use-dependent gap is modest: mean wire-on vs wire-off MI at 2,000 is 0.35 vs 0.23
    (A) and 0.48 vs 0.22 (B).
  * **Reading:** neither fix gives the code a protection that meets the registered bar. Per Cam's plan, the next
    step is his call (a stronger fix, COMA-style per-message credit with a better critic, a longer or weaker
    erosion window, or accepting that rung 3 needs a different pressure).

- **Cam's rulings (2026-11-08, credit fixes).** (1) A FAIL and B FAIL accepted as registered; rung 3 is not shown;
  the restart disclosure is fine (deterministic, exact match); the unregistered slowdown stays exploratory.
  (2) **Bar change, prospective only:** future rung-3 tests take *reliance* as primary (swap drop >= 30%, paired
  drop > 2 SE, listener deliveries >= NOSIG level), with MI >= 0.5 bit secondary. MI >= 1 was stricter than the
  property of interest. This does not rescue B. (3) **Next batch** (toy, Modal CPU, fresh seeds, registered first,
  in parallel): **T1** B replication on the new bar (wd 3e-4, wire-on x5, wire-off x2; pass = reliance in >= 4 of
  5 wire-on and wire-off MI < 0.5); **T2** generational turnover (no decay, no credit fix; PS annealed 1,000-1,500;
  then every 250 updates up to 3,000, reinitialise one side, alternating sender message head / listener
  wire-input layers; wire-on x3, wire-off x2; metrics before each reset: reliance, MI and code continuity
  (token -> fire agreement with the pre-reset mapping, chance 25%); pass = reliance and continuity >= 0.8 before
  each of the last 3 resets in >= 2 of 3 seeds; manipulation = wire-off MI < 0.5 after the first sender reset);
  **T3** turnover + newborn imitation (each reset sender head first imitates the previous head's (fire, token)
  pairs from its last 50 updates, then learns normally; seeded iterated learning, Lu et al., ICML 2020).
  (4) Toy/CPU allowance $10 total.
- **M's decision (2026-11-08): T3 approved.** The newborn copying drive is a **permanent part of the agents' nature,
  not a scaffold**. It is registered and run in parallel with T1 and T2: wire-on x3, wire-off x2, the same pass bar
  as T2.

- **REGISTRATION -- T1 / T2 / T3 (before any run).** `comm-toy` `69ad45e`; analysis `scripts/analyze_turnover.py`;
  launcher plan `tbatch` (17 Modal CPU containers, 2 cores / 4 GiB). Everything else as the erosion protocol
  (ORACLE0-toy warm start, `--wire-init-scale 0.06`, cost 0.45, PS 1.99 annealed to 0 over 1,000-1,500).
  * **T1 (credit B on the reliance bar):** wd 3e-4 on the message head from 1,500, 2,000 updates. Wire-on seeds
    120-124, wire-off 125/126. **Pass:** reliance at 2,000 in >= 4 of 5 wire-on, **and** wire-off MI < 0.5 at 2,000
    in both. Reliance = empirical-swap deposit drop >= 30%, paired drop > 2 SE, listener deposits (50 updates
    before) >= the wire-off mean over the same window. Secondary: MI >= 0.5.
  * **T2 (generational turnover):** no decay, no credit fix, 3,000 updates. **Resets at 1,750 / 2,000 / 2,250 /
    2,500 / 2,750**, alternating sender / listener / sender / listener / sender:
    - **sender reset** = the message head (`gwt_comms_1` + `head_signal_slot*`) re-initialised from a fresh init;
      the codebooks are kept;
    - **listener reset** = the wire-input rows of `enc_0`, re-initialised at the same 0.06 scale;
    - Adam moments are zeroed for the reset parameters.
    Wire-on seeds 130-132, wire-off 133/134. Eval (10 empirical swap pairs + MI) at 1,500 and just before every
    reset, plus at 3,000. **Code continuity** at an eval point = mean over slots of the accuracy of decoding the
    current tokens (updates u-9..u) to fires with the per-slot token -> fire map recorded at the previous eval point,
    i.e. across the reset in between. Chance 25%; tokens unseen in the old map count as misses.
  * **T3 (turnover + newborn imitation; approved by M as a permanent part of the agents):** as T2. After each
    **sender** reset, the new head first trains by supervised cross-entropy on (obs, token) pairs from the previous
    head's last 50 updates: 500 Adam steps, lr 1e-3, minibatch 512, only the message head moves. Then it learns
    normally. Wire-on seeds 140-142, wire-off 143/144.
  * **T2 / T3 pass (Cam: "reliance and continuity >= 0.8 before each of the last 3 resets in >= 2 of 3 seeds"),
    operationalised:** at 2,250, 2,500 and 2,750, all three must hold:
    - reliance (the bar above);
    - **reliance retention >= 0.8**, i.e. drop(u) / drop(1,500), because an absolute deposit drop of 0.8 is above
      what even the peak toy channel reached (0.67-0.76);
    - **continuity >= 0.8**.
    The arm passes if >= 2 of 3 wire-on seeds do. *Interpretation flagged to Cam: "reliance >= 0.8" is read as
    retention plus the absolute rung-3 bar.*
  * **Manipulation check:** wire-off MI < 0.5 at 2,000 (after the first sender reset) in both wire-off seeds. This
    is a gate for T2. **For T3 it is reported but not a gate, registered in advance:** newborn imitation passes the
    code on whether or not anyone listens, so a maintained wire-off code is the expected effect of copying, not an
    artifact. T3 is read against T2 on the wire-on bar.
  * **Spend:** within the $10 toy/CPU allowance (~$3.6 used before; estimate ~$4.7 for the 17 runs).

- **Cam's rulings (2026-11-08, T-batch and architecture).**
  1. **Pre-data amendment to T2 / T3** (no T data had been read): "reliance" = the absolute rung-3 reliance bar,
     and ">= 0.8" applies to continuity only. Retention (drop / drop at 1,500) is reported as a secondary, not a
     gate. The analysis was amended and committed before any T data was read (`comm-toy` `b32fded`).
  2. T3's wire-off is reported, not gated; T3 wire-on vs wire-off shows what use adds beyond copying (secondary).
  3. Reset details accepted.
  4. **The architecture doc is accepted as the target and is now in the roadmap.** When the production learner
     fixes land, also **disable the culture-grid writers and the ToM and symbol heads** (no loss; they write noise
     into the world).
  5. **T4 approved** (below).
  6. **Toy/CPU allowance $15 total; guard raised by $5** (to $33.40).
- **REGISTRATION -- T4, a MAPPO-style centralized critic for message credit (before any run).** `comm-toy`
  `07e8c34`; analysis `scripts/analyze_t4.py`; launcher plan `t4` (10 Modal CPU containers).
  * **Critic (training time only; actors unchanged; separate params and Adam):** an MLP 128 x 2 on global features
    of the world at that step:
    - the sender's obs and the listener's obs (positions are inside both);
    - the listener's GRU state;
    - the active-fire one-hot.
    **T4a:** V_shared(g), PopArt-normalised, on the shared (listener-delivery) reward. The token's advantage is its
    GAE, standardised over sender rows. **T4b:** per-slot q_i(g, m_i) over the 64 codes, regressed on the shared
    lambda-return (units of one delivery). The token's advantage is the COMA counterfactual
    sum_i [q_i(g, m_i) - sum_m pi_i(m) q_i(g, m)]. Movement keeps the full advantage in both. Listener rows get no
    token credit (they receive no shared reward).
  * **Self-tests PASS, mutants caught:**
    - the actor param tree is identical to the baseline network;
    - the token term reaches only the message heads;
    - the critic reacts to the listener and fire inputs (max change 1.19 / 1.84) while a listener-blind (local)
      mutant does not (0.0);
    - the token stream is unchanged when only the sender's own reward changes, and the full-reward mutant is caught;
    - T4b's baseline has E_pi[A] = 2.4e-8 (the no-baseline mutant 0.17).
    The joint path still reproduces PS0 bit for bit; the A / B self-tests still pass.
  * **Protocol:** the erosion test's (2,000 updates; PS 1.99 annealed over 1,000-1,500; wd 3e-4 on the message head
    from 1,500; eval at 1,500 and 2,000). **Fresh seeds:** T4a on 150-152, off 153/154; T4b on 160-162, off 163/164.
  * **Pass per arm:** the reliance bar (empirical-swap drop >= 30%, paired drop > 2 SE, listener deposits >= the
    arm's wire-off mean) in >= 2 of 3 wire-on at 2,000, **and** wire-off MI < 0.5 bit at 2,000 in both. Secondary:
    MI >= 0.5; retention vs 1,500.

- **RESULTS -- T4 (2026-11-08): T4a FAIL, T4B FAIL as registered.** Modal CPU, data `comm-toy` `b5de53b`, output
  `docs/data/toy_t4_2026-11-08_analysis.txt` (registered script, unmodified; all 10 runs complete, no restarts).
  * **T4a (central V_shared baseline):** wire-on reliance at 2,000 is +55% / -2% / +19% (1/3 pass); MI 0.22 /
    0.01 / 0.07. Wire-off MI **0.83** / 0.34, so the manipulation failed in one seed.
  * **T4b (central Q_shared counterfactual):** wire-on reliance at 2,000 is **+66% / +62% / +71%, all three pass,
    retention ~1.00**. Listener deposits 7.4 / 7.5 / 6.7 vs the NOSIG level 3.2; MI 1.29 / 0.86 / 1.03. **But
    wire-off MI 1.29 / 0.70:** the code survives the decay with no listener at all, which counts as an artifact
    (Cam's rule) -> FAIL.
  * **Reading.** MEASURED: under T4b the channel stays fully intact through erosion, but wire-on and wire-off codes
    survive alike (mean MI 1.06 vs 0.99), so there is no evidence that *use* is what protects the code.
    CONJECTURED (not tested): the sender only ever emits its current code, so the counterfactual critic's values
    for never-sent tokens are extrapolations. If they sit below the sent token's value, the counterfactual
    advantage always favours the token in use, which entrenches any existing code whether or not anyone listens
    (a known weak spot of COMA-style baselines when coverage is narrow). A test: the same arm with forced
    exploration of off-code tokens (or a critic trained with token dropout), with the wire-off control.

- **Cam's ruling (2026-11-08, T4).** T4a / T4b FAIL accepted; T4b's wire-on result is not evidence for rung 3 (the
  wire-off control kept its code). Two hypotheses: **H1 entrenchment** (counterfactual Q for never-sent tokens is
  extrapolated low, so the advantage always favours the token in use) and **H2 slow decay** (central critics remove
  gradient noise that helped erode codes, so wd 3e-4 is too weak; T4a's wire-off 0.83 fits H2). Free check on saved
  T4b outputs first; then T5a (forced off-code exploration, if H1), T5b (wd recalibrated on wire-off, if H2), or
  both. Relabel-only token dropout is ruled out. Bar unchanged. T5 cap $3 inside the $15 toy allowance, with a
  price probe. Build-order steps 2, 3 and 6 use the local critic (they test code formation, not survival); their
  registrations go to Cam with prices and do not wait for T5. T1-T3 are analysed first.
- **RESULTS -- T1 and T2 (2026-11-08), registered script (amended pre-data), `docs/data/toy_t1_t2_2026-11-08_analysis.txt`,
  data `comm-toy` `63ada8d`.**
  * **T1 (credit B on the reliance bar): FAIL.** Wire-on reliance at 2,000 is 0/5 (drops +9 / +3 / +6 / +4 / +53%;
    listener deposits 1.4-2.9, all below the NOSIG level 3.3). Wire-off MI 0.518 / 0.410: seed 125 is just above
    0.5. B's earlier partial channel (seed 110) does not replicate.
  * **T2 (generational turnover): FAIL (0/3); the manipulation check holds** (wire-off MI 0.09 / 0.08 at 2,000).
    After the first sender reset (1,750) the wire-on code is gone too (MI <= 0.2 from 2,000 on) and never re-forms
    within the 250-update windows. Without the nudge, a fresh message head does not rebuild a code through use.
    Continuity therefore alternates between 0.00 and about chance (0.23-0.31). Retention (secondary) 0.00-0.45.
- **T4 free check (Cam's item 3), partial.** (a) **wire-off MI trajectory**, 10-update means, 1,500 -> 2,000:
  * T4b s163: 1.99 -> 1.31 by 1,600, then flat at 1.26-1.45 (slope over 1,901-2,000: +0.07 bit / 100 updates).
  * T4b s164: 2.00 -> 0.53 by 1,700, then 0.73-0.81 (+0.01).
  * For comparison, T4a s153 / s154: still falling at -0.32 / -0.33 bit / 100.
  So **T4b's wire-off codes stopped decaying partway rather than still falling** (against H2 for T4b); T4a's fit
  H2. **(b) and (c) cannot be computed from the saved outputs:** the T4 runs saved neither the actor nor the
  critic parameters, and no Q values or message advantages were logged. Per the ruling ("anything else: report it
  and don't launch") nothing was launched. The runs are deterministic (the B s111 restart reproduced exactly), so
  a bit-identical regeneration of the T4b seeds with parameters saved at 1,500 and 2,000 (~$0.8) would give the
  exact states; that needs Cam's OK.

- **RESULTS -- T3 (turnover + newborn imitation), 2026-11-08: FAIL (0/3 wire-on).** Registered (amended) script,
  `docs/data/toy_t3_2026-11-08_analysis.txt`, data `comm-toy` `2ce9808`. *Disclosed:* wire-on seed 142's container
  restarted 3 times and re-ran from update 1. All 4 attempts are identical over their shared updates
  (deterministic); the final, complete attempt was kept (`t3_on_s142.clean.jsonl`; the raw file is kept). The
  verdict is the same on the raw and the cleaned data.
  * **Wire-off (reported, not gated):** imitation carried the code through every reset. MI 1.90 / 1.97 at 2,000 and
    1.64-1.95 at every later eval point. Copying alone preserves an unused code, as expected.
  * **Wire-on:** the code was **lost**, not carried. Continuity across the first sender reset was 0.08 / 0.07 /
    0.17 (below the 0.25 chance level), even though imitation reproduced the old head at 0.82 / 0.78 / 0.56
    exact-triple accuracy. By 2,250-2,750, MI was 0.00 in seeds 141 / 142 and 0.33-0.74 in seed 140.
  * **Seed 140 (not registered):** its listeners kept relying on the channel at 2,250 / 2,500 (deposit drop 64% /
    63%, retention 0.96 / 0.95, deliveries above NOSIG) with continuity only 0.26 / 0.40. The pair moved to a *new*
    code instead of keeping the old one. Reliance passed the absolute bar at two of the three checkpoints;
    continuity failed all three.
  * **Reading (MEASURED, toy):** with the wire live, the code was not stable even when each newborn started as a
    copy. With the wire off, it was. Same direction as the real network's live-wire collapse and the erosion test
    (wire-on eroded as fast as or faster than wire-off). CONJECTURED: once a listener's responses feed back into
    the sender's training, the copied mapping drifts within 250 updates.

- **Cam's rulings (2026-11-08, T1-T3 and next steps).**
  1. T1 / T2 / T3 FAIL accepted; seed 142's restarts accepted as disclosed.
  2. **The finding that matters most:** copied codes survive every reset with the wire off but are pulled apart with
     the wire on. With the erosion result and the real network's live-wire-only collapse: **the live wire is an
     active destabilising force, not just a missing restoring one.** Finding it is now the top priority, ahead of
     T5.
  3. **Step A (free, code only):** list every gradient path from the wire into the sender's message head, the
     codebook or any shared parameter. Say whether sender and listener share parameters in the toy. Add a unit test:
     with the token's own PPO loss zeroed, the gradient of the listener's losses w.r.t. the sender's message
     parameters, wire-on vs wire-off; a nonzero difference is a leak.
  4. **Step B (diagnostic, cap $1.5, price probe first):** regenerate the T3 wire-on seeds to 1,750; after the first
     sender reset and imitation, branch each for 250 updates: (i) as T3; (ii) listener frozen; (iii) stop-gradient
     on the wire if step A finds a leak, else the sender's tokens frozen after imitation while the listener learns.
     Readouts at 2,000: continuity, reliance, copy accuracy. Predictions written before launch. Cam's (~50%): the
     pair chase each other, so (ii) lifts continuity above the copy level and (iii) keeps reliance >= 30%.
  5. **Approved:** the T4b regeneration with params saved at 1,500 and 2,000 (~$0.8), then checks (b) and (c) as
     registered. T5 waits for step B.
  6. **Every toy run from now on saves actor and critic params at 1,500, 1,750 and 2,000.**
  7. **Step 3 approved as drafted; launch now.** Step 2 launches once step A reads out. If step A finds a gradient
     path through the VQ wire, Cam is told first (one-hot symbols as actions would then be a fix as well as an A/B,
     and step 2 would gain a registered no-nudge survival phase). Step 6 launches when step 2 reads out, on its
     winning channel. For step 6, chance on held-out pairs = both parts correct (1/16), checked against a
     shuffled-message null.
  8. Noted, unregistered and not scored: seed 140's pair moved to a new code and kept relying on it with no nudge,
     while a fresh head in T2 never rebuilt a code, so copying plus use did something there.
  9. Spend: step B + T4b regeneration + steps 2 and 3 ~ $6.7 of ~$10.7 left; step 6's $1.7 fits in $15.

- **RESULTS -- Step A (gradient-path audit, 2026-11-08, $0).** `comm-toy` `037266c` (`--selftest-leak`).
  * **Shared parameters:** sender and listener share **every** parameter (one ToyNet; the role is set only by the
    informed flag in the obs).
  * **Paths into the message parameters** (`gwt_comms_1`, `head_signal_slot*`, `codebook_*`), from the code:
    1. **The listener's own token policy gradient.** The listener's tokens are sampled from the same shared head
       and enter the joint PPO ratio with the listener's advantage; its input includes the heard wire.
    2. **The listener's VQ commitment and codebook loss.** It pulls the shared head **and the codebook** (the wire
       content itself) toward the listener's z_e, computed from an obs that includes the wire.
    3. **The listener's token-entropy bonus,** by the same route.
    4. **Shared normalisation:** advantages are standardised over both roles and PopArt is shared, so the
       listener's rewards rescale the sender's token credit (a scale coupling, not a gradient).
    5. **None** from the movement or value losses (the message pathway is a separate branch).
  * **Unit test** (token PPO term zeroed, listener rows of one wire-on rollout; gradient w.r.t. the message
    parameters with the heard wire as recorded vs zeroed). At a **trained code** (PS0 final):
    - VQ: 0.026 vs 0.179 (difference 0.179);
    - token entropy: 0.054 vs 0.156 (0.166);
    - the listener's token PG: 0.25 vs 196 (the zeroed wire is far off-distribution);
    - movement / value: 0.0 / 0.0 / 0.0.
    At ORACLE0 (start): differences 0.04 / 0.12 / 0.28 / 0.0. **Leaks exist**, through all three listener message
    losses. The codebook gets 0.012 (trained) / 0.097 (start) from the listener's VQ loss.
  * **Forward coupling (not a gradient) -- the largest effect.** `gwt_comms_1` reads the full obs, including the
    heard wire, so the **sender's token depends on what the listener just broadcast**. At the trained code,
    replacing the sender's heard wire with random tokens changes the sender's own argmax token in **53%** of slots
    (TV 0.55), and zeroing it gives TV 0.90. At the warm start: 15%, TV 0.012. The dependence is learned with the
    code. With the wire live, the sender's fire -> token mapping is partly a function of the listener's broadcast,
    so any drift in the listener's tokens (learning, or a wire-input reset) moves the sender's code. With the wire
    off this input is always zero. CONJECTURED: this is the active destabilising force behind T3 / erosion / the
    real network's live-wire collapse; production's comms pathway also reads neighbour signals.
  * Per the ruling, **step 2 is held** and Cam is told (a gradient path through the VQ wire exists). Step B's arm
    (iii) needs his choice, because a stop-gradient alone would not cut the forward coupling.

- **REGISTRATION -- build-order step 3, no assigned sender (approved as drafted; before any run).** `comm-toy`
  `5100eb0`; analysis `scripts/analyze_step3.py`; launcher plan `step3` (10 Modal CPU containers, ~$2.0).
  * **PROX (wire on), seeds 170-174:** both agents identical. An agent sees the active fire's one-hot (and its
    informed flag is 1) only while within Chebyshev radius 2 of it. Both always speak and listen. The shared reward
    is symmetric: either agent's delivery also pays its partner 2.7. PS (c_ps 1.99, **on**, no anneal) acts on
    whichever rows are informed. Local (joint) critic. Otherwise the replication's PS recipe: ORACLE0-toy warm
    start, wire-init 0.06, cost 0.45, 2,000 updates, eval at 1,000 and 2,000; params saved at 1,500 / 1,750 /
    2,000.
  * **ASSIGNED (today's sender / listener; the concurrent reference), seeds 175-177. PROX_NOSIG (wire off), seeds
    178 / 179** (the NOSIG level).
  * **Swap (PROX):** every currently informed speaker's broadcast is replaced by a full token triple drawn from the
    triples informed agents emitted for T' in the paired control rollout. An apparatus check confirms the partner
    hears it. **Redirection:** Crafts at the T' hearth by agents **uninformed at that step**, per world.
  * **PASS:** at 2,000, PROX redirection (swap >= 2 x control, paired > 2 SE) in >= 4 of 5 seeds, **and** the PROX
    mean redirection ratio >= 0.5 x the ASSIGNED mean ratio ("on a par").
  * **Co-reported:** reliance (deposit drop under the swap), total deliveries vs PROX_NOSIG, the informed fraction
    (~3.5% of agent-steps at the warm start), and the MI of informed agents' tokens.
  * *Note:* step A found a forward coupling (sender tokens depend on the heard wire) and gradient leaks through the
    listener's message losses. Both act in PROX too (everyone speaks and listens). Step 3 is run as approved; its
    reading takes this into account.

- **REGISTRATION -- step B, live-wire branch diagnostic (before any run).** `comm-toy` `a746b64`; launcher plans
  `stepB_pre_s140/141/142` then `stepB_branch` (Modal CPU, 2 cores / 4 GiB; cap $1.5; price probe = the first
  regeneration container alone).
  * **Phase 1:** regenerate the T3 wire-on seeds 140 / 141 / 142 with T3's exact arguments to update 1,750
    (including the 1,750 sender reset + imitation). Then pickle the **full** training state (params, Adam, PopArt,
    env state, JAX key, numpy RNG, MI buffer, turnover maps, imitation buffer, and the elder's (obs, token) pairs).
    Fidelity check, reported: the regenerated records 1-1,750 vs the original T3 runs. The resume path was verified
    locally: resuming from a snapshot is bit-identical to a straight run.
  * **Phase 2, three arms per seed, 1,751-2,000, readouts at 2,000:**
    - **(i) as T3** (branch `none`; it must reproduce T3's updates 1,751-2,000 if phase 1 is bit-identical);
    - **(ii) listener frozen:** listener rows act with the params snapshotted at 1,750 (after the reset and
      imitation) and are masked out of every loss, so the listener's policy, tokens and value do not change; the
      sender learns normally;
    - **(iii) stop-gradient on the wire** (step A found leaks): the message parameters (`gwt_comms_1`,
      `head_signal_slot*`, codebooks) get gradient from **sender rows only**, rescaled to the all-row mean. The
      listener's token PG, VQ and token-entropy terms cannot reach them; all other parameters train as usual.
  * **Readouts at 2,000:**
    - continuity vs the elder's map at 1,750;
    - reliance (empirical swap, 10 pairs: drop, paired SE, deliveries);
    - copy accuracy: the head's exact-triple and per-slot agreement with the elder's (obs, token) pairs.
  * **Not run (disclosed):** an exploratory wire-blind arm (iv). At a trained code, zeroing the sender's heard wire
    alone changes its tokens massively (step A: TV 0.90), so switching the message head to wire-blind at 1,751
    would scramble the code by construction and make its continuity meaningless. Testing the forward coupling
    needs a head that is wire-blind from the start; proposed to Cam separately.
  * **Predictions (written before launch).**
    - *Mine:* (i) reproduces T3 (continuity ~0.1-0.3). **(ii) listener frozen holds the code best:** continuity
      clearly above (i) in >= 2 of 3 seeds, and reliance >= 30% in >= 2 of 3. With the listener's broadcast frozen,
      the forward coupling still exists but its input stops drifting. **(iii) stop-gradient helps less than (ii):**
      continuity above (i) by a smaller margin, because the forward coupling and the listener's own re-learning
      remain.
    - *Cam's (~50%):* the pair chase each other, so (ii) lifts continuity above the copy level and (iii) keeps
      reliance >= 30%.
  * **Registered reading (Cam):** if (ii) holds the code, the listener's re-learning drives the drift. If (ii)
    still drifts, the sender's own learning does it (through a leak or the token's credit). If (iii) loses
    reliance, listeners abandon an imperfect code. Anything else is reported.

- **RESULTS -- step B (2026-11-08).** Modal CPU (~$0.6), data `comm-toy` `9f8521d`, output
  `docs/data/toy_stepB_2026-11-08_analysis.txt` (registered script, unmodified).
  * **Fidelity.** The phase-1 regenerations are **bit-identical to the original T3 runs over updates 1-1,750** (all
    three seeds). The resumed as-T3 arm (i) first differs from the original at 1,751 by ~1e-6 (token entropy),
    float-level noise from the reset / imitation step running in a different process. It then diverges chaotically
    within ~10 updates (e.g. s141 listener deposits at 2,000: 1.59 vs 0.47 in the original). So arm (i) is a valid
    as-T3 continuation, not a bitwise replay, and **the post-reset dynamics are highly sensitive to tiny
    perturbations.** All three arms start from the identical snapshot, so the registered comparisons stand. (The
    local resume test was bit-identical; it had no imitation step between snapshot and resume.)
  * **Readouts at 2,000** (s140 / s141 / s142); copy level right after imitation at 1,750 (exact triple): 0.82 /
    0.78 / 0.56.
    - **(i) as T3:** continuity 0.069 / 0.081 / 0.168; reliance drop +67% / -2% / +1%; copy accuracy (per slot)
      0.23 / 0.10 / 0.02.
    - **(ii) listener frozen:** continuity 0.041 / 0.000 / 0.030; reliance +14% / -2% / +1%; copy 0.28 / 0.25 /
      0.02.
    - **(iii) stop-gradient:** continuity 0.090 / 0.000 / 0.169; reliance +55% / +6% / -3%; copy 0.16 / 0.10 /
      0.02.
    - Exact-triple copy accuracy at 2,000 is 0.000 in every arm and seed.
  * **Registered reading:** (ii) does **not** hold the code: continuity is above (i) in 0/3 seeds and reliance
    >= 30% in 0/3. So the drift is driven by **the sender's own learning**, not the listener's re-learning. (iii)
    makes no material difference (continuity above (i) in 2/3 by <= 0.02; reliance >= 30% in 1/3). **Both
    predictions failed** (mine: (ii) holds best; Cam's: (ii) above the copy level and (iii) keeps reliance).
  * **Reported as "anything else":**
    1. **Arm (ii) did not remove the forward coupling.** The frozen listener params are post-reset, and the message
       head is shared, so the frozen listener still broadcasts from the *new* head. The sender hears a wire unlike
       the elder era's, and its message head reads that wire (step A).
    2. **The head itself changes:** copy accuracy, measured on the elder's *fixed* (obs, token) inputs, fell from
       0.56-0.82 (exact) to 0.02-0.28 (per slot) in every arm. So the drift is in the weights, not only in the
       inputs.
    3. **The copy is overwritten within 250 updates in every arm**, while in T3 with the wire off the copied code
       held through every reset.
    CONJECTURED: the sender's message head is pushed by its own losses (token PG on its shared-reward-diluted
    advantage, VQ commitment toward codewords for z_e computed from the changed heard wire) once its inputs include
    a live wire. A wire-blind-from-the-start message head (proposed) would separate the input path from the
    credit path.

- **RESULTS -- build-order step 3, no assigned sender (2026-11-08): FAIL (PROX redirection 0/5).** Registered
  script, `docs/data/toy_step3_2026-11-08_analysis.txt`, data `comm-toy` `39e4acb` (all 10 runs complete, 2,000
  updates).
  * **PROX:** Crafts at the swapped fire by uninformed agents, control -> swap: 0.30 -> 0.28, 0.28 -> 0.31, 0.36 ->
    0.30, 0.29 -> 0.29, 0.28 -> 0.28 (ratio 0.84-1.12; no paired increase). Reliance drop +3% to +6%. MI of
    informed agents' tokens **1.99-2.00 bits** (PS makes the code informative). Informed fraction 0.17-0.21.
  * **ASSIGNED reference (rung 2 replicates again):** redirection ratios **25 / 44 / 33x**, reliance drop **71 / 73 /
    73%** (3/3).
  * PROX mean ratio 0.98 vs 0.5 x the ASSIGNED mean (16.9): not on a par.
  * **Not registered:** PROX deliveries with the wire on are 20.8 / 15.5 / 19.1 / 20.5 / 21.0 per world vs 14.7 /
    15.4 with it off, so the wire carries something useful, but not "which fire" in a form uninformed partners act
    on under the swap. CONJECTURED: on a 12 x 12 map, a radius-2 view finds the lit fire quickly (informed ~20% of
    the time), so the message adds little "where" information; the wire may carry timing or proximity
    information instead. Not tested.

- **RESULTS -- T4 check 3 (b)/(c) on the regenerated T4b seeds (2026-11-08): neither H1 nor H2 -> T5 not launched
  (per the ruling).** Data `comm-toy` `e61c23a`, `docs/data/toy_t4b_check3_2026-11-08.txt`.
  * **Regeneration fidelity:** s161 (on) and s164 (off) are **bit-identical** to the original T4b runs. s160 (on)
    and s163 (off) differ at the float level from updates 1 / 3 (~1e-6) and then diverge, so they are replicates,
    not replays. CONJECTURED cause: Modal CPU containers landing on hosts with different instruction sets (the
    same mechanism would explain step B's 1e-6 offset); not confirmed. s163's container also restarted once (the
    final complete attempt was used). **Regenerated s163 eroded to MI 0.0 / 0.91 / 0.38 at 2,000 (mean 0.43),
    where the original kept 1.29**, so T4b's "wire-off code survives" is not robust across replicates.
  * **(b) Q over all 64 tokens per slot, 500 sampled sender states,** sent-token top-Q share / Q spread (std over
    tokens):
    - wire-off s163: 0.248 / 2.08 at 1,500 -> **0.009 / 1.00** at 2,000;
    - wire-off s164: 0.241 / 1.97 -> **0.108 / 2.75**;
    - wire-on s160: 0.269 / 1.82 -> 0.001 / 3.61;
    - wire-on s161: 0.308 / 4.80 -> 0.555 / 6.23.
  * **(c) mean counterfactual advantage of the sent token:** wire-off +0.0000 / -0.0002 at 2,000 (+0.0000 /
    +0.0000 at 1,500); wire-on -0.0093 / +0.0184.
  * **Registered reading:**
    - **H1 (entrenchment)** needs the sent token to top Q in >= 80% of states in both wire-off seeds: measured
      0.9% and 10.8%, and the wire-off sent-token advantage is ~0. **Not supported.**
    - **H2 (slow decay)** needs wire-off MI still falling (check (a): flat for T4b) **and** a wire-off spread under
      a quarter of wire-on's (measured 1.88 / 4.92 = 0.38). **Not supported.**
    -> **"Anything else": reported; T5 is not launched.**

- **RESULTS -- real-network PS confirmation (2026-11-08): PRIMARY FAIL (1/2) as registered.** `comm-jit` `326c8cb`,
  A10G, seeds 50 / 51, 450 updates each, both complete; no halts (the update-2 apparatus check and the update-5 MI
  check, 1.83 bits vs 0.92, passed on both). Data `docs/data/confirm_PS5{0,1}_326c8cb.jsonl.gz`; output
  `docs/data/confirm_PS_2026-11-08_analysis.txt` (registered script, unmodified).
  * **Seed 51: PASS, strongly.** Redirection on the probes at 350 / 400 / 450 (30 pairs): Crafts at the swapped
    fire per world 2.12 -> **39.78 (18.7x)**, paired +37.65, SE 1.59. **Reliance rose steadily across probes:**
    +26 / +40 / +33 / +40 / +48 / +50 / +56 / **+61** / +53% (updates 50-450); movement Delta +0.05 to +0.40.
    Listener deliveries per world (training window) climbed from 2.4 to 5.2-5.9, above the final run's no-signal
    level (4.26). Sender deliveries never crashed (window minima >= 11.8 from update 150).
  * **Seed 50: FAIL.** A weaker channel formed early (redirection 1.5-2.0x and reliance 12-23% at probes 50-200).
    It faded by 250-300, and then **a sender crash** (window minimum sender deliveries 1.8 at 350 and 2.2 at 400;
    window mean 9.7 at 400) took the listener with it: deliveries 0.8 at probes 350 / 400. Over 350-450,
    redirection is 5.05 -> 5.56 (1.10x).
  * MI of sender tokens ~2.0 bits at every probe in both seeds (null p95 <= 0.10). Swap tokens were 100%
    in-distribution.
  * **Reading.** As registered, the confirmation fails (the bar needed both seeds). MEASURED: **seed 51 is the first
    real-network channel that listeners depend on and act on** (rung-2 behaviour, 18.7x redirection, 61% reliance
    at 400), with the same PS recipe that passed in the toy. Seed 50 shows the risk the averaging was meant to
    absorb: a sender crash-and-recover cycle that landed on the primary window. Per the roadmap, nothing is called
    a result before a replication passes. Next step is Cam's.

- **Cam's rulings (2026-11-08 evening).**
  1. Accepted as registered: step B (the sender's own learning drives the drift; both predictions failed), step 3
     FAIL 0/5, the T4 check (neither H1 nor H2), and the confirmation primary FAIL 1/2. Restart and regeneration
     disclosures accepted. Bit-identity across Modal hosts is no longer required (rule-6 snapshots remove the need
     to regenerate).
  2. **T5 dropped** (T4b's wire-off survival did not replicate).
  3. **C1, the wire-blind message head from the start** (the leading suspect is step A's forward coupling). Fresh
     seeds, cap $2.5, price probe first. Wire-blind = the sender's tokens cannot depend on what it hears by any path,
     including a shared trunk. Apparatus check before launch: token TV under random heard input is exactly 0; a
     mutant with one live wire row must fail it. **C1-T3** (T3 protocol, wire-on x3 / wire-off x2): the coupling is
     the destabiliser if, in >= 2 of 3 wire-on seeds, continuity across the first reset is >= 0.5 **and**
     exact-triple copy accuracy on the elder's inputs at 2,000 keeps >= half its post-imitation value. **C1-E**
     (erosion protocol, same counts): the rung-3 bar, unchanged. **Formation gate:** at 1,500 the wire-blind head
     must meet the P1 reliance bar in >= 2 of 3 wire-on seeds in each protocol; otherwise stop and report.
     Predictions first; Cam's (~55%): C1-T3 passes its reading, and C1-E still fails the rung-3 bar (erosion also
     tests credit).
  4. **Step 2: option 2.** It launches when C1 reads out: the wire-blind head in both arms if C1-T3 confirms the
     coupling, the normal head otherwise. Step 6 follows step 2.
  5. **Step 3:** follow-up waits for C1. A free check: how often the uninformed partner finds the lit fire on its
     own before a swap could matter, and how often the informed agent just delivers itself.
  6. **Confirmation:** seed 51 is recorded as the strongest positive evidence yet, not as a result. Free checks
     before any replication: a seed-50 post-mortem (does the 250-300 fade start with sender MI or listener
     reliance; before the 350-400 crash, the PS loss's share of the gradient, grad norm, KL, clip fraction, policy
     entropy, value loss and EV), and step A's random-heard-input test on the real net (seed 51 final; seed 50 near
     update 200). The replication (PS x3 + matched NOSIG, ~$24) waits for C1 and these checks, and for M to top up;
     no paid GPU launch until then.
  7. Spend: ~$8.4 left in the toy allowance; C1 ($2.5) + step 2 ($2.4) + step 6 ($1.7) = $6.6. Guard stays at
     $33.40.

- **REGISTRATION -- C1, the wire-blind message head from the start (before any run).** `comm-toy` `f6f574e`; analysis
  `scripts/analyze_c1.py`; launcher plan `c1` (Modal CPU, 2 cores / 4 GiB; cap $2.5; price probe = c1t3_on_s180
  alone first; ~$0.2 per run, 10 runs ~ $2.0).
  * **Wire-blind:** the message pathway (`gwt_comms_1` -> slot heads -> codebooks) is a feed-forward branch from the
    obs that shares nothing with the trunk. Its input has the heard-wire dims zeroed, for both roles, from update 0
    (the warm start's wire rows are simply ignored). The listener's *policy* still reads the wire through the trunk
    (`enc_0`).
  * **Apparatus check, passed before launch** (`--selftest-wireblind`): the sender's token distribution under
    random heard input vs recorded is **exactly** unchanged (max |dp| = 0.0) at both a trained code (PS0 final) and
    ORACLE0-toy. The one-live-row mutant changes it (max |dp| 0.42 / 0.0037) and fails, as required. The normal head
    changes its argmax in 43% / 14% of slots. The default path still reproduces PS0 bit for bit.
  * **C1-T3:** T3 protocol (PS 1.99 annealed over 1,000-1,500; sender / listener resets from 1,750; newborn
    imitation), **run to 2,000** (the readout update; later resets are not needed). Wire-on seeds 180-182, wire-off
    183 / 184.
  * **C1-E:** erosion protocol (wd 3e-4 on the message head from 1,500; 2,000 updates). Wire-on 185-187, wire-off
    188 / 189.
  * **Bars (Cam):**
    - **formation gate:** P1 reliance at 1,500 in >= 2 of 3 wire-on seeds per protocol, else stop and report;
    - **C1-T3 reading:** the coupling is the destabiliser if, in >= 2 of 3 wire-on seeds, continuity across the
      first reset (2,000 vs the 1,750 map) is >= 0.5 **and** exact-triple copy accuracy on the elder's inputs at
      2,000 is >= half its post-imitation value (same 4,096 sampled rows);
    - **C1-E:** the rung-3 bar (reliance at 2,000 in >= 2 of 3 wire-on; wire-off MI < 0.5 in both).
  * **Predictions (before launch).**
    - *Mine:* formation gate passes in both (~80%: PS builds the code, and listeners read it through the trunk).
      **C1-T3 confirms the coupling** (~60%). With the head's inputs identical to the elder era, the copy should
      hold as it did with the wire off in T3; the risk is that the sender's own token credit still overwrites it.
      **C1-E fails the rung-3 bar** (~65%): erosion also tests credit, and the diagnostic showed the credit carries
      no restoring direction.
    - *Cam's (~55%):* C1-T3 passes its reading; C1-E still fails the rung-3 bar.

- **RESULTS -- free checks (2026-11-08 evening).**
  * **Seed-50 post-mortem** (saved confirmation logs):
    - **The 250-300 fade starts with the listener, not the sender.** Sender MI stays 1.995-1.998 bits through every
      window, and so does the PS term (4.13 nats). Reliance fell from +16% (probe 200) to -2% (probe 250). Seed 50's
      listener per-attempt correctness never rose (0.12-0.15); seed 51's rose 0.17 -> 0.32.
    - **The crash (onset update 341; sender deliveries 21 -> 4 within 6 updates)** was preceded by rising
      **policy entropy** (window means 1.65 at 301-325, 1.87 at 326-350; 2.19 at 342) and a slight EV dip
      (1.000 -> 0.99). Token entropy and MI were unchanged.
    - **Not answerable from the logs:** the PS loss's share of the gradient, grad norm, KL, clip fraction and value
      loss were never written to the real-testbed records (`ppo_update` computes most of them; they were not
      emitted). Adding them is a free change before any replication.
  * **Step A's random-heard-input test on the real network** (`comm-jit` `--coupling-test`, one rollout, 4,096
    sender rows). Only *final* checkpoints were saved for the confirmation, so there is no seed-50 checkpoint near
    update 200; both finals were used. Replacing the sender's heard wire with random tokens changes its own token
    argmax in **97.6% (seed 51) and 94.6% (seed 50) of slots** (TV 0.98 / 0.95); zeroing it changes 99.7%. At the
    ORACLE0 warm start: 16.7% (TV 0.021). **On the real network, the trained sender code is almost entirely a
    function of (fire, what the partner just said)**, including in seed 51, whose channel works. The forward
    coupling exists, and is learned, on the real network too.
  * **Step 3's world** (saved PROX params at 2,000, 4 rollouts each, 3,700-5,100 delivered fire periods per seed):
    **96-98% of deliveries are by the agent that became informed first**, with a **median of 1 step** from becoming
    informed to delivering (seeing the fire at radius 2 means already being at it; the delivery radius is 1).
    Partners deliver 2-4% of the time and find the fire on their own beforehand in 6-13% of periods. **The world
    gives almost no reason to listen**, so per Cam's rule the redesign is the world, not the agents.

- **RESULTS -- C1, the wire-blind message head (2026-11-08): formation gate PASS (3/3 both protocols); C1-T3
  coupling CONFIRMED as the destabiliser (3/3); C1-E PASS -- the first pass of the rung-3 bar.** Registered script,
  `docs/data/toy_c1_2026-11-08_analysis.txt`, data `comm-toy` `09d16e4`. *Disclosed:* seed 180's container (the probe)
  restarted once; the final complete attempt was used (raw file kept). ~$2 Modal CPU.
  * **Formation (1,500):** C1-T3 drops +65 / +67 / +73%, listener deposits 5.1 / 7.9 / 9.3 vs NOSIG 2.3. C1-E +69 /
    +73 / +65%, 5.7 / 7.1 / 6.5 vs 2.1. MI 1.98-2.00. **A wire-blind head forms the code as well as the normal one.**
  * **C1-T3:** continuity across the first sender reset **0.868 / 0.957 / 0.853** (T3 with the normal head: 0.07 -
    0.17). Exact-triple copy accuracy post-imitation -> 2,000: 0.781 -> 0.500, 0.492 -> 0.417, 0.384 -> 0.309 (all
    >= half; T3: -> 0.000). Wire-off continuity 0.957 / 0.961. **Removing the forward coupling lets a copied code
    survive the reset.**
  * **C1-E (rung-3 bar):** wire-on reliance at 2,000 **+39%** (paired 2.03, SE 0.08; deliveries 5.27 vs NOSIG 2.50),
    **+73%** (3.81, SE 0.07; 5.48), +17% (fails); **wire-off MI 0.001 / 0.022** (eroded). **PASS (2/3, wire-off
    erodes).** With the coupling removed, listener use kept the channel alive through erosion while the unused
    code died. Secondary: wire-on MI at 2,000 is 0.18 / 0.41 / 0.03 (below 0.5). The code got sparser but stayed
    relied on.
  * **Predictions:** C1-T3 passes (mine ~60%, Cam's ~55%) -- right. C1-E fails (mine ~65%, Cam's) -- **wrong.**
  * **Not registered, reported:** in C1-T3, reliance at 2,000 is -4% / -15% / +2% despite continuity 0.85-0.96.
    The sender kept its mapping across the reset, but listeners were not relying on it at that checkpoint. Not
    explained yet.
  * **Reading:** the live wire's forward coupling (the message head reading the heard wire) is the active
    destabiliser behind T3's lost copies, and plausibly behind the erosion failures and the real network's
    collapse (step A on the real net: 95-98% token dependence on the heard wire). Rung 3 passes in the toy with a
    wire-blind head. This is the toy only; nothing is called a result before a replication. Per the ruling, step
    2 now launches with the wire-blind head in both arms.

- **Cam's rulings (2026-11-08, free checks).**
  1. All three accepted. Approved (free): add the PS loss's gradient share, grad norm, KL, clip fraction and value
     loss to the real testbed's logs, with the default path bit-identical. **Every future paid run saves a
     checkpoint every 50 updates.**
  2. The real-net coupling (95-98% vs 17% at ORACLE0) means the toy's suspect exists there too, and stronger. The
     replication waits for C1. If C1-T3 confirms the coupling (**it did, 3/3**), the replication gets a wire-blind
     message pathway (with its apparatus check) against the current pathway; Cam registers it.
  3. Seed 50 noted (the fade began with listeners who never learned to decode; the crash followed rising action
     entropy). No ruling until the new logs exist.
  4. **Step 3b, a redesign of the world:** a **lookout** -- a cell or small area far from all 4 fires. Whoever
     stands there sees which fire is lit; nobody else does, and no roles are assigned. The lookout-to-fire distance
     and the fire's lit duration are set (by a free calculation from movement speed) so that walking there yourself
     loses to telling a nearer partner. A value-of-information check comes first: LOOKOUT-ORACLE (the agent not at
     the lookout is fed the lit fire) vs NOSIG must give >= 1.5x deliveries; if not, retune the distances, not the
     agents. Arms: LOOKOUT x5, NOSIG x2, ASSIGNED x3 in the same world. Pass: redirection in >= 4 of 5 LOOKOUT at
     >= 0.5x the assigned mean. Report, don't gate, the share of time at the lookout. Priced with the draft; it waits
     for M's top-up if it doesn't fit after C1, step 2 and step 6.
  5. Rejected: making the informed agent unable to deliver (a role by rule; the lookout puts the pressure in the
     geography instead).

- **REGISTRATION -- build-order step 2, channel A/B (launches now per Cam's ruling; C1-T3 confirmed the coupling, so
  both arms use the wire-blind head).** `comm-toy` `ec4be03`; analysis `scripts/analyze_step2.py`; launcher plan
  `step2` (12 Modal CPU containers, ~$2.4).
  * **Base (both arms):** the replication's PS recipe (ORACLE0-toy warm start, wire-init 0.06, cost 0.45, c_ps 1.99
    **on**, local critic, 2,000 updates, eval at 1,000 and 2,000), **plus the wire-blind message head** (C1).
  * **S2_VQ (seeds 190-194):** today's channel (3 slots x 64 learned VQ codes, VQ loss 0.1).
  * **S2_SYM (seeds 195-199):** 3 symbols from a vocabulary of **8**, broadcast one-hot. Implemented as a
    codebook-distance policy over **fixed orthogonal codewords** c_k = 0.3 e_k (k < 8), with the other 56 rows pushed
    unreachably far. -||z - c_k||^2 / tau = (2 x 0.3 / 0.08) z_k + const, i.e. a linear symbol head (temperature tau
    / 0.6) on the same message pathway, and the broadcast is 0.3 x one-hot. No VQ loss, so the codewords never
    change. Everything downstream (the joint PPO ratio, the PS term, the swaps, MI) is unchanged.
  * **S2_NOSIG (seeds 200 / 201):** wire off (the NOSIG level).
  * **Apparatus self-test PASS** (`--selftest-sym`): probability on unreachable symbols 0.0; broadcasts are exactly
    0.3 x one-hot; the constant-codebook mutant is caught; after one real update the codebooks are bit-identical and
    the symbol head moved. The default path still reproduces PS0 bit for bit.
  * **Bars (as drafted):** SYM is **adopted** iff its reliance passes in >= 4 of 5 seeds **and** its mean deposit
    drop is >= VQ's mean - 0.10. Otherwise VQ stays; if both arms fail their own reliance bar, the A/B is
    uninformative. Redirection is co-reported (4 of 5). Secondary: MI, formation speed (first update with plug-in MI
    > 1 bit), listener deliveries, message entropy.

- **Done (free, Cam's item 1):** the real testbed (`comm-jit` `c242635`) now has `--log-diag` (PS gradient share,
  grad norm, approx. KL, post-update clip fraction, value / policy / VQ loss), computed in separate passes on a fixed
  2,048-row sample. **Training is bit-identical with and without it** (params after 2 updates compared byte for
  byte). `--ckpt-every 50` checkpoints every paid run. Smoke values: grad norm 1.60, PS share 0.33, KL 0.020, clip
  fraction 0.33.
- **Ready for the replication (free): a wire-blind message pathway on the real network** (`AgentNetworkJax
  wire_blind=1`: the heard-neighbour block of the message pathway's input is zeroed; the pathway shares nothing else
  with the trunk). **Apparatus check on seed 51's trained weights:** max |dp| of the token distribution under random
  input on all 6 neighbour slots = **0.000000**. The one-live-dim mutant gives 1.0 (caught); the normal pathway
  changes 97.6% of tokens. The gradient tests still pass (12/12).

- **RESULTS -- build-order step 2, channel A/B (2026-11-08): VQ STAYS.** Registered script,
  `docs/data/toy_step2_2026-11-08_analysis.txt`, data `comm-toy` `3723769` (all 12 runs complete; wire-blind head in
  both arms).
  * **S2_VQ:** reliance **5/5** (drop +71 / +71 / +71 / +67 / +91%; listener deliveries 6.8-9.5 vs NOSIG 3.1);
    redirection 5/5; MI 1.98-2.00; MI > 1 bit by update 8-9. **Rung 2 replicates again, now with the wire-blind
    head.**
  * **S2_SYM** (3 x 8 symbols): reliance **1/5**. Drops of +69 / +60 / +57 / +65% in four seeds and redirection 4/5:
    listeners do depend on the symbols. But their deliveries are 6.9 / 2.3 / 2.2 / 0.4 / 1.2, **below** the NOSIG
    level in four seeds. Seed 198 never formed a usable code (drop 0%, MI 1.33, message entropy 3.9). MI 1.33-1.99;
    MI > 1 bit by update 10-11. Mean drop +50% vs VQ's +74% (-0.10 margin not met).
  * **Reading:** in this toy, 3 x 8 one-hot symbols chosen as actions do not match the learned VQ wire: listeners
    rely on symbols but deliver less with them than with no channel. CONJECTURED (not tested): the fixed, low-norm
    one-hot inputs are harder for the listener to decode than learned codewords, or the symbol-policy temperature
    (tau / 0.6) is mis-sized. Per the ruling, **step 6 follows on the winning channel (VQ)**. Note for Cam: with 64
    codes per VQ slot, 16 (fire x material) meanings do **not** outnumber one slot's codes, which the step-6 design
    requires.

- **REGISTRATION -- build-order step 6, compositionality pilot (launches now: step 2 read out, winner VQ).**
  `comm-toy` `e48e98f`; analysis `scripts/analyze_step6.py`; launcher plan `step6` (5 Modal CPU containers, ~$1.7).
  * **World:** the target is a **(fire, material) pair**, 4 x 4 = 16 meanings. The sender sees the fire one-hot
    (need dims) and the material one-hot (in the 4 former noise dims; the obs width and warm start are unchanged).
    Craft is replaced by **4 Craft-material actions (5, 9, 10, 11)**; a delivery needs the active fire **and** the
    target material's action. The pair re-rolls to a different training pair on a delivery or after 96 steps.
    **Held out: pairs 1 = (fire 0, material 1) and 11 = (fire 2, material 3)** (one per fire family; fixed before
    running), never active in training (asserted every rollout).
  * **Channel: step 2's winner, VQ, with the wire-blind head**, and the **slot vocabulary cut to 4** (codes 4-63
    unreachable; codes 0-3 stay learned VQ codewords), so the 16 meanings outnumber one slot's codes. *Disclosed:*
    the draft specified the cut for symbols; it is applied to VQ here because the design requires meanings to
    outnumber one slot's codes, which 64-code VQ slots would not.
  * Base: the replication's PS recipe (PS on, labels = the 16 pairs), ORACLE0-toy warm start, wire-init 0.06,
    cost 0.45 (any of the 4 Craft actions when not delivering), **3,000 updates**, eval at 1,000 / 2,000 / 3,000.
    Seeds 210-214.
  * **Apparatus self-test PASS:** every delivery is at the active fire with the target material's action; material
    dims are present for informed rows only; no held-out pair is active. **The leak mutant trips the training
    assertion at update 1.** The default path still reproduces PS0 bit for bit.
  * **Gates (Cam):**
    1. topographic similarity at 3,000 above a 1,000-permutation null (p95) in >= 4 of 5 seeds;
    2. held-out generalisation: listener success per attempt (both parts right) above chance 1/16 (binomial p <
       0.01) **and** above a **shuffled-message null** (each listener hears another world's sender; two-proportion
       p < 0.01) in >= 3 of 5 seeds.
    PASS = both.

- **Cam's rulings (2026-11-08 night).** C1 accepted: C1-T3 confirms the coupling (3/3) and C1-E passes the rung-3 bar as
  registered (a registered pass, **not yet a result** until a replication passes). Free checks on C1 first:
  - C1-E's redirection at 2,000;
  - wire-on MI and reliance slopes over 1,800-2,000;
  - whether C1-T3's 2,000 probe came after a listener wire-row reset.

  Approved:
  - C1-E wire-on x3 continued under erosion to 3,000 (reliance bar at 3,000 in >= 2 of 3);
  - C1-T3 x3 continued to 2,750 (reliance at 2,250 and 2,750, after 250 updates of listener relearning, in >= 2 of
    3; continuity >= 0.8 across each reset), together capped at $0.6;
  - **a C1-E replication** (fresh seeds, wire-on x5 / wire-off x2, cap $1.5; pass = the reliance bar at 2,000 in
    >= 3 of 5, pooled mean drop >= 30%, wire-off MI < 0.5 in both; redirection reported);
  - **step 3b's value-of-information check** ($0.8): the non-lookout agent is fed the lit fire only while the other
    agent stands at the lookout; report occupancy.

  Step 2: VQ stays, SYM parked. Step 6's vocabulary cut accepted (pre-data, design-consistent). Step 3b layout
  accepted. Toy allowance $18; guard $36.40.

  North star: all four ideas agreed. When hearing reconnects, tie it to age, as songbirds do (learn, then
  crystallise; a trait of their nature, so M's OK). Order: lookout -> two predator kinds -> what x where. Build the
  dictionary and the "speak to them" test now. The culture test is drafted after the C1-E replication. Cam's own
  proposal: separate brains in the toy next (2, then 4 with rotating partners; Rita et al., ICLR 2022).
- **Cam (2026-11-08): M won't top up; use this account's remaining credit, then move to a new account.**
  - Check the real remaining credit first; guard at $41.0 metered (or $1.5 under the real limit if lower).
  - **The real-net replication is shrunk to fit:** wire-blind PS x2 on fresh seeds, cap $13, otherwise as registered
    (450 updates, `--log-diag`, `--ckpt-every 50`, the confirmation's probes / halts / primary / bar). Pass = primary
    in 2 of 2; 1 of 2 = partial (the third seed and NOSIG run on the next account). The final run's 4.26 is the
    historical NOSIG reference.
  - Toy items first (~$2.9), then the replication.
  - **Before any account switch, copy every checkpoint, snapshot and log off Modal.**

- **C1 free checks (Cam's item 2; $0, exploratory; `comm-toy` `86bd9c6`, `scripts/analyze_c1_free.py`, output
  `docs/data/c1_free/analysis_c1_free.txt`).** These are eval-only re-probes of the saved C1 actor params (local,
  ~30 s each).
  - **Re-probe validation:** controls and constructed swaps are bit-identical to the in-run probe. The empirical
    replacement triple is a different draw (the eval RNG is seeded with the update number, and in-run MI consumes it
    first). The re-probes reproduce the in-run 2,000 drops: C1-E 39 / 72 / 16% vs in-run 39 / 73 / 17%.
  - **(c) C1-T3's 2,000 probe came after the listener wire-row reset: yes, a probe artifact.** The final
    `evaluate(params, a.updates)` runs after the loop, and the loop's last step had already applied the 2,000
    listener reset (newborn `enc_0` wire rows). The u2000 params were saved before that reset.
    - Re-probed pre-reset at 2,000, **reliance passes in 3 of 3 wire-on seeds:** drop +67 / +69 / +73%, paired
      5.1 / 5.0 / 6.9 (SE 0.10-0.16). Listener deliveries 7.9 / 7.8 / 9.7 vs NOSIG 3.06. Redirection ok 3/3
      (crafts at T' 0.5-0.7 -> 18.6-23.2).
    - The in-run post-reset numbers were -4 / -15 / +2%.
    - The registered C1-T3 reading is unaffected. Continuity is recorded before the reset. `copy_acc` is emitted
      after it, but the listener reset touches only `enc_0`'s wire rows, which the wire-blind message pathway never
      reads.
  - **(a) C1-E redirection at 2,000 (in-run): 2 of 3.**
    - s185: crafts at T' 3.10 -> 15.39.
    - s186: 0.49 -> 15.67.
    - s187: 3.12 -> 3.87 (fails, as its reliance does).
  - **(b) C1-E wire-on slopes: the code is decaying in 2 of 3 seeds.**
    - Reliance (re-probes) at 1,500 / 1,750 / 2,000:
      - s185: 69 / 56 / 39%;
      - s186: 72 / 68 / 72% (stable);
      - s187: 66 / 53 / 16%.
    - Over 1,800-2,000, per 100 updates:
      - plug-in MI: s185 -0.020 (0.25 -> 0.22), s186 -0.034 (0.45 -> 0.40), s187 -0.057 (0.13 -> 0.04);
      - listener deliveries: s185 +0.12, s186 -0.15, s187 -0.24.
    - Wire-on MI(MM) at 2,000 is 0.18 / 0.41 / 0.03, so even the passing seeds sit below the 0.5-bit "eroded" line.
    - Per-slot sender MI is low while listeners still rely on the code. The wire carries the sampled tokens'
      codebook vectors, so per-step information is capped by the token MI. The likely reading is that the
      listener's GRU integrates a weak per-step signal over many steps, and the swap feeds it a misleading T' triple
      at every step. **Not measured yet:** the dictionary work computes the information carried in the whole triple.
  - **My prediction (registered before any continuation):** C1-E's 2,000 pass is a snapshot of a decaying code.
    - s185 crosses 30% by ~2,100-2,300; s187 is already below.
    - The 3,000 bar (>= 2 of 3) **fails** (~75%).
- **Item 3 cannot run as written: C1 saved actor params only, not full-state snapshots.** There is no optimizer,
  PopArt, environment or RNG state at 2,000. Options for Cam:
  - **(A) Faithful regeneration.** Same seeds, rerun from 0 in one process (deterministic; a different host can
    differ at the float level, as in step B), with extra eval points.
    - C1-T3 wire-on x3 to 2,750 with `--reset-until 2500`. With `_T3` as written, the 2,750 probe would come after
      the 2,750 sender reset: the same artifact as (c).
    - NOSIG level declared now as C1-T3 wire-off at 2,000 (3.06), or regenerate the wire-off pair too (+$0.55).
    - ~$0.83.
  - **(B) For C1-E: fold it into item 4.** Run the replication's 5 + 2 fresh seeds to 3,000 with evals at 2,000 /
    2,500. A mid-run eval leaves training bit-identical: tested locally, 60/60 train rows identical with vs without
    `--eval-at 30`. So the registered 2,000 readout is unchanged, and the 3,000 question gets 5 seeds instead of 3.
    About +$0.7 over item 4.
  - **(C) Cheap but confounded:** warm-restart from the u2000 actor params (fresh Adam moments, PopArt
    re-initialised, new environment state), ~$0.5. The optimizer restart perturbs exactly the slow drift under test.
    I don't recommend it.
  - **Recommendation:** A (T3, declared NOSIG level) + B (E) ~ $0.83 + $2.1 = $2.9, plus 3b's VOI check $0.8 =
    **$3.7** (vs $2.9 approved). This waits for the credit check and Cam.

- **RESULTS -- step 6, compositionality pilot (registered; `comm-toy` `e48e98f`; `scripts/analyze_step6.py`
  unmodified; data `docs/data/step6/`): FAIL.**
  - **Gates:**
    - Gate 1 (topographic similarity) 5/5: passes, but trivially.
    - Gate 2 (held-out generalisation) 0/5: success on the held-out pairs is 0.000-0.025 per attempt vs chance
      1/16, and equals the shuffled-message null (only s214 differs from the shuffled null, and it is still below
      chance).
  - **Why gate 1 is hollow:** the sender uses only **4-7 distinct messages for 14 meanings**. rho is identical at
    1,000 / 2,000 / 3,000 in every seed, so the code froze early. Meanings that share a fire share a message, which
    alone gives rho > 0.
  - **Diagnostic (not registered): the sender's token policy goes deterministic within 10-15 updates.** Token
    entropy < 0.01 nats from update 10 / 11 / 10 / 10 / 15. MI(token; pair) is 0.65-0.91 bits at that point and
    only 1.2-1.4 bits at 3,000, against log2 14 = 3.81 needed. Listener correct per attempt at the end: 0.34 /
    0.34 / 0.07 / 0.23 / 0.27.
  - **Comparison (free):** step-2 VQ and C1 (full vocabulary) start at 9.5 nats of sender token entropy
    (3 slots), fall to 0.8-1.7 by update 20 and **never** go below 0.01. Step 6 starts at **1.09 nats at update 1**,
    before any learning: the warm-started z_e already sits deep in single cells of the 4 retained codewords. The
    early collapse is therefore specific to step 6's vocabulary cut against the warm-start codebook.
  - **Two candidate causes, not separated yet:**
    - **(i) Codebook geometry.** Vocab 4 at tau 0.08 leaves no sampling exploration, so PS moves z_e across a cell
      boundary only rarely (MI 0.66 -> 1.25).
    - **(ii) The material enters through the old noise slots.** In COMP the material is written into O_NOISE,
      which carried pure Gaussian noise throughout ORACLE0 training. The warm-started pathway has no learned use for
      it, and a saturated softmax gives PS little gradient to build one.
    - Evidence on (ii): in s212 / s213 / s214 the 14 meanings map to exactly 4 messages, consistent with fire only
      (rho > 0). In s210 / s211, 5 / 7 messages: the material splits a fire's message at most occasionally.
  - The failure is upstream of compositionality: there is no complete code to compose.
  - **Candidates for a rerun (not run; Cam's call):**
    - for (i): a token temperature matched to the vocab-4 codebook geometry, or a token-entropy floor early;
    - for (ii): the material on fresh dims (not the old noise slots), or no warm start for the comp pathway.
    - Either way, with "distinct messages >= 12 of 14" as a precondition gate before compositionality is read.
  - Spend ~$0.65 (metered $24.13 -> $24.78; 5 x 3,000 updates; no restarts).
- **North star: dictionary + "speak to them" (Cam's item 9.3; exploratory, $0, local; `comm-toy` `1873439`
  `--speak-test`, `scripts/analyze_speak.py`; data `docs/data/speak/`).**
  - **Method.** Frozen saved actor params. The dictionary maps fire -> the sender's modal triple ("dictionary") or
    each slot's modal token ("slot dictionary"), built from 4 frozen control rollouts on their own keys.
  - We then "speak": the listener hears our word for X = T + s instead of its sender, over 10 paired episodes. It
    is compared with the control (real sender), the sender's own triples for X ("own words") and babble (uniform
    random triples).
  - Readouts: listener Crafts at X, and **specificity** = Crafts at X / Crafts at any fire. Specificity is needed
    because babble makes listeners Craft everywhere: raw counts under babble reach 10-20 per world.
  - "Understood" (descriptive): for every s in 1..3, dictionary Crafts at X >= 0.8x own words, specificity >= 0.5,
    and specificity >= babble + 0.25.
    - **Disclosure:** this is my own descriptive rule, **revised after the first pass**. The first version had only
      the count (>= 0.8x own words, babble < 0.25x). The babble counts (10-20 per world) showed that a count is not
      specific, so I added specificity and the rows were re-run with Crafts at any fire logged. No registered bar is
      involved.
    - **Not broken down by target fire:** fire 0's modal-triple purity is 0.1-0.8% in every checkpoint (shared warm
      start). The per-slot dictionary covers it, but an average over targets could hide one word that fails.
  - **Understood in 12 of 14 checkpoints:**
    - C1-T3 x3 (u2000, pre-reset);
    - step-2 VQ s190-193;
    - C1-E x3 at u1500;
    - C1-E s185 / s186 at u2000.
    - **Saying "X" sends listeners to X:** ~18-27 Crafts at X per world (control 0.4-0.8), specificity 0.73-0.80
      (babble 0.26-0.33). Our dictionary word works as well as the sender's own words; the per-slot dictionary
      works as well as the modal triple.
  - **Not understood:**
    - C1-E s187 u2000 (eroded: triple MI 0.12 bit; no condition moves listeners);
    - step-2 VQ s194, an odd listener: babble itself sends it to T+2 (57.5 Crafts, specificity 0.83). That is where
      the criterion fails, even though our "T+2" gives 89 Crafts at specificity 0.98. For T+1 / T+3, our words and
      its own words are specific (0.67 vs babble 0.07) but few (~4.9 Crafts).
  - **Explains C1-E's puzzle.** In the eroded C1-E seeds s185 / s186 at u2000:
    - per-slot MI is 0.0-0.54 and triple MI 0.57 / 0.63 bit;
    - **our dictionary works *better* than the sender's own words** (18-20 vs 14.5-15.6 Crafts at X; specificity
      0.57-0.62 vs 0.55-0.57 in s185, 0.79 vs 0.78 in s186).
    - Erosion degrades the *sender's* use of the words. The *listener* still understands the original vocabulary.
      Reliance survives because the sender still sometimes says the right word, and the listener integrates those
      uses over steps.
  - **Caveat:** the triples are diverse (363-4,076 distinct triples, modal-triple purity often < 1%) while each slot
    is nearly pure. The words are per-slot tokens, and the three slots are redundant copies, not a composition.

- **REGISTRATIONS -- this account's remaining runs (before any launch; Cam's night rulings). Launch waits for the
  verified remaining credit.**
  - **Code:**
    - `comm-toy` `1f8e51d` (launcher PINNED_SHA); `comm-jit` `c242635` (jit launcher PINNED_SHA; plan `replicate`).
    - Default toy path re-verified bit-identical to PS0 after the speak-test and lookout additions (30 updates,
      common keys).
  1. **C1-E replication (item 4), plan `c1rep`.**
     - Wire-blind head, erosion protocol exactly as C1-E. Fresh seeds: wire-on 230-234, wire-off 235 / 236.
       2,000 updates.
     - Analysis `scripts/analyze_c1rep.py`, registered: reliance as C1. **PASS = reliance at 2,000 in >= 3 of 5
       AND pooled drop >= 30%** (1 - sum swap / sum control over all 50 wire-on empirical pairs) **AND wire-off MI
       < 0.5 in both.** Redirection reported.
     - **Each run also saves a full-state snapshot at 2,000** (`testbed/toy/snap/c1rep_*_u2000.pkl`). If Cam
       approves extending to 3,000, the continuation resumes from the real state.
       - Checked locally: snapshot at 25 + resume to 40 reproduces a straight 40-update run bit for bit, training
         rows and final swap probe, under erosion + wire-blind.
       - The registered 2,000 readout is unaffected (the snapshot consumes no RNG).
     - Price ~$0.6-1.4 (step 6 metered ~$0.045 / 1,000 updates; C1's estimate was ~$0.1).
     - **My prediction:** given C1-E's decay (item 2), reliance at 2,000 passes in 3 of 5 (~45%) and the replication
       fails on the count (~55%). The pooled drop >= 30% is likely (~65%).
  2. **Step 3b value-of-information check (item 6), plan `s3b_voi`.**
     - World: G 24, fires at (3,3) (3,9) (9,3) (9,9), lookout Chebyshev 1 around (18,18), reroll 10, warm start
       ORACLE0, PS off, wire off in both arms.
     - LOOKOUT-ORACLE (`--lookout-oracle`: an agent is informed while it **or its partner** stands at the lookout)
       s220 / s221 vs NOSIG (informed only while standing there itself) s222 / s223. 2,000 updates.
     - **Apparatus** (`--selftest-lookout`): PASS for both arms. Geometry: lookout -> every fire 16 steps, cluster
       centre (6,6) -> every fire 4. The informed bit and the need dims are nonzero exactly where the predicate,
       recomputed from positions, says. The everyone-at-the-lookout mutant FAILS in both arms.
     - Analysis `scripts/analyze_step3b_voi.py`. Deliveries by either agent per world, mean over 1,801-2,000.
       **QUALIFIES iff ORACLE >= 1.5x NOSIG AND every ORACLE seed > every NOSIG seed AND ORACLE >= 0.5 per world.**
       - The last two conditions are **my additions; Cam can strike them.**
       - Why the floor: in a 20-update local smoke, both arms deliver ~0 per world, and the warm-start policy stands
         at the lookout in <= 0.1% of agent-steps. If neither arm learns the world, a 1.5x ratio of two near-zeros
         means nothing.
     - Occupancy reported (agent-steps at the lookout; world-steps with either agent there). Price ~$0.4-0.8.
     - **My prediction:** does not qualify at 2,000 (~60%). Discovering the lookout and holding a lookout / runner
       division of labour from a 0.1% start is a hard exploration problem. NOSIG stays near blind search.
  3. **Real-net replication, shrunk (Cam's message 2), plan `replicate`.**
     - The confirmation's recipe exactly (450 updates, tau 0.08, craft cost 0.1, c_ps 2.015, ORACLE0 warm start,
       apparatus check at 2, MI halt K = 5 / floor 0.92 / two-probe halt, empirical-swap probes every 50 x 10
       pairs), **plus the wire-blind message pathway (`--wire-blind 1`, apparatus PASS earlier), `--log-diag`, and
       `--ckpt-every 50`** (params to `testbed/comm_jit/ckpt/`).
     - Fresh seeds 52 / 53 (unused on the real net: not in the protocol, not on the volume).
     - Primary and analysis unchanged: `scripts/analyze_confirm.py` (redirection on probes 350 / 400 / 450,
       swap >= 2x control and paired > 2 SE). **PASS = primary in 2 of 2; 1 of 2 = partial** (the third seed and
       NOSIG on the next account; historical NOSIG reference 4.26).
     - **Price (from Modal's per-app billing report):** the confirmation's app cost **$11.26 for its two runs**
       (A10G $10.86, memory $0.32, CPU $0.08), so **$5.63 per run** including evals and checks. `--log-diag` adds
       un-jitted gradient passes inside `t_update` (unmeasured), which leaves ~15% headroom for two runs under $13.
     - **Price probe and go rule:**
       - `rep_PS52` runs alone until ~10 updates are logged.
       - Projected per run = $5.63 x (its mean t_update over updates 3-10 / 35.2 s, the confirmation's).
       - `rep_PS53` launches only if 2 x the projection <= $12.5, so both runs complete through the 450 probe:
         one total-metered guard firing near update 430 would kill both primary windows.
       - Otherwise I stop and put options to Cam (drop `--log-diag`, which the confirmation didn't have; or one seed).
         The guard does not decide.
     - Spend guard on the jit app at baseline + $13.
     - **My prediction:** primary 1 of 2 (~45%), 2 of 2 (~35%), 0 of 2 (~20%). Wire-blind removes the coupling but
       not the sender crash seen in seed 50.
  - **Budget arithmetic.** Metered $24.78 now, + toy (1 + 2) ~$1.0-2.2, + real net <= $13 = **~$38.8-40.0**, plus
    item 3 if approved (~$0.4-1.4). That leaves < $1-2 of slack under $41. The real limit is still unverified, so
    the guard stays where it is until it is.

- **Backup pass 1 (Cam's rule before any account switch), 2026-11-08 ~18:00.**
  - The whole `throng-runs` volume on `rapidcrisp` is copied to `~/throng-backup/rapidcrisp_throng-runs/testbed/`:
    895 MB, 285 files. Verified against the volume listing by name and size, 0 mismatches:
    - `comm_jit` 11, `params` 3 (including the real-net ORACLE0 warm start), `toy` 106, `toy/params` 162, `toy/snap` 3.
  - Egress within the free allowance.
  - **Pass 2 is required after the last run on this account** (c1rep snapshots, s3b params, real-net checkpoints).

- **Cam's rulings, Nov 9 (pasted by the user; M's decision included).**
  1. **Credit verified.** M reported $18 left at 21:50 with the meter at ~$24.3, so the limit is ~$42.3 (~$17.5 left
     at $24.78). The user read **$17.8 left** on the billing page on Nov 8 ~19:30 with the meter at $24.73, which
     agrees (limit ~$42.5). **Guard stays at $41.0 total metered**, restarted before each launch.
  2. **Free checks accepted.** C1-T3's ~0 was the post-reset probe; the pre-reset re-probe passes 3/3. C1-E's 2,000
     pass stands as registered, but in 2 of 3 seeds it is a decaying code: **rung 3 is not shown until the 3,000
     readout.**
  3. **Item 3: B approved, A deferred to the next account, C rejected.** The C1-E replication continues all 7 seeds to
     3,000. The 2,000 readout stays the registered primary.
     - **Registered bar at 3,000:** reliance in >= 3 of 5 wire-on seeds AND wire-off MI (Miller-Madow) < 0.5 bit in
       both. No pooled-drop term. NOSIG level = the wire-off mean over the 50 updates before 3,000. Redirection
       reported. Added to `analyze_c1rep.py`.
     - **Implementation (disclosed):** the 7 runs go **straight to 3,000** instead of 2,000 + resume. Evidence that this
       is the same experiment:
       - in `comm_toy.py`, `--updates` is used only as the loop bound and for the final eval;
       - local check: a 30-update run with `--eval-at 20` reproduces a 20-update run row for row
         (31/31 train / MI / swap rows identical up to update 20);
       - mid-run evals and snapshot + resume were already shown bit-identical.
     - The 2,000 full-state snapshot is still written. Eval at 1,500 / 2,000 / 2,500, final at 3,000. Params saved
       at 1,500 / 1,750 / 2,000 / 2,500 / 3,000.
  4. **Approved, free: the listener rows' share of the message-head gradient in C1-E** (u1500 and u2000, wire-on
     s185-187), plus its cosine with the sender rows' gradient. Registered before computing:
     - Gradient = the first-epoch training gradient of `total_loss` at the saved params on fresh rollouts (4
       rollouts, every minibatch of a random permutation, ratio = 1, pre-clip). Every term is a row-masked mean, so
       g_all = c_S + c_L exactly, with c_X = (X's row fraction) x the gradient with alive = X's rows. The split
       residual is reported. c_ps = 0 at both checkpoints under the erosion protocol.
     - Message head = the step-B (iii) key set (gwt_comms_1, head_signal_slot0-2, codebook_0-2). Also reported
       without the codebooks.
     - **Share = ||c_L|| / (||c_L|| + ||c_S||)**, which is bounded in [0, 1] even when the cosine is negative. Also
       reported: ||c_L||^2 / (||c_L||^2 + ||c_S||^2), cos(c_L, c_S), and the projection c_L . g_all / ||g_all||^2.
     - **PopArt stats are not in the actor-only saves.** They are fitted by OLS of the GAE returns on the raw value-head
       output, iterated 5x. Approximate, disclosed. Exact cross-check later on the c1rep u2000 full-state snapshots
       (which hold the PopArt stats): same tool, exact vs fitted.
     - **Trigger (Cam):** if the share >= 30%, register for the next account: C1-E with the message head trained by
       sender rows only (step B's (iii) flag), wire-on x3 and wire-off x2. I read "the share" as **>= 0.30 in at least
       2 of the 3 seeds at either checkpoint**; Cam can amend.
     - Tool: `comm_toy.py --grad-share` (eval-only; exits before training; the default path is untouched).
  5. **Speak test accepted as descriptive** (with the specificity disclosure). **It meets translation-track step 2's
     gate in the toy** (our word on par with the real sender's). Recorded: in the eroded C1-E seeds our dictionary word
     beats the sender's own (18-20 vs ~15 Crafts at X), so **erosion is on the production side**; the listener keeps
     the vocabulary.
  6. **Step 6 FAIL accepted. Rerun one arm on the next account:**
     - keep ORACLE0 for navigation;
     - re-initialise the message head and the material input rows;
     - set tau so the starting sender token entropy matches step 2's (~9.5 nats summed over slots, update 1);
     - **precondition gate:** >= 12 distinct messages (of 14 training meanings) at update 1,000 in >= 4 of 5 seeds,
       otherwise stop and report before reading compositionality.
  7. **3b VoI: my two added conditions accepted.** It runs on this account after the replication launches if the probe
     leaves room, otherwise on the next account. If it fails on occupancy, the next design gives agents a reason to
     pass by the lookout, not a bigger reward for information.
  8. **Real-net PS x2 (seeds 52 / 53) approved as planned, with the probe gate.** Order: real-net probe, then the C1-E
     replication, then VoI.
  9. **North star.**
     - Crystallization on the production side, tied to the message head's plasticity (hearing stays plastic), and
       learning-speed variety across agents: agreed. **M approved both traits as permanent parts of their nature:
       message-head plasticity that settles with age, and varied learning speeds across agents. Design them into the
       separate-brains stage** (after the toy repeat).
     - **Consequence to plan for (Cam):** with crystallization plus copying, wire-off codes will persist too (T3 showed
       copying alone keeps them), so the wire-off control stops discriminating. The bar moves to **reliance across
       generations, plus adapting when the world changes** (e.g. the fires move): a living code persists while it is
       useful and changes when the world does.
     - Order: the C1-E replication, then separate brains with rotating partners and varied learning speeds.

- **Real-net probe, first attempt (2026-11-08 19:34): out of GPU memory, ~$0.1.**
  - `rep_PS52` on c242635 crashed in update 1, **in `--log-diag`, not in training**: the PPO update completed
    (64 minibatches); the eager (un-jitted) gradient of the loss on the 2,048-row diag sample then exhausted the A10G
    (`RESOURCE_EXHAUSTED`, every allocator chunk in use, so not fragmentation).
  - **Apparently never run on the GPU before:** its verification (training bit-identical, smoke values) was recorded as
    free work, i.e. a local CPU run. A first-update GPU smoke of every new flag belongs in the config audit from now on.
  - **Fix (comm-jit 7366052, launcher re-pinned):** the same loss on the same sample, jitted once; the KL forward is
    jitted; an unused eager loss evaluation was removed. **Update-1 self-check:** the jitted vs the eager gradient on a
    256-row sub-sample, relative difference <= 1e-3, otherwise the run stops (exit 4). The training path is untouched.
  - A local CPU run of the real net was too slow for the laptop rule (> 10 min at update 1) and was stopped. The
    relaunched probe is the GPU test.

- **Real-net probe, second attempt (7366052): out of memory again, ~$0.1.** The update-1 self-check PASSED (jitted vs
  eager gradient on 256 rows: rel. diff 2.0e-5), but the jitted gradient on the full 2,048-row sample needs **one 15.3
  GiB buffer** (memory scales with rows: ~7.6 MB per row in this network; training's 512-row minibatches fit).
  - **Fix (comm-jit 80e3d6e, re-pinned): the diag gradient is the mean of the gradients on the sample's four 512-row
    chunks; the KL forward is chunked the same way.** **Definition change, disclosed:** the PS term is a batch
    statistic, so `ps_grad_share` is now the mean training-minibatch gradient's share (what the optimizer sees per
    step), not the 2,048-row gradient's. `grad_norm` is likewise the norm of the mean minibatch gradient. Neither is a
    bar. Training path untouched.
  - Cumulative cost of the two failed starts ~$0.2. **If the third attempt fails, I stop and put "drop --log-diag" to
    Cam** rather than iterate on paid GPU.

- **Item 4 result (free): the trigger fires.** `toy_out_modal/grad_share/analysis_grad_share.txt` (copy in
  `docs/data/grad_share/`). Listener rows' share of the C1-E message-head gradient, ||c_L|| / (||c_L|| + ||c_S||):

  | seed | u1500 | u1750 (extra) | u2000 | cos(c_L, c_S) at 1500 / 1750 / 2000 |
  |---|---|---|---|---|
  | s185 | 0.61 | 0.43 | 0.41 | -0.01 / -0.06 / -0.15 |
  | s186 | 0.63 | 0.45 | 0.57 | -0.03 / -0.32 / -0.22 |
  | s187 | 0.62 | 0.49 | 0.40 | +0.03 / +0.05 / -0.01 |

  - **>= 0.30 in 3/3 seeds at both registered checkpoints.** The split is exact (residual ~2e-7). Without the
    codebooks the shares are the same to 3 decimals: the listener-row gradient lands on gwt_comms_1 and the slot heads.
  - **Descriptive only:** listener rows contribute 0.7-1.7x the sender rows' gradient magnitude on the message head,
    cosine with the sender rows' gradient -0.32 to +0.05.
  - **Split-half noise check (exploratory, after the result; `splithalf.txt`):** c_L and c_S each recomputed from two
    independent halves (2 rollouts each). The halves barely agree: split-half cosine of c_L -0.36 to +0.41, of c_S
    -0.35 to +0.23, of g_all -0.07 to +0.29. **At this sample size the message-head gradient is noise-dominated on both
    sides**, so the share measures the relative size of the two sides' sampling noise, and a near-zero cosine is what
    independent noise gives. **No mechanism claim** ("the listener pushes against the sender") is supported. What
    stands: about half of the per-step random walk on the code-carrying weights comes from listener rows, whose tokens
    nobody reads under the wire-blind head. The stop-grad arm removes exactly that half; it remains a fair test.
  - Caveat: PopArt stats are fitted (actor-only saves). The exact cross-check on the c1rep u2000 snapshots (seeds
    230-234) validates the fitting method; it does not re-measure seeds 185-187.
  - **Registered for the next account (Cam's trigger):** C1-E with the message head trained by sender rows only (step
    B (iii): the MSGK keys take the sender-row gradient rescaled by the sender row fraction, i.e. exactly c_S), wire-on
    x3 / wire-off x2, fresh seeds, the C1-E protocol otherwise, the C1-E replication's 2,000 bar (and its 3,000 bar).
    **Code needed:** the (iii) flag currently runs only as a branch from a resumed snapshot (`--resume --branch
    stopgrad`); a from-scratch flag plus its apparatus check (listener-row message-head gradient = 0; mutant caught).

- **Real-net probe, third attempt (80e3d6e, app ap-IUr76MOVkalziEh1gJv8WC): running.** Diag self-check PASS (rel. diff
  2.0e-5), apparatus PASS at update 2, no OOM. **Analyse only `rep_PS52_80e3d6e.jsonl`** (the volume also holds the two
  failed starts' files).
  - **Go rule: PS53 NOT launched.** t_update over updates 3-10 = 39.5 s, plateau 39.7 s from update 10 (the
    confirmation: 35.2-35.5 s over the same windows), so the projection is $5.63 x 39.7 / 35.2 = **$6.35 per run; 2x =
    $12.7 > $12.5.** With the failed starts ($0.135 by the per-app billing report) option (a) totals ~$12.8 of Cam's $13.
  - Options put to Cam: (a) PS53 as configured (~$12.8 of $13; total metered ~$39 of $41); (b) PS53 without
    `--log-diag` (~$12.1): the same experiment, because the diag branch draws its own sample from
    `np.random.default_rng(u)`, calls pure jitted functions, and writes nothing back into params, optimizer, PopArt or
    any RNG that training uses; (c) PS53 dropped (PS52 alone = partial at best). **Recommend (b).**
- **C1-E replication launched** (plan `c1rep`, 7 runs straight to 3,000; pin 1f8e51d), after the probe, per Cam's order.
- **3b VoI launched** (plan `s3b_voi`, 4 runs). Room: metered $25.1 + PS52 rest ~$6.2 + c1rep ~$1.0 + PS53 if
  approved ~$6.35 + VoI ~$0.4 = ~$39 < $41.
- **If the Mac sleeps the local guard stops.** Worst case without it: the runs end on their own (PS52 projected ~$6.35;
  its function timeout is 8 h = ~$9; toy runs ~$0.05 per 1,000 updates), so metered stays < ~$36 without PS53.

- **Cam, Nov 9 early.**
  1. **PS53: option (b).** It launches now without `--log-diag`. PS52 keeps the diagnostics, enough for a crash
     post-mortem on one seed. Same registered experiment and bar (primary in 2/2 = PASS, 1/2 = partial).
  2. Accepted: the OOM fix and the `ps_grad_share` redefinition (not a bar); C1-E straight to 3,000; VoI launched.
  3. Grad share: the trigger fired (accepted); withdrawing the "opposing push" reading was right. **The stop-grad arm
     runs first on the next account**, with its from-scratch flag and **apparatus check: only sender rows send
     gradient into the message head, and a mutant that leaks one listener row must fail.**
  4. **Separate-brains stage:** if the code weights mostly random-walk, crystallization (message-head plasticity
     falling with age) damps that walk directly, and separate brains remove the listener half by construction. **Log
     gradient noise and code drift** so each trait's effect can be measured.
  5. **Next account, in order:**
     1. backup pass 2;
     2. move the spend guard into a small scheduled Modal function, so it doesn't depend on the Mac (check
        feasibility and price first);
     3. the stop-grad arm;
     4. C1-T3 to 2,750 (option A);
     5. the step-6 rerun;
     6. the 3b arms, if VoI qualifies;
     7. the third real-net seed plus NOSIG;
     8. a 2-minute real-net timing on an A100 vs the A10G (cost per run, future runs only).
  6. Each batch is analysed on landing with the registered scripts.
  - Launcher: `REPLICATE` adds `--log-diag` for seed 52 only.

- **Step 3b VoI result (registered analysis, `analyze_step3b_voi.py`; 4 runs complete, 2,000 updates each): DOES NOT
  QUALIFY.**
  - Deliveries per world at 2,000: ORACLE 0.00 / 0.00, NOSIG 0.00 / 0.00 (ratio 0.76; every-ORACLE > every-NOSIG
    false; floor false). `docs/data/s3b_voi/`.
  - **Two failures, not one** (descriptive, from the train rows):
    - **Occupancy at chance:** lookout agent-steps 0.015-0.016 at the end. The lookout is 9 of 576 cells (0.0156),
      so this is uniform wandering; no lookout behaviour emerged. The ORACLE arm is informed only 3% of the time
      (either agent at the lookout), so it cannot show value either.
    - **The base task collapsed:** Craft attempts fall from ~1-4 per world (updates 1-10) to ~0 by update 11-100 in
      all four runs, and deliveries stay ~0.005 per world throughout. With craft cost 0.45 and success rare in the
      24-grid, the warm-started policy learns not to Craft. Informed or not, nobody delivers.
  - **Reading for Cam's rule** ("if it fails on occupancy, give agents a reason to pass by the lookout"): it fails on
    occupancy, but a lookout reason alone would not rescue it, because informed agents don't deliver either. The next
    world design has to keep the base task alive (e.g. a lower craft cost in the 24-grid, or fires nearer the
    spawn area) *and* route agents past the lookout. That is Cam's design call. No 3b arms on this account.
  - Cost ~$0.35 (per-app billing report not yet posted).

- **Cam, Nov 9 (VoI follow-up).** (1) The export for M goes to M's Drive folder `My Drive/CascadeProjects/throng/for_m/`
  with a combined `for_m_all.json`. Built in `docs/data/for_m/` (+ `docs/data/for_m.zip`). **This session cannot
  write the synced Drive folder** (macOS denies access to `~/Library/CloudStorage`, "Operation not permitted"), so the
  user copies it. (2) and (3) below.
- **Culture tests (Cam, recorded):** toy seeds converge on the same words because they share the ORACLE0 start, though
  ORACLE0 itself has no code. A shared starting brain acts like a shared body that makes some words easier. **The
  separate-brains and culture tests need different starting weights**, or newborns' words will match elders' by
  default.
- **REGISTERED (before data), for the next account: step 3b VoI, retuned world (Cam: retune the world, not the
  agents).**
  - World: G 24, fires (3,3) (3,9) (9,3) (9,9), lookout Chebyshev 1 around (18,18), reroll 10, as before, plus:
    - **spawn box 1,1-11,11** (`--spawn-box 1,1,11,11`, new flag; start and respawn cells restricted to the fire
      cluster's region; 85 cells);
    - **craft cost 0.381 = half the blind-search break-even.**
  - **Free calculation** (`throng-toy/scripts/calc_s3b_world.py`; scripted agents in the exact world rules, 1,024
    worlds x 128 steps):
    - Blind searcher (tours the fires, one Craft at each): P(success per Craft) q = 0.220, so break-even
      **c\* = R q / (1 - q) = 2.7 x 0.220 / 0.780 = 0.762**.
    - At c = 0.381: blind net reward +48 per world per episode (11.9 deliveries); informed scripted 30.5 deliveries,
      2.56x blind.
    - Geometry rule kept: lookout to any fire 14 steps (+1 Craft) > reroll 10, so walking loses. A told partner in the
      spawn box needs 7.4 steps on average (max 16, so far corners can miss).
    - Every spawn cell is >= 12 steps from the lookout.
  - Arms as registered: LOOKOUT-ORACLE (informed while self or partner at the lookout) x2 vs NOSIG x2, 2,000 updates,
    ORACLE0 warm start, PS off, wire off. Analysis `analyze_step3b_voi.py`, with one extra condition.
  - **QUALIFIES iff ORACLE >= 1.5x NOSIG AND every ORACLE seed > every NOSIG seed AND ORACLE >= 0.5 per world AND
    (new, Cam) NOSIG >= 0.5 per world** (base-task floor; deliveries by either agent per world, mean over 1,801-2,000).
  - **Smoke gate before paying (<= 10 min, laptop):** both arms, 50 updates. **Pass iff mean Craft attempts per world
    over updates 41-50 >= 0.5x the mean over updates 1-10, in both arms.** Otherwise stop and report.
  - **Risks flagged before data:**
    - **Occupancy by chance is now ~0.** Every spawn cell is >= 12 steps from the lookout, so ORACLE gains only if
      agents learn to walk out. That is the real question, but a hard exploration problem.
    - **Warm-start navigation may not transfer to G 24.** The calculation shows the *old* VoI world was not over
      the blind break-even either (cost 0.45 vs c\* 0.78 with spawns anywhere), so its collapse was not the cost.
      Candidate cause: ORACLE0 learned on G 12, and the observation scales positions and fire offsets by G (pos / G,
      offset / (G/2)), so on G 24 every fire looks half as far. A free diagnostic (ORACLE arm, everyone informed,
      G 24 vs G 12, a few updates) follows and is reported as such; if navigation is broken, the remedy is Cam's call
      (it touches the observation, i.e. the body).

- **Retuned 3b world: registered smoke gate FAILS (laptop, $0); stopped as registered.**
  - Smoke (seeds 240 ORACLE / 241 NOSIG, 50 updates, the registered world): Craft attempts per world, updates 1-10 →
    41-50: ORACLE 0.31 → 0.00, NOSIG 0.38 → 0.00. Deliveries per world 0.04 → 0. The scripted blind searcher in the
    same world makes 11.9.
  - **Diagnostic (reported as such): the ORACLE0 warm start cannot navigate on G 24.** ORACLE arm (everyone always
    informed), seed 242, 3 updates, deliveries per world:
    - G 12 (the warm start's own world): 24.4 / 24.0 / 22.6;
    - G 12 with reroll 10: 23.8 / 23.1 / 22.1;
    - **G 24, same fire coordinates, spawn box: 0.12 / 0.03 / 0.00.**
  - **This is also the cause of the first VoI's collapse**, not the craft cost (the old world's blind break-even was
    0.78 > 0.45). ORACLE0 learned on G 12, and the observation scales positions and fire offsets by G (pos / G,
    offset / (G/2)), so on G 24 every fire looks half as far as it is.
  - Options for Cam (no 3b run until he picks):
    - **(a) A G 24 warm start:** train an ORACLE0-style navigator in the 3b world itself (ORACLE arm, PS off), ~1
      toy run, then the VoI on top. The agents learn their own world; the cleanest.
    - **(b) A constant observation scale** (positions and offsets divided by 12 on any grid): the world is unchanged,
      but the sensor changes and offsets beyond 6 exceed the trained range.
    - **(c) Shrink the layout into G 12:** impossible with the geometry rule (torus max 6 cells per axis; the lookout
      can't be 14+ steps from the fires).
    - Recommend (a). Its smoke gate is the same: Craft attempts don't collapse by update 50, and the ORACLE navigator
      delivers >= 0.5x the scripted informed level (30.5 per world) before the VoI starts.

- **Cam, Nov 9 (3b follow-up).** (1) No Drive copy needed; Cam read `for_m` from the repo with M's permission. (2) Option
  (a) approved: a G 24 navigator warm start. Gate: **navigator >= 0.5x scripted informed (>= 15.3 deliveries per world)
  and no Craft collapse by update 50.** Launch now only if the projected account total stays <= $40.0 metered,
  otherwise first on the next account. The VoI rerun on top goes to the next account either way. Break-even numbers
  and craft cost 0.381 accepted. (3) Design requirement (architecture section below). (4) Culture note acknowledged.
- **REGISTERED: the G 24 navigator** (plan `nav24`):
  - ORACLE0's own recipe moved to the 3b world: arm ORACLE (everyone always informed; no lookout flag), **from scratch
    (no warm start)**, PS off, G 24, fires (3,3) (3,9) (9,3) (9,9), spawn box 1,1-11,11, reroll 10, craft cost 0.381,
    seed 250, 2,000 updates (params auto-saved at 1,500 / 1,750 / 2,000).
  - **Gate:** (i) no Craft collapse by 50: mean Craft attempts per world over updates 41-50 >= 0.5x updates 1-10 (local
    smoke first, then the same rows in the paid run); (ii) **deliveries by both agents per world, mean over updates
    1,951-2,000, >= 15.3.** The saved u2000 params become the 3b warm start only if both hold.
  - Budget rule: launch only when the projection (metered + remaining real-net + remaining c1rep + ~$0.2) <= $40.0.
    At 21:03 it was ~$39.7, within the c1rep estimate's error, so the decision waits for c1rep to land (~21:50)
    and pin its cost.
- **Architecture requirement for our own world (W2+), Cam:** senses in **absolute local units with a limited
  range**, not scaled by grid size, so worlds can grow without breaking navigation. Option (b)'s direction long-term;
  no work now. (Root cause found in 3b: ORACLE0's pos / G and offset / (G/2) features made fires on G 24 look half
  as far.)

- **G 24 navigator: registered smoke gate (i) FAILS (laptop, $0). Not launched.**
  - Seed 250, from scratch, craft cost 0.381, 50 updates: Craft attempts near a fire per world 1.02 (updates 1-10) →
    0.03 (41-50); deliveries 0.24 → 0.01.
  - **Why:** a random beginner Crafts anywhere and pays 0.381 per failed Craft. On G 24 only 36 of 576 cells (6%) are
    next to a fire, versus 25% on G 12 where ORACLE0 learned, so the policy learns to stop crafting before it learns
    to navigate. The blind break-even (0.762) assumes a searcher that Crafts only at fires, which a beginner isn't.
  - **Exploratory smokes, same seed and world (after the gate failed; disclosed):**
    - cost 0: attempts 2.73 → 12.78, deliveries 0.55 → 2.16 (learning);
    - cost 0.1: attempts 1.62 → 3.30, deliveries 0.37 → 0.82 (learning).
  - **Proposal for Cam:** train the navigator at a **density-matched craft cost**: ORACLE0's 0.45 x (near-fire cell
    share G 24 / G 12 = 0.0625 / 0.25) = **0.11**. Same gates (no collapse by 50; >= 15.3 deliveries per world at
    2,000), then the VoI on top at 0.381 as accepted. Alternatively cost 0 for the navigator only. Next account
    (the gate failed, so nothing launches here).

- **Cam, Nov 9 (navigator).** Smoke FAIL and diagnosis accepted.
  - **REGISTERED for the next account: the G 24 navigator at the density-matched craft cost 0.11**, not 0 (which
    risks teaching craft-spam that then collapses at 0.381). Otherwise as the `nav24` registration: arm ORACLE, from
    scratch, PS off, G 24, the four fires, spawn box 1,1-11,11, reroll 10, seed 250, 2,000 updates. Gates unchanged:
    no Craft collapse by update 50 (local smoke first), and >= 15.3 deliveries per world (both agents, mean over
    1,951-2,000).
  - **The VoI on top stays at 0.381, with its own <= 10-minute smoke first.** That smoke must also show **no Craft
    collapse when the navigator moves from 0.11 to 0.381**. Same rule: mean Craft attempts per world over updates
    41-50 >= 0.5x updates 1-10, in both VoI arms, warm-started from the navigator's u2000 params. If it collapses,
    report before anything paid.

- **C1-E replication: RESULT (registered analysis `analyze_c1rep.py`; 7/7 runs complete, 3,000 train rows each, no
  restarts; `docs/data/c1rep/analysis_c1rep.txt`).**
  - **At 2,000 (the registered primary): FAIL.**
    - Reliance 2/5 (s231 +52%, s234 +69%; s230 +12%, s232 +13%, s233 +11%). The bar needs 3.
    - **Wire-off s236 MI 0.93** (>= 0.5; s235 0.001).
    - Pooled drop 37% (would pass), redirection 4/5.
    - My registered prediction was pass ~45%.
  - **At 3,000 (the registered continuation bar, Cam Nov 9): PASS.**
    - Reliance 3/5: s231 +80%, s232 +58%, s234 +51%; s230 +4%, s233 -1%.
    - Wire-off MI 0.001 / 0.133 (< 0.5 in both).
    - Redirection 3/5; pooled drop 47%.
  - **Per seed (descriptive), reliance drop at 1,500 / 2,000 / 2,500 / 3,000:**

    | seed | 1,500 | 2,000 | 2,500 | 3,000 | reading |
    |---|---|---|---|---|---|
    | s231 | +73 | +52 | +66 | +80 | held |
    | s234 | +70 | +69 | +45 | +51 | held |
    | s232 | +72 | +13 | +32 | +58 | **recovered** |
    | s230 | +76 | +12 | +5 | +4 | died |
    | s233 | +70 | +11 | -1 | -1 | died |

    Formation at 1,500: 5/5 reliance and redirection, MI ~2 bits.
  - **Reading.**
    - The registered primary fails. The C1-E 2,000 pass (3/3) does not replicate on fresh seeds.
    - Under the registered 3,000 bar, 3 of 5 seeds hold a code the listener relies on, 1,500 updates after PS was
      removed and with the erosion pressure still on. One of them (s232) recovered after nearly losing it.
    - **Two cautions before calling rung 3:**
      - The wire-off control discriminates only late: s236's PS-made code was still at 0.93 bits at 2,000 and
        decayed by 2,500.
      - At 3,000 the reliant seeds carry little sender MI (0.09-0.26 bits per slot, Miller-Madow) yet listeners lose
        51-80% of deliveries under the swap: a weak but consistently read code.
    - Rung 3 is Cam's call.
- **Grad-share PopArt cross-check (registered method validation; `docs/data/grad_share/xcheck.txt`):** c1rep u2000,
  seeds 230-234, exact PopArt (snapshot) vs fitted (OLS, the C1-E method).
  - **The fitted sigma is 9-12x too small** (16-20 vs 143-231).
  - The share still agrees within 0.19 (mean |diff| 0.08), and every exact share is >= 0.30 (0.37-0.58).
  - **So the C1-E 185-187 shares are approximate to about +-0.2, and the trigger stands.** The cosine is not robust to
    the fit (s231: exact -0.22, fitted +0.19), in line with the split-half finding.

- **Cam, Nov 9 ~02:40: C1-E replication ruling.**
  1. **Verdict: toy self-sustaining code MET, FRAGILE.** The u3000 readout decides, as agreed at 00:40. It passed
     at the minimum (reliance 3/5, pooled 47%, wire-off MI 0.001 / 0.13, redirection 3/5). Also recorded:
     - the u2000 primary FAILED (2/5), so the original C1-E pass at 2,000 does not replicate;
     - 2/5 seeds lost the code for good, so **a used code and silence are both stable end states**;
     - **this is not ladder rung 3**, which needs reliance across >= 3 generations of separate brains.
     - **New protocol rule: erosion tests read no earlier than 1,500 updates after PS ends** (s236 kept 0.93 bits
       through 500 erosion updates with no listener).
  2. **Free checks on the u3000 params** (laptop if each < 10 min, else Modal CPU; cap $0.30). Report-only except (a).
     - **(a) REGISTERED: same-spot swap control** on s231 / s232 / s234 (tool `comm_toy.py --same-spot`; analysis
       `analyze_same_spot.py`).
       - 10 pairs per seed (keys 10_000+k / 20_000+k, as the in-run probe).
       - The table is built per pair from the control rollout, as the in-run empirical swap.
       - **Cross-spot swap:** the listener hears a random triple the sender used for T' = T + 1, exactly the in-run
         probe; the empirical draw differs from the in-run one (disclosed before).
       - **Same-spot swap:** the same table, shift 0 (a random triple the sender used for the same lit spot T).
       - Drop = 1 - sum(swap deliveries) / sum(control deliveries) over the 10 pairs.
       - **The verdict is WITHDRAWN iff same-spot drop >= 0.5 x cross-spot drop in >= 2 of the 3 seeds.**
     - (b) Speak test at u3000 on the same three, as before.
     - (c) MI over all three slots jointly (plug-in and Miller-Madow), wire-on (s231 / s232 / s234) vs wire-off
       (s235 / s236) side by side; and MI restricted to steps before the listener's first Craft in each lit period.
       From the same control rollouts.
     - (d) Probe SEs for s232 at 2,000 / 2,500 / 3,000 (from the in-run swap rows).
     - (e) Export the s231 / s232 / s234 u3000 dictionaries to `docs/data/for_m/`.
     - (f) The original C1-E seeds have no u3000 readouts (they ran to 2,000), so there is no pooled count. No new
       runs.
  3. Grad-share cross-check accepted: the C1-E shares stand at +-0.2. **Cosines are dropped from future reports.**
  4. Spend on this account: nothing new beyond PS52 / PS53. Cam's projection is ~$38.4 at their finish; report if mine
     passes $40.5.
  5. **Next-account queue:** stop-grad moves up to right after the guard move.
     - Spec: wire-on x5 + wire-off x2 to 3,000, same protocol and bars as this replication.
     - **Adopt unless it does worse:** adopt iff >= 3/5 hold >= 30% reliance at both 2,500 and 3,000 (this
       baseline: 3/5) AND wire-off MI < 0.5 in both.
     - Price it from this replication's billed cost first; cap $1.5.
     - The result decides how the separate brains train their message heads.
  6. **Start now (code + unit tests only, laptop-sized): a registered design for the separate-brains toy.**
     - 4 brains with different starting weights: their own navigation warm starts, so no shared ORACLE0 word bias.
     - Rotating pairs, newborn copying, speech that settles with age, varied learning speeds.
     - Gates and a cost estimate. No paid runs until Cam signs off on the next account.

- **Free checks on the C1-E replication's u3000 params ($0, laptop; `docs/data/u3000_checks/`).**
  - **(a) Same-spot swap control (registered): the verdict STANDS** (0/3 seeds have same-spot drop >= 0.5x
    cross-spot).

    | seed | cross-spot drop (paired, SE) | same-spot drop (paired, SE) |
    |---|---|---|
    | s231 | +80% (4.45, 0.08) | +1% (0.06, 0.09) |
    | s232 | +58% (2.52, 0.07) | -1% (-0.04, 0.09) |
    | s234 | +49% (1.87, 0.06) | 0% (-0.01, 0.07) |

    Swapped triples differ from the original in >= 99.7% of steps in both modes. The listener reads which spot the
    message names, not merely whether it is an ordinary-looking message.
  - **(c) MI** (Miller-Madow, bits; 10 control rollouts, n = 81,920 sender steps):

    | | slots | joint (3 slots) | joint, steps before the listener's first Craft in the period |
    |---|---|---|---|
    | wire-on s231 | 0.05 / 0.00 / 0.70 | 0.79 | 0.81 |
    | wire-on s232 | 0.02 / 0.00 / 0.24 | 0.27 | 0.28 |
    | wire-on s234 | 0.20 / 0.08 / 0.20 | 0.23 | 0.22 |
    | wire-off s235 | 0.00 / 0.00 / 0.00 | 0.02 | 0.02 |
    | wire-off s236 | 0.05 / 0.19 / 0.15 | **0.25** | 0.24 |

    - **Explaining 0.09-0.26 bits per slot against 51-80% drops:**
      - (i) The per-slot mean hides concentration: s231's code sits in slot 3 (0.70 bits).
      - (ii) **The swap measures misdirection, not information.** A message for the wrong spot sends the listener
        there. With control deliveries only 3.8-5.6 against the NOSIG level 2.8, the code adds little, but a wrong
        message removes more than the code adds.
      - Restricting to steps before the listener's first Craft changes nothing (the information is not concentrated
        at decision moments).
    - **Caution for future bars: wire-off s236 keeps 0.25 bits jointly at 3,000**, as much as wire-on s232 / s234. Its
      per-slot mean (0.13) is under the 0.5 bar, but only reliance separates the arms, not MI.
  - **(b) Speak test at u3000:** our dictionary word steers listeners in all three (Crafts at X 5.6-17.9 vs control
    1.3-3.4) and equals or beats the sender's own word (s232 17.9 vs 7.6; s234 8.2 vs 5.0; s231 5.6-8.7 vs
    6.3-8.9). The descriptive "understood" rule passes 1/3 (s232): s231 fails on T+3, where babble is also specific
    (0.70); s234 is just under the 0.5 specificity line (0.42-0.50).
  - **(d) s232's recovery is real at the probe level.** Paired effect 0.51 (SE 0.11) → 1.32 (0.09) → 2.55 (0.07)
    deliveries per world at 2,000 / 2,500 / 3,000; steps of +0.81 (z 5.7) and +1.22 (z 10.4). The SEs are probe noise
    on one seed's params, not seed-level chance. The base also fell: control deliveries 10.2 at 1,500 → 3.9-4.4.
  - **(e)** Dictionaries exported to `docs/data/for_m/C1REP_s23{1,2,4}_u3000/` (README and `for_m_all.json` updated).
    The codes are diffuse (modal triple <= 1.4%, slot words 8-23%, read-back 4-95% by spot), and **each seed now uses
    its own tokens**: the shared ORACLE0-start words are gone.
  - **(f)** The original C1-E seeds ran to 2,000 only, so there is no u3000 pooled count.

- **Cam, Nov 9 ~02:55: free-check ruling.**
  1. (a) accepted: the same-spot control is clean (0/3); the listener reads which spot the message names.
  2. **The lead caution changes the verdict, pending one free check. REGISTERED (before computing):**
     - **Shuffle null for joint MI.** All 7 replication seeds at u3000, plus s236 at u2500. Same 10 control rollouts
       as the u3000 checks (keys 10_000+k / 20_000+k, n = 81,920 sender steps). Spot labels permuted 100x at the same
       N. Report the null mean and 95th percentile next to the Miller-Madow joint MI. Rationale: diffuse codes (modal
       triple <= 1.4%) over 64^3 triples can inflate MI beyond what Miller-Madow removes.
     - **Decision rule:** if s236's u3000 joint MI is <= its null 95th percentile, the control did its job and "met,
       fragile" stands. If s236 clears its null, the verdict becomes **"bar passed on the letter; the claim that use
       keeps the code alive is not shown."**
     - Either way: how far each wire-on survivor sits above its own null, and the joint MI of the dead wire-on seeds
       s230 / s233 at u3000.
     - Estimator applied: MM joint MI and plug-in, with the null computed with the same estimator on permuted
       labels. Shuffle-corrected MI = MI - null mean.
  3. **Protocol changes from now on:**
     - MI bars use **shuffle-corrected joint MI over all slots**, never the per-slot mean.
     - Reliance bars also require **a real gain: true-message deliveries >= NOSIG + 1.0 per world**, so misdirection
       alone can't pass.
     - An erosion test is valid only at an **erosion strength calibrated so that unused codes reliably die within the
       read window**.
  4. **Next account, new first toy item (before stop-grad): erosion calibration.**
     - Wire-off only. Start from the u1500 snapshots of s235 / s236 plus any other saved wire-off u1500 snapshot;
       regrow if fewer than 3 exist. (Today only u2000 full-state snapshots exist for s235 / s236, so **regrow is
       needed**: 3 wire-off seeds with `--snapshot-at 1500`.)
     - Message-head weight decay 3e-4 / 1e-3 / 3e-3, to u3000, shuffle-corrected joint MI every 250 updates.
     - **Registered pick:** the smallest strength at which every wire-off seed is below 0.05 bits shuffle-corrected
       joint MI by u2500.
     - Cap $1 after the 2-minute price probe.
     - **Then the rung-3 rerun at that strength:** C1 baseline wire-on x5, stop-grad wire-on x5, wire-off x3
       (stop-grad on).
       - Bars: reliance >= 30% at both u2500 and u3000 in >= 3/5 per arm; the gain bar above; wire-off below 0.05
         bits joint at u3000 in all three.
       - Adopt stop-grad unless it does worse than baseline. Price first; cap $3.
  5. **Stop-grad PS fix accepted:** the sender-row part at c_ps = 0, scaled; the PS gradient added unscaled.
     Apparatus check before any run:
     - the listener-row contribution to the message-head gradient is exactly 0;
     - the PS-term gradient on the message head is allclose to flag-off at update 1 (rtol 1e-4,
       atol 1e-6 x max|g|);
     - the old scaled-PS version must fail that check.
  6. (b), (d), (e) noted. **s232 is recorded as rising reliance on a weaker base (control 10.2 → ~4), not a rebuilt
     code.** The separate-brains design continues, code + tests only.

- **Joint-MI shuffle null: RESULT (registered rule applied; `docs/data/mi_null/analysis_mi_null.txt`; $0, laptop).**
  Miller-Madow joint MI over the 3 slots (same 10 control rollouts, N = 81,920) vs 100 spot-label permutations:

  | checkpoint | MM joint MI | null mean | null p95 | shuffle-corrected |
  |---|---|---|---|---|
  | wire-on s231 u3000 (survivor) | 0.787 | 0.122 | 0.126 | **0.665** |
  | wire-on s232 u3000 (survivor) | 0.266 | 0.029 | 0.031 | **0.237** |
  | wire-on s234 u3000 (survivor) | 0.225 | 0.013 | 0.014 | **0.212** |
  | wire-on s230 u3000 (dead) | 0.033 | 0.030 | 0.033 | 0.003 |
  | wire-on s233 u3000 (dead) | 0.131 | 0.102 | 0.105 | 0.029 |
  | wire-off s235 u3000 | 0.017 | 0.016 | 0.018 | 0.001 |
  | **wire-off s236 u3000** | **0.253** | 0.025 | **0.027** | **0.228** |
  | wire-off s236 u2500 | 0.485 | 0.007 | 0.008 | 0.478 |

  - The u3000 values for the 5 seeds in the earlier check reproduce exactly (same rollouts).
  - **Rule: s236's u3000 joint MI (0.253) clears its null p95 (0.027), so the verdict becomes "bar passed on the
    letter; the claim that use keeps the code alive is not shown."**
  - With no listener, s236 keeps 0.228 corrected bits, as much as survivors s232 (0.237) and s234 (0.212). Only
    s231 (0.665) is clearly above it. The erosion pressure (wd 3e-4) is too weak to remove an unused code by 3,000,
    so survival under use isn't separated from survival without use. Hence the erosion calibration first on the next
    account (Cam's item 4).
  - Dead wire-on seeds: s230 0.003 and s233 0.029 corrected (s233's raw MM 0.131 is mostly estimator bias, null mean
    0.102).
  - The diffuse-code inflation Cam suspected is real but small at this N: null means 0.007-0.122 MM (largest where the
    triples are most diverse, s231 / s233).

- **Stop-grad from scratch: built and apparatus-checked (comm-toy, laptop, $0).**
  - Flag `--msg-grad sender`. Every parameter takes the usual all-row gradient, except the message head (MSGK), which
    takes (sender-row fraction) x the sender-row gradient of the loss **at c_ps = 0**, plus the PS term's gradient
    **unscaled** (Cam's fix).
  - **Bug found by the check:** `total_loss` ignores its c_ps argument unless `--ps-anneal` is set (it then uses
    `--ps`). Added an explicit `ps_force` override (never set on the default path). The self-test asserts the
    protocol config (`--ps-anneal` on).
  - **Apparatus check `--selftest-sg2`: PASS** (ORACLE0 start, update-1 minibatch, c_ps 1.99, sender-row fraction
    0.52):
    - perturbing every listener row's advantage / return / value / log-prob / actions / tokens leaves the MSGK
      gradient **bit-identical**;
    - flag-off changes it, and the one-listener-row-leak mutant changes it;
    - the PS gradient on MSGK is allclose to flag-off (rtol 1e-4, atol 1e-6 x max|g|; norm ratio 1.0000);
    - **the old scaled-PS composition FAILS** (norm ratio 0.523 = the sender fraction).
  - **Default path bit-identical** to the committed code (12 updates, 19/19 rows). The flag changes training as
    intended.
  - Cost: 1.19x the default update time (laptop, sequential).
- **Prices for the next account** (from the replication's billed cost):
  - c1rep: $1.019 posted for 20:13-21:00 → ~$1.55 for 72 min, i.e. **~$0.22 per 3,000-update run** (~$0.074 per
    1,000 updates, evals included). Firm figure when the 21:00 hour posts.
  - Erosion calibration (regrow 3 wire-off seeds to 1,500 with `--snapshot-at 1500`, then 3 strengths x 3 seeds
    1,500 → 3,000): ~$1.3, over the $1 cap. **To fit: stop at u2500**, where the registered pick is read (~$1.0).
  - Rung-3 rerun (baseline x5 + stop-grad x5 + wire-off x3 with stop-grad, to 3,000): 5 x 0.22 + 8 x 0.22 x 1.19 =
    **~$3.2, over the $3 cap.** Options: wire-off x2, or stop at u3000 without the u2500 eval. Cam's call.
  - Stop-grad alone as first specified (x7): ~$1.85 vs its $1.5 cap; superseded by the rung-3 rerun plan.

- **DESIGN FOR SIGN-OFF (Cam item 6): the separate-brains toy. Code + unit tests only; no paid run until Cam signs
  off on the next account.**
  - **Built (comm-toy):**
    - `scripts/brains.py`: population mechanics as pure functions.
    - `tests/test_brains.py`: **11/11 pass**; each property is paired with a mutant that must fail it:
      - pairs are balanced (each ordered pair W / 12 times per update) and reshuffled every update;
      - the brain-aware forward equals each brain's own forward;
      - **gradients stay inside a brain** (brain-0 rows put exactly 0 on brains 1-3; a shared-brain mutant leaks);
      - the clip is per brain (a global clip would shrink the others);
      - the plasticity-by-age schedule and the per-brain learning speed are applied to the Adam *updates* (Adam ignores
        gradient scale), and a no-age-schedule mutant is detected;
      - vmapped per-brain Adam equals independent optimizers;
      - a newborn reset touches only its brain (parameters and Adam state);
      - imitation draws only from elder senders (never the newborn itself, a younger brain, or a listener row);
      - the message-head gradient rule ('all' / 'sender' rows).
    - Brain-aware forward = compute-all-brains-and-select. At 512 rows it costs 2.7x a plain forward + gradient
      (per-row vmap would cost 8.7x). Gradient isolation is exact.
    - Not yet wired into the training loop (the integration follows sign-off, with its own apparatus checks).
  - **Stage 0a: navigators (different starting weights; no ORACLE0 word bias).** 8 G 12 navigators by ORACLE0's own
    recipe (arm ORACLE, from scratch, PS off, craft cost 0.45, 1,500 updates), seeds 260-267: 4 for the founders, 4
    for newborns (a newborn always takes a navigator no living brain started from).
    - Gate N1: each navigator's deliveries per world over its last 50 updates >= 0.7x ORACLE0's (the same rule as the
      confirmation's warm-start check).
  - **Stage 0b: word-bias gate G0 (Cam's shared-body concern, tested directly).** The C1 recipe (wire-blind,
    PS formation, to 1,500) as isolated pairs: navigator A x 2 seeds, navigator B x 2 seeds.
    - Same-start pairs should share slot words: the positive control, as the ORACLE0 seeds did (3 of 4 fires
      identical).
    - **Pass iff different-start pairs agree on slot words no more than a fire-label-permutation null (95th
      percentile).**
    - If different starts still converge, the bias isn't from the start, and the culture test needs rethinking before
      it runs.
  - **Stage 1: the population.**
    - World: G 12, 4 fires, assigned sender / listener per pairing, wire-blind head.
    - **B = 4 brains, W = 48 worlds** (each of the 12 ordered pairs in 4 worlds, reshuffled every update).
    - **PS only for the founders' formation** (c_ps 1.99 annealed to 0 over 1,000-1,500, as C1). **Never for newborns.**
      Message-head weight decay from 1,500 at the **calibrated erosion strength** (next account's first item, so that
      unused codes reliably die).
    - **Generations:** lifetime 2,000 updates. Founders are replaced at 1,500 / 2,000 / 2,500 / 3,000 (staggered), then
      every 2,000, so every lineage slot turns over at 1,500-3,000, 3,500-5,000 and 5,500-7,000. **At 7,500 every
      living brain is generation 4 and none ever met PS.**
    - Newborns: a fresh navigator start and a fresh Adam state.
      - Copying: imitation of elder senders' (obs, token) pairs, message head only, during the sensitive period.
      - **Speech that settles with age:** message-head plasticity 1.0 for the first 1,000 updates of life, then linear to
        0.1 over 500; hearing stays plastic.
      - **Varied learning speeds:** a fixed per-lineage multiplier 0.5 / 0.75 / 1.0 / 1.5.
    - Message-head gradient rule per brain: `all` or `sender`, **set by the stop-grad result** on the next account. With
      rotating pairs each brain also listens, so its own listener rows would train its own message head unless `sender`.
      Separate brains alone don't remove that half.
    - Arms: POP (wire on) x3 seeds; POP-NOSIG (wire off) x2.
  - **Bars (registered for sign-off), at 7,500, all ordered pairs:**
    - **Rung 3 (primary):** in >= 2 of 3 POP seeds:
      - cross-spot reliance >= 30%;
      - **real gain:** true-message deliveries >= POP-NOSIG + 1.0 per world;
      - **same-spot control** drop < 0.5x cross-spot.
    - Code liveness: shuffle-corrected joint MI of POP-NOSIG < 0.05 bits at 7,500. If it fails, the erosion strength
      wasn't enough, and the primary is read only through reliance and gain.
    - Reported: which founder's words (if any) survive to generation 4; per brain, the agreement of its slot words with
      the population's.
  - **Adaptation (secondary; design question for Cam).** In this toy, moving the fires is transparent to the code: the
    observation gives every fire's offset by fire index, so a word for "fire k" still works after fire k moves.
    **Proposal:** reserve a 5th fire's dims from the start, never lit until 7,500, then lit like the others. Pass iff by
    9,000 listeners redirect to fire 5 when told (cross-spot swap on fire 5) in >= 2 of 3 seeds: a new word coined by
    generation-4 brains with no PS.
  - **Logged per brain, for each trait's effect (Cam Nov 9 item 4):** message-head gradient norm, its split-half
    cosine every 250 updates (gradient noise), message-head displacement per update, code drift (share of its modal
    slot tokens changed vs 250 updates earlier), age, generation, plasticity, learning-speed multiplier.
  - **Cost estimate** (toy billed rate $0.074 per 1,000 updates, evals included; population update ~1.6x a toy update
    from the 2.7x network factor and W 48 / 64; to be re-timed on the laptop after integration):
    - navigators 8 x 1,500 = ~$0.9;
    - G0: 4 x 1,500 = ~$0.45;
    - population: 9,000 updates x 1.6 x $0.074 / 1,000 = ~$1.07 per run, x5 = ~$5.3;
    - **total ~$6.7**, after the erosion calibration and the stop-grad decision.

- **Real-net replication (wire-blind PS x2, seeds 52 / 53): RESULT. PRIMARY PASS, 2/2** (registered
  `scripts/analyze_confirm.py`; `docs/data/realnet_rep/analysis_confirm_rep.txt`). Both runs completed 450 updates
  with no halts (apparatus at 2 and MI check at 5 passed in both).
  - Primary (probes 350 / 400 / 450, 30 pairs), listener Crafts at T' per world, control → swap:
    - **s52: 1.93 → 31.40 (x16.3), paired +29.47, SE 1.28;**
    - **s53: 2.52 → 21.66 (x8.6), paired +19.14, SE 2.44.**
  - Reliance (deposit drop under the swap) at 350 / 400 / 450: s52 +50 / +67 / +61%; s53 +34 / +36 / +61%. It rose
    across probes in both (from +10-16% at 50). MI ~2 bits throughout (null p95 <= 0.05).
  - **Descriptive caveats:**
    - **s53's probe 400 is degenerate:** control deposits 0.37 per world and Crafts at T' 0.35 → 2.58, against the
      training window's 5.74 listener deliveries. The pooled primary passes with it included. The cause is not
      investigated (a probe-rollout oddity or a transient policy state).
    - **Cam's new gain rule** (adopted after this was registered, so descriptive here): listener deliveries per world
      in the training window vs the historical NOSIG reference 4.26 + 1.0 = 5.26. s52 5.86 / 6.45 / 5.85 (passes at
      every primary probe). s53 5.57 / 5.74 / **3.35** (fails at 450, with a late dip; sender window minimum 9.3).
      There is no NOSIG arm on this account; the next account's third seed + NOSIG gives the real reference.
    - PS52 carries `--log-diag` (the chunked-diag definition), for post-mortems.
  - This is the real-net counterpart of the shared-brain code with the wire-blind fix: the code forms and is used
    with PS on (PS is never removed in this 450-update recipe). It is not an erosion or rung-3 result.
  - **Account spend final: $38.44 metered** (Cam's projection ~$38.4; the guard never fired and exited at 01:33
    with no live apps). Real net this account: two failed starts $0.135 + PS52 + PS53.
- **Backup pass 2 (Cam's rule before any account switch), 2026-11-09 ~01:40: VERIFIED.** The whole `throng-runs`
  volume was re-copied to `~/throng-backup/rapidcrisp_throng-runs/testbed/`: **373 files, 1.35 GB, 0 mismatches**
  by name and size (walked per directory; sizes are integers in the listing).
  - `params` 5 (incl. rep_PS52 / rep_PS53 finals), `comm_jit` 14, `comm_jit/ckpt` 18 (both seeds every 50),
    `toy` 117, `toy/params` 209, `toy/snap` 10 (incl. the c1rep u2000 snapshots).
  - Nothing remains only on Modal.

- **Cam, Nov 9 ~07:00: account close-out and next-account plan.**
  1. **Shuffle null accepted. Toy rung 3 = "bar passed on the letter; use keeping the code alive NOT SHOWN".**
     s236's decay (0.93 at u2000 → 0.48 at u2500 → 0.23 at u3000, roughly halving every 500 updates) is the
     unused-code clock at wd 3e-4; the calibration has to beat it.
  2. **REAL NET: rung 2 MET on the real network** (registered rule >= 2/3 seeds; 2/2 passed, so a third seed can't
     change it). Scope: formation + use with PS on, not erosion. Caveats recorded: s53's gain-rule dip (3.35 at
     u450) and the degenerate probe 400.
     - Probe-400 post-mortem: re-run that probe on the s53 u400 checkpoint with a new probe seed. Free only if it
       runs on the laptop in < 10 min, else next account (cap $0.5). Report only.
     - Third real-net seed + NOSIG, and the A100 timing: **DEFERRED** (the next stages run in the toy, then our own
       world).
  3. **Next account, in order (allowance $14, guard $15):**
     - **(a) Guard on Modal** as a scheduled function. M creates the token secret; M gets the exact steps; the agent
       never handles the token. Until it's live, the Mac guard runs as before.
     - **(b) Erosion calibration to u2500** as registered, cap $1.1. **The 3 wire-off seeds grow with stop-grad ON**
       (every later arm uses it). If no strength qualifies, report; don't extend.
     - **(c) Rung-3 rerun at the picked strength,** as registered: C1 x5, stop-grad x5, wire-off x3, fresh seeds,
       both readouts. **Cap $3.4**, all arms and the u2500 eval kept. The calibration seeds must not double as this
       control. If the picked strength leaves 0/5 survivors in BOTH wire-on arms, stop and report before (e).
     - **(d) Separate brains: navigators + G0 word-bias gate**, in parallel with (b), cap $1.4.
     - **(e) Separate-brains population runs after (c): APPROVED as designed, cap $6**, plus:
       - **control population:** the same design with the wire OFF and copying ON (copying alone could carry a code
         across generations). Bar: shuffle-corrected joint MI < 0.05 at the readout in every control seed;
       - message-head gradients follow (c): sender rows only, unless stop-grad does worse;
       - **fifth fire APPROVED as a registered secondary** (reported, not part of the rung-3 bar). Its offset slot is
         in the obs from update 0, it is never lit before 7,500, and PS never applies to it. Also report which age
         group coins its word (newborns in their sensitive period, or settled brains);
       - **ladder rung 3 is met only if the bars hold in gen-4 brains in >= 2/3 population seeds.**
     - **(f) Step-6 compositionality rerun** as ruled at 00:40 (re-init message head + material rows; tau for step-2's
       starting entropy; gate >= 12 distinct messages at 1,000 in >= 4/5). Price first, cap $1. Any time.
     - **DEFERRED:** C1-T3 to 2,750 (superseded by (e)); the 3b navigator / VoI (the G-scaled obs is a toy limit;
       rebuild the lookout test in our own world with absolute, limited-range senses).
  4. Accepted: the stop-grad build, its apparatus check, the ps_force fix, the population code and its 11 tests.
  - **Budget check (my estimates):** (b) ~$1.0 + (c) ~$3.2 + (d) navigators $0.9 + G0 $0.45 + (e) 5 runs ~$5.3 plus
    the control population (+2 runs ~$2.1) = ~$7.4 vs the $6 cap, so **(e) needs re-pricing or one fewer seed**, to
    be timed after integration + (f) ~$1 = ~$13.9 against the $14 allowance. (e) is the item to re-price first.

- **BILLING FINDING (Nov 9 ~07:10; Modal `billing summary --json`, rapidcrisp): credits -$30.00, billed cost
  $8.43**, metered $38.44.
  - At 19:33 on Nov 8 the summary showed credits = metered ($24.72), billed $0.00. So the account's credits were $30
    (it looks like the plan's monthly credit), and **$8.43 has been billed to the payment method**.
  - The "$17.8 left" / "~$42.3 limit" reading was a spending limit, not credit.
  - Spend stayed within Cam's $41.0 guard throughout; this is a fact for M, not a rule breach. The next account's
    allowance ($14, guard $15) should state whether it means credits or billed money.
- **(a) Guard on Modal: code ready, not deployed** (`scripts/modal_guard.py`; M's steps in `docs/GUARD_ON_MODAL.md`).
  - A scheduled function (every 2 min, 0.25 CPU) reads `modal billing summary --json` → `metered_cost`, lists live
    apps, and stops every app except itself when metered >= GUARD_CAP (default 15.0).
  - The CLI runs with only the secret's token (the container's own MODAL_* identity is dropped).
  - `::check` = a dry run that stops nothing.
  - The token lives only in M's Modal secret `throng-guard-token`.
  - Cost ~$0.03 / day.
  - Next account: the dry check first, then deploy. The Mac guard runs until the dry check passes.
- **Probe-400 post-mortem (Cam 2):** not laptop-feasible. On CPU a real-net rollout takes ~2-3 min (the M export:
  2 dictionary rollouts + 1 transcript rollout, with compile, in ~8.5 min), and the probe needs 20 rollouts (10
  pairs x control + swap). **Next account, cap $0.5.**

- **New account `roadtoagi111` (2026-11-09 ~02:10).**
  - The user set the profile in their own terminal; the agent never handled the token. A token had first been
    pasted into chat; the user was advised to revoke it and set a fresh one.
  - Verified: $0 metered, no apps; `throng-runs` volume created (empty). The toy warm start `toy_out/ORACLE0.msgpack`
    is in git, so toy runs need no upload. Real-net params stay in the backup (real-net work deferred).
  - Mac guard `~/throng-smoke/cap_guard_r2.sh` at CAP 15.0, started with the first launch, until the Modal guard
    is live (M's secret `throng-guard-token`).
  - **Nothing paid until Cam confirms whether the $14 allowance means credits only.**

- **New account: the user reports the workspace is "loaded with $42.5"**, the same figure as rapidcrisp before it
  billed past $30. Asked whether it is credit or a spending limit. **Cam's guard $15 is below $30 either way**, so the
  plan below is not expected to bill.
- **REGISTERED launch details, (b) erosion calibration and (d) navigators + G0** (toy launcher re-pinned to comm-toy
  `9c26a23`, which adds `--msg-grad sender`. The default path was verified bit-identical when that flag landed; the
  other additions since 1f8e51d are eval-only modes or off-by-default flags).
  - **(b) `ero_grow`:** 3 fresh wire-off seeds 270 / 271 / 272, the C1-E recipe with wire-blind and **stop-grad ON**, to
    1,500, full-state snapshot at 1,500.
    - Weight decay starts at **1,501** (not 1,500), so the snapshot is pre-erosion and every strength starts from the
      same state; disclosed, a 1-update shift.
    - **`ero_cal`:** each snapshot resumed at wd 3e-4 / 1e-3 / 3e-3 to 2,500 (9 runs), params saved at 1,750 / 2,000 /
      2,250 / 2,500.
    - **Shuffle-corrected joint MI every 250 updates is computed from those saved params on the laptop**
      (`comm_toy.py --same-spot --mi-null 100`, as for the u3000 checks; free, no in-run code).
    - **Pick (as registered):** the smallest strength at which every wire-off seed is below 0.05 bits by u2500. If none
      qualifies, report; don't extend. Cap $1.1 (estimate ~$0.7: NOSIG runs carry no swap evals).
  - **(d) `nav`:** 8 navigators, seeds 260-267, ORACLE0's own recipe (arm ORACLE, from scratch, craft cost 0.45, 1,500
    updates, wire-blind 0 as ORACLE0); final params to `testbed/toy/nav/`.
    - **Gate N1:** deliveries per world (both agents), mean over updates 1,451-1,500, >= 0.7x ORACLE0's 24.89 =
      **17.42**.
  - **(d) `g0`, after `nav`:** the C1 formation recipe to 1,500 (wire-blind, PS 1.99 annealed 1,000-1,500,
    wire-init 0.06, craft cost 0.45, `--msg-grad sender`) from navigator 260 (seeds 280 / 281) and navigator 261
    (seeds 282 / 283).
    - Analysis `analyze_g0.py` on the `--export-m` dictionaries of the u1500 params: agreement = share of the 12
      (fire, slot) cells with the same token.
    - **PASS iff the mean different-start agreement <= the 95th percentile of a fire-relabelling null** (4 cross pairs
      x 23 non-identity permutations). Same-start agreement is reported as the positive control.
    - Caps: nav + g0 together $1.4 (estimate ~$0.9).
  - Local smoke (laptop): grow → snapshot → resume at a different strength with saves; navigator → G0 warm start.
    All 4 chains run.
  - Guard: Mac guard `cap_guard_r2.sh` at **$15** until the Modal guard is live.

- **(b) grow done; (d) navigators done (roadtoagi111).**
  - `ero_grow`: 3/3 complete (1,500 updates, snapshots on the volume). Every wire-off seed formed a full code by 1,500
    (per-slot MI 1.99 in all three; c_ps annealed to 0). `ero_cal` (9 runs) launched ~02:37.
  - **`nav`: 8/8 PASS gate N1** (deliveries per world over the last 50 updates: 24.45 / 24.93 / 24.65 / 24.72 /
    25.34 / 22.48 / 24.66 / 24.97 vs 17.42; `docs/data/nav/`). Params in `testbed/toy/nav/`. **G0 (4 runs) launched
    ~02:40.**

- **Cam, Nov 9 ~07:45: billing and budget.**
  1. **From now on, allowances mean FREE CREDIT ONLY; nothing may be billed without M's explicit OK.** Guard cap =
     min(approved allowance, credit balance - $1). **The rapidcrisp $8.43 billed is recorded as Cam's planning error**
     (he treated the ~$42 spending limit as credit), not a rule breach.
  2. **(e) re-price:** the wire-off + copying control population also gives the NOSIG delivery baseline (wire-off
     listeners are no-signal listeners, as in c1rep), so there is no separate NOSIG population.
     - **My 5 runs were 3 POP + 2 POP-NOSIG.** In the registered design every newborn copies elders, so that NOSIG
       population already had copying ON: it *is* Cam's control. No design change; the ~$7.4 figure double-counted it.
  3. Probe-400 post-mortem: DEFERRED with the rest of the real net.
  4. Plan total ~$11.9 against $14. N1 (8/8) noted. Proceed: (b) pick and G0 by the registered rules, then (c).
- **Cam, Nov 9 ~07:50: own world (W2), spec first.** Code + tests only, no paid runs, in parallel with (b)-(f).
  `docs/OWN_WORLD_SPEC.md` for sign-off before any code beyond a prototype.
  - Requirements:
    - pure JAX, jit / vmap end to end, >= 100k agent-steps/s on one A10G (laptop CPU measured first);
    - **senses absolute, local, limited range** (a small window; no G-scaled positions);
    - **body and reward:** energy drains every step; food refills it; death at 0; reproduction at high energy;
      offspring inherit traits (learning speed, plasticity schedule) with mutation; **no task reward, a homeostatic
      reward** (Keramati & Gutkin 2014);
    - things worth talking about, staged behind flags: moving / depleting food patches; a lookout with a wide view;
      two predator kinds needing different escapes (the alarm-call test); facts with parts (kind x place);
    - the toy's wire (VQ, wire-blind message head, the stop-grad rule from (c)), with the swap, same-spot and speak
      probes ported.
  - **Prototype gates:** (1) a no-comm agent survives longer than a random one; (2) an ORACLE agent told where the
    food is lives >= 2x as long as a blind one (value of information); (3) steps/s measured. Build plan + cost to the
    first paid smoke.
- **Cam, Nov 9 ~07:55: budget raised.** M confirms the full ~$42 on this account is spendable.
  - **Guard raised to $41** (Mac guard restarted at 02:44, CAP 41.0).
  - Per-item caps are estimates: overruns up to 25% are fine without asking; anything more, tell Cam first.
  - The extra buys statistical power: **(c) wire-off x3 → x5; (e) 3 POP → 5 POP, 2 control → 3 control**, both
    re-priced before launch.
  - Keep ~$25 in reserve for the own-world prototype smoke and follow-ups.
  - **Re-price (estimates, $0.22 per 3,000-update toy run, stop-grad 1.19x):**
    - (c) C1 x5 + stop-grad x5 + wire-off x5 (stop-grad on) = 5 + 10 x 1.19 = 16.9 run-units = **~$3.7**;
    - (e) 8 population runs x ~$1.07 = **~$8.6**, to be re-timed after the population is wired in.

- **REGISTERED (before data): (c) rung-3 rerun launch details** (plan `rung3`; analysis `analyze_rung3.py`).
  - Fresh seeds: C1 baseline 290-294, stop-grad 295-299, wire-off 300-304 (stop-grad on).
  - The C1-E erosion protocol (erode-from 1,500) to 3,000 at the **picked weight decay** (env `RUNG3_WD`; the plan
    refuses to run without it). Evals at 1,500 / 2,000 / 2,500 + final 3,000; params saved at 1,500 / 1,750 / 2,000 /
    2,500 / 3,000.
  - **A seed HOLDS iff, at BOTH 2,500 and 3,000:**
    - reliance: drop >= 30%, paired > 2 SE, listener window >= the wire-off window mean (as C1 / c1rep);
    - **gain:** listener window >= wire-off mean + 1.0 per world.
  - **Arm PASS iff >= 3/5 hold. Wire-off bar:** shuffle-corrected joint MI < 0.05 at u3000 in all 5 (laptop
    `--mi-null` on the u3000 params).
  - **Stop-grad adopted unless (# stop-grad seeds holding) < (# baseline seeds holding).**
  - Note: the u2500 readout is 1,000 updates after PS ends, inside Cam's "read no earlier than 1,500 after PS"
    rule. Cam asked for both readouts here, and the calibrated strength is chosen so that unused codes die by 2,500;
    flagged, not changed.
  - Price: ~$3.7 (Cam's cap $3.4 + 25% = $4.25).

- **Cam, Nov 9 ~07:50: overnight mode (M asleep ~7 h).** Proceed (b) → (c) → (d) → (e) and (f) by the registered
  rules without waiting; the own-world spec and prototype code (code + tests) in parallel. **HOLD and wait for M if:**
  - a registered stop condition fires (e.g. (c) leaves 0/5 survivors in both wire-on arms);
  - **G0 fails** (hold (e));
  - a result needs a judgment call no registered rule covers;
  - **projected spend passes $25.**

  Leave a short morning summary for M: results against each bar, spend, and what's waiting on Cam.
- **Cam, Nov 9 ~08:00: own-world spec addendum (open-endedness).** The spec must leave room for all of these;
  prototype only (1), design hooks for the rest.
  1. **Generative physics, not a fixed object list:** materials are property vectors (heat, mass, nutrition,
     hardness, ...) with a small set of interaction rules (combine, burn, grow, decay, break). Products are materials
     again, so combinations compound. No named objects in any code path the agents see.
  2. Unbounded map: chunks generated on demand from a seed (hash-based), no edge; only nearby chunks simulated.
  3. World change by agents: place, store, build; changes persist.
  4. Channel flag for variable-length messages (symbol sequences with an end symbol), off for now.
  5. Drives: homeostatic energy, plus a curiosity drive behind a flag (reward = learning progress of the agent's own
     world model, not raw prediction error); inborn traits stay heritable ranges.
  6. Dreaming hook: each brain's world model trains on real data, and a sleep phase does policy updates inside it.
     Off until the rung-6 gates pass: it predicts real change, it beats no-dreaming, and no imagined action is ever
     executed.
  - Metrics to plan for: novelty (distinct material combinations per life); vocabulary in use; whether new words
    appear for new things without PS.

- **(f) step-6 rerun: code ready, launch HELD for Cam (judgment call; overnight rule).**
  - New flags (comm-toy): `--reinit-msg` re-initialises the message head (gwt_comms_1, head_signal_slot0-2) and enc_0's
    material input rows (O_NOISE..+4) after the ORACLE0 warm start; `--tau` overrides the token temperature. The
    default path is bit-identical (12 updates, 19/19 rows).
  - **The judgment call:** "tau so the starting token entropy matches step 2's". Step 2 started at 9.53 nats summed
    over 3 slots of 64 symbols; with step 6's 4-symbol vocabulary the maximum is 3 ln 4 = 4.16 nats, so the literal
    target is impossible.
  - Proposed reading: **match the fraction of maximum:** 9.53 / 12.48 = 0.764 → 3.18 nats.
  - Laptop calibration (update-1 summed sender entropy, `--comp --vq-vocab 4 --reinit-msg`): tau 0.08 → 0.65, 0.3 →
    2.15, 0.5 → 2.89, 0.6 → 3.12, 0.7 → 3.30, 1.0 → 3.63. **Proposed tau = 0.63.**
  - Otherwise as ruled: one arm, 5 seeds (fresh, 310-314), 3,000 updates; gate >= 12 distinct messages at 1,000 in
    >= 4 of 5 seeds, else stop before reading compositionality; then the step-6 analysis. Price ~$0.7-1.0, cap $1.
- **W2 prototype (laptop, code + tests):** `w2/env.py`, the world core (energy drain / eat / death / reproduction mask,
  food patches, egocentric absolute window, ORACLE offset, homeostatic reward). **6/6 tests pass**, including **the same
  local scene giving an identical observation at L = 64 and L = 256**.

- **(b) Erosion calibration: RESULT. Registered pick = weight decay 1e-3** (`analyze_erocal.py`;
  `docs/data/ero_cal/`). 9/9 runs complete. Shuffle-corrected joint MI (bits) of the wire-off seeds (stop-grad ON),
  from ~1.99 at u1500:

  | wd | s270 at 1,750 / 2,000 / 2,250 / 2,500 | s271 | s272 |
  |---|---|---|---|
  | 3e-4 | 0.955 / 0.515 / 0.127 / 0.009 | 0.883 / 0.025 / 0.025 / 0.003 | 1.008 / 0.340 / 0.199 / **0.143** |
  | **1e-3** | 0.245 / 0.000 / 0.000 / -0.001 | 0.227 / 0.002 / 0.000 / 0.000 | 0.072 / 0.002 / 0.000 / 0.001 |
  | 3e-3 | 0.000 throughout | 0.000 | 0.000 |

  - 3e-4 fails (s272 still at 0.143 at 2,500). **1e-3 is the smallest strength with every unused code < 0.05 by
    u2500** (in fact <= 0.002 by u2000). 3e-3 kills the code within 250 updates.
  - Cost: grow + calibration ~$0.6 (billing report to confirm).
  - **(c) launched at wd 1e-3** (`RUNG3_WD=1e-3`, plan `rung3`, 15 runs).

- **(e) Population: wired and apparatus-checked (laptop, $0); launch HELD on price (Cam's 25% overrun rule).**
  - `scripts/pop_toy.py` (comm-toy 5c205a0). The toy's world with B brains:
    - per-brain PPO / vmapped Adam / PopArt, per-brain clip;
    - the sender rule (sender-row gradient at c_ps = 0 x the sender fraction + PS unscaled, as `--msg-grad sender`);
    - founders-only PS (annealed 1,000-1,500); message-head weight decay from 1,500;
    - staggered newborns from navigators no living brain started from, with a fresh Adam / PopArt;
    - copying (cross-entropy on elder senders' tokens for their observations, message head only, during the sensitive
      period); plasticity by age; lineage learning speeds;
    - evals: cross-spot and same-spot empirical swaps with per-brain tables, per-brain words, token dumps.
  - **`--selftest`: PASS in all four configurations** (COMM / NOSIG x `--msg-grad sender` / `all`):
    - perturbing brain 0's rows leaves brains 1-3's gradients bit-identical and changes brain 0's;
    - under `sender`, perturbing listener rows leaves every message head's gradient bit-identical (under `all` it
      changes: the mutant has power);
    - imitation moves only the message head; the PS term is exactly 0 without founder rows;
    - NOSIG heard wire = 0.
    - Plus a 6-update end-to-end smoke with forced births.
  - **Price:** laptop 0.60 s per update at W 48 / T 128 / B 4, vs the toy's 0.21 s (2.8x, the compute-and-select
    factor). At the toy's billed rate, **~$1.9 per 9,000-update run; 5 POP + 3 control = ~$15** vs the $6 cap.
    Over by more than 25%, so **held for Cam.**
    - Options:
      - (i) shorter lives: 1,000-update lifetimes and a stagger of 250 reach generation 4 at ~4,000 updates, ~$0.85
        per run, ~$6.8 for 8;
      - (ii) 3 POP + 2 control at full length, ~$9.5;
      - (iii) a 2-minute L4 GPU timing probe (~$0.05), in case the small batched nets run cheaper per update on GPU.
    - **Projected account total if (e) ran as specified: ~$1.5 now + (c) ~$3.7 + G0 ~$0.3 + (e) ~$15 + (f) ~$1 =
      ~$21.5**, under the $25 hold line but not under (e)'s cap.

- **W2 prototype (laptop, $0; comm-toy 0df7a03).**
  - **Generative physics** `w2/physics.py`: materials as property vectors `[heat, mass, nutrition, hardness,
    moisture]`, five rules (combine, burn, grow, decay, break), products are materials. **5/5 tests:** closure,
    compounding (depth-2 materials the depth-1 set can't make), rule effects incl. mass conservation on break,
    jit / vmap, no object names in code.
  - **World core** `w2/env.py`: **6/6 tests**, incl. the same local scene giving an identical observation at L 64 and
    L 256.
  - **P2 premise (scripted, before learning):** first world (L 64, 6 patches sigma 2, drain 0.005): oracle / blind =
    1.20x, too much food to need telling. **Retuned the world (not the agents):** L 96, 6 patches sigma 1.0, drain
    0.008.
    - Mean lifespan of 3,000 steps (16 worlds x 64 agents): random 60.7, blind forager 187.3 (SE 15.5), oracle
      forager 994.8 (SE 41.6).
    - **Oracle / blind = 5.31x (P2 premise OK, >= 2x); blind / random = 3.09x** (room for P1).
  - **P3 throughput:** env + observation, laptop CPU, 64 worlds x 64 agents: **~7.9-9.8 million agent-steps/s**. The
    brains, not the world, will set the speed.
  - **Learned gates (laptop, `w2/learn.py`; a shared-brain PPO, MLP 2 x 128, homeostatic reward only, 400
    updates, 1 seed; frozen-policy lifespan test as the scripted one):**
    - **P1 PASS:** learned blind 645.3 (SE 36.6) vs random 60.7 (SE 0.2);
    - **P2 PASS:** learned oracle 1,512.9 (SE 44.3) = **2.34x** learned blind (>= 2x).
    - The learned blind forager beats the scripted one (187), so the learner finds a better foraging strategy.
    - Caveat: one seed, shared brain; per-agent brains (spec option A) are the next build step.
  - Next (laptop): per-agent brains + PPO for the learned P1 / P2. Then the 2-minute A10G smoke (~$0.3) after Cam's
    sign-off.

- **(d) G0 word-bias gate: RESULT, PASS** (`analyze_g0.py`; `docs/data/g0/`). 4/4 runs complete; codes formed by 1,500
  (per-slot MI 1.43-2.00 bits).
  - Slot-word agreement over the 12 (fire, slot) cells:
    - **same start (positive control): 280-281 0.500, 282-283 0.500;**
    - **different starts: 0.000 / 0.083 / 0.000 / 0.083, mean 0.042**;
    - fire-relabelling null mean 0.014, **p95 0.083**.
  - **PASS (0.042 <= 0.083).** Cam's shared-body effect is confirmed directly: two seeds from one navigator share half
    their slot words; seeds from different navigators share no more than chance. The separate-brains design (each
    newborn from a navigator no living brain started from) removes the bias. (e) is not held by G0, only by its price.

- **(e) re-price probe (Modal, ~$0.1; `scripts/modal_pop.py`; 12 updates at W 48 / T 128 / B 4):** mean t_update over
  updates 4-12: **2-core CPU 3.15 s; 8-core CPU 3.42 s (no gain); L4 GPU 6.18 s (slower).** The first combined probe's
  L4 leg was killed by my own client timeout during its image build; it was retried alone, detached.
  - At the toy's effective ~$0.18 per container-hour (c1rep billed), a 9,000-update run costs **~$1.4**, so **5 POP + 3
    control = ~$11.3** vs the $6 cap (over 25%; held for Cam). A 9,000-update run also takes ~7.9 h, past the toy
    launcher's 6 h function timeout; it needs a longer timeout.
  - **Option (i) shorter lives** (lifetime 1,000, stagger 250, sensitive period 500, settle 250; generation 4 at ~4,000
    updates): ~$0.63 per run, **~$5.0 for 8**, within the cap. A design change, so Cam's call.

- **(c) Rung-3 rerun at wd 1e-3: RESULT (registered `analyze_rung3.py`; `docs/data/rung3/`). 15/15 complete.**
  - **C1 baseline: FAIL, 2/5 hold** (reliance + gain at both u2500 and u3000): s290 (+46% / +49%, listener window
    4.91 / 5.17 vs gain bar 4.25 / 4.13) and s294 (+49% / +53%, 4.40 / 4.42). The other three show no reliance
    (drops -4 to +2%); s293's listener window collapsed to 0.44 at u2500.
  - **Stop-grad: FAIL, 0/5 hold.** Only s298 relies (+42% at u2500, +30% at u3000, missing the gain bar at 3,000:
    3.97 < 4.13). s297's listener window collapsed (0.13 / 0.35).
  - **Wire-off: PASS.** Shuffle-corrected joint MI at u3000: 0.002 / 0.000 / -0.000 / -0.000 / 0.001 (all < 0.05).
    **The calibrated erosion works: unused codes die, so the control now discriminates.** The NOSIG listener level is
    3.25 / 3.13.
  - **Stop-grad NOT adopted** (registered rule: 0 < 2). So the population's message-head rule is the all-rows default.
  - **The registered stop condition did NOT fire** (it needs 0/5 in BOTH wire-on arms; baseline has 2).
  - **Reading:** at an erosion strength that reliably kills an unused code, a used code survives to 3,000 in 2 of 5
    baseline seeds. That is below the 3/5 bar, so **the toy does not show that use keeps a code alive at this
    strength**. Where it does survive, it is real (strong reliance and gain with the control at zero).
    - Removing listener-row gradients from the message head made survival worse, not better (0/5 vs 2/5). This is
      against the "listener noise erodes the code" hypothesis; it is one comparison of 5 vs 5.
  - Next per plan: (e). It is held on price (Cam's call); not held by (c).

- **Overnight close (Nov 9 ~04:35):** nothing paid is running. Spend **$3.92 metered, all credit, $0 billed.**
  - Backup of `roadtoagi111` volume: 182 files, 99 MB, 0 mismatches (`~/throng-backup/roadtoagi111/`).
  - Holds for Cam: (e) price (~$11.3 as specified vs $6; ~$5.0 with shorter lives); (f) the tau reading (0.63);
    the own-world spec sign-off.
  - Lesson: a detached `modal run` whose entrypoint calls `.remote()` left the L4 app up with an idle container after
    it returned; stopped by hand. The Mac guard now matches all `throng-*` apps (it had missed `throng-pop`).
  - Morning summary for M: `docs/MORNING_SUMMARY_2026-11-09.md`.

- **Cam, Nov 9 ~14:45: morning rulings.**
  1. **(c) accepted. Toy rung 3 at calibrated erosion: FAIL** (baseline 2/5, stop-grad 0/5; the wire-off control at ~0
     bits now discriminates). Stop-grad not adopted; message-head rule = all rows.
     - **Verdict for the shared-network toy: use protects a code against erosion only sometimes.** Likely because the
       code is worth little here (listeners +1-3 deliveries over no signal), so the pressure to keep it is weak.
       **This question is no longer tested in the shared-network toy.**
     - The stop-grad direction (0/5 vs 2/5) is recorded as **weak evidence (p ~0.4) that the listener's gradient
       through the shared head helps rather than erodes.**
  2. **(e) population: LAUNCH** at the registered lifetimes (2,000), **5 POP + 3 control, cap $12.** Changes before
     launch:
     - **Erosion OFF:** turnover is the decay force (newborns start from navigators with no code; a code survives only
       if copied and kept).
     - **Primary (ladder rung 3), at u7500** (all gen 4, before fire 5), in >= 3/5 POP seeds:
       - reliance >= 30% with paired > 2 SE;
       - true-message deliveries >= control-population deliveries + 1.0;
       - same-spot control clean (same-spot drop < half the cross-spot drop).
     - **Secondary (use keeps it alive):** shuffle-corrected joint MI at u7500, POP median >= 2x the control median AND
       >= 0.2 bits above it; per seed and per generation (u1500 / 3500 / 5500 / 7500) in both arms.
     - **Fire 5:** redirection to fire 5 by u9000 in >= 3/5 POP seeds; report which age group coins its word.
     - Export one dictionary per generation per POP seed (word drift, for M).
     - Runtime ~8 h per run, past the 6 h timeout: raise the timeout, or chunk with checkpoint + resume (bit-identity
       verified first). Cam's prediction: primary pass ~45%.
  3. **(f) tau = 0.63 APPROVED** ("that's what I meant"). Launch, cap $1.
  4. Own world: Cam needs a <= 30-line summary of the spec's key choices in the next report.
     - **Brains: ONE PER AGENT.** W2 v1: 8 agents, B = 8, with copying and turnover from the population code.
     - **v1 = food + lookout only.** Predators next, behind a flag: two kinds with different escapes (one can't reach
       agents in cover cells, the other can't reach agents on high cells; the wrong escape gets caught). Kinds are
       property vectors, with no names.
     - **Size: the tuned prototype world** (P6, sigma 1.0, L96, drain 0.008), 8 agents spawned clustered, hearing range
       ~3x the view radius.
     - No paid W2 runs until Cam signs off on the summary.
  5. Housekeeping accepted. Budget: ~$4 spent of $41; (e) + (f) ~$13.
- **(f) launch details:** plan `step6r`, seeds 310-314, toy launcher re-pinned to comm-toy `bc63ba0` (adds `--tau` /
  `--reinit-msg`; default path bit-identical). Analysis: the precondition gate (>= 12 distinct messages at u1000 in
  >= 4/5, from the topsim rows) first, then `analyze_step6.py`.

- **REGISTERED (before launch): (e) population run details** (`scripts/modal_pop.py::population`, comm-toy
  `5c5b07a`; analysis `analyze_pop.py`).
  - **Seeds:** POP 320-324 (wire on), POPCTL 325-327 (wire off, copying on = the NOSIG baseline).
  - **Design:** 9,000 updates, B 4, W 48, founders' PS 1.99 annealed 1,000-1,500, **erosion OFF**, **msg-grad all**;
    replacements at 1,500 / 2,000 / 2,500 / 3,000, then every 2,000 per slot (all gen 4 at 7,500); sensitive period
    1,000, settle 500, floor 0.1; learning speeds 0.5 / 0.75 / 1.0 / 1.5; copying coefficient 1.0; newborns from
    navigators no living brain started from (pool 260-267).
  - **Fifth fire** at the grid centre (6,6): its offset (2 dims) and need (1 dim) are in the obs from update 0 (D 62).
    The navigators' first-layer weights are expanded with zero rows, so they are unchanged in function (apparatus:
    `expand_preserves_navigator`). Lit only from 7,500 (re-rolls over 5 fires from then). PS never touches it (PS ends
    at 1,500).
  - Evals (10 pairs each) at 1,500 / 3,500 / 5,500 / 7,500 / 9,000 + token dumps; brains saved at 7,500 / 9,000.
  - **Bars exactly as Cam ruled:**
    - primary at u7500, reliance >= 30% (paired > 2 SE) + true-message >= control-population + 1.0 (both from the
      probe's control rollouts) + same-spot drop < 0.5x cross, in >= 3/5;
    - secondary: shuffle-corrected joint MI (all brains' sender steps pooled; 100 fire-label permutations), POP
      median >= 2x control and >= +0.2 bits;
    - fire 5 at u9000: swap-to-fire-5 Crafts at fire 5 >= 2x control and paired > 2 SE in >= 3/5, plus the age groups.
  - **Apparatus `--selftest` with fire 5: PASS** in COMM and NOSIG (brain isolation, imitation on the message head only,
    PS exactly 0 without founders, navigator expansion function-preserving, fire-5 need reaching the message path,
    wire-off zero). A fire-5 end-to-end smoke passed.
  - **Runtime:** ~8 h per run on 2-CPU containers; function timeout raised to 12 h (Cam's option). **Price ~$8-11.3**
    (cap $12).

- **Cam, Nov 9 ~17:50: W2 v1 SIGNED OFF**, with three changes before the first paid smoke. (e) / (f) launches accepted
  (the zero-row navigator expansion + its identical-output selftest is the right way); (f)'s gate is read first, as
  registered.
  1. **Aligned interests: inclusive-fitness reward** r_i = own drive reduction + k x mean drive reduction of living kin.
     - k = relatedness: parent / offspring / sibling 0.5; the founders' cluster 0.5 at the start; tracked by lineage.
     - Nothing is rewarded for messages.
     - Behind a flag, default on; the k = 0 arm is the control.
  2. **Founding:** PS for founders only, annealed as in the toy, then off for everyone born after. Founding without PS
     is a later stretch goal.
  3. **Reproduction vs the setpoint:** choose between triggering at the setpoint and a one-sided drive. The smoke
     reports births per 1,000 steps; target: every slot turns over at least once per ~3 lifetimes.
  - Newborns need **W2 navigators** (independent seeds, learned in W2 at k = 0, no comm), with a gate like N1 (>= 0.7x
    the best one's lifespan).
  - Approved next: per-agent brains + PPO on the laptop; then the first paid smoke (2-min A10G timing + ~10-min no-comm
    run), cap $0.5; then a registered plan for the first communication run (k on vs k = 0, PS for founders, swap /
    same-spot / joint-MI probes, food location as the thing worth saying), for sign-off, with its price.
  - **Choice (3): reproduction triggered at the setpoint**: E >= 0.8 held for 50 consecutive steps; the parent pays 0.3;
    the newborn starts at 0.5.
    - Why not a one-sided drive: the symmetric Keramati-Gutkin drive stays as published, and it penalises
      over-eating. With rival food patches, a one-sided drive would make hoarding free.
    - Risk: agents could learn to hover just under 0.8 to avoid paying for reproduction. Inclusive fitness counts
      the offspring's drive reductions (k 0.5), which works against that, and the smoke's births-per-1,000-steps
      readout will show it. If births fall short of the turnover target, the fallback is the one-sided drive.

- **Incident (Nov 9 ~12:54): a network drop on the Mac stopped (e) and (f) mid-run.**
  - The `modal run --detach` clients died with `[Errno 8] nodename nor servname provided`. Modal's detached mode keeps
    only the last-triggered function alive, so both apps were stopped at ~12:59. The Mac guard also exited.
  - Lost: the 8 population runs ~45 min in (~$0.8); step-6 rerun seeds 311-314 partway. **Step-6 seed 310 had
    completed** (its JSONL is saved).
  - **Fix: deploy the apps and spawn each job** (`scripts/spawn_jobs.py`), so runs no longer depend on the Mac's
    connection. Results go to the volume.
  - Relaunched 13:36: the 8 population runs (same registered args and seeds), step-6 seeds 311-314. s310 is kept:
    same code, config and pin.
  - Spend at relaunch $5.35 (all credit). (e) with the lost partial: ~$12.1 vs cap $12, inside the 25% allowance.
  - The Mac guard still depends on the Mac. The Modal guard (waiting on M's secret) removes that.

- **W2 after sign-off (laptop, $0; comm-toy).**
  - `w2/env.py`: setpoint reproduction (E >= 0.8 held 50 steps, parent pays 0.3, newborn at 0.5), lineage relatedness
    (founders 0.5; parent / offspring / sibling 0.5; others 0.5 x the parent's; the dead leave the table), and the
    inclusive-fitness reward flag (own drive reduction + mean over living kin of relatedness x theirs). **14/14 tests**,
    incl. the k = 0 control equalling own reward.
  - **W2 navigators** (`w2/navigators.py`; blind, k = 0, no comm, seeds 1000-1007, 400 updates each). Frozen-policy
    lifespans 653 / 540 / 549 / 623 / 599 / 754 / 605 / 627. **Gate (>= 0.7x best 754 = 527): 8/8 pass.**
  - **Per-agent brains + PPO** (`w2/agents.py`): one MLP per agent slot, own Adam, W replicate worlds vmapped.
    - A newborn's slot is reset inside the rollout to a navigator no living agent of its world started from, and its
      Adam is reset.
    - Each brain trains only on its current individual's rows.
    - Founders spawn clustered; extinct worlds are re-seeded (counted).
  - **Laptop runs** (8 worlds x 8 agents, T 256, 200 updates, seed 1):

    | arm | births per 1,000 steps per world, by quintile | alive / 8 | extinctions |
    |---|---|---|---|
    | inclusive | 4.43 / 4.68 / 4.92 / 4.88 / 4.86 | 6.7 | 9 (all in the first 40 updates) |
    | k = 0 | 4.65 / 4.77 / 4.72 / 4.77 / 5.02 | 6.7 | 9 (first 40) |

    - **Turnover:** ~0.61 births per slot per 1,000 steps, i.e. one per ~1,630 steps. Mean lifespan ~1,370 steps (6.7
      alive / 4.9 deaths per 1,000 steps), so every slot turns over about **once per ~1.2 lifetimes. Cam's target (at
      least once per ~3 lifetimes) is met.** Agents do not avoid reproduction at the setpoint.
    - No inclusive vs k = 0 difference yet over 200 updates (no comm; kin rarely meet in this short run).
    - 0.35 s per update on the laptop (~47k agent-steps/s with learning).

- **W2 first paid smoke (A10G, deployed app `throng-w2`, spawned; Cam cap $0.5): DONE.**
  - **Timing:** 64 worlds x 8 agents, T 256, per-agent PPO: **0.19 s per update = ~690k agent-steps/s with learning**
    (target >= 100k).
  - **No-comm run** (120 updates, inclusive on): births per 1,000 steps per world 4.78 / 4.63 / 4.81 / 4.70 / 4.96 by
    quintile. Extinctions 76 / 0 / 0 / 0 / 0 (all in the first 24 updates, while the navigator-start agents learn to
    reproduce). Alive 6.7 / 8. The turnover target holds on the GPU too.
  - Cost: well under $0.5 (it ran ~1 min of A10G plus image build; the per-app figure follows).
- **DRAFT for Cam's sign-off: the first W2 communication run** (`docs/W2_COMM_RUN_PLAN.md`).

- **Cam, Nov 9 ~20:15: W2 comm-run ruling.**
  - Accepted: setpoint reproduction (the fallback is fine), lineage relatedness, the kin flag, 8/8 W2 navigators, the
    per-agent trainer, the paid smoke, deploy + spawn.
  - **The guard is still Mac-only while runs now outlive the Mac,** so the Modal guard is M's priority. Until it's
    live, **keep every spawned job's timeout tight.**
  - **FOUNDING PHASE APPROVED,** with two changes:
    1. the energy floor is near zero (0.05), so hunger and food still matter during founding;
    2. **PS in its generic form only** (message entropy across states up, entropy given the speaker's own observation
       down, as in the toy), never MI with a variable we pick. **Food direction is a READOUT, not a target.** Also
       report MI with other candidates (nearest-kin direction, own energy, at-lookout), to see what they choose to
       talk about.
  - **The bigger problem: learning per life.** ~1,400 steps of own data (~5-22 updates) may be too little for a newborn
    to learn to listen, so the transmission test could fail for a reason unrelated to language.
  - **LEARNABILITY GATE before any paid comm run** (laptop, or cap $0.5):
    - newborns (fresh W2 navigators) live among senders frozen with a fixed code (scripted, or the founders' frozen
      code once it exists);
    - **pass: newborn reliance >= 30% (cross-direction swap) within one lifetime, in >= 50% of lives**;
    - if it fails, add in order, re-gating after each: (a) a juvenile period (the parent provisions the newborn's
      energy for the first J steps and pays it; the young stays within hearing range); (b) longer lives (raise the
      age cap / lower the drain) while P2 (oracle >= 2x blind) still holds;
    - if it still fails, report; Cam will ask M about copying elders' actions as another inborn trait.
  - **Register the bars before the comm run.**
    - Primary, in >= 3/5 K runs, among agents born after founding: cross-direction reliance >= 30% (paired > 2 SE);
      food gain vs OFF >= a margin proposed from the smoke; same-direction swap clean (< half the cross drop).
    - Secondary: K vs K0; shuffle-corrected joint MI per candidate variable; per-generation dictionaries.
    - Then price it. Arms K x5 / K0 x5 / OFF x3.

- **(f) step-6 rerun: precondition gate FAILS, 0/5. Stopped before reading compositionality, as registered**
  (`docs/data/step6r/gate_clean.txt`).
  - Distinct messages at u1000 (of 14 training meanings): **6 / 5 / 6 / 6 / 6** (the gate needs >= 12 in >= 4/5).
  - Update-1 summed sender entropy 3.24-3.62 nats, on the 3.18 target, so the starting-entropy fix worked. Yet the
    sender still settles on ~5-6 messages, about one per fire plus one or two: **the material isn't being encoded**.
    The collapse is not set by the starting entropy.
  - Bookkeeping: the volume files held repeated segments. The first (killed) launch had completed s312-314, a
    preemption restarted s311, and the spawned relaunch appended again. Segments were split at each update-1 row;
    every complete segment gives identical values (deterministic). The analysis uses the last complete segment
    (`.clean.jsonl`). The duplication cost ~$0.4 extra.
  - Next is Cam's call. Candidates (not run):
    - material on its own input dims (not the old noise slots) with stronger signal;
    - a larger vocabulary (8);
    - a curriculum where material matters before fire.

- **CORRECTION (W2): navigator lifespans are bimodal; the gates used means.** A frozen W2 navigator (s1005), 16
  worlds, 3,000 steps: **median lifespan 62** (N 64 random starts), 62 (N 8), 66 (N 8 clustered); **means 754 / 911 /
  653**.
  - Most newborns starve in ~60 steps (E0 0.6 / drain ~0.011 = ~55 steps without food). A minority that start near a
    patch live to the cap.
  - The navigator gate (>= 0.7x best), P1 (645 vs 61) and P2 (2.34x) were computed on **means**, which this minority
    dominates. They remain true as stated (mean lifespan) but overstate the typical life.
  - For the learnability gate this is decisive: **a typical newborn lives about one 64-step update**, too short to learn
    anything in its own life.
- **Learnability gate (laptop), first read:** baseline (no juvenile period), 4 worlds x 20 updates: **0/75 lives pass;
  median lifespan 66** (identical with learning off). FAIL, as expected from the above. Running at full scale (16
  worlds x 150 updates) alongside Cam's fallback (a), a juvenile period of J = 500 provisioned steps within hearing
  range.

- **Learnability gate: first full reads, and an apparatus fix.**
  - Full scale (16 worlds x 150 updates, T 64, 2 epochs), test 4 paired episodes per life:
    - baseline: 15/2,090 lives pass (0.7%), median life 67;
    - (a) juvenile J = 500: 15/662 (2.3%), median life 572, **median drop 0.2%**;
    - (a) + (b) juvenile + drain halved: 4/553 (0.7%), median life 641, median drop 0.0.
  - **Positive control** (`--sanity`: a scripted listener that walks the heard sector when no food is visible): eaten
    9.6 (true) vs 4.1 (swapped), median drop 67%, **yet only 8/74 lives passed with 4 episodes**. My added
    "paired > 2 SE" condition was underpowered at n = 4.
  - **Fix:** 16 paired episodes per life. The positive control then **passes the gate: 48/74 = 65% of lives, median
    drop 63%**. The rest are lives where food is visible near the beacons, so the message doesn't matter.
  - The learned newborns' median drop is ~0 in every variant, so the fail looks genuine. Both fallbacks are being
    re-run on the 16-episode test before any verdict.

- **Learnability gate: RESULT, FAIL after both fallbacks (16-episode test; `docs/data/w2_learnability/`).**

  | variant | lives | pass | median drop | food eaten, true / swapped (mean, 300 steps) |
  |---|---|---|---|---|
  | (a) juvenile J = 500 | 662 | **0.8%** | 0.0 | 3.46 / 3.48 |
  | (a) + (b) juvenile + drain halved | 553 | **0.0%** | 0.0 | 5.26 / 5.29 |
  | positive control (scripted listener) | 74 | **65% (gate PASS)** | 0.63 | 10.36 / 3.90 |
  | baseline (4-episode test) | 2,090 | 0.7% | 0.0 | - |

  - **Reading:** the code is worth learning (a listener that uses it eats ~2.7x more than the learned newborns), and the
    test detects use. **But a newborn starting from a navigator does not learn to listen within one life**, even with
    a 500-step provisioned juvenile period and longer lives (median life 572-641 steps, ~9-10 updates of its own
    64-step data).
  - Per Cam's rule: report. **Cam asks M about copying elders' actions as an inborn trait.**
  - Other levers (not run, for Cam): higher plasticity in the young (a larger newborn learning rate, already a
    heritable trait); a pretrained listening prior (navigators trained with a scripted speaker); or brains that learn
    across lives.

- **Cam, Nov 10 ~00:35: two gate failures.**
  - **(f) FAIL accepted.** Before any rerun, a free check: **does material matter to the listener?** VoI on saved params,
    or a scripted listener: deliveries when told fire + material vs fire only. If the gap is < 25%, the world gives no
    reason to name material: fix the world first (reward depends on the right material). If the gap is real, rerun
    once with material on its own freshly initialised input rows (not the old noise dims), vocab unchanged, same gate,
    cap $1. **Dedupe by segment from now on.**
  - **W2 learnability FAIL accepted** (the 4 → 16 positive-control fix was right). Cam's reading: reward-only PPO on
    ~600 steps of own data can't learn a 9-way mapping; a learning-mechanism problem, not a language problem. Levers,
    in order:
    1. **Juvenile provisioning becomes the W2 default** (the parent pays; the newborn spawns next to the parent).
       **Re-report P1 / P2 on MEDIANS** with it on; P2 (oracle >= 2x blind) must hold on medians.
    2. **Predictive learning:** an auxiliary self-supervised loss on a shared trunk, heard messages as input,
       predicting the next observation window, own energy change, and food-in-view a few steps ahead. Dense signal
       every step, no designed meanings; the start of the world model the curiosity drive needs.
    3. **Sleep replay:** after each rollout, K extra passes (K = 8) over the agent's own recent memory, predictive
       loss only. Report gradient steps per life.
    4. Rerun the learnability gate (16-episode test, >= 50% of lives) for baseline+1, +2, +2+3.
    5. **M APPROVED (Nov 10) copying elders' actions as a permanent inborn trait for the young:** an extra arm
       +2+3+copy-actions (behaviour cloning on nearby elders' obs → action, weighted like the signal-copying drive,
       young only), alongside the others.
    - **Not allowed:** navigators pretrained with a scripted speaker (that teaches our code).
    - If all fail: a generic fast-learner prior (meta-learned on many random codes, RL^2-style memory), design only.
      Laptop only; cap $0.5 if anything needs Modal.
  - (e): analyse when it lands, deduped by segment.

- **(f) material VoI check (Cam Nov 10; free; `throng-toy/scripts/calc_step6_voi.py`, scripted listeners in the exact
  step-6 rules, 4,096 worlds x 128 steps, 4 seeds):**
  - told fire + material: 24.7 deliveries per world, net reward +66.7;
  - told fire only (tries materials until one works, each miss costs 0.45): 19.0 deliveries, net +38.4.
  - **Delivery gap 23.1% (sd 0.1% over seeds), under Cam's 25% line** (the reward gap is 42%, because the misses cost
    craft fees).
  - **Rule outcome: the world gives too little reason to name material, so fix the world first; no rerun.** A candidate
    fix for Cam: a wrong-material Craft spoils the opportunity (the pair re-rolls). A fire-only listener would then
    succeed ~1/4 of the time per opportunity, a delivery gap of ~70%.

- **W2 P1 / P2 on MEDIANS with juvenile provisioning (J = 500; Cam Nov 10 lever 1; `w2/p12_medians.py`;
  `docs/data/w2_learnability/p12_medians.txt`).** Same learner and budget as before (400 updates, seed 0), provisioning
  in training and test; nobody pays (no parents in this setting).
  - Median lifespans of 3,000 steps (16 worlds x 64 agents): **random 559, learned blind 710, learned oracle 709**
    (bootstrap SE 0 / 11 / 13).
  - **P1 PASS** (blind > random by > 2 SE). **P2 FAIL on medians: oracle / blind = 1.00x** (needs >= 2x).
  - **Reading:** with provisioning, most agents still die ~200 steps after it ends, informed or not. The oracle's
    advantage (2.34x on means without provisioning) lives in the minority that reaches a patch.
  - Cam's rule (P2 must hold on medians) is not met, so **the world needs retuning before the comm run**, at Cam's
    call. Candidates: denser or larger patches, or a lower drain so a typical post-juvenile agent can find food, while
    information still doubles the median life.

- **W2 learnability gate with Cam's levers: ALL FAIL** (16-episode test, 16 worlds x 150 updates;
  `docs/data/w2_learnability/gate_*_summary.json`):

  | arm | lives | pass | median drop | grad steps per life (median) |
  |---|---|---|---|---|
  | baseline + 1 (juvenile 500) | 637 | 0.3% | 0.0 | 18 |
  | + 2 (predictive trunk) | 682 | 0.4% | 0.0 | 18 |
  | + 2 + 3 (sleep replay K = 8) | 758 | 0.9% | 0.0 | 306 |
  | + 2 + 3 + copy elders' actions (M-approved trait) | 732 | 1.1% | 0.0 | 306 |

  - **Why replay didn't help:** it trains only the predictive loss (by design). The behaviour-shaping losses (PPO,
    and the copying loss) still get ~18 gradient steps per life.
  - **Disclosure on the copy arm:** the elders are scripted listeners (the gate's code is scripted). In real W2 the
    elders are the population.
  - **Per Cam's rule, next lever = a generic fast-learner prior** (RL^2, meta-learned on random codes): design only,
    `docs/W2_FAST_LEARNER_DESIGN.md`. Two cheaper one-flag variants are listed there (copying inside replay; a
    young-plasticity trait).

- **Cam, Nov 10 ~02:25: rulings.**
  - **(f) world fix APPROVED:** a wrong-material Craft spoils the opportunity (the pair re-rolls).
    - Re-run the free scripted VoI check first; the gap must be >= 25% (Cam expects ~75%).
    - Then ONE rerun with the world fix AND material on freshly initialised input rows. Same gate (>= 12 distinct
      messages at u1000 in >= 4/5), cap $1. Recompute NOSIG for the new rules.
  - **W2 WORLD RETUNE (blocks any comm run).** New gates, all on MEDIANS, juvenile provisioning on, parents paying:
    - P1m: learned blind median life >= 3x random;
    - P4: learned blind median life >= 2,000 steps;
    - P2m: informed vs blind on reproductive success, not lifespan: median offspring per life (or energy intake per
      step), oracle >= 2x blind.
    - Levers: lower drain, food that moves or relocates, patch density. Retune the world, never the agents. Laptop.
  - **Learnability:** the four FAILs accepted; the copy arm with scripted elders is acceptable for the gate. Next
    (laptop, same gate):
    1. a free diagnostic: does the predictive head learn the code within a life? Food-in-view prediction accuracy with
       the true vs a swapped message at end of life. If not, go straight to the fast learner;
    2. copying inside replay (K = 8 passes over the copy loss too; never replay PPO);
    3. young plasticity: learning rate x4 at birth, decaying to the lineage speed by the end of the juvenile period.
       Arms: 2, 3, 2+3;
    4. if all fail: **the fast-learner design is APPROVED to build** (random code each life, leak test, gates as
       written), laptop first, cap $3.
  - (e): analyse when it lands.

- **(f) world-fix VoI check (free): gap 75.6%** (`docs/data/step6r/voi_spoil.txt`). Told fire + material: 24.75
  deliveries, net +66.8; fire only: 6.04, net +8.2. The gap is real (>= 25%; Cam expected ~75%).
- **REGISTERED: (f) rerun 2, plan `step6f`** (comm-toy `24f3925`, deploy + spawn; toy function timeout tightened to
  2 h).
  - COMM x5 (seeds 330-334) + **NOSIG x2 (335 / 336) for the new rules' baseline**, 3,000 updates.
  - Flags: `--comp --vq-vocab 4 --reinit-msg --tau 0.63 --spoil-wrong --material-rows`:
    - **world fix:** a wrong-material Craft at the lit fire re-rolls the pair;
    - **material on 4 new input dims before the wire**, rows freshly initialised (ORACLE0's 59-dim weights expanded);
      the old noise slots carry noise.
  - **Same gate:** >= 12 distinct messages at u1000 in >= 4/5 COMM seeds, else stop before reading compositionality.
    Then `analyze_step6.py`. Cap $1 (estimate ~$0.9).
  - Checks: default path bit-identical (15/15 rows); the new flags run end to end (laptop smoke).

- **Learnability round 2 (Cam Nov 10 ~02:25): ALL FAIL; the diagnostic says go straight to the fast learner**
  (`docs/data/w2_learnability/g2_*_summary.json`; 16-episode test, 16 worlds x 150 updates).
  - **Diagnostic (predictive + replay arm, 64 lives x 4 true-message test episodes):** the head's food-in-view-4-ahead
    error on the same observations with the heard sector intact vs shifted by 4: MSE 0.0980 vs 0.0979, **swap increase
    -0.06%, paired z -0.04.** The predictive head does not use the message at all. Per Cam's rule: within-life data is
    too thin; go straight to the fast learner.
  - Arms on the copy-arm base (juvenile + predictive + replay + copy):

    | arm | lives | pass | median drop |
    |---|---|---|---|
    | + copying inside replay | 664 | 0.75% | 0.0 |
    | + young plasticity (x4 decaying over J) | 708 | 1.7% | 0.0 |
    | + both | 710 | 1.1% | 0.0 |

    All at ~306 gradient steps per life.
  - **Next: build the fast learner** (approved; laptop first, cap $3): RL^2-style recurrent prior meta-trained on a
    random code each life, with the leak test and the gates in `docs/W2_FAST_LEARNER_DESIGN.md`.
- **W2 world retune harness built** (`w2/retune.py`). Env adds parent-paid juvenile provisioning (`juvenile`) and
  relocating food (`relocate`), with 2 new tests (11/11).
  - The smoke caught two gate-logic bugs, both fixed: P2m passed on 0 >= 2 x 0 (now it needs a positive oracle
    median); and unprovisioned founders dominated the medians (the gates now use lives born during the evaluation,
    with all-lives medians reported).
  - The sweep is running.

- **Cam, Nov 10 ~03:15: fast-learner addition. REGISTERED (`w2/fastlearner.py`, comm-toy):**
  - **Each life's code is about a randomly drawn topic.**
    - Useful (affect intake): nearest-food direction, richest-patch direction (the patch with the most food within 2
      cells of its centre), food-distance band (Manhattan distance to the nearest patch / 6, capped at 7).
    - Useless: nearest-agent direction, the speaker's energy band, pure noise.
    - A random token mapping per life.
  - **Held out:** the topic richest-patch direction (training topics: the other 5) and code family B (permutations
    with odd sigma(0)).
  - **Gates:**
    - G1 reliance >= 30% (paired > 2 SE over 16 branches) in >= 50% of lives on the held-out topic x family;
    - G2 useless-topic (and no-code) messages leave intake unchanged within 5% vs silence;
    - G3 leak: held-out vs training family within 0.1 in median drop;
    - G4 foraging kept: median intake within 10% of the plain W2 navigator's (comparison added before the full run).
  - Reliance reported per topic.
  - **Laptop pilot running** (1,500 updates, 32 worlds, quick held-out gate every 250 updates). **The full run goes to
    Modal (cap $3) only if the pilot's held-out reliance is rising.**

- **W2 world retune sweep: NO config passes** (`docs/data/w2_retune/`; 8 configs; the same learner and budget per config;
  frozen-policy evaluation with reproduction + parent-paid juvenile J 500; gates on lives born during the evaluation).
  - **P1m PASSES everywhere:** blind median 668-1,510 vs random 61-152.
  - **P4 FAILS everywhere:** blind median life 668-1,510 < 2,000.
  - **P2m FAILS everywhere:** median offspring 0-1 for both; median intake per step identical (0.0015-0.0087).
  - **The structural finding (means, offspring lives):** information **extends life** (oracle vs blind 1,978 vs 1,366;
    2,580 vs 998 with relocation) but **does not raise reproduction** (offspring per life x0.67-1.00; lower in every
    relocating world).
    - **Intake per step equals metabolic need under a homeostatic drive** (an agent eats what it burns), so it cannot
      show the value of information.
    - Setpoint reproduction (E >= 0.8 held 50 steps) is rate-limited by the hold, not by how much food an agent finds.
  - **Reading:** in this world, knowing where food is doesn't convert into fitness. Retuning drain, patches or
    relocation won't change that; **the reproduction rule is the bottleneck.**
  - **Options for Cam (world rules, not agents):**
    - (i) reproduction paid from surplus: an energy store above the setpoint, an offspring whenever the store reaches
      the cost, so more food found means more offspring;
    - (ii) a one-sided drive (the earlier fallback), so eating beyond need is rewarded and stored;
    - (iii) P2m measured on births per 1,000 steps per world (population growth) rather than per-life medians, which
      are coarse integers here.

- **Fast-learner laptop pilot: NOT RISING, no Modal run (Cam's rule).** 1,500 updates, 32 worlds x 4 learners, 0.41 s
  per update.
  - **The agent never learned to forage:** training food eaten per step 0.0001 in every quintile.
  - Held-out reliance pass fraction 0.00-0.06 at every 250-update check. True = swapped intake everywhere; the
    "median drop 1.000" is 1 - 0/0 on lives that eat nothing (meaningless).
  - All six topics are identical (messages ignored).
  - **Cause:** the RL^2 GRU starts from scratch, without the navigators' foraging, and 1,500 small updates (128 agents
    x 64 steps) don't find food. The W2 navigators had 400 updates of 8 worlds x 64 agents x 128 steps.
  - **Proposed fix (Cam's call; not run):** give the meta-learner the navigators' foraging first, by behaviour-cloning
    the W2 navigators' actions (no messages; our own W2 agents, no code taught). Then meta-train on random topics and
    codes, and re-pilot. Alternatively keep the navigator MLP as the policy trunk and add the GRU as a side memory
    whose state feeds the policy.

- **Cam, Nov 10 ~03:40: W2 retune ruling.** P2m dropped: with a fixed slot cap, births happen only when someone dies,
  so longer lives mean fewer births per life. The setpoint reproduction rule is kept for the comm run;
  surplus-paid reproduction is logged as the W3 upgrade, tested then by relative fitness in MIXED populations. New
  gates on medians, lives born in the eval: **P1m** blind >= 3x random; **P2** oracle median lifespan >= 2x blind;
  **P4** blind median >= 1,000. Pick the config passing all three with the largest P2 margin; if none passes P2 on
  medians, report before any further retune.
- **Retune under the revised gates: NONE passes all three** (`docs/data/w2_retune/summary_v2.txt`).
  - Only one config passes P2: **d0 0.002 / 6 patches / relocation 0.001: random 151, blind 811, oracle 2,130 (2.63x)**,
    but P4 fails (811 < 1,000).
  - The configs passing P4 miss P2: d0 0.002 / 12 / 0.0005 (blind 1,050, oracle 1,706, 1.62x); d0 0.003 / 8 / 0.0005
    (1,510 vs 2,253, 1.49x); d0 0.004 / 6 / 0.0005 (1,210 vs 1,609, 1.33x).
  - **Reported before any further retune, as ruled.** The likely next point is between the two leaders: relocation
    ~0.001 with d0 ~0.0015-0.002 and 8-12 patches.
- **(f) rerun 2 (world fix + material rows): gate FAIL 0/5, but moving** (`docs/data/step6f/gate.txt`; deduped by
  segment).
  - Distinct messages at u1000: **10 / 7 / 8 / 9 / 8** (needs >= 12 in >= 4/5; was 6 / 5 / 6 / 6 / 6 before the fix).
  - New NOSIG listener deliveries per world (last 50): 0.15 / 0.25 (blind guessing is now costly).
  - Stopped before compositionality, as registered.
  - Bookkeeping: a stalled download first produced a truncated local file; re-fetched with a size check. s334 had a
    restart segment; the last complete one is used.

- **Cam, Nov 10 ~03:55: rulings.**
  - **W2 retune: the in-between sweep APPROVED** (relocation ~0.001, d0 0.0015-0.002, 8-12 patches; laptop). Same
    three gates and the same pick rule. If nothing passes, report.
  - **(f) FAIL accepted** (moving: 7-10 distinct vs 5-6; the code is now worth a lot, NOSIG 0.15-0.25). **One last toy
    try, REGISTERED:**
    - vocab **8** codes per slot, everything else as rerun 2 (world fix, material rows, reinit-msg, tau 0.63,
      COMM x5 + NOSIG x2, fresh seeds 340-344 / 345-346);
    - run to **u2000**, gate read at u2000: >= 12 distinct messages in >= 4/5;
    - if it passes, read compositionality with the registered analysis (`analyze_step6.py` at U = 2,000); cap $1.5;
    - **if it fails, step 6 is parked in the toy**, and compositionality moves to W2 (kind x place facts from the
      generative physics).
  - **Fast learner: behaviour cloning APPROVED** (our own W2 navigators, no messages, no code taught):
    1. clone the navigators' foraging into the GRU agent; **gate: median intake within 10% of the navigators' before
       any meta-training**;
    2. meta-train on random topics / codes with a small BC loss kept on; re-pilot under the same rising-reliance rule
       before Modal;
    3. if cloning can't reach the intake gate, switch to the navigator MLP trunk + GRU side memory.
  - (e): analyse when it lands.

- **W2 retune sweep 2 (in-between): PICK = d0 0.0015, 8 patches, relocation 0.001** (`docs/data/w2_retune/summary_v3.txt`).
  - Medians, lives born in the eval: **random 173, blind 1,002, oracle 2,983; P1m PASS, P4 PASS, P2 PASS 2.98x.**
  - Also passing all three: d0 0.0018 / 10 / 0.0008 (random 160, blind 1,056, oracle 2,832, 2.68x).
  - **Caveat:** the pick's P4 margin is razor-thin (1,002 vs 1,000) on one learner seed. Suggest confirming on 2-3 more
    seeds before the comm run (the runner-up is sturdier on P4).
  - Others: d0 0.0015 / 12 / 0.001 (1.45x), d0 0.0018 / 10 / 0.0012 (1.92x), d0 0.002 / 12 / 0.001 (1.30x),
    d0 0.002 / 8 / 0.001 (P4 fails, 884).
- **Fast learner: behaviour cloning FAILED the intake gate; the side-memory fallback PASSES it.**
  - Cloning (DAgger, 300-1,500 updates): clone intake ~0 vs the navigators' 29.4 per 300 steps.
    - The navigators are near-uniform on the clone's states (entropy 1.6 of 1.79), and KL 0.17-0.43 doesn't fall.
    - Even with expert roll-in the logged intake stayed ~13x below the navigators' in the same world: an unresolved
      cloning-pipeline issue (not chased, since Cam's fallback was approved for exactly this case).
  - **Side memory (`--arch sidemem`):** navigator MLP trunk (weights loaded) + GRU over [heard, previous action,
    previous reward] adding to the policy logits through a zero-initialised head. **Intake gate PASS: 28.6 vs 29.4
    (0.97x).**
  - Meta-training pilot running (1,500 updates, BC 0.1 kept on, quick held-out gate every 250).

- **Cam, Nov 10 ~04:35: rulings. REGISTERED:**
  - **W2 pick confirmation:** run the pick (d0 0.0015 / 8 / reloc 0.001) and the runner-up (d0 0.0018 / 10 / 0.0008) on
    3 more learner seeds each (seeds 1-3; the existing runs are seed 0). **The pick stands iff all three gates pass on
    the median across its 4 seeds AND in >= 3/4 seeds;** otherwise the runner-up by the same rule; if neither,
    report.
  - **Fast learner:** side memory accepted (intake 0.97x); the pilot rule is unchanged (Modal <= $3 only if held-out
    reliance rises). Before Modal, two apparatus checks: (a) heard messages enter the GRU side memory; (b) a
    no-message run gives ~0 reliance.
  - **Noted (doesn't block): the cloning roll-in bug.** The navigator itself, driving the roll-in, got ~1/13 of its
    usual food. **Rule: any harness used later must reproduce the navigator's own W2 intake first.**
  - (f) / (e): analyse when they land.

- **Fast learner, side-memory apparatus (Cam's two checks): PASS** (`w2/fastlearner.py --apparatus`).
  - Heard tokens change the GRU side memory's state (max |dh| 0.48).
  - At init they don't reach the policy (logit difference exactly 0, the zero-head design); with a nonzero head they do.
  - No-message runs: true and swapped arms give identical intake (drop 0.0).
  - Pilot fix: the first pilot ran the intake gate after one BC update, which had nudged the trainable trunk (0.87x).
    The gate now runs on the untouched initial weights (0.97x), and the pilot is relaunched (1,500 updates, BC 0.1
    kept on, quick held-out gate every 250).
  - Harness-intake rule: the gate's navigator reference eats 29.4 per 300 steps in the beacon world (fixed-length
    lives, floored energy). That is the harness's own navigator baseline, which the side memory reproduces (0.97x);
    it is not the navigator's natural-W2 intake.
- **W2 pick confirmation running:** pick and runner-up x seeds 1-3 (`w2/retune.py --seed`).

- **RESULT (Nov 9 ~23:45): (f) last toy try step6v8 (vocab 8): gate FAIL, 3/5** (`docs/data/step6v8/gate.txt`).
  - Distinct messages at u2000 (of 14 meanings): 14 / 11 / 13 / 9 / 12; the bar was >= 12 in >= 4/5.
  - Every seed has the same count at u1000 and u2000: the code settles by u1000 and does not grow afterwards.
  - Up from vocab 4 (7-10 distinct at u1000) but short of the gate. NOSIG deliveries/world 0.09 / 0.31; COMM 2.4-6.0.
  - **Per the ruling: step 6 is parked in the toy; compositionality moves to W2.** Compositionality was not read.
- **INCIDENT (Nov 9 23:39), my error: the spend guard stopped all three deployed apps.**
  - The guard (`~/throng-smoke/cap_guard_r2.sh`) had exited at 22:32: a transient empty app list ended its loop.
  - I restarted it without `CAP=41`. The script's default was still 15; metered spend was 16.82. On its first tick it
    stopped throng-pop, throng-comm-toy and throng-w2.
  - Lost: 4 population runs in flight. pop_on_s322 at u6496, pop_on_s324 u6158, pop_ctl_s326 u6508, pop_ctl_s327
    u2222.
    - The runs had also been restarting from scratch on preemption before this (2-4 segments each).
    - s327 had an earlier segment reach u8827, past the u7500 primary readout.
  - Not lost: step6v8 (all 7 complete at u2000 before the stop). Population s320 / s321 / s323 / s325 (complete at
    u9000).
  - **Fixes:**
    - the guard's default CAP is now 41;
    - it no longer exits on an empty app list;
    - it was restarted at 23:42 with CAP=41.
  - **Relaunched the 4 lost runs unchanged at 23:43** (same pinned commit 5c5b07a, same seeds and args; deploy + spawn).
  - Cost: throng-pop so far ~$6.51 of the $12 cap (~$0.073 per 1,000 updates, restarts included). The 4 reruns are
    ~29k updates, ~$2.1-3.5, so (e) stays inside its cap.
  - Analysis: deduped by segment; the last complete segment (u9000) per seed. Lands ~08:00 if not preempted.

- **RESULT (Nov 9 ~23:50): fast-learner side-memory pilot (laptop, 1,500 updates, BC 0.1): FAIL, no rise. No Modal**
  **(pilot rule).** Data in `docs/data/fl_pilot/`; comm-toy `54bd6bc`.
  - **Intake-gate fix first.**
    - The earlier 0.89 compared the navigator-0 trunk with the 8-navigator pool. The reference is now navigator 0, on 64
      lives with the same worlds and keys: ratio **1.000** on the initial weights.
    - This is expected: the zero side head makes agent = navigator. It verifies the gate harness, which is the
      harness the training rollout also uses (same `step()`).
  - **Held-out reliance (family B, topic richest-patch): pass fraction 0.0 at u250, 500, 750, 1000, 1250 and 1500**
    (median drop ~0).
  - **Final gates:**
    - G1 FAIL (0.0);
    - G2 useless topics unchanged (msg vs silence -3% to -4%);
    - G3 leak OK (trivially; both drops ~0).
  - **Diagnostics added:**
    - **In-distribution (family A, trained topic nearest-food): pass 0.0, drop ~0.** Messages are not used even on
      what it was trained on. Every topic shows messages vs silence at -2% to -5%, i.e. a small cost.
    - **G4 foraging of the trained agent: 17.0 vs the navigator's 27.4 (0.62x): FAIL.** Meta-training degraded
      foraging: training intake/agent-step 0.0153 (u1-50) fell to 0.0097-0.0111 from u200 on.
    - The side head barely moved (max |w| 0.044 from 0). The trunk is not frozen, and BC 0.1 pulls it toward a random
      navigator per world, not navigator 0.
  - **Reading:** within 1,500 updates, meta-RL learned no message use and partly unlearned foraging.
  - **Options for Cam** (not run; each a laptop pilot first):
    - (i) freeze the trunk; train only the GRU + side head;
    - (ii) a VoI check for this harness: a scripted listener that follows the nearest-food code. How much more does it
      eat? If ~0, there is nothing to learn here;
    - (iii) longer meta-training;
    - (iv) stop the fast-learner track and carry W2 comm with the population/turnover route.

- **RESULT (Nov 9 ~23:58): W2 pick confirmation: NEITHER STANDS** (`docs/data/w2_retune/summary_confirm.txt`, script
  `confirm_summary.py`; same basis as summary_v3).
  - **Pick (d0 0.0015 / 8 / 0.001):**
    - blind medians 1002 / 922 / 951 / 937 -> median 944;
    - oracle 2983 / 2160 / 3169 / 3494 (P2 3.26x on the median);
    - **P4 fails on the median (944 < 1,000); all three pass in 1/4 seeds -> FAILS.**
  - **Runner-up (d0 0.0018 / 10 / 0.0008):**
    - blind 1056 / 796 / 1389 / 917 -> median 986;
    - oracle 2832 / 4460 / 2699 / 2005 (P2 2.80x on the median; seed 2 fails P2 at 1.94x);
    - **P4 fails on the median (986); 1/4 seeds -> FAILS.**
  - **Pattern:**
    - P1m passes 8/8 (blind 5-8x random). P2 passes 7/8 seeds, with large margins on the medians.
    - **P4 (blind median >= 1,000) is the only binding gate.** It misses by 5.6% (pick) and 1.4% (runner-up). The
      seed-1 sweep value of 1,002 was the high draw.
    - Learner-seed spread of the blind median is wide: 796-1,389 for the runner-up, with offspring-life counts 653-2,739.
  - Per the rule: **report**. No world chosen; the W2 comm run waits.
  - **Caveat (measurement):**
    - `retune.py` counts lives still alive at the 6,000-step horizon at their cut-off length (censored, line 53). The
      blind and oracle medians are therefore biased low. The oracle is biased more, since more of its lives are still
      running at the end, so P2 is understated too.
    - The registered verdict stands on the registered measurement. A censoring-corrected read (Kaplan-Meier median, or
      only lives born early enough to finish within the horizon) is offered to Cam, not run.
- **Fast-learner harness note:**
    - The 1.000 intake ratio shows the gate and the training rollout agree with each other (agent = navigator 0, same
      keys): self-consistency.
    - It has NOT been checked against navigator 0's intake in its own native evaluation.
    - The fast-learner harness runs on the prototype world (P6, d0 0.008), not on a retune candidate.

- **Cam, Nov 10 ~05:15: combined rulings.**
  1. **Guard incident:** the handling is accepted. Also:
     - the guard refuses to start without an explicit CAP;
     - it writes a heartbeat every tick.
     - Runs over 2 h get checkpoint + resume (bit-identity verified on a short chunk) or non-preemptible containers,
       whichever is cheaper.
     - (e) reruns: analyse when they land.
  2. **(f) step6v8:** parked as registered. Free and exploratory (no claim): the registered compositionality analysis
     on the 3 seeds with >= 12 distinct messages, labelled exploratory.
  3. **W2 pick:**
     - "neither stands" accepted;
     - censoring is an instrument bug, so **lifespan medians are Kaplan-Meier with right-censoring at the horizon
       from now on**;
     - re-read the 8 runs with KM and report, but do not pick from that re-read;
     - **sweep (c):** d0 0.0012-0.0013, 8 patches (+ the old pick for reference), 4 learner seeds, KM medians;
     - **pick rule:** all three gates on the 4-seed median AND in >= 3/4 seeds, AND blind KM median >= 1,100 (P4
       margin >= 10%). Same P1m / P2. If none passes, report.
  4. **Learnability + fast learner: apparatus first (laptop only).**
     - (a) **Hearing probe** in the learnability harness:
       - train only the hearing rows + policy head, by cross-entropy on the scripted listener's actions given
         (obs, heard), at the arm's learning rate, ~300 steps;
       - expected: held-out accuracy >= 90% and gate >= 50% of lives;
       - check that the heard message reaches the trunk input with the expected values;
       - if it fails: a pipeline bug, found before further work;
       - if it passes only at a higher learning rate: rerun copy-in-replay at that rate.
     - (b) Move both harnesses to the retuned W2 world.
     - (c) Then: a VoI check (scripted nearest-food listener vs silence); if it gains, freeze the trunk and train only
       the side memory; longer meta-training only after rising reliance. Don't drop the track.
- **REGISTERED (before data): W2 KM re-read + sweep (c)** (comm-toy `cb813cf`; `w2/km.py` + 4 tests;
  `w2_out/retune/run_km.sh`, laptop).
  - **Configs, seeds 0-3 each (seed 0 = the original sweep's learner seed):**
    - the old pick 0.0015 / 8 / 0.001 (reference + re-read);
    - the runner-up 0.0018 / 10 / 0.0008 (re-read);
    - **sweep (c): d0 0.0012 / 8 / 0.001 and d0 0.0013 / 8 / 0.001** (relocation kept at 0.001).
  - **Instrument:** the same evaluation; the per-life KM median over lives born in the eval (blind, oracle) and over all
    lives (random). Per-life arrays are saved (npz), so later instrument changes need no retraining.
  - **Reproducibility check:** the old naive medians must reproduce exactly in the rerun.
  - **Gates on KM medians:**
    - P1m: blind >= 3x random;
    - P2: oracle >= 2x blind;
    - P4: blind >= 1,100.
    - If S(t) never reaches 0.5, the median is reported as "> horizon" and counts as passing P4.
  - **Pick: candidates are the two sweep (c) configs only.** All three gates on the 4-seed median AND in >= 3/4 seeds;
    the largest P2 margin among passers.
    - The old pick's 4 seeds are the same runs as its re-read, so it is reference only, not a candidate (Cam: "don't
      pick from that re-read alone"). The runner-up re-read is reported only.

- **RESULT (Nov 10 ~00:20): 4a hearing probe: FAIL as specified. The pipeline bug is DATA COVERAGE: within a life,
  a learner hears ONE message** (`docs/data/hearing_probe/`; comm-toy `3541b79`; `learnability.py --hearing-probe`).
  - **Setup:**
    - train only the heard rows (Dense_0 rows 100:111) + the policy head of each learner, from its navigator;
    - cross-entropy on the scripted listener's actions, on the states where it hears a beacon;
    - Adam 3e-4 x {1, 4, 16}, 300 steps x batch 128, from its own world's teacher data;
    - held-out accuracy measured on other worlds; the harness's unchanged 16-episode life-test gate.
  - **As specified: FAIL at every rate.**
    - Held-out accuracy 0.475 / 0.458 / 0.391 (x1 / x4 / x16). On "code-driven" states (nothing underfoot or in
      view, so the action depends only on the message): 0.35 / 0.36 / 0.37.
    - Gate 1.6% at every rate. The curves are flat from step 50.
  - **Pipeline checks: all OK.**
    - Input 111 dims (100 obs + 8 one-hot sector + flag + 2 offset / 9); kernel rows 111; one-hot sums to 1; unheard
      states all zero.
    - The broadcast sector equals the unclipped beacon -> nearest-patch direction (4/4; the r_oracle 16 clip did not
      bite here).
    - On code-driven states, the teacher's action is the heading of the heard sector in 100% of states.
    - Gradient reaches the heard rows (max |g| 2.2 at step 0). Dense_0 is not saturated (0.08% of units with
      |tanh| > 0.99).
    - Training ALL layers fails the same way (code-driven 0.36, gate 0%).
  - **The bug: coverage.** The 4 beacons sit within a 4x4 square, so they point at the same nearest patch. The patches
    don't move, and a learner hears only its nearest beacon.
    - Distinct sectors a learner hears in its whole training stream: **median 1** (43/64 learners hear 1, 19 hear 2,
      2 hear 3).
    - Code-driven accuracy is 0.72-0.76 on held-out states whose sector the learner heard, and 0.27 on unheard ones.
      82% of held-out code-driven states carry an unheard sector.
    - The life test re-places the beacons and the swap shifts the sector: it asks for a mapping the life's data never
      contained.
    - **This bounds every learnability arm so far:** gradient, predictive, replay, copy and copy-in-replay (elders hear
      the same clustered beacons).
    - The positive control passed (65%) because the scripted listener has the mapping built in.
  - **The pathway works when coverage is fixed.** Diagnostic `--probe-pool`: every learner trains on teacher data pooled
    over all 16 worlds (all 8 sectors).
    - **x16: gate 53% PASS** (median drop 60%; code-driven accuracy 0.76; all-states accuracy 0.65).
    - **x1: gate 39%** (drop 55%; accuracy still rising at step 300: 0.41 -> 0.61 on code-driven).
    - The 90% accuracy bar is not met in 300 steps at either rate. It is slower than expected, but it learns.
  - **Follow-up (comm-toy `b28c591`): with coverage the pathway is SLOW, not blocked; the gate is noisy.**
    - A pooled rerun at x16 (head only) gave **gate 47%** (the first run gave 53%; only the batch sampling differed).
      So the x16 "pass" is at the line, not a pass.
    - **Training-set accuracy is also < 90% at 300 steps:** code-driven 0.62 / 0.73 (x1 / x16, head only); all layers
      0.73 / 0.83.
    - **3,000 steps, all layers, x16:** training accuracy 0.97 (code-driven 0.95); held-out code-driven 0.86, all
      states 0.77. But **gate only 30%** (median swap drop 50%; the scripted positive control passes 65%).
    - **Reading:**
      - coverage is necessary;
      - with coverage, the mapping is learnable, but it needs ~10x the gradient steps a life gets (~300);
      - the life-test gate is noisy even for a well-fit listener.
  - **Coverage in a retuned candidate world** (fast learner, `--world 0.0013,8,0.001`): useful topics still give a
    median of 1-2 distinct tokens per life (nearest-food 1.5, richest-patch 1, distance band 2). **Moving to the
    retuned world (4b) does not fix coverage by itself.**
  - **Judgment call (flagged):** copy-in-replay was NOT rerun at x16. Its data has the same one-message coverage, so it
    would test nothing new until coverage is fixed.
  - **Implication for the fast learner:** its beacons are clustered the same way (offsets +-2), so a life likely hears
    ~1 token value too. To be measured when the harnesses move to the retuned world (4b). Relocating food there will
    vary the message within a life somewhat.

- **RESULT: the fast learner has the same coverage hole** (`fastlearner.py --coverage`, comm-toy `4cecd27`; prototype
  world, 64 lives x 4 listeners, adapt + test = 600 steps, navigator-trunk policy).
  - Median distinct heard tokens per life:
    - **useful topics:** nearest-food **1** (160/256 lives hear a single token), richest-patch **1** (221/256),
      distance band **1**;
    - useless topics: nearest-agent 6, energy band 2, noise 8.
  - So the topics that carry value are near-constant within a life. A life cannot identify a code from one token, and
    the swap test hands it a token it never heard. **This alone explains the null pilot** (reliance 0 in and out of
    distribution), independent of the meta-learner.
  - Meanwhile the useless topics vary, so "the message changes" in-life is predictive of nothing useful: a prior that
    learned to ignore changing tokens would be the rational one.
- **Item 1 decision: checkpoint + resume** (not non-preemptible).
  - Modal's non-preemptible containers cost 3x the list price for CPU and memory.
  - Preemption cost (e) about 23% extra (~89k updates run for 72k needed, before the incident).
  - Resume will be built and verified bit-identical on a short chunk before the next run over 2 h. The 4 reruns in
    flight have none.
- **Guard r3 live** (`~/throng-smoke/cap_guard_r3.sh`).
  - It refuses to start without an explicit CAP, or with CAP at or below metered spend (both tested).
  - Heartbeat file every tick; `guard_check.sh` reports its age and flags a dead guard after 3 min.
- **(f) exploratory compositionality (no claim)**, step6v8 s340 / s342 / s344 at U = 2000
  (`docs/data/step6v8/exploratory_comp.txt`):
  - **topsim above the permutation null in 3/3** (rho 0.49 / 0.53 / 0.60 vs null p95 ~0.17-0.19);
  - **held-out generalisation 0/3** (at or below chance 1/16; indistinguishable from shuffled);
  - rho is identical at u1000 and u2000: the meaning-to-message map is frozen from u1000.
  - So the codes are structured but do not generalise to unseen combinations.

- **RESULT (Nov 10 ~00:45): W2 KM re-read + sweep (c): NO PICK. Report** (`docs/data/w2_retune/summary_km.txt`; per-life
  arrays in `km_lives/`).
  - **Instrument check:** the reruns reproduce every old naive median and life count exactly (16/16 cells checked on
    the first 4 runs; same seeds, deterministic), so this is a true re-read.
  - **KM vs naive:** KM raises the blind medians modestly (+0 to +25%) and the oracle medians a lot (+50-90%; ~55-75% of
    oracle lives are censored). The old P2 margins were understated.
  - **Sweep (c), the candidates (P4 >= 1,100):**
    - **d0 0.0012 / 8:** blind KM 1189 / 1005 / 1093 / 1200, median **1141**; oracle median 4609 (4.04x). P4 on the
      median PASS, but **2/4 seeds -> fails.**
    - **d0 0.0013 / 8:** blind 1136 / 1055 / 1078 / 1303, median **1107**; oracle 5739 (5.18x). Median PASS, **2/4
      seeds -> fails.**
    - Both pass all three in 4/4 seeds at the old 1,000 bar. The 10% margin is what fails.
  - **Re-read (reported only, not picked from):**
    - **Old pick:** blind 1142 / 929 / 1111 / 970, median 1040; 2/4 seeds -> fails at 1,000 and at 1,100.
    - **Runner-up:** blind 1307 / 911 / 1696 / 1133, median **1220**; P2 3.89x; **3/4 seeds -> it would pass the new
      rule at 1,100.** Not a pick, per Cam (re-read only).
  - **Observation (not a test): lower drain does not buy lifespan.**
    - Blind intake per step falls with drain (0.00138 at d0 0.0015, 0.00105 at 0.0013, 0.00084 at 0.0012): the
      homeostatic agents eat less.
    - The median lifespan of the lives that ended moves only 986 -> 1,102.
    - Mean offspring per life is ~0.84 in every config, and ~half of the lives that ended had a child.
    - So the drain lever is nearly exhausted for P4.
  - **Reading of the rule (flagged for Cam).** I registered 1,100 as the per-seed P4 bar, before the data. Cam's text
    also reads as: the gates per seed at 1,000, plus the margin on the 4-seed median (>= 1,100).
    - Under the registered reading: no pick.
    - Under the alternative: both sweep (c) configs pass 4/4 at 1,000 with medians >= 1,100. The largest-P2 pick
      would be **d0 0.0013** (median 1,107, clearing the margin by 7; P2 5.18x); d0 0.0012 is sturdier on P4 (1,141)
      with P2 4.04x.
    - Not adopted: Cam to say which reading was meant.
  - **Options for Cam:**
    - (i) a fresh confirmation of the runner-up on 4 NEW learner seeds (4-7) under the same rule. It passed the rule
      on its re-read; fresh seeds avoid picking from the re-read. ~35 min laptop.
    - (ii) a smaller P4 margin. Any new bar is now set after seeing these numbers, so it would need fresh seeds to
      count.
    - (iii) a different world lever for lifespan (e.g. the reproduction cost c_rep or the provisioning cost).

- **Cam, Nov 10 (rulings on the ~00:50 report).**
  0. **Budget:** ~$17 of $42 spent; the guard stays at $41. **Cap for everything below: $8 total** (25% leeway); the rest
     is held for the W2 comm run.
  1. **Pick rule, as intended:** "blind KM median >= 1,100" meant the 4-seed MEDIAN. Per seed, the standard gates
     (P1m >= 3x, P2 >= 2x, P4 >= 1,000) in >= 3/4 seeds.
     - **W2 WORLD PICKED: d0 0.0013, 8 patches, relocation 0.001** (P2 5.18x, blind KM median 1,107, lowest seed 1,055).
       **Picked under Cam's clarified reading; the registered strict reading gave no pick.**
     - **Free confirmation, registered now:** the navigator retrain in the picked world re-measures the blind KM median
       on the retune evaluation. If the median over navigators is < 1,000, or fewer than 3/4 of the navigators reach
       >= 1,000, switch to d0 0.0012 and retrain there. Nothing else changes the pick.
  2. **Coverage: option (a).** A code cannot be learned from one word.
     - **Recorded: every learnability and fast-learner null so far tells us nothing about the levers. It is NOT
       evidence against them.** Learners heard ~1 message per life, so no lever could have been tested.
     - **Fix in the apparatus, not the world** (the pick stands): beacons are spread out and wander (a random walk at
       about agent speed), so a roaming listener hears several of them. The code's definition stays as registered
       (each beacon broadcasts the sector to ITS nearest patch); only where the beacons are and how they move changes.
       The same change goes to the fast learner's topics.
     - **APPARATUS GATE** (scripted beacons, no learner training; registered before any learning arm):
       - (i) **Coverage:** median distinct sectors heard per life >= 4 of 8, AND in the median life >= 3 sectors heard
         >= 25 times each. Fast learner: >= 4 tokens per useful topic, same rule.
       - (ii) **The scripted-listener control** passes the life test in >= 90% of lives AND beats blind (the navigator)
         >= 2x on deliveries (food eaten in the test window). If (ii) fails, fix the test (more probe trials per life,
         longer windows), not the bar.
       - **Fallback,** only if wandering / spread beacons cannot meet (i): faster food relocation (a world change: then
         re-check P1 / P2 / P4 on 4 seeds first).
     - **Learner bar unchanged:** cross-direction reliance >= 30% within one life in >= 50% of lives. It is now scored
       only on the sectors that life heard >= 25 times.
  3. **Order after the apparatus gate passes:**
     - (a) **learnability rerun, 2 arms x 5 seeds:** no levers vs ALL approved levers on (juvenile, predictive aux,
       sleep replay, copy signals, copy actions, young plasticity). Ablate only if all-on passes.
     - (b) **fast-learner VoI check** (4c) with the trunk FROZEN, same coverage rule.
     - For both, report steps to first reliance against the median lifespan (~1,100).
  4. **Checkpoint + resume:** build now (code + unit test, laptop, < 10 min). Required before any run over 2 h,
     including the W2 comm run.
  5. **Step 6:** stays parked. Structure without generalisation is what a holistic code with a regular layout looks
     like. In W2, compositionality is measured with held-out combos registered from the start.
  6. **(e):** when the 4 reruns land, `analyze_pop.py` against the registered u7500 bars, deduped by segment. No design
     changes.
  7. Guard r3 accepted; still waiting on M for the throng-guard-token secret.
- **REGISTERED (before data): navigator retrain in the picked world = the pick confirmation.**
  - 8 navigators (seeds 1000-1007), each trained exactly as retune.py trains its blind learner (learn.train, blind, 400
    updates, juvenile 500, world d0 0.0013 / 8 / 0.001).
  - Each is evaluated with retune.evaluate (setpoint reproduction, provisioning J 500, 16 worlds x 64 slots, 32
    founders, 6,000 steps): KM median lifespan of the lives born in the eval.
  - **Rule:** switch to d0 0.0012 iff the median over the 8 navigators is < 1,000 OR fewer than 6/8 (3/4) reach >= 1,000.
  - Output: `w2_out/nav_w13/` (comm-toy `1b6077e`).

- **RESULT (Nov 10 ~02:20): pick confirmation via the navigator retrain: PICK STANDS (d0 0.0013 / 8 / 0.001)**
  (`docs/data/nav_w13/`).
  - Blind KM medians of the 8 navigators (lives born in the retune eval): 1001 / 961 / 1064 / 1062 / 1052 / 1148 / 1113 / 1003.
  - **Median 1057; 7/8 reach >= 1,000.** The registered switch condition (median < 1,000 or < 6/8) is not met.
  - Margin note: the median is 4% above the old 1,000 bar. Seed noise is as wide as the gap between candidates.
  - The 8 navigators are the W2 newborn starting weights for this world. Navigator gate (each >= 0.7x the best):
    8/8.

- **Item 4 DONE: checkpoint + resume** (comm-toy `1fd73d0`).
  - `scripts/ckpt.py`: atomic save (tmp + fsync + os.replace) and load. `pop_toy.py --ckpt PATH --ckpt-every N`
    saves the full loop state:
    - brains, optimiser, per-brain PopArt, birth/generation tables, replacement schedule, navigator assignment;
    - the numpy Generator and the JAX key, the env state, the head-drift reference;
    - the output file's byte offset. On resume the JSONL is truncated to that offset, so rows written after the
      checkpoint are not duplicated.
  - **Test** (`tests/test_pop_ckpt.py`, 55 s): a tiny run straight through vs the same run killed after u5
    (checkpoints at u2 / u4) and restarted on the same input.
    - It really resumes from u4; births fall after the resume point; train updates are 1..6 with no duplicates.
    - **Every row and the final brains are identical: PASS.**
    - Mutation check: restoring a fresh numpy Generator instead of the saved one FAILS the test, so the test has
      teeth.
  - **Default path (no --ckpt) is row-identical to the pinned 5c5b07a** (21/21 rows on the same tiny config).
  - The W2 comm-run harness will use the same `ckpt.py`.

- **Coverage apparatus (ruling 2) built** (comm-toy `65b9bd3`, defaults unchanged; learnability default path verified
  row-identical, 14/14 lives).
  - **Beacons:** `--beacon-spread k` puts the 4 beacons at (+-k, +-k); `--beacon-walk` = one random move per step (agent
    speed). The code is as registered: each beacon broadcasts the sector to its own nearest patch.
  - **Deviation (flagged): `--young-seek`.** A young (juvenile period) that hears nothing steps toward the nearest
    beacon instead of standing still. Otherwise wandering beacons leave the young out of range for good.
  - **Life test `--test heard25`:** the swap is a random derangement among the sectors that life heard >= 25 times
    (other sectors unchanged). A life with < 2 such sectors cannot be scored and counts as a fail.
  - **`--no-train`:** the apparatus gate; with `--sanity`, the blind navigator is also run on the same lives and keys.
- **APPARATUS GATE (i) coverage: PASS in both harnesses** (picked world 0.0013 / 8 / 0.001, navigators `nav_w13`,
  spread 6 + walk; `docs/data/apparatus/`).
  - **Learnability (natural lives):**
    - scripted-listener lives (n 264, median lifespan 2,144): median 8 distinct sectors, 6 sectors heard >= 25x;
    - navigator-policy lives (n 428, median lifespan 891): 7 distinct and 5 >= 25x.
  - **Fast learner:**
    - at its old 600-step lives, richest-patch FAILS (3 distinct, 2 >= 25x): every speaker points at the same single
      richest patch, so its direction moves slowly;
    - **with 1,100-step lives (adapt 800 + test 300; the W2 median lifespan, Cam's ~1,100): all 3 useful topics
      PASS** (nearest-food 7 / 4, richest-patch 4 / 3, distance band 5.5 / 4). Spread 9 gives the same.
    - **Richest-patch is exactly at the bar.**
    - **Change (flagged): fast-learner lives become 1,100 steps.**
- **APPARATUS GATE (ii) scripted control: FAILS so far.** Fixing the test, not the bar.
  - 16 trials x 300 steps: pass 58.7% (true 14.8 vs swap 8.8).
    - The failures are dilution: 88 of 109 have drop < 30%; only 21 are significance failures.
    - Pass rises with the number of well-heard sectors: 0% at 2, 21% at 3, 43-55% at 4-6, 85-87% at 7-8. The probe
      episode re-places the beacons, so much of what it hears falls outside the life's set and is not swapped.
  - **48 trials x 600 steps (Cam's named fixes): 68.2%.** All 84 failures are drop < 30%; zero significance failures.
    More trials cannot close a dilution gap.
  - **Next test fix (running): `--test-start life`.** Each probe episode starts in the life's own world at its end
    (patch centres + the beacons where they were; the learner beside a random beacon).
  - **Deliveries vs blind: passes trivially** (scripted 41-60x blind). In this low-drain world the homeostatic
    navigator eats only ~0.25-0.7 per window, because it barely needs to. **Flag: this half of (ii) is not
    informative here.**

- **RESULT (Nov 10 ~03:35): apparatus gate (ii): the scripted control does not reach 90% under any test fix tried.
  STOP for Cam** (comm-toy `e1353c9`; `docs/data/apparatus/k6_scripted_*.json`; 264 scripted-listener lives each).

  | test variant | trials x window | pass | fails: drop < 30% / significance |
  |---|---|---|---|
  | heard25, whole-window food | 16 x 300 | 58.7% | 88 / 21 |
  | same | 48 x 600 | 68.2% | 84 / 0 |
  | + probe starts in the life's own world | 16 x 300 | 46.6% | 95 / 46 |
  | same | 48 x 600 | 61.0% | 98 / 5 |
  | **heard25, food credited to the last heard TRUE sector (`--score last-heard`)** | 16 x 300 | 58.3% | 57 / 53 |
  | **same** | **48 x 600** | **79.9%** | 50 / 3 |

  - **What limits it: lives with few well-heard sectors.**
    - Best variant by number of sectors heard >= 25x: 2 -> 17%, 3 -> 50%, 4 -> 53%, 5 -> 80%, 6 -> 88%, 7-8 -> 100%.
    - With 2-4 sectors (often adjacent), the derangement is mostly a 45-degree turn, which costs a perfect follower
      little food.
    - At 48 x 600, failures are drop < 30%, not noise; more trials will not close it.
  - **Options for Cam** (each changes what counts as a scorable life or a swap, so it is Cam's call):
    - (a) **a life is scorable only if it heard >= 5 sectors >= 25x.** Scripted control: 91.9% pass on the 75% of lives
      that are eligible. Navigator-policy lives eligible: 60%. At >= 6: 96.5% pass, 54% / 34% eligible. At >= 4: 86.8%.
    - (b) **a true cross-direction swap:** every heard sector maps to one >= 90 degrees away. Not implemented; lives
      whose well-heard sectors are all adjacent could not be scored.
    - (c) **more coverage** (wider spread or faster beacons) to thin out the few-sector tail. An apparatus change; the
      code is unchanged.
  - **Option (c) tried (within the apparatus brief, beacons still at agent speed): spread 9, last-heard, 48 x 600 ->
    68.8%** (260 lives). It is WORSE than spread 6 (79.9%), and the 2-4-sector tail is not thinner (65 vs 66 lives).
    Coverage medians are unchanged (8 / 6 scripted, 7 / 5 navigator). Wider spacing does not fix it.
  - **Last-heard scoring is a metric change, not only a test fix.** "Drop" becomes food credited to well-heard
    sectors, and it would also become the learner's scoring. Cam to accept.
  - **Denominator question for (a):** if lives below the minimum are unscorable and count as fails, ~40% of
    navigator-policy lives are ineligible at >= 5. "Reliance in >= 50% of lives" would then need ~83% of eligible
    lives, a much stricter bar.
    - Suggest: the 50% is over ELIGIBLE lives, with a minimum count of eligible lives per arm (e.g. >= 50).
    - Eligibility reported per arm, since a lever that changes movement changes how many sectors a life hears.
  - **Suggested replacement for the "2x blind" half of (ii):** scripted with true messages vs the same scripted
    listener with silence, on the same lives and keys. That is the VoI of the code in this harness (built,
    `--no-train --sanity`; not yet run).
  - Recommended: (a) at >= 5 with last-heard scoring and 48 x 600. It is the smallest change, and the scripted control
    clears 90% on the eligible lives.

- **Cam, Nov 10 (rulings on the ~04:30 update).**
  1. **Gate (ii) test:**
     - "last-heard" scoring is ACCEPTED as THE metric for the scripted control, the negative control and every learner
       arm (calibrated before any learner data, applied identically to all arms);
     - **(a) ACCEPTED:** a life is scorable iff it heard >= 5 sectors >= 25x;
     - **denominator = eligible lives only:** >= 50 eligible lives per arm (add lives if short), eligibility rate
       reported per arm;
     - if an arm's eligibility differs from the no-lever arm by > 15 points, also report pass rates stratified by
       sector count (5 / 6 / 7-8);
     - (b) as a free secondary, no bar: the pass rate on probes whose swap moved >= 90 degrees.
  2. **Negative control:** a non-listener (wire-off navigator) on the same eligible lives must pass in <= 10%. Both
     control rates are reported with CIs. If the non-listener passes > 10%, the test is too easy: stop and report, don't
     tune.
  3. **VoI half of (ii):** the scripted listener with true messages vs the same listener with silence, same lives and
     keys. **Bar: true-message food >= 1.5x silence, paired > 2 SE.** If it fails, the code isn't worth learning here:
     stop and report.
  4. **Young-seek:** accepted for the apparatus only, as test scaffolding, iff it triggers on geometry (no speaker within
     the hearing radius), never on the message channel. It stays out of the W2 comm run unless M approves it as an
     inborn trait.
  5. **Fast learner:** 1,100-step lives accepted. Richest-patch: try a faster beacon walk for margin (wider spread is
     ruled out). Score held-out generalisation on qualifying lives only, and report how many qualify.
  6. **Freeze:** once (2) and (3) pass, freeze the test (commit hash here). Then learnability 2 arms x 5 seeds (no
     levers vs all approved levers), then fast-learner 4c with the trunk frozen. Bars as registered; batch cap $8 total.
  7. **Laptop: only checks under ~10 min.** The ~20 min apparatus jobs and both arm runs go to Modal (small CPU
     containers, --ckpt on).
  8. **(e):** dedupe, then analyze_pop.py against the registered u7500 bars. Send the first three seeds as they land;
     the verdict waits for s322.
- **Implemented** (comm-toy `b61afb2`):
  - `--min-sectors 5` eligibility; pass over eligible lives with Wilson 95% CIs; stratified 5 / 6 / 7-8;
  - the >= 90 degree secondary, defined as **probes whose derangement moves the well-heard sectors >= 90 degrees on
    average** (requiring every sector to move >= 90 degrees left no qualifying probes in a smoke run). Lives need
    >= 4 such probes;
  - negative control = the untrained navigator (zero hearing rows: a non-listener), true vs swap on the same lives and
    keys;
  - VoI = the scripted listener with true messages vs muted hearing, same lives and keys;
  - young-seek now triggers on geometry (Chebyshev distance to the nearest beacon > R_HEAR). This is identical to the
    old trigger whenever hearing is not muted, so the earlier apparatus numbers stand.
  - **`learnability.py --ckpt`:** bit-identity test (all levers; prototype world so deaths follow the resume), and a
    mutation (fresh rng) fails it.
  - **Fast learner `--beacon-speed`:** speed 2 and 3 do NOT add margin. Richest-patch stays at 4 distinct / 3 heard
    >= 25x, and the heard fraction falls 0.62 -> 0.34 / 0.30 (speakers outrun listeners). Speed stays 1.
  - Modal: new app `throng-w2jobs` (`scripts/modal_w2jobs.py`): CPU 4 cores; --ckpt to the volume, committed every
    2 min.
- **REGISTERED (before data): apparatus gate (ii) run `app_gate_scripted`** (Modal, ~$0.2).
  - Picked world, nav_w13; spread 6 + walk + young-seek; heard25 + last-heard; >= 5 sectors >= 25x; 48 probes x 600
    steps; 16 worlds x 150 updates; no training; scripted listeners.
  - **Gate (ii) PASSES iff:** >= 50 eligible lives AND scripted control >= 90% (eligible) AND non-listener <= 10% AND
    VoI true >= 1.5x silence with paired > 2 SE.
  - **If it passes, the test is frozen at `b61afb2`.**

- **RESULT (Nov 10 ~06:35), PARTIAL: (e) population, 5 of 8 seeds complete** (deduped: the last complete segment;
  `docs/data/pop_e/analyze_pop_partial_5seeds.txt`; POP s320 / s321 / s323, control s325 / s327).
  - **Primary at u7500:** cross-spot drop +1% / -0% / -3% (paired ~0, SE 0.01); true-message deliveries 0.42 / 0.52 /
    0.44 vs the gain bar 1.41 (control 0.41 + 1.0). **0/3 POP seeds pass.**
    - **The primary outcome is already determined: at most 2/5 < 3/5 -> rung 3 FAIL**, whatever s322 / s324 show.
      The formal verdict waits for s322, per Cam.
  - **Secondary MI (bits, shuffle-corrected):**
    - POP: 1.14-1.29 at u1500 -> 0.17-0.22 at u3500 -> 0.03-0.05 at u5500 -> 0.00-0.01 at u7500.
    - Control: 1.16-1.38 -> 0.40-0.52 -> 0.03-0.04 -> 0.006.
    - The founders' code dies out through turnover in BOTH arms by generation 3; use does not keep it alive. POP
      median at u7500 0.010 vs control 0.006: FAIL.
  - **Fire 5 at u9000:** 0/3 (told-fire-5 crafts no higher than control).
  - **Remaining:**
    - s322 and s326 are finishing (5c5b07a).
    - **s324 was preempted AGAIN at ~u6329 (~05:35) and restarted from u1.** I cancelled that restart and relaunched
      s324 at 06:32 on `throng-pop-ck`, which is checkpointed: comm-toy `003ed2c`, default path row-identical to
      5c5b07a, `--ckpt` every 250 updates, volume committed every 2 min. Same seed and args; output
      `pop_on_s324_003ed2c.jsonl`; ETA ~14:30.
  - **Cost:** (e) ~$10.1 so far (estimated from metered spend); finishing adds ~$1.3, so ~$11.4 against the $12 cap.
    Option for Cam: cancel s324 (~$1.0 saved); the primary outcome is already fixed.

- **RESULT (Nov 10 ~06:40): fast-learner 4c VoI check: MARGINAL, and the FL life test is not calibrated. STOP for Cam
  before the frozen-trunk pilot** (comm-toy `62b6758`; `docs/data/fl_4c/`; picked world, spread 6 + walk, 1,100-step
  lives, 32 codes x 8 episodes x 4 listeners).
  - **Built:**
    - `--freeze-trunk` (only side_enc / gru / side_head + the value head learn);
    - per-episode qualification (an episode qualifies iff its listener heard >= 5 tokens >= 25x in the 800-step
      adaptation; a code is scorable with >= 4 qualifying episodes);
    - `--scripted-voi`: a scripted listener that decodes the life's code perfectly and walks the decoded direction,
      true vs silence on the same episodes;
    - `--score last-heard` (the ruled metric).
  - **Nearest-food, the useful training topic:**
    - whole-window scoring: VoI 0.70x (navigator fallback; z -3.9) / 1.09x (random fallback);
    - **last-heard scoring: 1.53x (z 3.3, navigator fallback) PASS / 1.44x (z 4.1, random fallback) just under 1.5x.**
  - **Richest-patch (the held-out topic): only 11-15 of 1,024 episodes qualify (1-1.5%).** Unassessable. Faster beacon
    walks do not help (above).
  - **The FL test's positive control fails: the perfect decoder passes the true-vs-swap test in only ~10% of scorable
    codes** (nearest-food, either fallback; learnability's calibrated test gives 92%). A frozen-trunk pilot scored on
    this test would be uninterpretable.
  - **Appetite confound found (applies to learnability's VoI too):** with the navigator as the scripted listener's
    silence fallback, the comparison partly measures the navigator's satiety.
    - The fast learner floors energy (hungry navigator): VoI looks low. Learnability (sated navigator, idles): VoI
      looks high (10.5x in a smoke run).
    - With a random-move fallback in both arms (appetite-free), the learnability smoke gives **2.8x (z 7.1)**: the code
      is genuinely worth something there.
    - Learnability now reports both (`voi_random_fallback`). The registered VoI bar used the navigator-fallback form.

- **RESULT (Nov 10 ~06:45): APPARATUS GATE (ii) PASSES** (`docs/data/apparatus/app_gate_scripted_b61afb2.json`; Modal).
  - 264 scripted-listener lives (median lifespan 2,144); **197 eligible (74.6%)**.
  - **Scripted control 91.9%** (Wilson 95% CI 87.2-94.9%; bar >= 90% on the point estimate). Stratified: 5 sectors
    80% (n 55), 6 88% (n 42), 7-8 100% (n 100).
  - **Non-listener (negative control) 0.0%** (CI 0-1.9%; bar <= 10%).
  - **VoI: true 23.7 vs silence 6.9 food per probe = 3.42x, paired z 50** (bar >= 1.5x, > 2 SE). This is the
    navigator-fallback form; the appetite-free form was not in this run.
  - Secondary (no bar): probes whose swap moved the well-heard sectors >= 90 degrees on average: 92.4% (197 lives).
  - Coverage (i) re-confirmed: median 8 distinct / 6 sectors >= 25x.
  - Note: the control's CI lower bound (87%) is below 90%. The bar was on the point estimate.
- **TEST FROZEN at comm-toy `b61afb2`** (Cam ruling 6). The learner arms run at `62b6758`.
  - Its diff from `b61afb2` adds training-side flags only (--seek-age, --snap-ages, --ckpt), the appetite-free VoI
    and report fields.
  - **Verified: the same gate config at both commits gives identical per-life results (true / swap / pass / blind)
    and an identical heard25 report** (8 lives, tiny config).
- **REGISTERED (before data): learnability 2 arms x 5 seeds** (Modal `throng-w2jobs`, plan `learn_arms`, `62b6758`,
  --ckpt on; est. ~$2).
  - **Common to both arms:**
    - picked world; nav_w13 navigators; 16 worlds x 4 learners x 150 updates;
    - spread 6 + walk; young-seek as scaffolding at `--seek-age 500` in BOTH arms (geometry trigger; off in the test);
    - the frozen heard25 test: last-heard, >= 5 sectors >= 25x, 48 probes x 600 steps;
    - age snapshots at 250 / 500 / 1,000 for steps to first reliance.
  - **No levers:** `--juvenile 0`, pred 0, replay 0, copy 0, young-lr 1.
  - **All levers:** `--juvenile 500 --pred 1.0 --replay 8 --copy 1.0 --copy-replay --young-lr 4`.
    - **"Copy signals" has no counterpart in this listener-only harness** (learners do not speak); flagged.
  - **Bar (registered):** cross-direction reliance >= 30% (paired > 2 SE) in >= 50% of ELIGIBLE lives, per arm,
    >= 50 eligible lives. Eligibility rate reported per arm; stratified 5 / 6 / 7-8 if eligibility differs from the
    no-lever arm by > 15 points. Steps to first reliance vs median lifespan.
  - Ablate only if all-on passes.

- **Cam, Nov 10 (rulings on the ~06:45 / ~06:46 reports).**
  1. **(e) population: VERDICT FAIL as registered.**
     - Primary 0/3 POP seeds, so at most 2/5 < 3/5. Secondary FAIL (MI at u7500: POP 0.010 vs control 0.006). Fire 5:
       0/3.
     - **s324 CANCELLED** (07:03). s322 and s326 finish and go into the record.
     - **Recorded: "Separate-brains toy population: the founders' code dies through turnover in both arms; cultural
       transmission not shown. Consistent with W2: one-life learnability is the bottleneck." The toy population is
       CLOSED.** Transmission moves to W2 once learnability passes.
     - Free diagnostic from the existing dumps (laptop): per generation, speaker MI and listener reliance by age. Did
       any newborn (gen 2+) ever acquire the founders' code? Did the founders' listeners rely at u1500?
     - Dictionaries per generation go to `docs/data/for_m`.
  2. **Gate (ii) PASS accepted.** The bar was on the point estimate (91.9%). **CI caveat: the 95% CI lower bound is
     87.2%, below 90%.**
  3. **VoI:** the registered bar stands for this gate (no moving it after the fact). The random-fallback VoI on the
     full gate lives is a REPORTED number (`app_gate_voir`, launched 07:03). **From now on every harness's VoI bar needs
     BOTH forms >= 1.5x** (navigator fallback and random fallback).
  4. **Copy signals** applies in the W2 comm run (newborns speak), not here.
  5. **Young-seek in both arms** (seek-age 500, geometry trigger, off in the test): accepted.
  6. **Fast learner 4c: PARKED, no spend.**
     - If learnability all-on passes, it stays parked.
     - If all-on fails, recalibrate it with the learnability test design (last-heard, eligibility, stratified). The
       held-out topic may be replaced first: richest-patch cannot reach coverage.
  7. **Learnability arms decision tree (registered now).** Bar per arm as registered; also reliance at ages 250 / 500 /
     1,000 and the age at first reliance vs median lifespan.
     - **ALL-ON PASS:** leave-one-out ablations, 6 arms x 3 seeds (~$3.6, inside the $8 cap). Then report; Cam writes
       the W2 comm-run registration.
     - **ALL-ON FAIL with reliance rising with age** (1000 > 500 > 250, paired > 2 SE): learning is real but too slow.
       Report the slope and the extrapolated age at 30%. Launch nothing; Cam chooses between a longer childhood and
       stronger levers.
     - **ALL-ON FAIL, flat:** rerun the swap-on-predictions check (does the predictive head use the message?), laptop
       only; report.
     - **NO-LEVER PASS:** report immediately.
  8. Spend fine (~$20.65; batch ~$0.5 of $8).
  - **Deviation (flagged): the age trend cannot be tested paired.** The running arms (`62b6758`) store each age's pass
    fraction over the eligible lives that reached it, not each life's pass at each age. So the trend is tested with a
    two-proportion z-test between consecutive ages (pooled over an arm's seeds), the later set being a subset of the
    earlier. Rising = 1000 > 500 > 250 with each step z > 2. Per-life snapshot outcomes are to be stored in later runs.

- **RESULT: (e) transmission diagnostic (free, from the existing dumps; 5 complete seeds; s322 / s326 to be appended)**
  (`docs/data/pop_e/transmission_diag.py`, output `transmission_diag_5seeds.txt`; dictionaries for M in
  `docs/data/for_m/pop_e_dictionaries_5seeds.json`).
  - **Q2: was there a working channel to pass on? YES.**
    - At u1500 (all founders except slot 0, just replaced) POP population cross-spot reliance is **52% / 53% / 43%**
      (s320 / s321 / s323), with founders' speaker MI 1.1-2.0 bits per brain.
    - It collapses after turnover: 1-7% at u3500, ~0 from u5500 on.
  - **Q1: did any newborn (gen >= 2) acquire the founders' code? NO.**
    - Across 17 newborn observations per seed (each brain at each eval point), **a newborn's modal word per fire never
      matches the founders' pooled modal word (agreement 0.00 everywhere)**.
    - POP gen-2 newborns carry only 0.13-0.35 bits at u3500 (ages 500-1,500); gen 3+ ~0.
  - **Caveats:**
    - The founders do not share one code: each founder's words match the founders' pooled dictionary on only 25-50% of
      fires (separate brains, separate words).
    - Control-arm (wire-off) newborns carry MORE fire information than POP's (0.34-0.82 bits at u3500) although no
      listener can use it. Newborn MI is not evidence of transmission.
    - The ~0.62 bits of the age-0 brain at u9000 in every seed is an inborn correlation of a fresh navigator once fire 5
      is lit, not acquired code.
  - **Reading:** the founders had a working channel; nothing of it was passed on. Each new generation starts from a
    navigator with no code, and one life with copying (imit 1.0, sensitive period 1,000) does not acquire the elders'
    words. This is the toy analogue of the W2 one-life learnability bottleneck.
- **RECORDED (Cam): "Separate-brains toy population: the founders' code dies through turnover in both arms; cultural
  transmission not shown. Consistent with W2: one-life learnability is the bottleneck." The toy population is CLOSED.**

- **RESULT (Nov 10, read ~18:10): LEARNABILITY 2 ARMS x 5 SEEDS (frozen test): ALL-ON FAIL, reliance RISING with age;
  NO-LEVER FAIL, flat zero.** (`docs/data/learn_arms/`: per-seed JSONs + logs, `summarize.py` (registered),
  `age_trend.py`; Modal `62b6758`; all 10 exited 0.)
  - **No levers:**
    - pass 0/934 eligible lives (0.0% in every seed; CI upper bounds ~2%);
    - eligibility 15-20%; median lifespan ~340; **12 gradient steps per life**;
    - 0% at every snapshot age (250 / 500 / 1,000).
  - **All levers:**
    - pass 4-11% per seed (s0 11.0%, s1 9.1%, s2 10.1%, s3 3.9%, s4 4.7%); **pooled 90/1,164 = 7.7%** (bar >= 50%):
      FAIL in 5/5 seeds;
    - eligibility 58-64%; median lifespan ~890; 476-510 gradient steps per life.
  - **Eligibility differs by 43 points**, so stratified per the ruling. All-on by sector count: 5 -> 1-7%, 6 -> 3-12%,
    7-8 -> 4-17%. No-lever: 0% in every stratum. The all-on > no-lever difference holds within every stratum.
  - **Age trend (all-on, pooled):** age 250 2.7% (32/1,164) -> 500 6.4% (74/1,164) -> 1,000 10.4% (69/661).
    - Two-proportion z: +4.2 and +3.1, so **RISING** under the registered rule (1000 > 500 > 250, each step z > 2).
    - Caveat: the 1,000 set is the lives that survived to 1,000 (a subset), so survivor selection may flatter the late
      point.
  - **Extrapolation (corrected ~18:20; see `age_trend.txt`).** What is extrapolated is the FRACTION OF LIVES
    PASSING. The registered arm bar is 50% of eligible lives; "30%" is also given, since Cam's wording allows either.
    - Segment slopes:
      - 250 -> 500: **14.4 points per 1,000 steps** (the SAME 1,164 lives at both ages, so no survivor selection);
      - 500 -> 1,000: **8.2 points per 1,000** (survivors only; the flatter step).
    - **To 50% (the bar): ~3,700-5,800 steps** (steep to shallow slope; the 3-point linear fit gives ~4,850). That is
      ~4-7x the median lifespan of ~890.
    - **To 30%: ~2,400-3,400** (linear ~2,900).
    - A log-age fit gives ~36,000 to 30%: the curvature is unknown from 3 points.
    - The unpaired z understates the paired z (pass outcomes correlate within a life), so the deviation is
      conservative.
  - **Reliance is not stable within a life:** the share of all-on lives that pass at ANY point (9.5-17%) exceeds the
    end-of-life pass rate (3.9-11%). Some lives pass at a snapshot and later stop passing.
  - **First reliance:** 9.5-17% of eligible all-on lives ever pass at a snapshot or at death; the median first age
    among those is 500 (s1: 735), against a median lifespan of ~890.
  - **Lifespan confound in the no-lever arm, partly resolved by the matched-age snapshots:**
    - With juvenile 0, no-lever newborns live ~340 steps (~12 gradient steps per life vs 476 all-on).
    - **At age 1,000 both arms have had about the same number of PPO updates: no-lever 0/380 eligible lives pass,
      all-on 69/661 (10.4%).**
    - So plain RL gives 0% at the age where the lever package gives ~10%. "The levers beat plain RL at matched age" is
      supported; WHICH lever carries it is not (that is what the ablations would show).
    - A longer childhood with NO levers has a 0% data point behind it.
  - **Branch (Cam's registered tree): ALL-ON FAIL with reliance rising -> learning is real but too slow for one life.
    Report the slope and extrapolation; LAUNCH NOTHING.** Cam to choose between a longer childhood and stronger levers.
- **RESULT: gate rerun at `62b6758` (`app_gate_voir`) reproduces the frozen gate exactly** (scripted 91.88%,
  non-listener 0%, 197 eligible).
  - **Appetite-free VoI (random fallback, reported): true 25.6 vs silence 8.3 = 3.09x, paired z 55.**
  - Navigator-fallback form: 3.42x. Both forms are >= 1.5x.
- **RESULT: (e) final record, 7 seeds** (`docs/data/pop_e/analyze_pop_final_7seeds.txt`, `transmission_diag_7seeds.txt`;
  dictionaries `docs/data/for_m/pop_e_dictionaries_7seeds.json`).
  - **Primary 0/4 POP seeds** (s322: cross drop +1%, true-message 0.45 vs gain bar 1.42). **Secondary FAIL** (POP
    median 0.010 vs control 0.006). **Fire 5: 0/3** (s322 has no fire-5 probe).
  - s326 complete. **s322 incomplete** (stopped at u8692 in its 7th segment), but its u7500 primary and MI are
    complete. s324 cancelled per Cam.
  - Transmission diagnostic on 7 seeds, unchanged: founders' reliance at u1500 43-53% (s322 52%); newborn-founder word
    agreement 0.00 in every seed.
  - **VERDICT FAIL as registered; toy population CLOSED.**
- **COST OVERRUN, disclosed (my error):** (e) cost ~$15.15 against its $12 cap (throng-pop $6.51 on Nov 9 + $8.57
  on Nov 10, throng-pop-ck $0.08): **26% over, beyond the 25% leeway.**
  - s322 was preempted yet again at ~11:30 and restarted from u1 on the un-checkpointed app.
  - When I moved s324 to the checkpointed app, I did not move s322.
  - My session ended ~07:20 and took the Mac guard with it (heartbeat stale from 07:21). Nothing watched s322 until
    the operator stopped throng-pop at ~17:40.
  - The global $41 guard cap was never at risk (metered $24.76).
  - **Lessons:**
    - any run over 2 h goes on a checkpointed app from launch;
    - a dead guard must be noticed (`guard_check.sh` at the start of every session);
    - per-item caps need their own watch, not only the global guard.
  - New-work batch (cap $8): throng-w2jobs $2.75 + pop-ck $0.08 = ~$2.83.

- **Cam, Nov 10 (rulings on the ~18:20 report).**
  1. **Which 30%: the registered bar is 50% of eligible lives passing, a passing life having reliance >= 30%.**
     Crossings, labelled:
     - **ARM BAR (50% of lives pass): ~3,700-5,800 steps (4-7x a life); linear 3-point ~4,850.** The log-age fit makes
       it far worse.
     - (Secondary) 30% of lives pass: ~2,400-3,400 steps; linear ~2,900.
  2. **Read accepted.** Matched age (0/380 vs 69/661) shows the lever package beats plain RL. No-lever gets ~12
     gradient steps per life vs all-on ~480 (40x), so the lead hypothesis is **in-life learning compute**. "Longer
     childhood without levers" is off the table.
  3. **Next batch: dose-response** (compute per life vs experience per life).
     - Frozen test b61afb2, same eligibility, young-seek as before, all-on base, 5 seeds each:
       - **R32:** replay 8 -> 32;
       - **R128:** replay 8 -> 128;
       - **J2000:** juvenile 500 -> 2000 (replay 8).
     - 2-min price probe first. **Item cap $4** (batch total $8, ~$2.83 used); if the probe says > $4, cut R128 to 3
       seeds.
     - Report per arm: pass at ages 250 / 500 / 1,000 (+ 2,000 for J2000) and at death; ever-pass vs at-death; pass vs
       cumulative gradient steps; median lifespan; eligibility.
     - **Registered decision:**
       - any arm >= 50% at death (>= 50 eligible) -> report; that setting goes into the W2 registration, ablations
         after;
       - R arms rise with dose (age-1000 pass R128 > R32 > 10.4%, z > 2) but none passes -> compute-limited; Cam picks
         the next dose or the fast learner;
       - R flat, J2000 rises -> experience-limited; longer childhood becomes a W2 life-history question;
       - all flat -> the learner is the limit, not the dose; the fast learner becomes the priority.
  4. **Free checks first** (laptop; existing snapshots and dumps):
     - (a) prove each lever ran in all-on (its own loss or signal is nonzero and changes over a life), and say who
       copy-actions copies;
     - (b) prove copying ran in (e): the copy-signal loss over a gen-2 newborn's life, and newborn-vs-elder token
       agreement on the same inputs vs chance. If it was a no-op, fix it before copying goes into W2; (e)'s verdict then
       reads "uninformative" rather than "transmission failed";
     - (c) the predictive-head swap check on the all-on snapshots.
  5. **Fast learner:** free laptop recalibration now with the learnability test design:
     - last-heard scoring, eligibility, stratified probes;
     - positive control >= 90%, negative control <= 10%, both VoI forms >= 1.5x;
     - the new held-out topic picked and registered before any learner runs;
     - no Modal.
  6. **(e) overrun accepted.** Addition: **the per-item watch must STOP the item at cap + 25%**, not just report it.
     The Modal guard (waiting on M's secret) fixes the guard dying with the session.
  7. (e) closed, FAIL as registered (7 seeds); check 4b decides how the verdict reads.

- **REGISTERED (before data): dose-response batch `dose`** (Modal `throng-w2jobs` at comm-toy `bd6f4af`; test path
  re-verified identical to the frozen `b61afb2`, 8/8 lives; --ckpt on).
  - **Price probe (laptop, training only; the eval cost is known from the all-on arms):**
    - training per update in steady state: R128 ~28 s (~70 min of training), R32 ~7 s by linear scaling (the probe
      window was too short to read), J2000 3.4 s (~9 min);
    - est. per run: R32 ~$0.22, R128 ~$0.42, J2000 ~$0.16;
    - 5 + 5 + 5 seeds = ~$4.0, at the $4 cap. **Per the rule, R128 is cut to 3 seeds: total est. ~$3.2.**
  - **Arms:**
    - all-on base (juvenile 500, pred 1.0, copy 1.0, copy-in-replay, young-lr x4) plus: **R32** (replay 32) x5,
      **R128** (replay 128) x3, **J2000** (juvenile 2000, replay 8) x5;
    - snapshots 250 / 500 / 1,000 (+ 2,000 for J2000); per-life snapshot pass and gradient steps are now stored, so
      age trends can be tested PAIRED;
    - everything else as the all-on arm (frozen heard25 test, >= 5 sectors, 48 x 600, seek-age 500, spread 6 + walk).
  - **Flag:** in this code `--juvenile` also sets the period over which young-lr x4 decays. J2000 therefore lengthens
    both provisioning AND heightened plasticity (as specified: juvenile 500 -> 2000).
  - **Decision rule: as Cam registered (above).** "Rising with dose" = age-1,000 pass R128 > R32 > 10.4% (two-proportion
    z > 2 per step).
  - **Item watch:** `~/throng-smoke/item_watch.sh`, APP throng-w2jobs, CAP 4.0. It **stops the app at $5.00** (cap +
    25%), counting all metered spend since its start (only this item runs).

- **RESULT (Nov 10 ~18:50): FREE CHECKS 4a-4c** (laptop; comm-toy `c92d447`; `docs/data/check_4b/`).
  - **(a) Every lever ran in the all-on arm.** `--log-levers`, 30 updates, all-on config, picked world; each lever's own
    signal on the same rollout, measured before the update, after the PPO epochs, and after the replay passes:
    - **Predictive aux:** loss 0.89 at mean age ~64, falling to 0.06-0.14 later in life.
    - **Copy actions:** CE 5.8 at the start of life, falling to ~1.3-1.9. 64 learners copying at mean age 64, falling
      to 3-8 by age ~1,200 (copying stops at age 1,000).
      - **Who it copies: 2 immortal scripted elders.** They forage by the heard code (eat on food, head for visible
        food, else walk the heard sector) and are copied when within hearing range of a young learner.
    - **Replay:** 32 extra passes per update once memory is full. Isolated effect per update: **the replay passes cut the
      predictive loss by 0.063** (the PPO epochs by 0.038).
    - **Copy-in-replay:** **cuts the copy CE by 0.98 per update** (the PPO epochs by 0.16).
    - **Young-lr:** factor ~3.6 near birth, decaying to 1 over the juvenile period.
  - **(b) Copying in (e) RAN but was INEFFECTIVE (not a strict no-op).** `pop_toy --log-imit` (tiny config, 600
    updates, one newborn copying founders) and `--copy-diag` (the saved u7500 brains of s320 / s321 / s323):
    - **The copy loss is nonzero and falls (44.7 -> 21.1 nats over 600 updates) but stays ABOVE uniform** (~7 nats
      per slot vs log 64 = 4.2).
    - Newborn-vs-elder argmax token agreement on the copied inputs stays at chance: 0.9-2.0% vs 0.7-1.5% for shuffled
      targets, at most a hint (2.0 vs 0.9%) by ages 450-600.
    - On the real u7500 brains, per-slot agreement of every brain with every other on the elder's own sender inputs
      is **0.5-4.6%, at chance** (fresh-navigator chance 1.6-2.7%; 1/64 = 1.6%). This includes the brain copying at
      age 500 and the one that has just finished at age 1,000.
    - **Likely cause: `TAU = 0.08`.** Token logits are VQ distances / 0.08, so every brain's token policy is nearly
      one-hot. A newborn starts confidently wrong, and cross-entropy on the message head moves it only slowly.
    - **Reading for (e):** newborns never came to emit their elders' tokens, so (e) did not test cultural transmission
      with a working copy mechanism. **Proposed verdict wording: "transmission uninformative: the copy pathway was
      ineffective (TAU 0.08)"**, not "transmission failed". (e) stays closed.
    - **Before copying goes into W2:** a copy-pathway unit check (a newborn must reach above-chance agreement with a
      fixed elder within its sensitive period), e.g. a softer temperature for the copy loss, or copying in z_e space.
  - **(c) The predictive head still ignores the message, with coverage fixed.** 64 trained all-on lives (s0
    checkpoint at u124) x 4 true-message episodes: food-in-view-4-ahead MSE 0.0862 true vs 0.0857 with the heard
    sector rotated by 4. **Swap increase -0.5%, paired z -0.9.**
    - Reading (not tested): the target (food within the 7x7 view four steps ahead) may be barely informed by a
      direction to a patch beyond view.

- **RESULT (Nov 10 ~19:15): fast-learner recalibration (free, laptop): NOT CALIBRATED. The positive control fails
  under every probe design; STOP for Cam** (comm-toy `a824ffa`, `fastlearner.py --calib`; `docs/data/fl_calib/`).
  - **Design ported from the frozen learnability test:**
    - a life = one listener's 800-step adaptation in one world;
    - well-heard tokens = >= 25x during adaptation; eligible iff >= 5 well-heard;
    - probes true vs a derangement among the life's well-heard tokens, last-heard credit;
    - pass = drop >= 30% AND paired > 2 SE over the probes; Wilson CIs, stratified 5 / 6 / 7-8.
    - Positive control = a scripted decoder (decodes the life's code perfectly, walks the decoded direction). Negative
      control = the untrained side memory (zero side head = the navigator, message-blind). VoI = scripted true vs
      silence, navigator AND random fallback.
  - **Three probe designs, nearest-food (picked world, spread 6 + walk, family B):**

    | probe design | eligible | positive (nav / random fallback) | negative | VoI nav | VoI random |
    |---|---|---|---|---|---|
    | in place (continue the adapted state, 8 x 300) | 25 / 64 | 0% / 4% | 0% | 1.58x (z 3.4) | 1.06x (z 1.2) |
    | fresh world, new patches (24 x 600) | 54 / 128 | 3.7% / 12.5% | 0% | 2.42x (z 17) | 1.70x (z 15) |
    | fresh world, the life's patches (24 x 600) | 54 / 128 | 0% / 7% | 0% | 2.62x (z 16) | 1.57x (z 11) |

  - **So in this harness the code has clear value** (VoI both forms >= 1.5x with fresh probes) and the negative control
    is clean. But **a perfect decoder does not lose >= 30% of its credited food when its well-heard tokens are
    deranged** (learnability's identical design: 92%).
    - The cause is not found. Candidates: fewer well-heard tokens per life (median 3-4 vs 6-8 in learnability, so
      derangements are often near-adjacent); hearing only from wandering speakers within radius 9 for a few steps
      before the decoder walks out of range.
    - Not tuned further on my own: three designs tried, and more would be forking paths.
  - **New held-out topic, candidate second_nearest_patch_dir (topic 6): NOT viable.**
    - Scripted eligibility is 12-17 / 128: the decoder walks away from the speakers.
    - VoI random fallback 1.49x.
    - No held-out topic is registered yet; the FL track stays parked.

- **RESULT (Nov 10, read ~23:05): DOSE-RESPONSE: NO ARM PASSES; MORE REPLAY PASSES DO NOTHING; J2000 DOES NOT HELP
  PAST AGE ~1,000 (two confounds below)** (`docs/data/dose/`: 13 per-seed JSONs + logs, all exited 0;
  `dose_summary.py`, output `dose_summary.txt`; item spend $3.54 of the $4 cap).

  | arm | eligible (rate) | pass at death | ever | age 250 / 500 / 1,000 (/ 2,000) | grad steps / life | median lifespan |
  |---|---|---|---|---|---|---|
  | all-on R8 (base, learn_arms) | 1,164 (61%) | 7.7% | ~13% | 2.7 / 6.4 / 10.4% | 476 | ~890 |
  | R32 x5 | 1,302 (59%) | 6.5% | 13.4% | 4.8 / 7.0 / 9.8% | 1,820 | ~865 |
  | R128 x3 | 880 (58%) | 6.0% | 13.1% | 3.5 / 5.2 / 9.2% | ~7,100 | ~855 |
  | J2000 x5 | 807 (82%) | 9.7% | 19.7% | 4.5 / 8.6 / 11.4 / 9.3% | ~1,350 | ~2,540 |

  - **Paired age trends** (McNemar on the same lives; per-life snapshots now stored):
    - R32: 250 -> 500 z +3.0; 500 -> 1,000 z 0.0.
    - R128: +1.9; +1.6.
    - **J2000: +3.8; +2.8; then 1,000 -> 2,000 z -1.9** (47 lives lost reliance, 30 gained).
  - **Pass vs cumulative gradient steps (quartile bins; the steps are mostly replay / copy passes), flat in the R arms:** R32 4.8 / 4.5 / 2.4 / 5.0%; R128 3.5 /
    3.5 / 2.4 / 4.5%. In J2000 it rises with steps, but steps track age there.
  - **Registered decision:**
    - any arm >= 50% at death: **none**;
    - **R rises with dose: NO.** Age-1,000 pass: R8 10.4% -> R32 9.8% (z -0.4) -> R128 9.2% (z -0.3), with 4x / 15x
      more gradient steps per life. Not compute-limited;
    - J2000: rises within life to age 1,000, as the base does, then turns down. At age 1,000 it is no different from
      the base (11.4% vs 10.4%, z +0.6). The extra childhood (1,000 -> 2,000+) adds nothing.
    - **Registered branch: "all flat" (with respect to dose).** Flagged: J2000's within-life rise to age 1,000 could
      be read as "J2000 rises", but it is the base's rise and does not continue.
  - **CONFOUNDS (found after the read; defaults confirmed in learnability.py): the dose arms did not vary what they
    were meant to vary.**
    1. **`--mem 4`:** replay re-passes the SAME 4 most recent rollouts (256 steps). R32 / R128 add passes over the
       same small memory, not more distinct experience.
       - Replay trains only the predictive loss and copy-in-replay, and check (c) shows the predictive head ignores
         the message.
       - The "gradient steps per life" (1,820 / 7,196) are mostly these replay passes; the PPO policy updates per life
         were the same in every R arm.
       - **So the finding is "more replay passes over a 4-rollout memory do not help", NOT "in-life compute is not the
         limit".**
    2. **`--young 1000`:** copying elders' actions stops at age 1,000 in EVERY arm, J2000 included (J2000 lengthened
       provisioning and the young-lr decay, not the copy window).
       - **J2000's downturn 1,000 -> 2,000 (paired z -1.9) starts exactly when copying stops.** This is consistent
         with reliance being carried by copying and fading after it ends.
       - J2000 therefore did not cleanly test "a longer childhood".
    - So "the learner is the limit -> fast-learner priority" is **premature**. The fast-learner branch is blocked
      anyway (its positive control does not calibrate).
    - Arms these confounds point to (not launched; Cam's call): **J2000 with `--young 2000`** (copying lasts the whole
      childhood) and **R32 with a larger `--mem`** (replay sees more distinct experience).
    - Batch headroom: $2.83 + $3.54 = **~$6.37 of $8 used, ~$1.63 left.**
  - Note: the guard and item watch died with the session again at ~20:23; all 13 jobs had finished at 20:13 (no
    unwatched spend). Guard restarted 23:03.

- **Nov 11: handoff and proposal written (no new data).**
  - Live handoff: `docs/HANDOFF_2026-11-11.md` (status, established facts with tags, toolbox, ranked work order, traps).
  - Proposal for Cam and M: `docs/NORTH_STAR_V2.md` (what we have been doing wrong; architecture v2; roadmap v2).
    - Main points: no gradient steps inside a life (learning in memory, slow weights across lives); a recurrent
      agent; adaptation before language in the ladder; inborn codes allowed, culture shown by cross-fostering; one
      harness and one probe suite; explore and confirm lanes.
    - Not adopted. Nothing in it overrides a ruling.

- **Cam, Nov 11-12: rulings on NORTH_STAR_V2 (4e73d85) and the open ~23:10 items** (supersedes his 09:27Z paste).
  0. **v2 ADOPTED as the mainline**, with the amendments below. Literature checked by Cam: RL^2 (Duan et al. 2016),
     "Learning to reinforcement learn" (Wang et al. 2016) and AI-GAs (Clune 2019) say what v2 cites them for;
     Bhoopchand et al. 2023 (Nature Communications) as described. Read its ablations before designing stage 1.
  1. **~23:10 items:**
     - dose reruns CANCELLED (they test in-life gradient learning, which v2 drops); keep the $1.63;
     - **toy population verdict: "transmission uninformative (copy pathway ineffective, temperature 0.08)"**
       [the cause in brackets was WITHDRAWN Nov 12: see the copy-pathway unit test below];
     - fast learner un-parked and folded into stage 1 as the main line, in the unified harness (not the old FL
       test);
     - idea A becomes v2's "next meal" head, trained on the slow weights across lives.
  2. **Amendments:**
     - (a) inborn codes only if they arise from training or selection on the world's pressures; claim name stays
       "inborn signalling" until cross-fostering shows culture;
     - (b) the stage 1 gate adds foraging within 10% of the navigators, and both VoI forms >= 1.5x in the unified
       harness;
     - (c) stage 1 has two arms from the start:
       - **listen-only:** associative learning from own meals;
       - **demonstrators:** scripted perfect followers acting on that life's random code, then dropping out, with
         the "where others will be" head;
     - (d) the adaptation yardstick is the measurable version of "surpassing"; M's full goal stays the north star;
       the LLM-agent comparison is M's call, not before stage 2;
     - (e) two lanes: EXPLORE (free or < $1, no bars, labelled) and CONFIRM (registered). Report effects with
       intervals, pooled over lives. Required before every launch: the resolved config, the arm diff, and the
       lever-did-work check;
     - (f) **W2 is the mainline. The toy and the production network are ARCHIVED:** code frozen, no further spend.
       Final status: **production network: rung 2 met Nov 9; toy: closed.**
  3. **Work order:**
     - (i) stage 0, a random code per life, gate perfect >= 90% and deaf <= 10%;
     - (ii) copying repair + unit test: a newborn copying a frozen elder reaches >= 50% agreement with the elder's
       top word per situation within 500 steps, chance reported;
     - (iii) stage 1 recurrent agent (GRU 128-256), slow weights across lives, no in-life gradient; 10-min laptop
       pilot, EXPLORE lane: reliance must rise with tokens heard;
     - (iv) one Modal stage-1 pilot with both arms; price probe first; **cap $6**. Decision tree registered before
       launch: rise -> CONFIRM on held-out code families (needs new credits); no rise by ~1B agent-steps ->
       key-value memory once; still none -> listening must be inborn, report.
  4. Guard: check at every session start and before every spawn. 5. No page needed: M prefers chat.
- **M APPROVED (card, 06:01Z), relayed by Cam: "Yes, all of it".**
  - Slow weights pass down lineages, with mutation and selection between lineages. Culture is shown only by the
    cross-fostering test.
  - **Four permanent inborn drives:** young stay near voices / parent; "where my next meal was" in hindsight; where
    others will be; the next view. No longer scaffolding; allowed in both stage-1 arms.
- **RESULT (Nov 12 ~01:05), EXPLORE lane: STAGE 0 PASSES** (comm-toy `18dfacd`, `learnability.py --code-per-life`;
  `docs/data/stage0/`).
  - **Design:** each life hears the beacons through its own random sector -> token permutation (drawn at birth, own
    RNG stream). The scripted listener decodes with the inverse, so it stays a perfect decoder. Swaps, credit and
    eligibility stay in sector space; coverage counts are mapped back at death. With the flag off the default path
    is identical (8/8 lives, identical report), and the resume test passes.
  - **Smoke** (8 worlds x 100 updates, 24 probes x 600, 59 eligible lives): with and without random codes, EVERY
    number is identical (scripted 83.1% [71.5, 90.5], deaf 0%, VoI 3.56x / 3.19x).
    - Expected: the perfect decoder inverts the code, and the deaf agent ignores messages.
    - So the frozen gate's full-scale result (91.9%, deaf 0%, VoI 3.4x / 3.1x; 197 lives x 48 probes) carries over
      by construction.
  - **The code is live (control with teeth):** a scripted listener that ignores the code passes 60.6% with codes off
    and **6.2% with codes on** (VoI 3.73x -> 1.54x). 4 worlds, 16 probes, ~33 eligible lives each.
  - Deviation: the smoke pair took 12.7 min on the laptop (over the ~10-min rule); later checks were sized down.

- **RESULT (Nov 12 ~01:30), EXPLORE lane: copy-pathway unit test. CORRECTION: the copy pathway WORKS; the toy
  population's "temperature 0.08" explanation is WITHDRAWN** (comm-toy `a0ea34e`, `pop_toy.py --copy-unit`;
  `docs/data/copy_unit/`).
  - **Setup:**
    - newborn = brain 1 (a fresh navigator); frozen elder = brain 0 (verified untouched after training);
    - training situations = 288 elder sender rows from 3 rollouts; held out = 96 rows from a 4th;
    - batch 512, the population's own optimiser and sensitive-period plasticity;
    - chance = fresh navigators' agreement with the same targets.
  - **Noise elder (an untrained navigator; 76 distinct words on 96 held-out rows):** 500 steps give 10% / 10% / 3% per
    slot (ce / soft / embed), chance 1.6%. Nothing to generalise; this is what my Nov 10 check (4b) actually tested.
  - **Functional elder (a fixed 3-slot word per lit fire, as a working founder has; 4 situations held out):**

    | loss | per-slot agreement, step 500 / 1,000 / 1,500 | whole word, step 500 / 1,000 / 1,500 |
    |---|---|---|
    | ce, TAU 0.08 (the population's own loss) | **66%** / 85% / 85% | 40% / **59%** / 58% |
    | embedding match | 55% / 80% / 87% | 17% / 50% / 65% |
    | soft temperature (1.0) | 39% / - / - | 12% / - / - |

    Chance: 0.4% per slot, 0% whole word. Every loss is flat for ~200 steps, then rises.
  - **Cam's bar (>= 50% agreement with the elder's top word within 500 steps):** met per slot by the unchanged ce loss
    (66%); the whole 3-slot word needs ~800-1,000 steps (59% by 1,000, within the population's 1,000-update
    sensitive period). One seed; no variance estimate.
  - **Correction on the record:** check 4b (Nov 10) attributed the failed transmission to TAU 0.08. That check copied
    a noise elder, which nothing can generalise, so it did not test the pathway. With a functional elder the same
    loss works. "Copy pathway ineffective (temperature 0.08)" is **WITHDRAWN** as the cause.
    - Remaining hypotheses, untested: each gen-2 newborn copied THREE founders whose dictionaries agreed on only
      25-50% of fires (conflicting targets), and the copy step competes with PPO updates.
    - **Proposed verdict wording, for Cam: "transmission uninformative; cause unknown; the copy pathway works on a
      single functional elder; conflicting founder dictionaries is the leading untested hypothesis".**
    - **Scope of the unit test:** one seed, 4 situations, 288 training rows reused across 500-1,500 steps, in the
      toy's channel only.
  - **No copy repair is needed for W2.** Keep the unit test (functional elder, >= 50% per slot by 500 steps; whole
    word reported) as a standing check.

- **RESULT (Nov 12 ~01:15), EXPLORE lane: stage-1 supervised in-context probe, laptop pilot. WEAK SIGNAL, UNDERPOWERED**
  (comm-toy `f608dd3`, `learnability.py --ic-probe`; `docs/data/icp/`).
  - **Question:** with a random code per life, can a GRU trained ACROSS lives (direct supervision; a diagnostic,
    never a drive) work out a life's code from that life's own stream?
    - Inputs: view/body obs, the heard token, the previous action, the reward.
    - Target: the true sector behind each heard token. Navigator behaviour, picked world, spread 6 + walk.
    - Baseline: a memoryless MLP on the same inputs.
  - **Prediction (written before running): P = 0.35** that the GRU reaches >= 10 points above chance by 20+ tokens
    heard.
  - **Listen-only** (216-220 training / 54 test lives; 28k heard test steps):
    - GRU 21.2%, memoryless 19.1%; chance 12.5% uniform, 17.1% majority;
    - by tokens heard (1-5 / 6-15 / 16-40 / 41-100 / 101+): GRU 11.9 / 13.7 / 16.7 / 19.8 / 21.9%; memoryless 7.4 /
      10.4 / 11.8 / 14.9 / 20.4%;
    - the GRU's edge is 1.5-5 points and does not grow with tokens heard. **Prediction not met** (+4 points at 16-40
      tokens).
  - **With demonstrators** (`--demonstrators`: the scripted elders, perfect followers, without a copy loss): GRU
    15.3% vs memoryless 13.7%, majority 17.4%. No gain.
  - **Caveats, why this is not yet a negative:**
    - only ~216 training lives, and the GRU overfits (training loss ~1.2-1.3 against 15-21% test accuracy);
    - how often a demonstrator is inside the learner's 7x7 view is NOT measured;
    - the memoryless baseline already beats uniform chance: the current step partly reveals the sector (the view,
      and a life's sector changes slowly).
  - Reading so far: under navigator behaviour the stream carries little usable evidence of a life's code.
- **REGISTERED (EXPLORE lane, < $1, no bars): plan `icp`** on Modal `throng-w2jobs` (comm-toy `f608dd3`):
  - the same probe at ~10x the lives: 64 worlds x 150 updates, 2,000 training steps; two jobs, listen-only and
    demonstrators;
  - resolved config = `_ICP` in `scripts/modal_w2jobs.py`; arm diff = `--demonstrators` only;
  - est. ~$0.15-0.2; item watch stops throng-w2jobs at $1.25.
  - **Prediction:** with ~10x the lives the GRU's edge over memoryless grows to 3-8 points but still does not grow
    with tokens heard (P = 0.6); the demonstrator arm beats listen-only by >= 5 points at 41+ tokens (P = 0.3).

- **RESULT (Nov 12 ~01:35), EXPLORE lane: `icp` in-context probe at scale** (Modal, both exited 0, **$0.15**;
  `docs/data/icp/icp_listen_f608dd3.json`, `icp_demo_f608dd3.json`).
  - ~1,480 training / ~370 test lives per arm; ~200k heard test steps. Chance 12.5% uniform, 14-15% majority.

    | arm | GRU | memoryless | GRU - memoryless, by tokens heard 1-5 / 6-15 / 16-40 / 41-100 / 101+ |
    |---|---|---|---|
    | listen-only | 21.9% | 20.0% | +0.6 / +1.5 / +1.4 / +1.6 / +2.1 points |
    | demonstrators | 21.9% | 18.7% | -4.7 / -3.4 / +1.0 / +2.7 / +3.6 points |

  - **Listen-only:** under navigator behaviour a life's stream carries almost no usable evidence of its code. Memory
    adds ~2 points with direct supervision.
  - **Demonstrators:** memory's advantage GROWS steadily with tokens heard (-4.7 -> +3.6 points). That is the signature
    of in-life inference, but small. The early deficit suggests the GRU discounts the current step until it has
    seen some demonstrations.
  - **Prediction scoring:**
    - "the edge grows to 3-8 points but not with tokens heard" (P 0.6): listen-only MISSED (edge ~2, flat);
      demonstrators MISSED the other way (it grows with tokens);
    - "demonstrators beat listen-only by >= 5 points at 41+ tokens" (P 0.3): MISSED (GRU +1.6 at 41-100, -0.2 at
      101+).
  - **Caveats:**
    - the GRU still overfits (training loss 1.2-1.5);
    - demonstrator visibility is unmeasured;
    - behaviour is the PASSIVE navigator. An agent that acts on what it hears creates its own evidence (follow a
      token, find food or not), which a passive probe cannot see. So this bounds what passive observation alone
      offers; it does not bound an active learner.
  - **Implications for stage 1:**
    - (a) the demonstrator arm is the more promising one, as Cam's amendment (c) expected;
    - (b) the listen-only arm will have to rely on its own exploration of tokens; the hindsight next-meal head is the
      drive that turns that into a learning signal;
    - (c) the effect sizes are small, so stage-1 pilots need many lives (thousands) to read.

- **Cam, Nov 12 (rulings on the ~01:20 and ~01:40 reports).**
  1. **Stage 0: PASS, accepted.**
  2. **Copying: accepted as working.** Record both readings of "top word": per slot passes at 500 (66%); the whole
     word reaches 59% only by 1,000 (40% at 500); chance 0.4%.
     - **(e) verdict ADOPTED: "transmission uninformative; cause unknown; copy pathway works on a single functional
       elder; conflicting founder dictionaries is the leading untested hypothesis".** The "temperature 0.08"
       wording is withdrawn. Do not test the hypothesis in the archived toy.
     - **Design note for stages 2-3:** newborns copy mainly from ONE elder (the parent), which the approved
       stay-near-parent drive supports.
  3. **In-context probe read accepted.** Extra caveat: 1,480 training lives is tiny for meta-learning an inference
     algorithm (RL^2-style results use 1e5+ episodes). The probe mixes "is the evidence in the stream" with "can a GRU
     learn to use it from 1,480 examples". Separate them first.
  4. **Next, free (laptop, < 10 min, EXPLORE): an IDEAL-OBSERVER counting decoder, no training.**
     - Per token in a life, accumulate evidence directions:
       - (a) food visible in view at hearing time;
       - (b) direction of the next meal from where the token was heard (hindsight);
       - (c) demonstrators' movement direction after hearing (demonstrator arm).
     - Decode each token as the argmax sector; accuracy vs tokens heard, per arm, on the probe's lives. Also report
       demonstrator visibility (fraction of tokens heard with a demonstrator in view).
     - **Decision:**
       - counting decoder >= 80% within a median life in an arm: the evidence is there and the GRU's weakness is
         meta-training data. Build the stage-1 agent for that arm first, sized for >= 1e5 training lives;
       - neither arm gets there: the world is evidence-poor; report, and Cam chooses between raising the evidence
         and moving to W2.1 parent calls.
  5. **Stage-1 agent after (4).** 1e5+ lives x ~1,000 steps = 1e8-1e9 agent-steps. If the learnability harness can't
     reach ~11k steps/s/container, port the frozen test's scoring onto the JAX W2 env and verify it reproduces b61afb2
     (perfect >= 90%, deaf <= 10%, within CI) before any pilot. Do not shrink the run to fit a slow harness. Then the
     $6 pilot with the registered decision tree.
  6. Container noted (scaled down by itself). Spend $28.45: fine.

- **RESULT (Nov 12 ~02:00), EXPLORE lane: IDEAL-OBSERVER counting decoder. THE WORLD IS EVIDENCE-POOR: no arm comes
  near 80%** (comm-toy `3933d1e`, `learnability.py --ic-probe --io-decoder`; `docs/data/ideal_observer/`; laptop,
  16 worlds x 80 updates, the laptop probe's lives).
  - **Method (no training):** for each token a life hears, votes for sectors from (a) the direction of the best
    visible food when it is heard, (b) the displacement from where it was heard to the life's next meal (available
    only after that meal), (c) the next move of any demonstrator within view (Chebyshev <= 3). Online: each heard
    token is decoded as the argmax of the votes available BEFORE that moment, and scored against the true sector.
  - **Decoder control:** an oracle source (the true sector, after the fact) reaches **98.7-99.4%**. The bookkeeping
    is correct.
  - **Results, accuracy over the second half of a median life (median 490-650 tokens heard); chance 12.5%:**

    | behaviour | (a) visible food | (b) hindsight meal | a+b | (c) demonstrators | a+b+c |
    |---|---|---|---|---|---|
    | navigator, listen-only (274 lives) | 13.1% | 14.9% | 15.6% | - | - |
    | navigator + demonstrators (270 lives) | 13.4% | 15.4% | 15.8% | 17.2% | **18.4%** |
    | scripted listener, control (184 lives) | 17.5% | 25.2% | 25.7% | - | - |

  - **A demonstrator is in view for only 4.0% of the tokens heard.**
  - **Even a listener that follows the code perfectly gets weak hindsight evidence** (25%): its next meal is often
    not at the patch the beacon meant.
  - **Decision (Cam's registered rule): neither arm reaches 80% within a median life -> the world is evidence-poor;
    no learner will fix that. Report; Cam chooses** between raising the evidence (demonstrators kept near the newborn,
    or more of them) and W2.1 parent calls.
  - **Caveats:**
    - this is a simple counting observer, not a provably optimal one. It ignores, e.g., the beacon's offset and
      agents seen in the occupancy view, so it is not a strict upper bound;
    - accuracy is measured on the beacon's sector, which the listener's own experience reflects only loosely because
      beacons wander and the listener is up to 9 cells away.
  - **Reading:** the beacon code describes "the direction from the BEACON to ITS nearest patch". A listener's own
    experience barely constrains that. A parent calling about food the young can then reach (W2.1), or demonstrators
    that stay beside the young, would make the evidence immediate.

- **Cam, Nov 12 (ruling on the ~02:00 ideal-observer report).**
  1. **Result accepted:** evidence-poor branch.
  2. **One free check first (EXPLORE):** a BEACON-relative observer. Cues (a) and (b) measured from the beacon's
     position using the speaker offset (a v2 agent input): the direction from the beacon to the food seen, and to the
     next meal. Reported next to the current numbers. It changes the choice only if it reaches >= 80% on its own in
     the listen-only arm.
  3. **CHOICE: option (1), with nearness rather than numbers.**
     - One "parent" demonstrator per newborn stays beside it (in view, <= 3 cells) through the juvenile period. It
       hears the same tokens and acts on them. Young-seek targets the parent, not the nearest beacon (the approved
       stay-near-parent drive).
     - The parent leaves at the end of the juvenile period (expert dropout, as in Bhoopchand).
     - The life test runs with NO demonstrators present, so following the parent cannot pass it.
     - **Re-run the counting decoder in this arm first. Decision:** >= 80% within a median life (any cue combination,
       reported at ages 250 / 500 and at parent dropout) -> build the stage-1 agent for this arm (>= 1e5 training
       lives, throughput check / JAX port as ruled). Below 80% -> report; Cam decides.
  4. W2.1 parent calls stay at stage 2 (learned speakers). Stage 1 keeps scripted speakers as the instrument.
  5. Budget unchanged: all free. The $6 pilot cap stands for the stage-1 agent.

- **RESULT (Nov 12 ~03:00), EXPLORE lane: beacon-relative check + PARENT ARM counting decoder** (comm-toy `7e72ae7`,
  `learnability.py --parent`, decoder with beacon-relative cues and age windows; `docs/data/ideal_observer/io3_*.json`;
  laptop, 16 worlds x 80 updates).
  - **Implementation of the parent arm:**
    - one scripted parent per newborn (elder l pairs with learner l), starting beside it; it steps back whenever more
      than 2 cells away;
    - the young seek THEIR parent when it is more than 3 cells away (while the parent is present);
    - at the end of the juvenile period (age 500) the parent leaves (moved half a world away);
    - the life test has no demonstrators (elders are not alive in test episodes);
    - default path verified identical (8/8 lives).
  - **Beacon-relative check (listen-only, 274 lives):** cues measured from the beacon's position via the speaker
    offset.
    - Visible food: exact 31.3% overall, 47.3% after age 500. Next meal: 23.0%. Both: 27.0% (listener-relative:
      12.5-15.5%).
    - **Well below 80%, so the choice is unchanged**, as ruled.
  - **Parent arm (271 lives; median 286 tokens heard per life; parent in view for 58.5% of tokens heard, vs 4% with
    roaming demonstrators).** Accuracy at age 200-250 / 450-500 (= at parent dropout) / after dropout:

    | evidence | exact sector (chance 12.5%) | same move as the truth (chance 31.25%) |
    |---|---|---|
    | parent's moves (c) | 40.4 / 45.0 / 34.4% | 77.8 / **81.8** / 68.7% |
    | beacon cues (A+B) + parent (c) | 43.7 / 49.0 / 51.7% | **80.4 / 83.7** / 75.6% |
    | beacon cues (A+B) alone | 18.7 / 16.9 / 43.1% | 42.9 / 38.0 / 57.3% |

    Over a whole median life, A+B+c reaches 80.8% on the move score and 44.3% exact.
  - **Measurement change, introduced AFTER seeing the exact-sector numbers (flagged):** the "same move" score counts
    a decode as correct when it implies the same move as the true sector.
    - Why: the scripted parent walks diagonal sectors as straight moves (sector 1 like 0, 3 and 5 like 4, 7 like 0),
      so its moves cannot separate them.
    - What a listener needs is which way to walk, but its chance level is 31.25%, not 12.5%.
  - **Decision against Cam's rule (>= 80% within a median life, any cue combination):**
    - exact sector: **NOT met** (max 51.7%);
    - same move: **met** at ages 250 and 500 (80.4%, 83.7%) and over the median life (80.8%), but not after dropout
      (75.6%).
    - **Which score the rule means is Cam's call.**
  - **Reading:**
    - nearness works: putting one parent beside the newborn raises visibility 15x and turns demonstrations into the
      strongest cue;
    - the parent's actions carry only 4 directions of the 8-sector code. If the agent must decode exact sectors,
      the parent cannot teach the diagonals;
    - median tokens heard per life halve in the parent arm (286 vs 628): following the parent takes the young out of
      earshot of the beacons more often.

- **Cam, Nov 12 (ruling on the ~03:00 parent-arm report).**
  1. **Which 80%: Cam meant exact sector.** A score added after the data cannot pass a bar on its own. **Recorded:
     parent-arm counting decoder, exact sector <= 52% (FAILS); same move 80-84% at ages 250-500 and 76% after
     dropout (POST HOC, flagged).** Settle it with the registered behavioural test instead.
  2. **Plug-in check (free, EXPLORE):** a "counting-observer listener" that acts on its CURRENT decoded mapping
     (argmax of evidence so far, beacon cues + parent) with the same sector -> move rule as the scripted perfect
     listener, run through the frozen life test (b61afb2) on parent-arm lives.
     - Confirm whether the scripted perfect listener uses the same sector -> move rule as the parent.
     - Report eligibility in the parent arm with the sector-count strata.
  3. **Decision tree:**
     - observer-listener passes >= 50% of eligible lives: build the stage-1 agent for the parent arm (>= 1e5 training
       lives, throughput check / JAX port first), then the $6 pilot;
     - below 50%: rerun the plug-in with the parent leaving at 1,000 instead of 500 (free); if that passes, build with
       it; if not, report;
     - fewer than 50 eligible lives in a check: add lives before reading it.
  4. Budget unchanged: all free; spend ~$28.4.

- **Plug-in check, design (comm-toy `f5783c6`; EXPLORE, < $1). Confirmed in code:** the scripted perfect listener and
  the parent use the same `scripted()` sector -> move rule (diagonals walked as straight moves). The life test
  therefore sees only the move class, and this check is the fair arbiter.
  - **`--obs-listener observer`:**
    - lives run with navigator behaviour plus the parent (leaves at 500);
    - at each life's end, the token -> sector table = the argmax of that life's counting-decoder evidence (beacon cues
      A+B + parent moves c; ties / no evidence -> random);
    - the frozen life test (heard25, last-heard, >= 5 sectors >= 25x, 48 x 600) then runs the scripted listener
      acting through that table.
  - **`--obs-listener true`:** the same lives, the table = the life's real inverse code. This is the perfect-decoder
    control ON PARENT-ARM LIVES (fewer tokens heard, so it may fall short of the frozen gate's 91.9%).
  - The deaf control is the navigator on the same lives. `--eval-eligible-only` runs the test only on eligible lives;
    the eligibility rate is recorded before the filter. A smoke run: ~26% of parent-arm lives eligible.
  - Plan `obsl`: 32 worlds x 150 updates, both modes; est. ~$0.25; item watch at $1.25. Plan `obsl1000` (parent
    leaves at 1,000) is held for the "below 50%" branch.
  - **Decision (Cam's tree):** observer >= 50% of eligible lives -> build the stage-1 agent for the parent arm; below
    -> run `obsl1000`; still below -> report.
  - **Prediction:** observer >= 50% with P ~0.45; true-code control >= 90% with P ~0.5.

- **RESULT (Nov 12 ~02:55), EXPLORE lane: plug-in check. THE COUNTING-OBSERVER LISTENER PASSES (54.2% >= 50%)**
  (Modal, both exited 0, $0.24; `docs/data/obsl/obsl_observer_f5783c6.json`, `obsl_true_f5783c6.json`; parent arm,
  parent leaves at 500, frozen test 48 x 600).
  - **Lives:** 791 parent-arm lives, **212 eligible (26.8%)**, scored. Median lifespan 2,028.

    | listener in the frozen test | pass, eligible lives (95% CI) | strata 5 / 6 / 7-8 sectors | deaf control | VoI nav / random |
    |---|---|---|---|---|
    | **counting observer** (life's decoded table) | **54.2%** (47.5-60.8) | 42.0 / 38.5 / 77.2% (n 81 / 52 / 79) | 0% | 2.37x / 2.20x |
    | true code (perfect decoder, same lives) | 87.3% (82.1-91.1) | 76.5 / 90.4 / 96.2% | 0% | 3.08x / 2.95x |

  - **Decision (Cam's registered tree): observer >= 50% of eligible lives -> BUILD the stage-1 agent for the parent arm**
    (>= 1e5 training lives, throughput check / JAX port first), then the $6 pilot.
    - Caveat: the observer's CI lower bound (47.5%) is below 50%; the bar is on the point estimate, as before.
  - **Prediction scoring:** observer >= 50% (P 0.45): HIT. True-code control >= 90% (P 0.5): MISSED (87.3%;
    parent-arm lives hear fewer sectors, and 5-sector lives pass 76.5%).
  - **Reading:** the evidence in a parent-arm life IS enough for an agent that uses it near-optimally to rely on the
    code in the frozen test, without demonstrators in the test. The observer reaches 62% of the perfect decoder's
    pass rate.
  - **Throughput note for the next step:** the per-learner learnability harness runs at roughly 2-4k agent-steps/s
    (all-on, laptop), well short of the ~11k/s/container that 1e8-1e9 agent-steps within $6 needs. Per Cam's ruling:
    port the frozen test's scoring onto the JAX W2 env and verify it reproduces b61afb2 (perfect >= 90%, deaf
    <= 10%, within CI) before any pilot.
    **[CORRECTED Nov 12 ~03:35, see below: the 2-4k figure was the all-on TRAINING path (per-learner nets + PPO +
    replay), not the harness's rollout speed.]**

- **Cam, Nov 12 (ruling on the ~02:55 plug-in report).**
  1. **PASS accepted** (observer 54.2%, CI 47.5-60.8, on the point estimate; true-code 87.3%; deaf 0%).
     **CI caveat recorded: the observer's lower bound (47.5%) is below the 50% bar.** **The parent arm is the stage-1
     arm.**
  2. **Headroom (EXPLORE, ~$0.25, same watch):** the same plug-in with the parent leaving at 1,000 (plan `obsl1000`).
     **PRE-REGISTERED PICK:** use parent-leave 1,000 for stage 1 iff its observer pass is >= 5 points above 54.2% (>=
     59.2%) with >= 150 eligible lives; otherwise keep 500. An apparatus choice made before any learner runs.
  3. **JAX port: approved as the main job.** Equivalence gate before any pilot, within CI on the JAX env:
     - (a) the original b61afb2 config: perfect 91.9% (87.2-94.9), deaf <= 10%;
     - (b) the parent arm: perfect 87.3%, observer 54.2%, deaf 0%.
     - If (a) or (b) misses, find the difference before going on. Do not retune the test.
  4. **Stage-1 agent (after the port):** parent arm; GRU 128-256; slow weights across lives; no in-life gradient; the
     4 approved drives; a random code per life; training code families only.
     - Report the learner's pass against BOTH reference points on the same config: the counting observer and the
       true-code control.
     - $6 pilot with the registered tree: reliance rises with tokens heard -> CONFIRM on held-out families (new
       credits); no rise by ~1B agent-steps -> key-value memory once; still none -> report.
  5. Spend $28.68 fine; ~$12.3 left under the guard.

- **CORRECTION + MEASUREMENT (Nov 12 ~03:35), laptop: the learnability harness's ROLLOUT throughput is far above
  ~11k/s.**
  - Parent arm, code per life, no training, timed as the difference between 3- and 8-update runs: **W=16: ~9.0k
    learner-steps/s; W=64: ~53k learner-steps/s** (~106k counting the parents). The W=256 reading was invalid
    (timing noise gave a negative difference).
  - My "2-4k agent-steps/s" note above was the all-on TRAINING path (64 separate networks, per-learner PPO, replay 8),
    not the environment or rollout speed.
  - **Implication (flagged for Cam):**
    - the learnability harness IS a JAX W2 env harness (`w2/env.py`), and the frozen test already lives in it;
    - the stage-1 agent (ONE shared network, GRU) could be built here, with training throughput measured once it
      exists, so the port and its equivalence gate may be unnecessary;
    - the port is NOT started pending Cam's answer.

- **Cam, Nov 12 (ruling on the ~03:35 correction).** **PORT CANCELLED; the recommendation is adopted.**
  - Build stage 1 in `learnability.py` behind `--agent recurrent`: one shared GRU network, parent arm, the 4 approved
    drives, a random code per life, training code families only.
  - The default path must stay identical (8/8 check), and the frozen test path byte-identical to b61afb2, so the
    equivalence gate falls away with the port.
  - **10-min laptop pilot: measure TRAINING throughput** (agent-steps/s including updates). Port only if it is
    < ~11k/s/container at the pilot's settings.
  - Everything else stands: the obsl1000 pick rule, both reference points in the learner report, the $6 pilot with its
    registered tree.

- **BUILT (Nov 12 ~04:00): stage-1 recurrent agent, `learnability.py --agent recurrent`** (comm-toy `1baefb9`; not
  yet pushed at the time of writing, see below).
  - **Network (`RecAgent`):**
    - the navigator trunk (navigator 0's weights, FROZEN);
    - a GRU memory (128) reading the heard token, the trunk's view features, the previous action and reward;
    - a zero-initialised head adding to the policy and value, so behaviour starts as the navigator's.
  - **Drives:**
    - three as auxiliary heads: the direction of the next meal (hindsight label within the chunk), the parent's next
      move (masked unless the parent is in view), the next view;
    - the fourth (stay near the parent) is the existing reflex.
  - **Training:** one shared weight set; PPO, 2 epochs; backprop through each 64-step chunk from its stored starting
    memory; memory reset at birth. Per-life codes from training family A (`code_families` parity split). Parent arm.
  - **Evaluation:** after training, `--eval-updates` with FROZEN weights; only lives BORN in that phase are tested. The
    life test uses the same probes, derangements (rng 4242), keys (7000+i) and last-heard credit as the frozen
    heard25 test, with each life's final memory carried into every probe, plus a memory-zeroed control. Pass over
    eligible lives with Wilson CI and strata.
  - **Checks:** default path identical (8/8 lives, identical report); a smoke run end to end.
- **RESULT (Nov 12 ~04:05), laptop pilot: stage-1 TRAINING throughput ~15.7k agent-steps/s** (rollout + 2 PPO/BPTT
  epochs, steady state, compile excluded; W=16: 0.26 s/update, W=64: 1.05 s/update; `docs/data/stage1/`).
  - The laptop used ~5-6 cores; the decision is on a 4-CPU container. Plan `s1tp` (a ~$0.01 price probe, W=64)
    measures it.
  - **Not yet launched:** the network dropped (GitHub and Modal unreachable), and a background retry pushes, deploys and
    spawns when the network returns.
  - Loss notes: the parent-move loss reads 0 once all children are past age 500 (no labels: the parents have left),
    not leakage. Meal and view losses fall.
  - **Risk flagged for the pilot:** the navigator-trunk agent eats little in a 600-step test window (homeostatic: it
    eats when hungry), so credited-food reliance may be hard to show even when the memory carries the code.

- **RESULT (Nov 12 ~04:05), EXPLORE: `obsl1000` headroom check -> PRE-REGISTERED PICK: PARENT LEAVES AT 1,000 for
  stage 1** (`docs/data/obsl/obsl1000_*_f5783c6.json`; ~$0.23).
  - 877 lives, **187 eligible**.
  - **Counting observer 70.6% (CI 63.7-76.7)**; strata 5 / 6 / 7-8: 57.8 / 66.7 / 92.9%.
  - True-code control 87.7% (82.2-91.7); deaf 0%.
  - Rule: >= 59.2% with >= 150 eligible -> met (+16.4 points over leave-at-500).
- **Cam, Nov 12 (ruling on the ~04:00 stage-1 build report).**
  1. Build accepted. Input fixes before the pilot:
     - (a) the SPEAKER OFFSET (dx, dy) of each heard token;
     - (b) own age (and energy, if the trunk doesn't already feed it to the GRU).
  2. **Appetite: test HUNGRY.** Every probe episode starts at a fixed low energy (e.g. 0.3) with drain on, identical
     for every arm (learner, memory-wiped, scripted perfect, deaf).
     - Verify the scripted controls reproduce their frozen numbers under the hunger start (report before going on if
       not).
     - Natural-energy test as secondary. Scoring byte-identical to b61afb2.
  3. **Second readout, independent of behaviour:** a linear probe on the frozen GRU hidden state predicting the current
     token's sector (and move class) on held-out lives, vs tokens heard. The same probe on the memory-wiped control and
     on shuffled-code lives. "The memory knows the code" and "the agent acts on it" are separate claims; report both.
  4. **Pre-launch checks:** print the resolved config and the arm diff; lever-did-work for each head (loss nonzero and
     falling). Stagger births so >= 25% of lives are under 500 at any time (the parent-move head needs juveniles).
  5. **Pilot:** after the container probe; $6 cap; --ckpt on. Readouts (linear probe + hungry life test, memory vs
     wiped) at 100M, 300M and 1B agent-steps. Registered tree: reliance or the probe rises with tokens heard ->
     CONFIRM on held-out families; no rise by ~1B -> key-value memory once; still none -> report. If the container
     is < ~11k/s, size the pilot to what $6 buys and say how many steps that is. Don't port.
  6. The network retry may launch ONLY the throughput probe.

- **RESULT (Nov 12 ~04:20): stage-1 v2 built and checked; CONTAINER THROUGHPUT ~25.9k agent-steps/s -> NO PORT**
  (comm-toy `8a0d027`).
  - **Changes per Cam:**
    - (a) the speaker offset was ALREADY an input: `hear()` returns one-hot token + flag + offset / 9, and the
      memory's side input is x[100:];
    - (b) own energy and age now feed the memory directly (x[98:100]);
    - hungry test start `--test-energy` (the learner's energy at probe start; default 0 = unchanged; stage-1 readouts
      use 0.3), with the natural start as secondary;
    - milestone readouts (`--readout-at`) on a fresh frozen-weight world batch: the life test hungry / natural x
      memory carried / wiped, plus a linear probe on the memory state (sector and move class) vs the memory-wiped
      state and shuffled-code labels, by tokens heard;
    - staggered starting ages (0-2,500): juveniles 44% of lives in a smoke run, above >= 25%;
    - the resolved config is printed at launch; per-head losses and label counts are logged every update.
  - **Checks:**
    - default path identical (8/8 lives, identical report);
    - **stage-1 resume bit-identical** (`tests/test_stage1_ckpt.py`: 40 updates vs killed after 25 and resumed). A
      mutant that skips restoring the RNG diverges; the first 8-update version of this test had no teeth (no deaths
      after resume) and was replaced.
  - **Throughput:** container (4 CPU, W=64, plan `s1tp`, ~$0.01): **median 0.631 s/update = ~25.9k agent-steps/s**
    at steady state (compile excluded; the summary's 14.3k includes the 4.75 s first-update compile). Laptop ~15.7k.
    **> 11k, so no port.** $6 at ~$0.24/h buys ~2e9 training agent-steps before readout costs.
- **REGISTERED (EXPLORE, ~$0.2): `hunger_ctl`**, the scripted controls under the hungry start (`--test-energy 0.3`),
  which must reproduce their frozen numbers within CI:
  - `hunger_gate` (the b61afb2 gate config): perfect 91.9% (87.2-94.9), deaf <= 10%;
  - `hunger_parent_true` (parent arm, leave 1,000, true code): 87.7% (82.2-91.7), deaf 0%.
  - If either misses, report before going on (Cam).

- **REGISTERED (before data): STAGE-1 PILOT `s1pilot`** (Modal `throng-w2jobs`, new function `run_w2_long`: 24 h
  timeout, 4 CPU, 8 GB; comm-toy `8a0d027`). **Launches only after `hunger_ctl` passes.**
  - **Resolved config:** parent arm, parent leaves at 1,000; random code per life from training family A; RecAgent with
    hidden 128 (navigator-0 trunk frozen; GRU memory reading heard token + speaker offset, trunk features, previous
    action and reward, own energy and age; 3 auxiliary drives, aux weight 0.5) + the stay-near-parent reflex; PPO, 2
    epochs, lr 3e-4; 64 worlds x 64 steps x 4 learners = 16,384 agent-steps per update; **61,100 updates ~ 1.0e9
    agent-steps**.
  - **Readouts at 1e8, 3e8, 1e9 agent-steps:** 64 fresh worlds x 60 frozen-weight updates; lives born there:
    - life test with the frozen scoring (heard25, last-heard, >= 5 sectors >= 25x, 48 x 600), **hungry start 0.3
      primary**, natural secondary; memory carried vs wiped;
    - linear probe on the memory state (sector, move class) vs the memory-wiped state and shuffled-code labels, by
      tokens heard;
    - checkpoint every 500 updates.
  - **Reference points for the report (same config):** counting observer 70.6% and true-code control 87.7% (obsl1000,
    natural start), plus the hungry-start control from `hunger_ctl`.
  - **Price:** ~10.7 h of training at the measured 0.63 s/update plus 3 readouts: est. **$3-4** at ~$0.24/h. Item cap
    $6; the item watch stops the app at $7.5.
  - **Decision tree (Cam, registered):**
    - reliance OR the linear probe rises with tokens heard -> CONFIRM run on held-out code families (new account
      credits);
    - no rise by ~1e9 agent-steps -> key-value memory, once;
    - still none -> report.
  - **"Rises" is operationalised before data as** either:
    - the hungry memory-carried pass rate in lives with > 600 tokens heard exceeding that in lives with <= 300 by a
      two-proportion z > 2; or
    - linear-probe sector accuracy (memory) rising across the token bins 1-5 -> 101-300 by >= 10 points AND above the
      memory-wiped probe in the 101-300 bin.
  - Lever-did-work: every head's loss nonzero and falling between the first and the last 100 updates, with labels
    present (juveniles >= 25%).

- **RESULT (Nov 12 ~04:30), EXPLORE: `hunger_ctl`. THE SCRIPTED CONTROLS REPRODUCE UNDER THE HUNGRY START**
  (`docs/data/hunger_ctl/`; ~$0.2).
  - **Gate config:** perfect 94.4% (90.3-96.9) vs frozen 91.9% (87.2-94.9); deaf 0%; 197 eligible; strata 89.1 / 92.9 /
    98.0%.
  - **Parent arm, leave 1,000, true code:** 88.2% (82.8-92.1) vs 87.7% (82.2-91.7); deaf 0%; 187 eligible.
  - CIs overlap: the hungry start does not distort the instrument. **The pilot's pre-launch gate is cleared.**

- **LAUNCHED (Nov 12 04:31): stage-1 pilot `s1pilot`** (call fc-01M77HHYN7HQ6DTSP8PF1163KS; log
  `testbed/w2jobs/s1pilot_8a0d027.log`; checkpoint `testbed/w2jobs/s1pilot.ckpt`; results
  `testbed/w2jobs/s1pilot_8a0d027.json`, rewritten at each readout).
  - Startup check (updates 90-110): 0.72-0.84 s/update (est. ~13 h for 1e9 + readouts, ~$3.5-4).
  - Labels present: meal ~750-900, other ~10k per update; juveniles ~63%.
  - Losses: meal falling 1.01 -> 0.80, view 0.011 -> 0.0097, other ~1.39 (flat so far), PPO small.
  - Watches: guard (cap $41); item watch (throng-w2jobs, cap $6, stops at $7.5).
  - Readout ETAs: 1e8 ~06:00, 3e8 ~09:00, 1e9 ~18:30 (Nov 12, EST).

- **Cam, Nov 12 (ack on the 04:31 launch): SANITY STOP added at the 100M readout** (no change to the registered tree).
  - Stop the run, save the rest of the $6 and report, if either:
    - the linear probe on shuffled-code lives is above chance;
    - the memory-wiped life test differs from the navigator's.
  - Otherwise let it run to 1e9 untouched. Send each readout (probe accuracy vs tokens heard, memory kept vs wiped,
    hungry life-test pass with CI).
  - **Operationalised before the readout (Will):**
    - (i) shuffled-code sector probe: STOP if it is ABOVE chance, i.e. the lower bound of its 95% Wilson CI (on its
      held-out rows) exceeds 12.5% (below-chance values are not leakage);
    - (ii) the navigator's pass rate on this life test is 0% (the deaf control in every frozen-test run): STOP if the
      memory-wiped HUNGRY pass rate exceeds the 10% negative-control bar.

- **Pilot note (Nov 12 ~06:05): one preemption, recovered by the checkpoint.**
  - Modal interrupted the container at ~update 5,220 (KeyboardInterrupt in the log), restarted it at 10:37 UTC, and the
    run resumed from the update-5,000 checkpoint ("resumed stage 1 at update 5000, 81,920,000 agent-steps"); ~220 updates
    were lost.
  - **Watch item before the 1e8 readout:** the training juvenile fraction rose from ~63% to 80-93%, and eaten per step
    fell from ~0.0025 (update 100) to ~0.0003-0.0007 (updates 5,000-6,100). This suggests shorter lives and worse
    foraging than the navigator, which bears on Cam's stage-1 gate condition (foraging within 10% of the navigators).
    To be checked against the readout's lifespans.

- **RESULT (Nov 12 ~06:30), free prep: stage 2 / stage 3 designs drafted** (`docs/STAGE2_STAGE3_DESIGN.md`), and the
  **cross-fostering instrument built and run on the laptop** (comm-toy `131f579`, `--crossfoster`).
  - At 16 probes: perfect foster-learner 70.7% foster / 0% birth; perfect birth-decoder 0% / 69.3%; deaf 0% / 0%.
  - Clean and symmetric, but NOT yet >= 90%. The probe count is the likely cause (the frozen test uses 48). The
    48-probe calibration needs Modal (~$0.1); asking Cam.

- **Cam, Nov 12 (rulings on the ~06:30 report).**
  1. **FORAGING RULE at the 100M readout** (on top of the sanity stop). Compare the agent with the navigator on the same
     lives: KM median lifespan and food per step at matched age, natural energy.
     - < 50% of the navigator: STOP (save the rest of the $6) and diagnose.
     - 50-90%: continue and re-check at 300M; still falling at 300M: stop and diagnose.
     - >= 90%: carry on as registered.
     - Separate cause from effect: report food/step for ADULTS only, and deaths by age and cause.
     - **Diagnosis if stopped (laptop):** per-head aux loss vs PPO loss; the norm of the GRU's contribution to the logits
       vs the trunk's; policy entropy; advantage / value stats. Likely first fix: a KL penalty toward the frozen
       navigator's policy (propose a coefficient; do not launch).
  2. **Stage 2 design approved in principle;** it waits for stage 1 and new credits. Build in:
     - (a) the speak head WIRE-BLIND (it cannot read the incoming wire);
     - (b) the approved generic PS nudge (founders / parents only) as an arm-level option against the zero-init
       chicken-and-egg collapse; calibrate the readouts first.
  3. **Cross-fostering 48-probe calibration on Modal APPROVED** (~$0.1, EXPLORE, item watch). Bar: perfect >= 90%,
     deaf <= 10%.
  4. **Budget:** nothing else on this account beyond the pilot and the $0.1 calibration.

- **REGISTERED (EXPLORE, ~$0.1): `xfcal48`**, the cross-fostering calibration at the frozen test's 48 probes x 600 steps.
  - Gate config with a random code per life; 16 worlds x 100 updates; eligible lives only.
  - Bar (Cam): perfect foster-learner >= 90% foster and <= 10% birth; perfect birth-decoder the mirror; deaf <= 10% on
    both.
  - Runs on a SEPARATE app (`throng-w2cal`) so the pilot's app is not redeployed.

- **RESULT (Nov 12 ~06:45): FORAGING CHECK -> STOP.** Laptop, comm-toy `9134001` (`--forage-check`), on the pilot's
  update-6000 checkpoint (98.3M agent-steps; the 100M readout fires at update 6104).
  - Method: the agent vs the navigator (the same weights with `side_head` / `side_value` zeroed) on the same 64 fresh
    worlds and keys, natural energy, 12,800 steps. Every life born in the window counts; lives alive at the end are
    censored. Adult = age >= 1000 (the parent leaves). 95% CIs bootstrap over worlds.
  - My application of the rule (not specified by Cam; written into the code before the real checkpoint was run, but
    not committed first): the decision uses the LOWER of the two ratios.
  - **Adult food per step: agent 0.00181 vs navigator 0.00937 = 19% (CI 18-21%).** Below 50%: STOP.
  - KM median lifespan: agent 955 vs navigator 879 (ratio 1.09). This does NOT mean the agent forages better:
    - In this harness most lives die at nearly the same age, of starvation on the starting energy: navigator 1,734 of
      2,393 deaths at age 800-899; agent 2,410 of 2,807 at 900-999. Juveniles almost never eat (food/step ~0.0004 at
      age < 500, both arms).
    - A longer median there means spending energy more slowly, i.e. moving less.
    - **Controls:**
      - Fresh init (agent == navigator): both ratios exactly 1.000 (life for life identical).
      - Damaged agent (side-head bias +4 on "stay"): KM ratio 1.08, adult food 38% (STOP).
      - So the lifespan median cannot tell a broken forager from a good one here; adult food per step can.
  - Deaths: all starvation except old age at A_max = 3000 (agent 80, navigator 249). Fewer agent lives reach adulthood.
  - Files: `docs/data/stage1/forage_check_u6000.json`, `forage_control_identical.json`, `forage_control_damaged.json`.
- **DIAGNOSIS (laptop, comm-toy `e8a15a1` `--grad-diag`, one training batch from the update-6000 checkpoint):**
  - **The agent has almost stopped moving.** Moves are 1.7% of its actions vs 8.4% for the navigator on the same
    states (both ~47% stay, ~45-51% eat).
  - The learned side-head term swamps the trunk: logit norm 43.9 vs 7.2. Mean contribution: up -34, right -13, stay
    +13, eat +13, down +10, left +10. KL(agent || navigator) = 0.39 nats per step.
  - Entropy 0.62 vs the navigator's 0.78 (max 1.79).
  - Gradient norm into the shared memory (side_enc + GRU): PPO 0.38; aux (weighted 0.5) meal 0.15, other 0.16,
    view 0.0002. The aux heads do NOT dominate; PPO is the larger force.
  - Value: explained variance 0.985; raw advantage sd 0.096 (mean ~0).
  - **A mechanism found in the code (hypothesis, under test):** `step_all` takes the PPO log-probability of the action
    AFTER the parent-seek reflex overrides it (`learnability.py` line ~238).
    - So for juveniles more than r cells from the parent, PPO trains on reflex-chosen moves as if the policy had
      chosen them.
    - Juveniles are 80-93% of training samples, and moves cost energy, so the policy can learn "moving is bad"
      from moves it never chose.
    - The same line serves the earlier non-recurrent learnability arms with reflexes. That is a watch item for those
      closed results, not a retraction.
  - Food per step in training fell from 0.0037 to 0.0013 by update 259, so a short laptop A/B can decide it:
    16 worlds x 250 updates, `--mask-forced` (reflex steps leave the PPO loss) vs unmasked; then the forage check.
    - Prediction, written before running: P(masked >= 0.9 of the navigator AND unmasked < 0.5) ~ 0.45.
    - If both collapse, the reflex is not the cause.
  - Files: `docs/data/stage1/grad_diag_u6000.json`.

- **RESULT (Nov 12 06:44): the 100M READOUT landed; pilot STOPPED at 06:45 per the foraging rule** (`modal app stop`
  throng-w2jobs, after the readout, at update ~6104). Pilot cost ~$1.62 in total (billing by app).
  The readout took 56 min of container time (~$0.45). It is the expensive part; restructure it before any relaunch.
  - **Sanity stop: not triggered.**
    - Shuffled-code probe 11.1%, Wilson 95% CI 10.75-11.44% on 31,941 rows. The lower bound is not above 12.5%.
    - Memory-wiped hungry pass 0% (0 of 181).
  - **Life test: 0% pass in all four arms** (hungry/natural x memory carried/wiped; 181 eligible of 750 lives; CI
    0-2.1%).
    - Food under true and deranged codes is equal (hungry 0.193 vs 0.193). The agent does not act on the code.
    - That is expected from an agent that has stopped moving.
  - **Linear probe on the memory, sector accuracy by tokens heard in the life:**

    | tokens heard | 1-5 | 6-15 | 16-40 | 41-100 | 101-300 | 301+ |
    |---|---|---|---|---|---|---|
    | memory | 24.4 | 35.6 | 40.9 | 44.7 | 43.2 | 37.2 |
    | memory wiped | 26.6 | 31.3 | 30.9 | 32.9 | 34.4 | 28.5 |
    | shuffled code | 12.2 | 10.9 | 10.2 | 11.6 | 11.9 | 10.5 |

    - Move class: memory 69% vs wiped 57%.
  - **Registered "rises" criterion (ii) is MET as written:** memory rises 18.8 points from the 1-5 bin to the 101-300
    bin (>= 10), and is above the wiped probe in the 101-300 bin (43.2 vs 34.4).
  - Criterion (i) (hungry pass by tokens heard) is not met: 0 everywhere.
  - **Caveat before anyone reads (ii) as code learning:**
    - Tokens heard grows with age, so a longer history may carry sector information without decoding the code
      (where food has been, where the speaker stands).
    - The wiped probe (current input only) is already 27-34%, well above chance.
    - A discriminating control is needed, e.g. re-draw the life's code mid-life and test whether the memory's sector
      accuracy drops for the new code. Not run.
  - Under the registered tree, (ii) points to CONFIRM on held-out code families (needs new credits). The foraging
    STOP takes precedence. The relaunch question is Cam's.
  - Files: `docs/data/stage1/s1pilot_100M_readout.json`, `s1pilot_8a0d027.log`.
- **RESULT (Nov 12 06:43): cross-fostering 48-probe calibration `xfcal48` PASSES** (Modal, comm-toy `131f579`,
  $0.13 vs the ~$0.1 estimate: +28%, just past the 25% leeway; disclosed).
  - 173 eligible lives.
  - Perfect foster-learner: 93.6% foster (CI 89.0-96.4), 0% birth (0-2.2).
  - Perfect birth-decoder: 0% foster, 91.9% birth (86.9-95.1).
  - Deaf navigator: 0% and 0%.
  - Both point estimates clear 90%; the lower CI bounds are just below it. The instrument is calibrated.
  - Files: `docs/data/crossfoster/xfcal48_131f579.json`.
- **DIAGNOSIS A/Bs (laptop, 16 worlds x 250 updates = 1.0M agent-steps from the navigator init; forage check on 64
  fresh worlds).** The laptop runs this harness at ~33k agent-steps/s, the same as the Modal container.

  | arm | adult food vs navigator (CI) | verdict |
  |---|---|---|
  | as the pilot (unmasked) | 29% (28-31) | reproduces the collapse in 250 updates |
  | `--mask-forced` (reflex-chosen steps out of PPO) | 34% (31-36) | **refuted**; reflex steps were only ~0.1% of steps |
  | `--ppo-min-age 500` (juvenile energy-floor steps out of PPO) | 36% (34-39) | **refuted** |
  | `--kl-nav 0.1` | 85% (79-90) | partial |
  | `--kl-nav 1.0` | 99% (95-104) | foraging kept |

  - Predictions scored:
    - mask-forced fixes it: p 0.45, MISS;
    - juvenile mask fixes it: p 0.4, MISS;
    - a KL arm reaches >= 0.9: p 0.5, HIT.
  - **The mechanism is still open.** Neither code hypothesis survived. The KL penalty works as a constraint, not as an
    explanation.
  - Lever code: comm-toy `4a73096` (`--mask-forced`) and `d6d155b` (`--ppo-min-age`, `--kl-nav`), default path identical,
    resume test passes.
  - Running: the KL arms at 2,000 updates (8M agent-steps), to see whether the collapse only takes longer.

- **RESULT (Nov 12 07:13): KL arms at 2,000 updates (8.2M agent-steps, laptop):**
  - `--kl-nav 1.0`: adult food 92% of the navigator (CI 87-97). Down from 99% at 250 updates.
    - KL to the navigator 0.002 nats per step; moves 3.0% vs the navigator's 3.3%.
  - `--kl-nav 0.1`: 68% (62-74), still falling.
    - KL 0.029 nats per step; moves 2.6% vs 5.1%.
  - Predictions:
    - beta 1.0 holds >= 0.9: p 0.65, HIT (narrowly);
    - beta 0.1 falls below 0.5: p 0.5, MISS (68%).
  - **Reading:** beta 1.0 keeps foraging by keeping the policy almost exactly the navigator's. That may also leave too
    little room for listening to change behaviour. The 0.002 nats per step is averaged over all steps; listening
    needs deviation only on heard steps.
  - Files: `docs/data/stage1/ab2000_*`.

- **Cam, Nov 12 (rulings on the ~07:20 stop report).**
  1. The STOP is correct, and "lower of the two ratios" is accepted. Food per step is the measure (KM lifespan flatters
     a frozen agent). `xfcal48` PASS accepted (93.6 / 91.9 / 0); the +28% on $0.13 is fine.
  2. **First, a free RETURN CHECK (laptop):** on the same lives and keys, the training objective (discounted return
     under the training gamma, with the actual per-step reward) for the navigator, the collapsed u6000 agent and a
     scripted stand-still agent.
     - If freezing scores >= the navigator: the objective rewards freezing. Fix the objective; report the gamma (and
       matching lambda) at which the navigator beats freezing; confirm the reward is the homeostatic drive reduction
       as designed, including the move cost.
     - If the navigator scores higher: PPO is failing to optimise. Check truncation / bootstrap at rollout ends and
       deaths, advantage normalisation, and the GRU's logit scale (consider bounding it).
  3. **Then a KL SCREEN (laptop, 2,000 updates each, same seeds):**
     - (a) beta 1.0 everywhere;
     - (b) beta 1.0 on silent steps only;
     - (c) beta 0.3 everywhere;
     - (d) the objective fix from (2) with no KL, if (2) found one.
     - Screen metric: adult food >= 90% of the navigator AND token influence > 0 and growing over updates. Token
       influence = KL between the policy with the true token and with a swapped token, on token steps.
     - Pick the variant that holds foraging with the largest token influence. Prefer (d) if it holds foraging, since a
       KL to a fixed navigator caps later learning.
  4. **Probe control:** the mid-life code re-draw on the 100M checkpoint (laptop). Re-draw at a fixed age; score the
     probe against the NEW code by tokens heard since the re-draw.
     - In-context learning is shown only if accuracy drops at the re-draw and climbs back above the wiped baseline.
     - Until then, criterion (ii) reads "met as written, confounded by age".
  5. **Relaunch:** one allowed, only if the screen produces a passing variant.
     - Same registered design plus that fix; $6 cap (~$10.9 under the guard).
     - Readouts halved at 100M / 300M, full at 1B. Same foraging stop rule.
     - If nothing passes: no relaunch; report.

- **RESULT (Nov 12 ~08:00): RETURN CHECK (laptop, comm-toy `17bb0c4` `--return-check`; u6000 checkpoint; 64 fresh worlds,
  12,800 steps; complete lives born in the first 9,800 steps; the actual training reward x20).**
  - **Reward confirmed as designed.** r = drive(E_prev) - drive(E), drive = (0.8 - E)^2. The energy update includes
    d_move 0.003 on moves (d0 0.0013). Inclusive fitness off.
  - **Structural fact:** this reward telescopes. Summed over a life it equals drive(E_birth) - drive(E_death), so
    every starving life gets the same undiscounted total however long it lived or ate.
    - Only discounting and old-age deaths separate policies.
    - The juvenile top-up (age < 500) adds unrecoverable negative reward: energy is refilled free after each paid
      loss. That is why stand-still lives total -17.2, not -12.
  - From-birth discounted return, mean (CI over worlds):

    | arm | gamma 0.99 | 0.995 | 0.998 | 0.999 | 1.0 |
    |---|---|---|---|---|---|
    | navigator | -0.965 (-0.98,-0.95) | -2.03 | **-5.19** | **-8.37** | **-15.5** |
    | collapsed u6000 agent | **-0.904** (-0.93,-0.88) | **-1.95** | -5.26 | -8.73 | -16.3 |
    | stand still | -1.047 | -2.22 | -5.92 | -9.67 | -17.2 |
    | stand and eat | -1.021 | -2.17 | -5.80 | -9.51 | -17.1 |

  - Return-to-go by age at gamma 0.99:

    | age | navigator | agent | stand and eat |
    |---|---|---|---|
    | 0-499 | -1.07 | **-1.04** | -1.14 |
    | 500-999 | **-1.83** | -1.95 | -2.19 |
    | 1000-1499 | **-0.44** | -0.79 | -1.03 |
    | 1500-1999 | **-0.47** | -0.89 | -1.09 |
    | 2000-2999 | **-0.45** | -0.70 | -1.15 |

  - **Reading: BOTH branches, in different phases.**
    - Pure freezing never beats the navigator.
    - The collapsed agent beats it only from birth at gamma <= 0.995. That return is dominated by the topped-up
      juvenile phase (0.99^500 ~ 0.007), where moving is pure cost and the objective does reward near-freezing.
    - In adult states the navigator earns clearly more under the training objective, at every gamma. PPO made adult
      behaviour worse by its own measure.
    - Masking juvenile steps did not fix it (36%), so the adult failure is primary.
    - Caveat: by-age return-to-go compares each policy on its own state distribution, not matched states.
  - **Navigator beats both freezing and the agent from birth at gamma >= 0.998** (lambda 0.95 kept: GAE horizon
    1/(1 - gamma*lambda) goes from 17 to 19 steps).
  - PPO mechanics checked against Cam's list:
    - Rollout-end bootstrap uses v(s_t), not v(s_T). Small bias, identical in the navigator's own training
      (`w2/learn.py`), which learned to forage.
    - Deaths cut the bootstrap correctly (nonterminal = 1 - dead).
    - Advantage std is taken over all steps, dead ones included (the mean is masked). Minor.
    - Reward scale x20 is the same as the navigator's.
    - The stage-1-specific difference is the unbounded side head (6x the trunk at u6000).
- **REGISTERED (Nov 12 ~08:00): KL SCREEN** (laptop, from the navigator init, 16 worlds x 2,000 updates = 8.2M steps;
  same seeds; forage check at the end on 64 fresh worlds; token influence every 100 updates).
  - Arms:
    - (a) `--kl-nav 1.0`;
    - (b) `--kl-nav 1.0 --kl-silent-only`;
    - (c) `--kl-nav 0.3`;
    - (d) the objective fix `--gamma 0.998` (lambda 0.95), no KL;
    - (e) MY ADDITION under Cam's item-2 checklist: `--side-bound 3` (side-head logits bounded to +-3), no KL.
  - Pass:
    - adult food >= 90% of the navigator (point);
    - AND token influence > 0 and growing, operationalised as mean over updates 1500-1999 > mean over 500-999.
  - Pick the passing variant with the largest final token influence. Prefer (d) if it passes.
  - Predictions (P food >= 0.9 / P influence growing):
    - (a) 0.6 / 0.3;
    - (b) 0.45 / 0.45;
    - (c) 0.3 / 0.4;
    - (d) 0.3 / 0.4;
    - (e) 0.25 / 0.4.

- **RESULT (Nov 12 21:48): PROBE CONTROL, mid-life code re-draw** (laptop, comm-toy `7d92832` `--redraw-probe 450`).
  - Setup:
    - Checkpoint u6000 (98.3M steps; the exact 100M weights were not checkpointed before the stop).
    - 64 fresh worlds x 6,400 steps, 1,261 lives, 390k probe rows.
    - Each life's code is re-drawn at the first rollout boundary after age 450, to a code that differs on every sector.
    - The probe is trained on pre-re-draw rows of 70% of lives and scored on the other 30%.
    - **Added negative control (mine): the same run at fresh init**, i.e. an untrained memory.
  - Sector accuracy (%):

    | | pre, 101-300 tokens since birth | post, by tokens since the re-draw: 1-5 / 6-15 / 16-40 / 41-100 / 101-300 |
    |---|---|---|
    | u6000 memory | 47.6 | 30.3 / 33.0 / 34.8 / 35.7 / 33.8 |
    | u6000 wiped | 36.3 | 26.1 / 25.1 / 24.5 / 22.9 / 16.3 |
    | fresh-init memory | 34.5 | 22.0 / 26.8 / 26.4 / 25.0 / 24.6 |
    | fresh-init wiped | 32.6 | 20.1 / 21.6 / 19.7 / 18.3 / 15.2 |

  - **Cam's literal test (drop at the re-draw, then climb back above wiped) is passed, and it is also passed by the
    fresh-init control.** Post rows are older lives in other states, so the accuracy drop and the falling wiped
    baseline are partly distribution shift. As worded, the test has no teeth here.
  - **Against the control:**
    - The memory's advantage over wiped falls at the re-draw from 11.3 points (pre, 101-300) to 4.2 (post, 1-5).
      The control's stays 1.9 -> 1.9.
    - So part of the trained memory's extra sector information depends on the life's code. That is evidence it reads
      tokens through a code-specific mapping.
    - Recovery is weak. Memory rises 5.4 points over the first 100 tokens after the re-draw (control +3.0) and never
      approaches the pre level (47.6).
  - **Reading:** code-dependent information in memory: suggestive, yes. In-context re-learning of a new code: not
    shown beyond the control.
  - Criterion (ii) now reads: "met as written; confounded by age; the re-draw shows a code-dependent component but no
    clear re-learning".
  - Prediction (drop >= 5 points AND recovery above wiped, p 0.3): HIT on the letter, but the control also hits.
    Scored as uninformative.
  - Files: `docs/data/stage1/redraw_probe_u6000.json`, `redraw_probe_freshinit_control.json`.
- **Ops:** the spend guard had died at 14:44 (heartbeat 7h stale; no Modal activity in the gap; metered $30.07
  unchanged). Restarted at 21:49 with CAP 41.0.

- **RESULT (Nov 12 22:26): KL SCREEN** (laptop; 16 worlds x 2,000 updates = 8.2M steps from the navigator init; same
  seeds; forage check on 64 fresh worlds; token influence every 100 updates).

  | arm | adult food vs navigator (CI) | token influence, mean over updates 500-999 -> 1500-1999 | trend (Spearman, 19 points) | pass |
  |---|---|---|---|---|
  | (a) KL 1.0 | 92.0% (86.7-97.4) | 6.2e-6 -> 1.3e-5 | rho 0.73, p<0.001 | yes |
  | (b) KL 1.0, silent steps only | 93.8% (88.9-99.2) | 7.5e-6 -> 1.9e-5 | rho 0.79, p<0.001 | yes |
  | **(c) KL 0.3** | **95.0% (89.4-100.7)** | 9.1e-6 -> **4.0e-5** | **rho 0.91, p<0.001** | **yes: PICK** |
  | (d) gamma 0.998, no KL | 27.3% | 1.0e-4 -> 1.8e-4 | rho 0.19, p 0.42 | no |
  | (e) side bound 3, no KL | 28.7% | 7.5e-5 -> 2.3e-4 | rho 0.71 | no |

  - **The pick by Cam's rule is (c), KL 0.3 to the navigator.** The objective fix (d) does not hold foraging, so it
    cannot be preferred. Bounding the side head (e) does not either.
  - Token influence is tiny in every arm (~1e-5 nats per heard step). "Growing" is real in (c) but starts from almost
    nothing. Without KL it is ~10x larger, but foraging collapses.
  - Non-monotone in beta: beta 0.3 (95%) here vs beta 0.1 at 68% and beta 1.0 at 92%. (c) and (a) are within CI of
    each other.
  - Predictions (P food >= 0.9 / P growing):
    - (a) 0.6 / 0.3: yes / yes;
    - (b) 0.45 / 0.45: yes / yes;
    - (c) 0.3 / 0.4: yes / yes (I under-rated it);
    - (d) 0.3 / 0.4: no / no;
    - (e) 0.25 / 0.4: no / yes.
  - Files: `docs/data/stage1/screen_*`.
- **REGISTERED (Nov 12 ~22:40): THE ONE RELAUNCH `s1kl03`** (Cam's item 5).
  - Design: the registered pilot design unchanged (`_PILOT`, the same bars, readout instruments, sanity stop, decision
    tree and "rises" criteria), plus `--kl-nav 0.3`.
  - Readouts: 32 worlds at 1e8 and 3e8 (halved), 64 at 1e9. Token influence logged every 100 updates.
  - The same foraging stop rule at 1e8 (laptop forage check on the nearest checkpoint; lower of the two ratios;
    < 50% stop, 50-90% recheck at 3e8, >= 90% carry on).
  - Code: comm-toy `6e6903e`. App `throng-w2jobs`, function `run_w2_long` (24 h), checkpoint
    `testbed/w2jobs/s1kl03.ckpt`.
  - Price: 23.8k agent-steps/s with KL (laptop = container) -> ~11.7 h of training. At the pilot's measured
    ~$0.34/h that is ~$4.0, plus readouts ~$0.65: **~$4.6**. Cap $6 (item watch stops at $7.5; guard $41).

- **AMENDMENT to `s1kl03` before launch (Nov 12 ~23:00):**
  - **The foraging rule is enforced inside the run (`--forage-stop`),** because the session may be unattended
    overnight (the guard died unattended at 14:44).
    - After each milestone readout, the forage check runs on the live milestone weights: 64 worlds x 200 updates,
      lower of the two ratios.
    - 1e8: STOP if < 0.5.
    - 3e8: STOP if < 0.5, or if it was in 0.5-0.9 at 1e8 and is lower now.
    - On a STOP the checkpoint is saved; a resumed STOP checkpoint never trains on.
    - This uses the exact milestone weights rather than the nearest checkpoint, as Cam's rule intends.
    - Smoke-tested: a healthy agent carries on; the damaged control stops at milestone 1 (0.39).
  - **Identity verified:** the relaunch code `a595b35` with no KL reproduces the registered pilot code `8a0d027`
    exactly (0 mismatches on all log keys over 30 updates). A gamma mutant differs (176 mismatches).
  - The resume test now also covers the KL relaunch path (both pass).
  - Pinned comm-toy `a595b35`.

- **Cam, Nov 12 (rulings on the ~22:50 relaunch report).**
  1. The return check is accepted. **The reward TELESCOPES** (summed over a life it is drive(birth) - drive(death);
     staying alive has value only through discounting). It must be fixed before stage 2; do not touch the running run.
     - Design item (laptop return check first, same instrument): compare (a) a terminal death penalty, (b) a small
       per-step alive bonus and (c) the current reward, on navigator vs freeze vs collapsed agents.
     - Pick the form under which the navigator beats freezing at gamma 0.99 in every age band. Send it to Cam before
       using it; it is a new pressure, so it goes to M.
  2. Screen pick (c) KL 0.3 accepted. Token influence ~1e-5 = room to listen, not listening.
  3. Probe control wording accepted: "met as written; confounded by age; code-dependent component, no clear
     re-learning".
  4. **Relaunch cost: option (iii), a conditional at 3e8 (REGISTERED here, before the readout).**
     - CONTINUE to 1B if ANY holds at 3e8:
       - (a) hungry life test, memory kept: pass > 0 with the CI lower bound above the memory-wiped arm;
       - (b) token influence at 3e8 >= 3x its 1e8 value;
       - (c) the probe's memory-minus-wiped advantage >= 3 points larger at 3e8 than at 1e8.
     - Otherwise STOP after the 3e8 readout (~$2.5), download the checkpoint off the volume for a later resume, and
       report.
     - If nobody is awake, running to 1B is acceptable (inside the leeway). The in-run foraging stop applies either way.
     - Script: `docs/data/s1kl03/decide_3e8.py`, committed before the data.
       - My operationalisation of (b): the mean of the last 5 logged values at or before each milestone's update.
       - (a): Wilson lower bound vs the wiped arm's pass rate.
       - (c): overall sector accuracy, memory minus wiped.
  5. Ops: before every deploy, check that `git status -sb` shows nothing "ahead". The guard still waits on M's secret.

- **Ops (Nov 12 ~23:10):** the guard and the item watch died at ~22:56 (the session restarted). Restarted at 23:11.
  - The item watch was restarted with the remaining item cap $5.86 (6 - the $0.14 already spent), so it stops
    `s1kl03` at $7.47 total (slightly stricter than $7.5).
  - The registered 3e8 conditional is applied by a detached watcher, `~/throng-smoke/s1kl03_watch.sh` (log
    `s1kl03_watch.log`):
    - on STOP it waits for the next checkpoint (which holds the 3e8 readout), stops the app and downloads the
      checkpoint to `~/throng-backup/s1kl03/`;
    - on CONTINUE it leaves the run going.
  - comm-toy now tracks `origin/comm-toy`, so `git status -sb` shows "ahead" (the cause of the silent push failures).
- **RESULT (Nov 12 ~23:30): REWARD-FORM RETURN CHECK** (Cam's design item; laptop, comm-toy `69b856e`
  `--reward-variants`; the same u6000 trajectories as the return check, gamma 0.99).
  - Forms: (c) current; (a) terminal penalty on starvation deaths of 1 / 5 / 20 drive units; (b) alive bonus of
    0.0005 / 0.002 / 0.005 drive units per step; plus (d), MINE, drive reduction computed on the energy AFTER the
    juvenile top-up. All x20 like the reward.

  | form | navigator beats freezing in every age band where freezing has lives | navigator beats the collapsed agent at age 0-499 | from birth: navigator / agent / freeze |
  |---|---|---|---|
  | (c) current | yes | no (-1.067 vs -1.043) | -0.965 / -0.904 / -1.047 |
  | (a) death 1 | yes | no | -0.967 / -0.906 / -1.049 |
  | (a) death 5 | **no** (0-499: -1.405 vs freeze -1.357) | no | -0.976 / -0.910 / -1.054 |
  | (a) death 20 | **no** (-2.42 vs -1.93) | no | -1.010 / -0.928 / -1.073 |
  | (b) alive 0.0005 | yes | no (-0.070 vs -0.045) | 0.035 / 0.096 / -0.048 |
  | (b) alive 0.002 | yes | no | 3.035 / 3.095 / 2.952 |
  | (b) alive 0.005 | yes | no | 9.034 / 9.095 / 8.952 |
  | (d) top-up credited | yes | no, near tie (-0.293 vs -0.289) | 0.027 / 0.054 / -0.011 |

  - **Why a death penalty backfires:** in this harness the navigator itself starves early.
    - 65% of navigator lives die at age 800-899: after the top-up ends at 500 it moves, burns energy faster, and
      rarely finds food in time. A freezer lives to ~962.
    - Any strong value on survival therefore makes freezing look better for young agents.
    - **The juvenile-to-independence transition is the real bottleneck, not the reward's form.** Juveniles barely
      eat (~0.0004 food per step).
  - **No form tested makes the navigator beat the collapsed agent in the juvenile band, or from birth, at gamma
    0.99.** That preference comes from the 100-step horizon and the juvenile ecology, not from telescoping.
  - **Candidate to send to Cam: (b) alive bonus 0.0005 drive units per step (0.01 at x20).** It removes the
    telescoping (an undiscounted life is then worth more the longer it lasts), meets Cam's criterion in every band,
    and is the smallest change. It is about the same size as the basal drain's drive cost (~0.0005 per step at
    E 0.6).
  - It is NOT sufficient alone: the KL patch (or a longer horizon) stays needed. The deeper fix is the juvenile
    ecology: the stage-2 W2.1 parents provisioning their young address exactly this transition.
  - Predictions:
    - (a) and (b) won't flip the juvenile band: p 0.7, HIT;
    - (d) flips it: p 0.6, MISS (near tie).
  - Caveat: by-age return-to-go is conditional on survival to that age (survivor bias), and each policy is scored
    on its own states.
  - Files: `docs/data/stage1/reward_variants_u6000.json`.

- **Cam, Nov 12 (rulings on the ~23:30 report).**
  1. The 3e8 operationalisations are accepted as the registered reading.
  2. **Reward form: NO CHANGE.** Telescoping is a conceptual weakness, not what broke pilot 1.
     - Death penalty rejected. Alive bonus 0.0005 parked, not adopted.
     - In stage 2, reproduction plus inclusive fitness gives survival real value. Re-run the same return check there;
       if telescoping still bites, the alive bonus goes to M.
  3. **Juvenile-to-independence is the key finding; TREE AMENDED (before the 3e8 data):**
     - The harness drops juveniles from a 500-step top-up into near-certain starvation, and the top-up's end (500) is
       misaligned with the parent leaving (1,000).
     - **If `s1kl03` fails** (stopped at 3e8, or no rise by 1B), the FIRST next step is a free laptop screen of
       GRADUAL WEANING, before key-value memory: the top-up tapers linearly from 500 to 1,000 and ends when the parent
       leaves.
       - Readouts: navigator survival past independence, adult food, the return check by age band, and token
         influence at 2,000 updates (KL 0.3 kept).
       - A world change in the harness, not a new drive: no M approval needed; report it.
     - Key-value memory stays as the option after that.
     - **If `s1kl03` passes,** weaning goes into the stage-2 design (W2.1 provisioning parents).
  4. Relaunch health noted.
  5. Ops: the guard dying at every session restart is now the most repeated failure in the protocol. It waits on M's
     secret.

- **PREP (Nov 12 ~23:50): gradual-weaning lever built, not screened** (comm-toy, `--wean-to N`).
  - My reading of "the top-up tapers linearly", to be confirmed by Cam: after the 500-step top-up, the parent supplies
    w x (d0 + d_move) energy per step (capped at E0), with w falling linearly from 1 at age 500 to 0 at N = 1,000 (the
    parent leaves). That is enough to cover a moving juvenile's drain at first, and nothing at independence.
    - The alternative reading (a floor on energy that tapers from E0 to 0) would put the cliff exactly at 1,000.
  - Lever check (navigator only, 8 worlds x 3,840 steps; NOT the screen):
    - no weaning: 62 of 76 navigator deaths before age 1,000, at 800-899;
    - `--wean-to 1000`: 0 deaths before 1,000, but **the cliff moves rather than vanishing**: 29 of 44 deaths at
      1,200-1,299 (KM 1,293 vs 883).
  - So under this reading weaning delays the starvation cliff by ~400 steps. The navigator still rarely finds food
    on its own after independence in this harness. The screen, if it runs, must report survival past ~1,300 as well
    as past 1,000.

- **RESULT (Nov 13 00:37): `s1kl03` 1e8 READOUT** (32 worlds; the readout took 26 min; 357 lives, 96 eligible).
  - **In-run foraging rule: adult food 71% of the navigator (CI 68-75) -> RECHECK at 3e8.**
    - KM 895 vs 879.
    - The run continues. At 3e8 it stops itself if < 50%, or if it is below 71% (still falling).
    - The KL holds foraging far better than pilot 1 (19%), but it drifts down from the screen's 95% at 8M.
  - **Sanity stop: not triggered.**
    - Shuffled-code probe 11.8%, Wilson CI 11.5-12.0% (54,916 rows); the lower bound is not above 12.5%.
    - Memory-wiped hungry pass 0 of 96.
  - **Life test: 0% in all four arms** (CI 0-3.9%). Food under true = deranged codes (hungry 0.352 vs 0.352).
  - **Probe, sector accuracy by tokens heard (1-5 / 6-15 / 16-40 / 41-100 / 101-300 / 301+):**
    - memory 23.6 / 34.4 / 39.5 / 43.5 / 38.8 / 39.6;
    - wiped 24.0 / 27.8 / 28.1 / 37.8 / 32.8 / 29.3;
    - shuffled ~12.
    - Criterion (ii) met as written (+15.2 points; 38.8 vs 32.8 in 101-300), with the registered caveat:
      "confounded by age; code-dependent component, no clear re-learning".
  - **Token influence:** the last 5 logs (5,700-6,100) average ~1.3e-4 nats per heard step, ~3-10x the screen's
    level at 8M.
  - Memory-minus-wiped advantage (acc_all): 8.2 points.
  - **The 3e8 conditional's bars (from the script's definitions):**
    - (b) token influence >= ~3.8e-4;
    - (c) advantage >= 11.2 points;
    - (a) any hungry memory-kept pass with the CI lower bound above wiped.
  - Throughput 20.2k steps/s. Spend: item watch +$0.47 at 00:37 since its restart (metered $30.68).
  - Files: `docs/data/s1kl03/s1kl03_1e8.json`.

- **Cam, Nov 13 (rulings on the 00:40 readout).**
  1. The weaning reading is CONFIRMED: the parent's SUPPLY tapers (w x (d0 + d_move), capped at E0, w 1 -> 0 from
     500 to 1,000).
  2. The 1e8 readout is accepted; the run continues unchanged. Bars (b) >= 3.8e-4, (c) >= 11.2 points, (a) as
     written.
     - Food fell 95% (8M) -> 71% (100M), so 2,000-update screens cannot see the drift. Future screens must run
       >= 25M steps to measure the slope.
  3. **If `s1kl03` stops at 3e8 (either rule): the WEANING SCREEN**, specified in advance.
     - Modal, EXPLORE, item cap $1. ~25M steps per arm, same seeds:
       - arm 1: KL 0.3 + `--wean-to 1000`;
       - arm 2: KL 0.3 (the s1kl03 config).
     - References, no training, under weaning: the navigator and the scripted true-code follower; survival past
       1,000 and past 1,300.
     - Readouts: adult food vs the navigator with its slope; token influence; return-to-go by age band.
     - Decision:
       - weaning goes into the next learner run if (i) follower survival past 1,300 >= 2x the navigator's AND
         (ii) arm 1's adult food and token influence >= arm 2's at 25M;
       - if (i) fails, report (Cam: "the world is too harsh even for a perfect listener").
       - The next learner run waits for new credits.
  4. If `s1kl03` continues to 1B: send the 1B readout.
- **PREP + REFERENCES (Nov 13 ~01:10; laptop, comm-toy `b25c687`; 64 fresh worlds x 12,800 steps; no training).**
  Run now because they do not depend on the 3e8 outcome and cost nothing.

  | | survival past 1,000 | survival past 1,300 | KM median | adult food per step |
  |---|---|---|---|---|
  | navigator, no weaning | 0.280 | 0.258 | 879 | 0.0094 |
  | true-code follower, no weaning | 0.567 | 0.505 | 1,318 | 0.0301 |
  | navigator, weaning to 1,000 | 1.000 | 0.406 | 1,282 | 0.0078 |
  | true-code follower, weaning to 1,000 | 1.000 | 0.643 | 1,977 | 0.0266 |

  - **Condition (i) FAILS under weaning: 0.643 / 0.406 = 1.58x (< 2x).** Without weaning it is 1.96x.
  - **It does not fail because the world is too harsh for a perfect listener:** 64% of followers live past 1,300.
    It fails because weaning helps the navigator more (0.26 -> 0.41) than the follower (0.51 -> 0.64). The value
    of listening shrinks as the world gets kinder.
  - Since (i) decides the screen on its own, the two training arms (~$0.35) cannot change its verdict.
    - The screen is staged on the separate app (`modal_w2cal.py` plan `wean25`, not deployed); it launches only on
      Cam's word.
    - It would still measure the KL drift slope at 25M and weaning's effect on token influence.
  - Files: `docs/data/weaning/`.

- **Cam, Nov 13 ~02:15 (ruling on the weaning references).**
  1. **Option (1):** skip the two training arms; `wean25` is NOT deployed.
     - (i) stays as registered and FAILS (1.58x < 2x), so weaning does NOT go into the next learner run. Not restated
       after seeing the data.
     - Cam on the record: the bar was a weak proxy (a kinder world lifts both survival rates). Future "does the world
       reward listening" bars go on the return gap under the training objective, registered before the data.
  2. **FINDING:** without weaning, a perfect listener already survives past 1,300 ~2x as often (0.505 vs 0.258) and
     eats 3.2x as much as an adult. The world pays well for understanding the code, so lack of incentive is not the
     leading explanation for the 0% life test. The "too harsh" branch did not fire (64% of followers pass 1,300 under
     weaning).
  3. A free laptop check (EXPLORE): the return check for the true-code follower vs the navigator, no weaning, gamma
     0.99, by age band. Does PPO's objective see the value of listening, or does it sit beyond the 0.99 horizon?
  4. If `s1kl03` stops at 3e8: save the checkpoint, send the readout; no weaning screen. Next in the tree is
     key-value memory (needs new credits): a one-page design note for Cam's review (free, no runs). If it continues
     to 1B: send the 1B readout.

- **RESULT (Nov 13 ~02:30): RETURN CHECK, true-code follower vs navigator** (Cam's item 3; EXPLORE; laptop,
  comm-toy `b25c687`; no weaning; 64 fresh worlds x 12,800 steps; complete lives; training reward x20; the
  follower = `--sanity`; ~5 min).
  - Lives: navigator 2,087 complete (mean 1,288 steps, 249 old-age); follower 1,592 (mean 1,737, 444 old-age).

  | gamma | from birth: navigator (CI) | follower (CI) | gap |
  |---|---|---|---|
  | 0.99 (training) | -0.965 (-0.982,-0.945) | -1.014 (-1.049,-0.978) | **-0.05** |
  | 0.995 | -2.03 | -1.87 | +0.16 |
  | 0.998 | -5.19 | -4.19 | +1.00 |
  | 0.999 | -8.37 | -6.62 | +1.76 |
  | 1.0 | -15.47 | -12.89 | +2.57 |

  - Return-to-go by age at gamma 0.99, navigator vs follower:

    | age | navigator | follower |
    |---|---|---|
    | 0-499 | -1.07 | **-0.83** |
    | 500-999 | -1.83 | **-1.08** |
    | 1000-1499 | **-0.44** | -0.45 |
    | 1500-1999 | -0.47 | **-0.41** |
    | 2000-2999 | -0.45 | **-0.30** |

    Per step: -1.13 vs -0.68.
  - **Reading:** in most states the 0.99 objective does see the value of listening: large in the 500-999 transition
    band, clear in juveniles and old adults, nil at 1000-1499.
    - **From birth it does not** (-0.05, CIs about touching). A listener moves on heard tokens during the top-up,
      when moving is pure cost, and the payoff lands after the top-up ends (~500 steps on, 0.99^500 ~ 0.007).
    - The from-birth value turns positive at gamma 0.995 and is large by 0.998.
    - So PPO's per-state advantages carry a real listening signal. The birth-anchored objective hides it behind
      the horizon.
  - Caveat: each policy on its own state distribution; later bands are conditional on survival.
  - The combined 1000+ band was not added (the edit did not apply; three exact adult bands are reported instead).
  - Files: `docs/data/weaning/return_check_{navigator,follower}_nowean.json`.

- **Cam, Nov 13 ~02:55 (ruling on the follower return check).**
  1. **Reading:** PPO's per-state advantages DO carry the value of listening at gamma 0.99 (the follower's
     return-to-go is better at 0-499, 500-999 and 1,500+).
     - The from-birth parity (-0.05) is the juvenile cost of acting on tokens while topped up. It does not block
       learning the code: the aux heads train the memory whether or not the agent acts.
     - No gamma change (0.998 collapsed in the screen; the per-state signal is already there). The three exact adult
       bands are fine.
  2. **Conclusion:** the world (2x survival, 3.2x food) and the objective both pay for listening. The leading
     explanation for the 0% life test is the LEARNER: a GRU inferring a new code within one life under PPO.
  3. **Key-value memory design note** (only if `s1kl03` stops at 3e8). One page:
     - what is stored per heard token, and what later evidence is attached;
     - retrieval keyed on the current token;
     - how it plugs into the frozen trunk with KL 0.3;
     - a lever-did-work unit test: on scripted streams with a known code, a supervised probe reads the code from
       the KV memory at >= 80% within a median life's tokens, before any RL;
     - throughput and cost.
     Architecture only; no meanings fed in; no runs (new credits needed).
  4. If it continues to 1B: send the 1B readout.

- **RESULT (Nov 13 03:50): `s1kl03` STOPPED at 3e8, BUT THE RUN HAD DIVERGED TO NaN AT UPDATE 9,848 (~161M
  agent-steps).** Everything after ~161M is void, including the whole 3e8 readout.
  - The watcher's verdict (STOP) is correct, but for the wrong reason: there is no scientific 3e8 result. The 1e8
    readout (before the NaN) stands.
  - **Onset:** losses normal through update 9,847 (ppo 0.068, meal 0.99, eaten 0.0027); all NaN from 9,848, eating
    0. There is no precursor in the last 12 updates or in token influence.
  - **Cause (confirmed mechanism; the exact step cannot be replayed because the last good weights are gone):**
    - After a death the rollout freezes that agent's memory (`jnp.where(alive, h2, Hh)`), but the training scan in
      `seq_loss` does not. So on dead (masked) steps the recomputed lp can sit near 0 while the stored lp0 is ~-100.
    - Measured on the pilot u6000 checkpoint: stored lp0 down to -105.7 on live steps and -97.3 on masked steps.
    - exp(lp - lp0) then overflows float32 (> 88.7). With a negative advantage the PPO term is +inf, and inf x 0
      mask = NaN, forward and backward.
    - The bug was latent in pilot 1 too.
  - **Two failures of my own instruments:**
    1. The in-run forage stop did NOT catch it. With NaN weights the navigator reference (the same weights with side
       heads zeroed) also eats nothing, so the food ratio was 0/0 and the rule fell back to the KM ratio of 1.0:
       CARRY_ON.
    2. The rolling checkpoint overwrites in place, so the only saved checkpoint (update 18,500) holds NaN weights. It
       cannot seed a resume. The last good weights are lost.
  - **Spend:** ~$1.5 on `s1kl03` up to the stop; ~$0.7 of it after the divergence. Metered $31.62.
  - **Fix (comm-toy `c851f02`; default path identical to `8a0d027`, 0 mismatches over 30 updates; resume tests pass):**
    1. The PPO log-ratio is clipped to +-20 and masked with `where` (identical whenever values are sane).
    2. A NaN guard skips any non-finite update and stops after 10 in a row. It has not been exercised yet.
    3. The forage stop counts "no adult food or NaN ratio" as total collapse.
       - Checked on the real NaN checkpoint: old rule CARRY_ON (KM 1.0), new rule worst = 0, STOP.
    4. A checkpoint copy is kept at each milestone readout.
    - **Poison test with teeth:** masked old log-probs set to -200. Old code: NaN in 26 of 30 updates. Fixed: 0 of 30.
  - **Open question for Cam:** the registered 3e8 test of GRU + KL 0.3 was never actually run.
    - Valid evidence ends at 161M (1e8 readout: life test 0%, token influence ~1.3e-4, forage 71%).
    - Options: (A) rerun `s1kl03` with the fix (~$1.9 to 3e8; ~$4.5 of the $6 item cap remains); (B) treat it as a
      fail and go to the KV memory (new credits).
  - Files: `docs/data/s1kl03/s1kl03_final_nan.json`, `s1kl03_a595b35.log`.
- **DESIGN NOTE (Nov 13 ~04:30): key-value memory** (`docs/KV_MEMORY_DESIGN.md`; Cam's item 3; no runs).
  - The count before building: the ideal counting observer on the same evidence reaches only 26 -> 56% exact sector
    (~80% heading-equivalent) by 301+ tokens. So Cam's proposed unit-test bar (>= 80% within a median life's tokens)
    is unreachable for the exact sector.
  - Proposed bar instead: the probe on the KV table reaches >= 90% of the counting observer, on both exact and
    heading, by ~600 tokens; plus a shuffled-code negative control.

- **Cam, Nov 13 ~04:25 (rulings on the divergence and the KV note).**
  1. Diagnosis and fix accepted; the 3e8 readout is VOID; the 1e8 readout stands. Three free laptop checks before any
     relaunch:
     - (a) **RATIO-1:** the training scan applies the same death freeze as the rollout. On the first minibatch, before
       any update, max |lp - lp0| < 1e-4 on ALL steps, live and masked. Keep the +-20 clip and the where-mask as
       backstops, with the log-ratio set to 0 on masked steps BEFORE exp.
     - (b) **Explain lp0 = -105.7 on live steps.** If they are reflex-overridden actions, report their share and leave
       them as registered. If any are policy-sampled, stop and report (a sampling/storage bug).
     - (c) **Fire the NaN guard on purpose:** it must skip and count, and stop at 10.
  2. **Decision (A), modified:** relaunch the GRU arm `s1kl03r` on the fixed code under the SAME registered 3e8
     conditional and the fixed forage rule. Item cap $2.4.
     - Replication check at 1e8: forage and token influence inside the original 1e8 CIs (forage 68-75%).
     - If not: report it; it does not stop the run.
  3. **New apparatus arm, alongside: an ORACLE-INPUT learner** = `s1kl03r` plus the true decoded sector of the last
     heard token as a side input.
     - Calibration only: never inherited. It asks whether PPO + the frozen trunk + KL 0.3 can learn to ACT on a
       correct signal.
     - Run to 1e8, item cap $0.8.
     - Readouts: hungry life test (true vs deranged), forage vs the navigator, token influence, KL to the navigator on
       heard vs silent steps.
     - Decision:
       - pass >= 50% of eligible lives with the Wilson LB above deranged: the policy side works, so the KV arm runs;
       - < 10%: fix the policy side first (KL on silent steps only, or a lower beta, screened >= 25M);
       - in between: Cam rules.
  4. **KV note accepted** with the bar "KV probe >= 90% of the counting observer (exact AND heading) by ~600 tokens;
     shuffled-code control at chance; plain GRU alongside". Cam withdrew his ">= 80% exact" (it contradicted the
     parent-arm result).
     - The raw-evidence fixed write is a DIAGNOSTIC arm, not a lineage trait. If it works, the next step is a LEARNED
       write.
     - Build and unit-test it on the laptop now. Launch it to 3e8 (item cap $2.4) only if the oracle arm passes.
  5. Budget: worst case $37.2, under the $41 guard. Back up milestone checkpoints as they land. `git status -sb`
     before each deploy.

- **RESULT (Nov 13 ~04:30): Cam's three pre-relaunch checks** (laptop, comm-toy `31cc819`).
  - **(a) RATIO-1: PASS.** The training scan now freezes the memory after a death exactly as the rollout does.
    - On the first batch before any update: max |lp - lp0| = 7.6e-6 on ALL steps, live and masked (u6000
      checkpoint); 4.8e-7 at fresh init.
    - The old scan (mutant `--unsafe-ratio`) gives 1.26 on masked steps, so the test has teeth.
    - Backstops kept: the log-ratio is set to 0 on masked steps before exp; the +-20 clip; the where-mask.
  - **(b) lp0 = -105.7 on live steps: reflex-overridden, as allowed.** In the u6000 batch, 11 live steps have
    lp0 < -30: all 11 reflex-forced, 0 policy-sampled. The lowest policy-sampled lp0 is -9.6. Forced steps are 0.075%
    of live steps; left as registered.
  - **(c) NaN guard fired on purpose** (`--debug-nan-at`):
    - 3 poisoned updates: 3 skips with the weights restored; training continues with finite losses;
    - 12 poisoned updates: NAN_STOP after 10 consecutive skips.
  - Poison test still 0 NaN. Resume tests pass (default, KL, oracle).
  - **Identity vs `8a0d027`: no longer bit-identical. Equal up to float32 rounding:** loss relative difference
    <= 9e-7 from update 0, with 0 differences in behaviour statistics (eaten, labels, juvenile share) over 30
    updates. The changed graph alters reduction order; dead steps contribute nothing to any loss.
- **LAUNCHED (Nov 13 04:33), on the fixed code (comm-toy `31cc819`):**
  - **`s1kl03r`** (app `throng-w2jobs`, call fc-01M7A425HVMBBHH0BE52WHRZBG): the s1kl03 config. Same registered 3e8
    conditional (`decide_3e8.py`); fixed forage rule; item cap $2.4.
    - Replication check at 1e8: forage inside 68-75% and token influence near ~1.3e-4.
  - **`s1orc`** (app `throng-w2cal`, call fc-01M7A42683WTA5CE3PB60EHYBS): the ORACLE-INPUT apparatus arm. To 1e8
    (6,110 updates); one 32-world readout plus the forage check; item cap $0.8.
    - **Deviation (mine):** the oracle input is the decoded sector of the message heard THIS step (zero on silent
      steps), not of the last heard token. The GRU must carry it across silences. Carrying it in state would touch
      every rollout / reset / checkpoint path.
    - The life test's derangement reaches the oracle: it receives the deranged sector, correctly decoded.
    - Token influence swaps the token and the oracle together. KL to the navigator is logged on heard vs silent
      steps (both arms).
  - Per-item spend watches are now keyed on each LIVE APP ID via `modal billing report`
    (`~/throng-smoke/item_watch_app.sh`), so concurrent items no longer double-count. Stops at 1.25x the cap.
  - The watcher `~/throng-smoke/watch_run.sh` backs up each milestone checkpoint to `~/throng-backup/<tag>/` and
    applies the 3e8 conditional for `s1kl03r`.
  - Cam's oracle decision rule, as registered: pass >= 50% of eligible lives with the Wilson LB above the deranged
    arm; < 10% means fix the policy side first; in between, Cam rules.
    - My operationalisation of "LB above deranged": the hungry memory-carried pass rate's Wilson LB > the pass rate
      of the same test's memory-wiped arm. The paired true-vs-deranged comparison is already inside each life's pass
      criterion.
    - This reading needs Cam's confirmation before the data.

- **RESULT (Nov 13 ~05:00): KV UNIT TEST (before any RL; laptop, comm-toy `fd0b362` `--kv-probe`).** The fixed-write
  key-value table and the counting observer on the SAME recorded streams.
  - Streams: navigator behaviour, the stage-1 config (parent arm, parent leaves at 1,000), a random code per life,
    16 worlds x 80 updates. 239 lives; median 291 tokens heard.
  - Table rows as in `docs/KV_MEMORY_DESIGN.md`, written only from evidence available BEFORE each heard step. A linear
    softmax probe on the heard token's row predicts the exact sector (70% of lives train, 30% test). Scored in the
    observer's own "late median life" window.

  | | exact sector | heading-equivalent |
  |---|---|---|
  | counting observer A+B+c (same streams) | 46.8% | 81.4% |
  | **KV table + probe** | **52.1% (1.11x)** | **71.5% (0.88x)** |
  | deranged-row control | 15.0% (chance 12.5%) | 23.6% (chance 31.25%) |

  - KV by tokens heard (1-5 / 6-15 / 16-40 / 41-100 / 101-300 / 301+):
    - exact 20 / 38 / 32 / 38 / 51 / 58;
    - heading 50 / 69 / 63 / 71 / 72 / 78.
  - **Bar (>= 0.9x the observer on exact AND heading): FAIL, on heading only (0.88x).**
    - The probe was trained on the exact sector. The observer's votes use the parent's moves, which carry heading
      directly.
    - With ~72 test lives, 0.88 vs 0.90 is likely within sampling error, but the bar stands as registered.
    - A heading-trained probe is a different readout and is NOT substituted after seeing the data. Cam's call.
  - Control at chance: yes.
  - **Plain GRU alongside (different streams and behaviour; `s1kl03` 1e8 readout):**
    - memory sector probe 38.8% (101-300) / 39.6% (301+), vs KV 50.8 / 58.5;
    - memory move-class probe 71.2% / 67.0%, vs KV heading 72.2 / 77.9.
    - So the GRU already holds roughly the KV's heading information but less exact-sector information.
  - Files: `docs/data/kv/`.

- **Cam, Nov 13 ~04:50 (rulings).**
  1. Pre-relaunch checks accepted. "Equal up to float32 rounding" is the recorded identity.
  2. The oracle deviation (this-step input, zero when silent) is accepted. If the arm FAILS, the result is ambiguous
     between "can't act" and "can't hold the signal across silences"; Cam rules then.
  3. **Oracle pass reading RESTATED** (the wiped arm is not a null for this arm: the oracle bypasses memory on heard
     steps). For `s1orc`:
     - PASS = hungry memory-kept pass rate >= 50% of eligible lives (point), with Wilson LB > 10% (the frozen test's
       deaf ceiling);
     - the wiped arm is reported descriptively;
     - < 10% = FAIL; in between, Cam rules.
     - `s1kl03r` keeps its registered rule (LB above wiped).
  4. The KV unit test is recorded as FAIL on heading (0.88x). **PRE-REGISTERED, run only if `s1orc` passes (free,
     laptop):** a replication on FRESH streams (new seeds, >= 2x the lives), with both probes fixed in advance
     (exact-trained for exact, heading-trained for heading); the same 0.9x-of-observer bar on both. The KV arm
     launches only if this passes. Heading is the behaviourally relevant readout.
  5. Free now: the move-class probe on WIPED GRU memory beside the kept numbers.
  6. Confirm the per-app costs register within ~1 h, else fall back to container-time estimates and say so.
- **RESULT (Nov 13 04:41): item 5, move-class probe on GRU memory kept vs wiped** (`s1kl03` 1e8 readout, existing
  data; 15,533 test rows; majority-class chance 37.5%).

  | tokens heard | 1-5 | 6-15 | 16-40 | 41-100 | 101-300 | 301+ |
  |---|---|---|---|---|---|---|
  | memory kept | 57.5 | 63.4 | 70.2 | 73.8 | 71.2 | 67.0 |
  | memory wiped | 50.2 | 53.0 | 59.2 | 63.6 | 59.2 | 52.5 |
  | gap (points) | 7.3 | 10.4 | 11.0 | 10.2 | 12.0 | 14.5 |

  - **Wiped is well below kept** (10-15 points from 6 tokens on, growing with tokens heard).
  - By Cam's rule, the GRU memory already holds heading information beyond the current view, roughly what the KV
    table gives (KV heading 72 / 78% at 101-300 / 301+, on different streams). The agent does not act on it, so
    acting is the suspected bottleneck. `s1orc` decides.
  - Caveat as registered: the kept-minus-wiped gap is partly age-confounded (the re-draw control showed only part of
    it is code-dependent).

- **Ops (Nov 13 05:30), Cam's item 6: the per-app watches read $0.00 for the first hour.**
  - `modal billing report` only reports COMPLETE intervals, and the watch used daily resolution, so today's spend
    never showed.
  - Fixed: hourly resolution (billed full hours) plus a container-time estimate at $0.35/h for the unbilled part. The
    measured rate is ~$0.26/h per run (04:33-05:00: $0.118 and $0.112).
  - Restarted at 05:30 counting from the 04:33 launch: `s1kl03r` ~$0.30, `s1orc` ~$0.29 so far (conservative; total
    metered +$0.47 over both).
  - The guard (total metered, real time) stays the backstop.

- **RESULT (Nov 13 ~06:45): BOTH 1e8 READOUTS.**
  - **`s1orc` ORACLE-INPUT ARM: FAIL** under Cam's restated rule.
    - Run: ended by itself at 05:58 after its 1e8 readout; 341 lives, 87 eligible; 30.4k steps/s; no NaN.
    - Hungry memory-kept pass **1 of 87 = 1.15% (Wilson 0.2-6.2%)**, below 10%. Wiped 1.15%; natural kept 1.15%;
      natural wiped 0%.
    - Food under true vs deranged messages: 0.490 vs 0.443 (+11%; a perfect follower gains ~3x).
    - **The signal is in the agent but barely moves the policy:**
      - probe on memory: move class 98.7%, sector 72.6% (wiped 87.2%: the oracle is in the current input);
      - token influence ~0.7-2.2e-3 nats per heard step, ~10x the GRU arm but tiny next to a follower's;
      - KL to the navigator ~0.004-0.02 on heard and silent steps alike, so the policy does not deviate more when the
        signal is present.
    - Because the oracle is in the input on heard steps, the failure does not need "holding across silences": the
      policy does not act even when the correct sector is in its current input. My reading: "can't act", not "can't
      hold". Cam rules (his note 2).
    - Forage 71.9% (68.6-75.6), RECHECK (moot).
    - Under Cam's tree (< 10%): fix the policy side first (KL on silent steps only, or a lower beta, screened
      >= 25M); the KV run waits; the KV replication does not run.
  - **`s1kl03r` 1e8 (fixed code):**
    - **Replication:** forage 71.2% (67.3-75.6), inside the original 68-75%: replicates.
    - Token influence: last 5 logs ~4.2e-5, vs ~1.3e-4 in `s1kl03`: lower by ~3x (token influence is noisy:
      `s1kl03`'s logs ranged 1.5e-5 to 3.4e-4). Reported, as ruled.
    - Life test 0% in all four arms (89 eligible).
    - Probe:
      - sector memory 24.2 -> 37.7% (1-5 -> 101-300), wiped 27.6% in 101-300: (ii) met as written (+13.6 points),
        caveat as registered;
      - move class kept 69.8 / wiped 57.0 (101-300).
    - No NaN; 19.3k steps/s.
  - **SANITY STOP TRIGGERED on `s1kl03r`, as operationalised, and applied:** shuffled-code probe 14.13%, row-level
    Wilson CI 13.61-14.67% (16,514 test rows): the lower bound is above 12.5%.
    - `throng-w2jobs` was stopped at 06:43 (~update 6,460, ~1.06e8). The 1e8 milestone checkpoint is safe in
      `~/throng-backup/s1kl03r/`; resumable.
  - **But the operationalisation is broken (mine):** test rows cluster by life (~165 rows per life, 108 test lives),
    so a row-level Wilson CI is far too narrow.
    - Check (laptop, comm-toy `b8d24b3` `--probe-null-check`): regenerated the readout's probe rows exactly (it
      reproduces 14.13% and the true-sector 34.94%).
    - **Life-clustered bootstrap CI: 11.9-16.3%, which includes 12.5%.**
    - **Null over 100 shuffle+split seeds:** mean 12.55%, sd 0.97%, max 15.7%. **The row-Wilson rule fires on 32% of
      null draws.** The test labels' majority-class rate averages 15.4%.
    - The observed 14.13% sits at rank p ~ 0.05 against the null: borderline, with no correction across the four
      readouts so far.
    - So the trigger is most likely a false positive of the operationalisation, not leakage.
    - Proposal: replace it with a permutation test against the re-shuffle null (p < 0.01), plus the life-clustered
      bootstrap.
  - **CORRECTION ON THE RECORD:** my earlier `s1kl03` 1e8 entry gave the shuffled-probe Wilson CI as 11.5-12.0% using
    all 54,916 rows. The correct test n is 15,533: 11.3-12.3%. Not triggered either way; the earlier number was
    wrong.
  - Spend: metered $32.71. Nothing runs.
  - Files: `docs/data/s1orc/s1orc_1e8.json`, `docs/data/s1kl03r/s1kl03r_1e8.json`, `probe_null_s1kl03r*.json`.

- **Cam, Nov 13 ~07:05 (rulings on the two 1e8 readouts).**
  1. **The oracle FAIL is accepted. Reading: CAN'T ACT.** The stage-1 picture:
     - the world pays for listening;
     - the objective sees it per state;
     - the memory holds the information;
     - the POLICY doesn't use it, even when handed the answer.
     The bottleneck is the RL/policy side. KV memory is SHELVED until acting works.
  2. **`s1kl03r` STAYS STOPPED** (its life-test question is moot under KL 0.3 after the oracle FAIL); keep the 1e8
     checkpoint.
     - **SANITY RULE REPLACED for all future readouts:** a permutation test against the reshuffled null (>= 100 draws,
       p < 0.01) AND a life-clustered bootstrap CI with LB > 12.5%. Both must fire.
     - Token influence is measured on a fixed held-out batch of heard steps at each readout.
  3. **Before the screen: two free laptop diagnostics on the `s1orc` 1e8 checkpoint:**
     - (a) **WHERE THE SIGNAL DIES** (heard steps, split hungry adult / sated adult / juvenile): the mean GAE
       advantage of the action toward the oracle sector vs other actions; and the PG vs KL gradient norm into the
       side head.
     - (b) **GAE/DEATH AUDIT** (unit tests on a hand-built trajectory, each with a mutant that must fail):
       - a death then a newborn in the same slot within one rollout: no leak across lives, and the dead step's
         target is terminal;
       - a rollout end on a live agent: bootstrapped, not terminal;
       - report the juvenile share of each batch and the advantage mean/sd per age band.
       If (b) finds a bug: fix, rerun ratio-1 and identity, and run the screen on the fixed code.
  4. **THEN THE SCREEN** (Modal, EXPLORE, 25M steps per arm, oracle input in every arm, same seeds, cap $0.6 total):
     - arms: A = KL 0.3 on SILENT steps only; B = KL 0.1 everywhere; C = KL 0.03 everywhere;
     - readouts at 12.5M and 25M: hungry life-test food true vs deranged (and pass rate); adult forage vs the
       navigator; KL heard vs silent; TI on the fixed batch.
     - **PICK:** the highest true/deranged food ratio among arms with ratio >= 1.5x at 25M AND forage >= 70%, not
       falling between 12.5M and 25M. The pick goes to 1e8 as an oracle CONFIRM (~$0.8, same restated rule) before
       any memory arm runs.
     - If none qualifies: report with the (a) diagnostics (PPO itself, not the KL dose); Cam rules on the learner.
  5. Watches: kill each watch when its app ends.

- **RESULT (Nov 13 ~07:40): Cam's pre-screen diagnostics on the `s1orc` 1e8 checkpoint** (laptop, comm-toy
  `37b5ac3`).
  - **(b) GAE/DEATH AUDIT: no bug.** GAE is factored into `w2/gae.py` and equals the former inline loop exactly. Tests
    in `tests/test_gae.py`:
    - a death then a newborn's data in the same slot: no leak, and the death step's target is terminal (the
      ignore-death mutant fails);
    - rollout end on a live agent: bootstrapped (the terminal mutant fails).
    - The bootstrap at a rollout end uses v of the last state seen, not v(s_T). Measured against the true v(s_T): mean
      |advantage difference| 0.018 vs an advantage sd of 0.30 (last step -0.016). Small; not the cause; left as is
      (it is also how the navigator was trained).
    - Batch composition: 71% juvenile steps; heard steps 22%; forced 0.15%. Advantage sd by age band: 0-499: 0.064
      (topped-up, nearly flat); 500-999: 0.50; 1000+: 0.26.
  - **(a) WHERE THE SIGNAL DIES** (heard, live, non-forced steps; one training batch):

    | phase | toward-oracle moves (n, mean advantage) | other moves | stay | eat |
    |---|---|---|---|---|
    | juvenile (age < 1000) | 26, **-0.73** | 48, -0.19 | 1530, -0.013 | 1116, -0.030 |
    | hungry adult (E < 0.6) | **2**, -0.16 | 13, -0.17 | 75, -0.025 | 68, -0.090 |
    | sated adult | **3**, -0.27 | 5, +0.08 | 339, +0.001 | 330, +0.012 |

    - **The policy almost never moves on heard steps** (moves 2.7% of juvenile heard steps; 2-3 toward-moves per adult
      phase in a whole batch), so PPO has almost no samples of following.
    - In juveniles (71% of the data) the toward-oracle move has a NEGATIVE advantage. In the topped-up phase moving is
      pure cost, and the food is beyond the ~17-step GAE horizon.
    - **The KL does not out-pull the PG:** the side-head gradient norm is PG 310 vs KL 145 on heard steps (2.1x);
      953 vs 801 on all live steps.
    - The true-v(s_T) bootstrap leaves the picture unchanged.
    - So the signal dies in exploration and credit assignment (no moves sampled; juvenile moves punished), not in the
      KL. My prediction for the KL screen: some arm qualifies, p ~ 0.15.
  - Files: `docs/data/s1orc/signal_diag_u6104.json`.
- **Cam, Nov 13 ~07:15 (two additions).**
  1. **NEW STANDING RULE, every stage:** before any run that asks agents to LEARN a skill, an oracle arm must show
     the agent can USE it when handed the answer (same harness, same pass rule). No learner arm launches until its
     oracle arm passes.
  2. **SCREEN ARM D, EVOLUTION:** oracle input, frozen trunk, no PPO, no KL.
     - The side-head weights are set by selection: a population (~32-64) of side heads, each scored on whole lives
       in shared worlds.
     - Fitness = lifespan (mean age at death, censored at the rollout cap). Keep the top fraction, mutate, repeat.
       Report population, sigma, generations.
     - **Lever check first (laptop):** from a side head initialised to large random noise, selection must recover
       the navigator's lifespan within the budget; a random-survivor mutant must not.
     - Same 25M budget, readouts and pick rule as A-C. Screen cap rises to $0.8.
     - If D wins, evolution becomes stage 1's slow-weight learner; PPO stays only if it adds something on top.

- **REGISTERED (Nov 13 ~08:00): THE ORACLE-INPUT SCREEN `kls`** (Modal app `throng-w2cal`, comm-toy `a1a48fd`;
  EXPLORE; cap $0.8 total; one per-app watch).
  - Every arm: `s1orc`'s config (oracle input, frozen trunk, the stage-1 GRU agent), 25M agent-steps, the same seeds.
    - A: KL 0.3 on SILENT steps only;
    - B: KL 0.1 everywhere;
    - C: KL 0.03 everywhere;
    - D: EVOLUTION (no PPO, no KL).
  - **Arm D:** population 32, elite 8, Gaussian mutation sigma 0.3 on the side head (the trunk, side_enc and GRU stay
    at their fixed initial weights).
    - Each member is scored on 4 worlds x 4 learners from birth to death, capped at 2,048 steps, in shared worlds
      with common random numbers. Fitness = mean capped lifespan. ~1.08M agent-steps per generation, ~23
      generations in 25M.
    - It starts from the navigator (side head zero). A navigator reference is scored every generation.
  - Readouts at 12.5M and 25M:
    - hungry memory-kept life test (food true vs deranged, pass rate);
    - adult forage vs the navigator;
    - KL to the navigator on heard vs silent steps, and token influence, on a fixed held-out batch.
    - (No probe, so no sanity rule.)
  - **PICK (Cam):** the highest true/deranged food ratio among arms with ratio >= 1.5x at 25M AND forage >= 70%, not
    falling between 12.5M and 25M. The pick goes to a 1e8 oracle CONFIRM (~$0.8, the restated pass rule). If none
    qualifies: report with the (a) diagnostics.
  - Predictions (P qualifies): A 0.08, B 0.08, C 0.10, D 0.2.
  - **A design caution on D (mine), from the lever-check calibration:** in this harness lifespan rewards moving less
    (freezer ~962 vs navigator ~879, KM). Over 128 fresh lives, a random head with N(0, 0.5) weights lives 1,061 vs
    the navigator's 1,010 (capped means).
    - So selection can climb by freezing as well as by following. Only following reaches ~1,300+.
    - Lifespan is a weak fitness signal near the navigator: the whole range from damaged (noise 5: 860) to navigator
      is ~150 steps, with ~300 sd per life.
- **REGISTERED (Nov 13 ~07:55): D LEVER CHECK** (laptop):
  - start from a side head with N(0, 5) weights (lifespan 0.85x the navigator on 128 fresh lives);
  - selection (sigma 0.3, pop 32, elite 8, 25M) must reach >= 0.95x the navigator on 128 fresh lives, and the
    random-survivor mutant must stay below 0.95x.
  - Predictions: selection recovers p 0.55; the mutant does not p 0.9.

- **RESULT (Nov 13 07:29): D LEVER CHECK: PASS by the letter, marginal** (laptop, comm-toy `a1a48fd`; 25 generations,
  ~26M agent-steps each run; final evaluation on 128 fresh lives, capped at 2,048).

  | run | best head | navigator | start head (N(0,5)) | best / navigator |
  |---|---|---|---|---|
  | selection (sigma 0.3, pop 32, elite 8) | 961.6 | 1,010.0 | 859.8 | **0.952** (bar >= 0.95) |
  | mutant: random survivors | 888.2 | 1,010.0 | 859.8 | **0.879** (stays below) |

  - Predictions: selection recovers p 0.55 HIT; the mutant does not p 0.9 HIT.
  - **Caveats:**
    - the margin (0.952 vs 0.950) is inside sampling error (~2.7% SE on 128 lives);
    - 961.6 equals the freezer's lifespan (~962). Selection most likely recovered by moving less, not by navigating.
  - Per-generation fitness is very noisy: the navigator alone scores 875-1,510 across generations' world sets
    (16 lives).
  - By the registered rule, D launches.
  - Files: `docs/data/evolve/lever_{sel,mut}.json`.

- **Cam, Nov 13 ~07:45 (pre-registration, no round trip).**
  1. (a)/(b) accepted: no GAE bug. The signal dies in exploration and credit assignment (rare, negatively advantaged
     juvenile toward-moves; juveniles 71% of the data); the KL is not the main restraint.
  2. **Cam's error on D, recorded:** lifespan fitness was checked at its endpoints (follower 1,318 > freezer ~962 >
     navigator 879) but not along the path. From the navigator the nearest climb is freezing, as the lever check
     shows. D runs to the end as registered; read it as "lifespan selection finds the freeze" unless it shows
     following.
  3. **If no A-C arm qualifies, run both** (EXPLORE, oracle input, 25M steps each, same readouts and pick rule):
     - **D' EVOLUTION ON FOOD:** as D, but fitness = total food eaten over the life. Laptop lever check first
       (recover the navigator's lifetime food from a noised head; the random-survivor mutant must not). Cap $0.3.
     - **E HUNGRY-ADULT ORACLE CHECK:** PPO, KL 0.3 (or the best A-C dose if one stands out on the food ratio). Every
       training life starts in the life test's start state: adult, low energy, no parent, no top-up. Cap $0.2.
     - **Reading:**
       - E passes and A-C fail: the juvenile/top-up life course starves the learning signal; fix the life course;
       - E fails: PPO in this harness can't learn even the simplest version, so evolution (if D' passes) or an
         unfrozen trunk is the route;
       - D' passes: evolution on food becomes the slow-weight learner.
  4. If an A-C arm qualifies: the 07:05 tree stands (pick -> 1e8 oracle confirm); D' and E are dropped.

- **RESULT (Nov 13 ~08:00): THE ORACLE-INPUT SCREEN `kls`: NO ARM QUALIFIES -> branch 3 (D' and E).** 25M
  agent-steps each, same seeds, no NaN or tracebacks; ~$0.6 real (metered $32.92 -> $33.52).
  - Hungry memory-kept life test (food true / deranged), adult forage vs the navigator, and token influence + KL to
    the navigator on the fixed batch, at 12.5M -> 25M:

  | arm | food ratio | pass | forage | TI | KL heard / silent (25M) |
  |---|---|---|---|---|---|
  | A KL 0.3 silent-only | 1.006 -> 1.011 | 0/93, 0/82 | 98% -> 94% | 1.4e-4 -> 1.5e-4 | 0.001 / 0.004 |
  | B KL 0.1 | 1.015 -> 1.048 | 0/93, 0/71 | 93% -> 75% | 4.7e-4 -> 1.8e-4 | 0.003 / 0.009 |
  | C KL 0.03 | 1.007 -> 1.016 | 0/91, 0/73 | 80% -> 70% (STOP flag) | 1.8e-3 -> 1.6e-3 | 0.030 / 0.081 |
  | **D evolution, lifespan** | 1.07 -> **0.98** | 2/60, 2/63 (3%) | **148% -> 147%** | 0.056 -> 0.146 | **3.5 / 3.1 -> 5.4 / 4.2** |

  - **A-C:** the KL dose barely matters. The policy stays near the navigator (KL <= 0.08) and the true message gains
    1-5% food. Lower beta mainly erodes foraging (C 70%).
  - **D (evolution on lifespan) did NOT find the freeze. It found a much better forager.**
    - Best heads live to the 2,048 cap from ~generation 6 (navigator 875-1,510 in the same worlds).
    - Adult food 1.47x the navigator; hungry life-test food ~2.2 vs ~0.4 for every PPO arm.
    - But it ignores the code: true vs deranged 2.235 vs 2.278.
    - The policy moved far from the navigator (KL ~5 nats) and responds to the oracle input (TI 0.15), just not
      usefully.
    - So Cam's reading 2 ("lifespan selection finds the freeze") is contradicted: the freeze was the lever check's
      nearest climb from a NOISED head, not from the navigator.
  - Predictions (P qualifies): A 0.08, B 0.08, C 0.10, D 0.2. None qualified, consistent with all of them.
  - **Branch 3 per Cam's pre-registration:**
    - **E launched 08:04** (`throng-w2jobs`, comm-toy `1256389`, KL 0.3 since no A-C dose stands out):
      `--juvenile 0 --parent-leave 0 --start-energy 0.3`, so every life starts as the life test does (age 0 input,
      hungry, no parent, no top-up, no reflex). Note: the forage check's "adult" band then covers all ages.
    - **D'** waits for its laptop lever check (running).
    - Watch: `throng-w2jobs` cap $0.5 (E 0.2 + D' 0.3).
  - Files: `docs/data/kls/`.

- **RESULT (Nov 13 08:07): D' LEVER CHECK (evolution on lifetime food): FAIL -> D' does NOT launch** (laptop, comm-toy
  `1256389`; start head N(0,2), which eats 0.05x the navigator's lifetime food; sigma 0.3, pop 32, elite 8,
  24 generations, ~25M steps; final evaluation on 128 fresh lives).

  | run | best head / navigator (lifetime food) |
  |---|---|
  | selection | **0.477x** (0.668 vs 1.399; bar >= 0.95x) |
  | random-survivor mutant | 0.000x |

  - Selection works (0.05x -> 0.48x, a ~10x gain; the mutant collapses to 0) but does not recover within the budget.
    Prediction "recovers" p 0.5: MISS.
  - **Why it is slow:** lifetime food is a very noisy fitness at 16 lives per member. The navigator alone scores
    0.0-5.86 across generations' world sets (food is concentrated in a few long lives). Selection is mostly ranking
    noise.
    - A fix would be more lives per member (e.g. 16 worlds = 64 lives, ~6 generations in 25M) or fitness averaged
      over generations.
    - Not run; Cam's ruling.
  - Note: D (lifespan fitness) already reached 1.47x the navigator's adult food without targeting food.
  - Files: `docs/data/evolve/leverF_{sel,mut}.json`.

- **Cam, Nov 13 ~08:20 (screen and D' rulings).**
  1. Screen: no arm qualifies; accepted. The KL dose is not the lever.
  2. **D: Cam's prediction was wrong.** From the navigator, lifespan selection found a much better FORAGER in ~6
     generations. Two consequences:
     - (a) evolution moves this policy far more than PPO did in 25M steps; it is a serious candidate for the
       slow-weight learner;
     - (b) **lifespan fitness SATURATED** (the best heads live to the cap), so a listening mutation earned nothing
       more. Any further evolution arm needs a non-saturating fitness.
  3. D': lever FAIL recorded; D' does not launch.
  4. **FREE NOW: THE LISTENING PREMIUM OVER A COMPETENT FORAGER.**
     - On the same 128 fresh lives: D's best head, the scripted true-code follower and the navigator. Report adult
       food per step, survival past 1,300 and to the 2,048 cap, hungry life-test food and pass rate, and the premium
       (follower / D-best) for each.
     - Food premium >= 1.5x: the world still pays for listening, so learner work continues.
     - < 1.5x: a good forager barely needs the code (the world is the bottleneck); Cam rules on a world change.
  5. **After E lands (pre-registered):**
     - E passes: the life course starves the learning signal; Cam rules on its design.
     - E fails AND premium >= 1.5x: **EVOLUTION v2**, one arm (EXPLORE, oracle input, 50M steps, cap $0.6): start
       from D's best; mutate side_enc + GRU + side head; fitness = lifetime food over censored lives; >= 32 lives per
       member, pop 32, elite 8; same readouts and pick rule.
     - E fails AND premium < 1.5x: no run; Cam rules on the world.

- **RESULT (Nov 13 ~09:06): ARM E (hungry-adult oracle check): FAIL at 12.5M; STOPPED at update 1,520 of 1,526 for
  its cost cap, so the 25M readout was not reached.**
  - 12.5M readout (`throng-w2jobs`, comm-toy `1256389`):
    - hungry life test 0 of 68 pass (CI 0-5.3%);
    - food true vs deranged 0.531 vs 0.529 (**1.005x**);
    - forage 96.7% (CARRY_ON);
    - token influence 1.5e-4; KL to the navigator 0.002 heard / 0.002 silent.
  - Even when every life starts in the life test's own state (hungry, no parent, no top-up), PPO + KL 0.3 shows no
    use of the oracle. Juvenile mechanics are not the whole story.
  - **CAP BREACH (my error):** E's cap was $0.20 (stop at $0.25). I set the app watch to the combined E + D' cap
    ($0.50) and did not lower it when D' was dropped.
    - Billed: ~$0.42 for E's ~1 hour (08:00-09:00 EST $0.415, at ~$0.4/h with the 8 GB long function). I stopped it
      by hand at 09:06 when I saw it.
    - Its checkpoints (update 1,500 and the 12.5M milestone) are in `~/throng-backup/klsE/`, so the last 26 updates
      plus the 25M readout can be resumed for ~$0.07 if Cam wants them.
  - Metered $34.02.
  - Files: `docs/data/klsE/`.

- **RESULT (Nov 13 ~09:40): THE LISTENING PREMIUM OVER A COMPETENT FORAGER** (Cam's item 4; laptop, comm-toy
  `4e6b4bd` + TIB fix `--premium-check`; no training).
  - The same 32 fresh worlds and keys for each policy (128 starting lives plus respawns, 12,800 steps), plus the
    hungry memory-kept life test (32 readout worlds).
  - Policies: the navigator, D's best evolved head (top elite of generation 24), and the scripted true-code follower.

  | | navigator | D-best | follower | **follower / D-best** |
  |---|---|---|---|---|
  | adult food per step | 0.0100 | 0.0139 | 0.0302 | **2.18x** |
  | survival past 1,300 (KM) | 0.24 | **0.82** | 0.54 | 0.66x |
  | survival past 2,048 (KM) | 0.18 | **0.74** | 0.40 | 0.54x |
  | KM median lifespan | 878 | 3,000 (A_max) | 1,503 | - |
  | hungry life-test food (true) | 0.44 | 2.23 | 22.2 | 9.9x |
  | hungry life-test pass | 0/94 | 2/63 (3.2%) | **62/62 (100%)** | - |

  - **Food premium 2.18x >= 1.5x: the world still pays for listening over good foraging** (Cam's reading).
  - D-best is a LONGEVITY forager: it eats less per step than the follower but outlives it (most reach A_max). The
    follower moves more and starves more often.
  - **Path check on the pre-registered v2 fitness (mine; the same trap as D's):** lifetime food over capped (2,048)
    lives, 128 fresh lives: follower 22.66 vs D-best 15.68 (**1.45x**), navigator 1.40.
    - So the v2 fitness does reward following over D-best's strategy, with ~45% headroom at the endpoint. Whether
      partial following pays along the way is untested.
- **BRANCH STATUS (pre-registered by Cam):** "E fails AND premium >= 1.5x -> EVOLUTION v2".
  - The premium holds.
  - E failed at 12.5M (1.005x) but was stopped before its 25M readout (my cap breach).
  - **Not launching v2 until Cam confirms** that E's 12.5M result counts as a fail (or orders E's ~$0.07 resume).
    Spend $34.02 vs his worst case ~$34.3; v2 is $0.6.
  - v2 machinery is ready and smoke-tested (comm-toy `4e6b4bd`+).
  - Files: `docs/data/premium/`.

- **Cam, Nov 13 ~10:40 (rulings).**
  1. **ARM E counted as FAILED** (option a). Across A-C the 12.5M -> 25M change was <= +0.03, so 25M cannot plausibly
     reach 1.5x. Not resumed on Modal; the 25M-equivalent readout from the u1500 checkpoint runs on the laptop for the
     record (does not block v2).
     - **Finding:** PPO + KL 0.3 does not use a perfect signal even when every life starts hungry, adult and
       parentless. The juvenile phase is not the explanation; PPO in this harness is.
  2. **Cap breach recorded** (E ~$0.42 vs $0.20, +110%). **STANDING RULE: one watch per Modal item, at that item's own
     cap +25%, set before spawn. Shared watches are never allowed.**
  3. Premium accepted (2.18x). **Stage-2 design note** (recorded in `STAGE2_STAGE3_DESIGN.md`): reproduction must be
     paid from gathered energy, so food intake, not just time alive, drives fitness.
  4. **EVOLUTION v2: LAUNCH as built.** EXPLORE, 50M, its own watch, cap $0.6 (stop $0.75).
     - Readouts: fitness per generation (best, elite mean, population mean); life test, food ratio and forage at 25M
       and 50M; TI on the fixed batch.
     - **Decision at 50M:**
       - PASS (food true/deranged >= 1.5x, forage >= 70% and not falling): oracle CONFIRM to 1e8 with the same setup,
         cap $0.8, same restated pass rule;
       - CLIMBING (ratio 1.1-1.5x and rising 25M -> 50M): report; Cam rules on extending;
       - FAIL (< 1.1x, or flat): no more learner runs on this account; Cam writes the stage-1 rethink for M (unfrozen
         trunk / end-to-end, a distance curriculum so partial following pays, the fitness design). Next learner work
         waits for new credits.

- **LAUNCHED (Nov 13 10:42): EVOLUTION v2 `evo2`** (`throng-w2jobs`, call fc-01M7AS5VB25MN0D0M4FM5XVAJ5, comm-toy
  `d262f70`; its OWN watch, cap $0.6, stop $0.75, started before the spawn).
  - Start: D-best (`klsD_evolve.ckpt` top elite).
  - Evolved: side_enc + GRU (sigma 0.02) + side head (sigma 0.3).
  - Fitness: lifetime food over 2,048-capped lives; 8 worlds = 32 lives per member; pop 32, elite 8; 50M agent-steps
    (~2.16M per generation, ~23 generations).
  - Readouts at 25M and 50M: hungry memory-kept life test (food ratio, pass), forage vs the navigator, TI + KL on the
    fixed batch. The fitness per generation is logged.
  - Generation 0: best 38.2, elite mean 21.3, population mean 11.8, navigator 3.95 (lifetime food).
  - Decision at 50M as Cam registered (PASS / CLIMBING / FAIL).
  - Prediction: PASS p 0.15, CLIMBING p 0.25, FAIL p 0.6.

- **Cam, Nov 13 ~10:50: winner's-curse check on v2. RESULT: no carry-over; v2 continues.**
  - In `learnability.py` at `d262f70`, the selection loop:
    - line 760: `score(pop + [nav_head], 300_000 + 100 * gen)` re-scores the WHOLE population (carried elites and new
      mutants alike) on fresh worlds every generation;
    - lines 762-763: ranking uses only that generation's scores;
    - line 773: the next population is the elites' parameters plus mutants, with no fitness carried.
    - A once-lucky member must be lucky again on new worlds to stay elite.
  - The gen-0 best (38.2 vs the follower's 22.7 on this fitness) is the expected max of 32 noisy draws, not a stored
    score.
  - The log records best, elite mean and population mean per generation. v2 is judged at 25M / 50M on the life-test
    food ratio and forage, as registered, not on best fitness.
  - The readout head at each milestone is that generation's top-scoring member (also a winner's-curse pick). Its
    readout is an independent evaluation.

- **Cam, Nov 13 ~11:00 (standing orders until tomorrow; M near a usage limit).**
  1. Elite re-scoring confirmed; no change.
  2. v2 at 25M: log only, no decision.
  3. **v2 at 50M: Will applies the registered rule:**
     - PASS: launch the 1e8 oracle CONFIRM (same setup, own watch, cap $0.8, stop $1.0); at 1e8 apply the restated
       pass rule (hungry memory-kept pass >= 50%, Wilson LB > 10%), then stop.
     - CLIMBING (1.1-1.5x and rising 25M -> 50M): extend v2 ONCE to 100M (own watch, +$0.6). At 100M: >= 1.5x with
       forage >= 70% and not falling -> CONFIRM as above; otherwise stop.
     - FAIL: stop. No more learner runs on this account.
     - **HARD CEILING: total metered $37.0.** If a step would cross it, don't start it; stop and wait.
  4. Draft `docs/STAGE1_RETHINK.md` (max 2 pages): what we know; three routes ((a) end-to-end / unfrozen trunk,
     (b) distance curriculum, (c) evolution with energy-paid reproduction), each with cost, lever check and
     falsifier; a recommendation and odds.
  5. Keep the guard alive; update the handoff at each decision point; nothing unattended without its own watch.
- **REGISTERED before the 25M/50M data (Will's operationalisation of Cam's 50M rule):**
  `docs/data/evo2/decide_50m.py`.
  - Ratio = hungry memory-kept food true / deranged at that milestone. Forage = the milestone's adult-food ratio vs
    the navigator.
  - PASS: ratio(50M) >= 1.5 AND forage(50M) >= 0.70 AND ratio(50M) >= ratio(25M) ("not falling" is read on the
    ratio).
  - CLIMBING: 1.1 <= ratio(50M) < 1.5 AND ratio(50M) > ratio(25M).
  - FAIL: anything else, including ratio(50M) < 1.1 or not rising.
  - The 100M check applies the same PASS clause with 50M as the comparison point.

- **LOG (Nov 13 ~11:12): v2 at 25M (generation 11; no decision, per Cam).**
  - Hungry life test: 2/45 pass (4.4%, CI 1.2-14.8%); food true 5.11 vs deranged 4.96 = **1.03x**.
  - Forage: adult food **3.05x** the navigator; KM lifespan 1.73x.
  - TI 0.146; KL to the navigator 5.8 heard / 5.0 silent.
  - Elite mean lifetime food ~31-35 since generation 5 (population mean 16-19).
  - Reading: v2 is an even stronger forager than D (life-test food 5.1 vs D-best 2.2; follower 22.2), still not
    using the code.
  - Two defects found while preparing the 50M branch; both fixed in comm-toy `b44629d` (the running v2 cannot be
    patched):
    - (1) any `--evolve` run that resumes from its own checkpoint crashed (the generic loader read `Ck["rp"]`). So a
      Modal preemption of v2 would have killed it, not resumed it;
    - (2) resumed evolution runs could not take new readout milestones (`--evolve-readout-override`).

- **RESULT (Nov 13 ~11:20): EVOLUTION v2 at 50M -> FAIL (registered rule, `decide_50m.py`). No more learner runs
  on this account.**
  - 50M readout (generation 23):
    - food true vs deranged 0.233 vs 0.218 = **1.069x** (25M: 1.031x): below 1.1;
    - pass 0/65 (CI 0-5.6%);
    - forage: adult food 2.54x the navigator; KM lifespan 2.95x;
    - TI 0.146; KL to the navigator 5.8 / 5.2.
  - Fitness: elite mean lifetime food ~30-32 from generation 4 on (population mean 15-19). It plateaued.
  - **Final evaluation, same 128 fresh lives (seed 999,000, 32 worlds), lifetime food over 2,048-capped lives:**
    - v2 best 35.7; D-best (start) 15.3; navigator 2.3;
    - the true-code follower scored 22.7 on the same evaluation (premium check).
  - **Finding: v2's code-free forager out-eats the perfect listener over a life (35.7 vs 22.7).**
    - On adult food per step the follower still leads, but only ~1.2x (3.0x vs 2.54x the navigator; the two runs'
      navigator baselines differ in world sets, so this is approximate).
    - So the listening premium shrinks sharply against the best evolved forager (2.18x vs D-best -> ~1.2x vs v2),
      and v2's own fitness no longer rewards listening.
    - This bears directly on Cam's world question: a competent forager barely needs the code in this world.
  - **Oddity:** the 50M readout head (that generation's top scorer, a winner's-curse pick) ate only 0.23 in the hungry
    life test, against 5.1 for the 25M head, while foraging 2.54x as an adult. Possibly a slow energy-saver that does
    badly from a hungry start. It does not change the verdict.
  - Spend: v2 ~$0.22 (watch estimate) of its $0.6 cap; metered $34.24. Nothing runs. The `evo2x` extension / confirm
    is NOT launched.
  - Prediction (PASS 0.15 / CLIMBING 0.25 / FAIL 0.6): FAIL.
  - Files: `docs/data/evo2/`.

- **Cam, Nov 13 (addendum 6, after the v2 50M report; relayed by the operator):** v2 FAIL accepted.
  - "Item 3(i)" is answered by the numbers already reported (v2-best out-eats the follower over a life, 35.7 vs 22.7;
    adult per-step premium only ~1.2x), so it is skipped; go straight to "the toy grid (3ii)".
  - The idle-watch kill was right.
  - The 50M readout head's 0.23 life-test food is noted as a likely unlucky pick; it does not change the verdict.
  - **Pending:** the message defining items 3(i) / 3(ii) (the toy grid's design) has not reached Will. It was
    requested from the operator before any work on the grid.

- **RESULT (Nov 13-14, for the record; Cam's item 1): arm E's 25M-equivalent readout** (laptop, from the u1500
  checkpoint = 24.6M agent-steps; `--premium-check` with E's life course; hungry memory-kept life test on 32 readout
  worlds; forage on 64 worlds).
  - Food true vs deranged 0.486 vs 0.473 = **1.028x** (12.5M: 1.005x).
  - Pass 0/35 (CI 0-9.9%).
  - Forage 101% of the navigator (CI 97-106%; under E's life course the "adult" band covers all ages); KM ratio 0.99.
  - Confirms the FAIL: E cannot plausibly reach 1.5x.
  - File: `docs/data/klsE/E_25M_equivalent_u1500.json`.

- **Ops (Nov 14 20:54):** the guard had died (heartbeat ~27 h stale; nothing ran in the gap; metered $34.21 ->
  $34.22). Restarted with CAP 41.0. Both apps are deployed and idle.

- **Cam, Nov 14 ~21:00 (full STAGE1_RETHINK review; replaces items 3(i)/3(ii)).**
  0. E's record readout accepted; FAIL confirmed.
  1. Diagnosis endorsed: partial following doesn't pay (the shared mechanism).
  2. **A second condition: the code must be NECESSARY.** Listening can emerge only where (i) the strongest code-free
     policy cannot come close to the follower AND (ii) partial following pays within credit / selection reach. Route
     (b) becomes "NEAR AND NECESSARY".
     - **STANDING RULE: premiums are always measured against the STRONGEST code-free policy (now v2-best), never the
       navigator.**
  3. **THE TOY GRID** (free, laptop only):
     - one agent; one beacon at its start naming the sector of one food item at distance d; harness reward and move
       cost; cap 4d;
     - grid: d in {3, 6, 12, 24} x food visible / hidden x GAE lambda {0.95, 0.99};
     - tiers T1 oracle -> T2 fixed code -> T3 random code per life, each run only where the previous passed;
     - learners L1 (harness, KL 0.3 and 0) and L2 (plain MLP / GRU from scratch);
     - 1M agent-steps per cell, one seed (3 on boundary cells);
     - readout: reach rate true vs shuffled (and silence as the necessity measure). Bar: true >= 80% AND >= 2x
       shuffled AND >= +30 points.
     - Readings:
       - L2 learns where L1 doesn't -> the architecture is the blocker;
       - neither learns at d = 3 in T1 -> audit PPO first;
       - both learn up to d* -> d* sets the world design.
  4. Results as a table in `STAGE1_RETHINK.md` and the handoff.
- **TOY GRID: build, controls and PPO AUDIT** (comm-toy `3cef923`, `w2/toy_grid.py`; laptop).
  - **Build.** A standalone JAX toy with the harness's observation format (7x7 food / agent windows, energy, age;
    hear = token + flag + beacon offset; previous action and reward; +oracle in T1). Harness reward x20 drive
    reduction, move cost 0.003, drain 0.0013, bite +0.1 energy; start energy 0.3. Food is placed on the sector ray at
    (round(d cos), round(d sin)). Episode ends at the eat, starvation or the 4d cap (all terminal).
  - **Deviations (disclosed):**
    - hearing is global (the beacon offset is scaled by 24), so T1 / T2 need no memory;
    - PPO is a re-implementation of the harness's loss and settings (not its code path);
    - "hidden" = food shown only when adjacent (Chebyshev <= 1).
  - **Positive control (scripted ray-walker): true-input reach 100%** at d = 3 and 24, visible and hidden.
    - Shuffled 0-3% wherever the food starts out of view (100% at d = 3 visible, where food is in view from the
      start).
    - The env and readout work.
  - **PPO AUDIT** (Cam's "neither learns at d = 3": it fired on the first cell), d = 3, visible, T1:

    | learner / setting | reach before -> after 1M steps |
    |---|---|
    | L2 MLP, harness move cost, harness PPO (2 full-batch epochs = 244 gradient steps) | 0.8% -> 0.0% (freezes) |
    | L2, harness move cost, 4 epochs x 8 minibatches | 0% (freezes faster) |
    | **L2, move cost 0**, harness PPO | 0.8% -> **97%** |
    | L2, move cost 0, 4 x 8 minibatches | -> **100%** within ~80k steps |
    | L1 harness learner, KL 0.3 | 1.4% -> 9% |
    | L1, KL 0 | 1.4% -> 70% (true = shuffled: the code is not needed at d = 3 visible) |

    - **The PPO implementation works:** the same code learns the task once moving is free.
    - **With the harness's move cost and a sparse payoff, from-scratch PPO learns to FREEZE** even at the easiest
      cell. Random reach is ~1.7% (~12 successes per 8k-step update), and the advantage is dominated by per-step
      energy cost, so stay / eat win. This is the stage-1 pathology in miniature.
    - The navigator itself reaches visible food 3 cells away only 1.4% of the time.
    - L1 can learn the visible task at KL 0 (its trunk helps), but KL 0.3 holds it near the navigator.
  - The full T1 grid then runs as specified (harness reward and PPO), one seed per cell.

- **Cam, Nov 14 (addenda 5-6 to the toy grid; relayed by the operator):**
  5. **L3 = evolution**: v2's selection machinery (pop 32, elite 8), fitness = reach-food rate over the cell's
     episodes; tiers T1 and T2 only; the same 1M-step budget per cell; reported beside L1 / L2. Cam will weigh
     evolution vs PPO as the stage-1 learner from this.
  6. **L2' = a small causal transformer memory** (blank init, 2-4 layers, sliding window over the life, ~the GRU's
     parameter count), tier T3 only, beside L2's GRU, same budget. If it beats the GRU on T3, it becomes the stage-1
     memory candidate.
  - **Will's implementation of L3** (comm-toy `toy_grid.py --learner L3`):
    - evolves L1's side_enc + GRU + side head on the frozen navigator trunk (as v2 did), sigma 0.3 head / 0.02 body;
    - each member scored on 64 episodes per generation with common random numbers;
    - fitness = reach rate; elite #1 evaluated with true / shuffled / silence.
    - More distant cells get fewer generations within 1M steps (longer episodes).
    - First cell (d = 3 visible, T1): 1.4% -> 62% true / 42% shuffled / 28% silence in 47 generations. Evolution
      climbs under the move cost that freezes PPO; below the bar.
  - **L2' is built only if some cell passes T2** (T3 is gated on T2; T1 has no passes so far for L1 / L2).

- **RESULT (Nov 14 ~21:45): THE TOY GRID, tier T1 (laptop, comm-toy `dd9299d`; full table in
  `docs/STAGE1_RETHINK.md` "Toy grid results"; files `docs/data/toy_grid/`).**
  - **No learner (L1 KL 0.3, L1 KL 0, L2, L3) passes T1 in ANY cell under the harness reward.**
    - L1 / L2: 0% reach everywhere except d = 3 visible (L1 KL 0: 70% true = shuffled, code not needed; KL 0.3: 9%).
    - L3 (evolution): d = 3 visible 62/42/28; d = 3 hidden 36/4/7; d >= 6 <= 18% with no oracle use.
    - T2 / T3 therefore do not run, and L2' is not built.
  - **The PPO audit clears the code:** at move cost 0, L2 learns d = 3 (hidden 90/10 on 3/3 seeds, visible 97/36) but
    nothing at d >= 6. L1 still fails every hidden cell.
  - Readings:
    - the harness move cost plus a payoff out of random reach makes PPO freeze;
    - the frozen-trunk architecture blocks even when movement is free;
    - lambda changes nothing;
    - evolution is the only learner that improves under the real cost, but weakly and only at d = 3.
  - Cam rules on the world change and the learner.

- **Cam, Nov 14 ~22:00 (rulings on toy-grid T1).**
  1. Readings accepted: PPO code cleared; the blocker is EXPLORATION under an action cost with a payoff outside random
     reach (PPO learns to freeze); the frozen trunk is a second blocker; lambda irrelevant; evolution is the only
     learner that improves under the real cost.
     - **KEY FINDING:** harness PPO takes only ~244 gradient steps per 1M samples (2 full-batch epochs). That
       handicapped every Modal run so far. Minibatched PPO becomes the default once round 2 validates it.
  2. **TOY ROUND 2** (laptop; T1, hidden food, oracle input):
     - learners: L2 (MLP from scratch), L1u (navigator-initialised, UNFROZEN, KL 0), L3 (evolution);
     - PPO for L2 / L1u: 8 minibatches x 4 epochs, entropy 0.01 (the harness's own value is also 0.01);
     - distance: (i) fixed d = 12; (ii) AUTO CURRICULUM: d starts at 1, +1 whenever true-input reach over the last 500
       episodes >= 80%, cap 24, d logged over steps;
     - move cost: harness vs 0; 3M agent-steps per run; seed 0, then 3 seeds on any passing recipe;
     - readout: max d reached; after training, d = 12 hidden reach true vs shuffled; learning curves;
     - **PASS:** under the HARNESS move cost, d = 12 hidden >= 80% true, >= 2x shuffled and +30 points, on 3/3 seeds.
  3. Reading:
     - a recipe passes -> T2 / T3 in the toy (GRU vs transformer), then the W2 stage-1 world is designed around it;
     - only move cost 0 passes -> the next lever is a curiosity / exploration bonus (M-approved hook), tested in the
       toy first;
     - nothing passes even with the curriculum at move cost 0 -> rethink the learner.
  4. Nothing on Modal.
  - **Will's operationalisation for L3's curriculum** (evolution has no rolling episodes): d advances when the 8
    elites' own episodes in that generation (8 x 64 = 512) reach >= 80%.

- **RESULT (Nov 14 ~22:15): TOY ROUND 2 scan, seed 0** (T1, hidden food, oracle input; 3M agent-steps; L2 / L1u
  minibatched PPO 8 x 4, entropy 0.01; L1u KL 0; files `docs/data/toy_grid/round2/`).

| learner | move cost | distance | seed | max d | d=12 true | d=12 shuffled | pass | train s |
|---|---|---|---|---|---|---|---|---|
| L1u | 0.003 | curriculum | 0 | 24 | 47 | 0 | - | 150.2 |
| L1u | 0.003 | fixed 12 | 0 | 12 | 0 | 0 | - | 150.5 |
| L1u | 0.0 | curriculum | 0 | 24 | 84 | 0 | PASS | 130.9 |
| L1u | 0.0 | fixed 12 | 0 | 12 | 100 | 0 | PASS | 135.5 |
| L2 | 0.003 | curriculum | 0 | 24 | 58 | 0 | - | 35.0 |
| L2 | 0.003 | fixed 12 | 0 | 12 | 0 | 0 | - | 37.2 |
| L2 | 0.0 | curriculum | 0 | 24 | 57 | 0 | - | 35.2 |
| L2 | 0.0 | fixed 12 | 0 | 12 | 0 | 0 | - | 35.4 |
| L3 | 0.003 | curriculum | 0 | 3 | 15 | 0 | - | 16.0 |
| L3 | 0.003 | fixed 12 | 0 | 12 | 12 | 11 | - | 7.8 |
| L3 | 0.0 | curriculum | 0 | 3 | 0 | 0 | - | 16.1 |
| L3 | 0.0 | fixed 12 | 0 | 12 | 13 | 12 | - | 8.2 |

  - **The auto curriculum is the breakthrough under the HARNESS move cost:** L2 and L1u climb from d = 1 to the cap
    d = 24, following the true input (shuffled 0%). Fixed d = 12 learns nothing under the harness cost (0%).
  - **But no recipe passes the registered bar under the harness cost:** the d = 12 test gives 58% (L2) and 47% (L1u).
    - Why (curves): L2 reached d = 24 by 0.49M steps, then trained ONLY at d = 24 for 2.5M steps at ~100% reach.
      Tested at d = 12 it gets 58-63%.
    - The policy most likely learned the d = 24 route (e.g. a staircase ending next to the far cell) rather than
      "follow the ray", so its path misses nearer hidden food. L1u's own d = 24 reach fell to ~0.4 after arriving
      there.
  - At move cost 0: L1u PASSES at fixed 12 (100/0) and with the curriculum (84/0). L2 at move cost 0 fails fixed
    (exploration) and gives 57/0 with the curriculum.
  - L3 (evolution) is far behind: its curriculum stalls at d = 3, and fixed 12 gives 12-13% with true ~ shuffled.
  - **Running:** (A) registered seeds 1-2 on the move-cost-0 passes; (B) EXPLORATORY (mine): a mixed curriculum (each
    episode's d ~ uniform{1..current d}) for L2 / L1u under the harness cost, to test the over-specialisation
    explanation.

- **RESULT (Nov 14 ~22:30): TOY ROUND 2: A RECIPE PASSES under the HARNESS move cost, but it is MY VARIANT (the
  mixed curriculum).**
  - **Registered seeds on the move-cost-0 passes:** L1u fixed d = 12 gives 100 / 56 / 87 (2/3 seeds); L1u curriculum
    84 / 65 / 69 (1/3). Neither is robust.
  - **EXPLORATORY: mixed curriculum** (`--curriculum-mix`: each episode's d ~ uniform{1..current d}; the same +1 rule
    at >= 80% over 500 episodes; cap 24), harness move cost 0.003, hidden, T1, 3M steps, minibatched PPO 8 x 4:

| learner | move cost | distance | seed | max d | d=12 true | d=12 shuffled | pass | train s |
|---|---|---|---|---|---|---|---|---|
| L1u | 0.003 | curriculum | 0 | 24 | 100 | 0 | PASS | 170.3 |
| L1u | 0.003 | curriculum | 1 | 24 | 94 | 1 | PASS | 163.6 |
| L1u | 0.003 | curriculum | 2 | 24 | 92 | 0 | PASS | 163.3 |
| L2 | 0.003 | curriculum | 0 | 24 | 100 | 0 | PASS | 39.1 |
| L2 | 0.003 | curriculum | 1 | 24 | 100 | 0 | PASS | 36.9 |
| L2 | 0.003 | curriculum | 2 | 24 | 100 | 0 | PASS | 35.6 |

  - **3/3 seeds for both L2 (100 / 100 / 100 true, 0 shuffled) and L1u (100 / 94 / 92).** Both reach d = 24 by ~0.5M
    steps; L2 trains in ~37 s.
  - This meets Cam's registered PASS (harness cost, d = 12 hidden, >= 80%, >= 2x and +30 points, 3/3), but the
    curriculum variant is not the registered one. Cam to rule.
  - Mechanism: the registered curriculum trains only at the current d. Once at d = 24 the policy over-specialises to
    that route and misses nearer hidden food (d = 12 test 47-58%). Mixing distances keeps it a ray-follower.
  - **Per Cam's pre-registered reading ("a recipe passes -> T2 / T3 in the toy"), proceeding with free laptop runs:**
    - T2 (fixed code) with this recipe for L2 and L1u;
    - then T3 (random code per life; GRU vs the small transformer, addendum 6).
    - All flagged as resting on the variant recipe.
  - Files: `docs/data/toy_grid/round2/`.

- **RESULT (Nov 14 ~22:50): TOY T2 (fixed code) with the mixed-curriculum recipe: PASSES 6/6** (harness move cost,
  hidden, minibatched PPO 8 x 4, 3M steps; test at d = 12 with the true vs a shuffled token).

| learner | move cost | distance | seed | max d | d=12 true | d=12 shuffled | pass | train s |
|---|---|---|---|---|---|---|---|---|
| L1u | 0.003 | curriculum | 0 | 24 | 84 | 1 | PASS | 122.5 |
| L1u | 0.003 | curriculum | 1 | 24 | 92 | 1 | PASS | 176.8 |
| L1u | 0.003 | curriculum | 2 | 24 | 93 | 1 | PASS | 142.2 |
| L2 | 0.003 | curriculum | 0 | 24 | 100 | 0 | PASS | 27.1 |
| L2 | 0.003 | curriculum | 1 | 24 | 100 | 0 | PASS | 27.4 |
| L2 | 0.003 | curriculum | 2 | 24 | 100 | 0 | PASS | 27.3 |

  - With the recipe, slow weights learn token -> direction under the real move cost (L2 3/3, L1u 3/3).
- **RUNNING: TOY T3 (random code per life)** with the same recipe; learners L2 (GRU), L2t (Cam's addendum-6
  transformer) and L1u (its own GRU); seed 0 first.
  - **Will's design choices (disclosed):**
    - 64 episodes per life (8 would leave almost no repeats of a token to learn from). Even if every first exposure
      to a token fails, the ceiling is ~88%.
    - Evaluation over 9,000 episodes, so every environment passes mid-life; **reach in the second half of each life
      (episodes 32+) is the in-context signal**.
    - L2t: 2 layers, width 40, 4 heads, a 128-step sliding window with a KV cache, ~35k parameters (GRU 33k). The
      window covers only a few episodes, while a token recurs ~every 16, so it may be unable to recall far enough
      back: a structural limit to weigh in its result.
    - Runs are checkpointed in < 10-minute chunks (chunked == straight run, exactly).

- **Cam, Nov 14 ~22:45 (round 2 rulings).**
  1. **MIXED CURRICULUM ACCEPTED as the recipe and REGISTERED for all later work:** each episode's d drawn from 1 to
     the current frontier; the frontier rises at >= 80% over the last 500 episodes; cap 24.
     - An explore-lane variant found after the registered curriculum failed; mechanistically motivated
       (over-specialisation on d = 24) and 3/3 on both learners.
     - **LESSON: a curriculum must keep sampling the whole range up to its frontier.**
     - Recorded FAILS: the registered auto-curriculum (58 / 47% at d = 12); the move-cost-0 recipes (2/3 and 1/3
       seeds); evolution L3 (stalled at d = 3).
  2. T2 PASS 6/6. The T3 design choices are accepted.
  3. **T3 interpretation, before any bar is applied:**
     - (a) IDEAL IN-CONTEXT LEARNER (scripted, same lives): for an unlearned token, search like the best code-free
       policy until the food is found; record token -> sector; walk straight on every later hearing. Its
       second-half reach is the ceiling.
     - (b) controls: a within-life SHUFFLED code (no consistent mapping inside a life); memory WIPED at each episode
       start.
     - (c) **BAR for a memory:** second-half reach >= 90% of the ideal learner's AND >= shuffled + 30 points AND
       >= 2x shuffled, on 3/3 seeds. Report the first-half -> second-half rise (the in-context signature).
     - (d) A transformer FAIL is not a verdict (128-step window vs recurrence every ~16 episodes). If the GRU also
       fails, try an EPISODE-LEVEL memory (attention over one learned summary per past episode, 64 slots) before
       concluding.
  4. After T3 passes: no Modal. Draft a one-page W2 port spec (the unfrozen learner, minibatched PPO, a
     near-to-far curriculum mapped onto development, food hidden until close, a random code per life, the oracle arm
     first, cost). It runs on new credits.
  - **Ops:** the first T3 launch was stopped by Will at its start (no results) to add the controls and final-weight
    saving, then relaunched.

- **RESULT (Nov 14 ~23:20): T3 interpretation tools (Cam's 3a-3c), before any memory is scored** (laptop, toy, d = 12
  hidden, 64 episodes per life, evaluation over 9,000 episodes so every environment passes mid-life).
  - **(a) Ideal in-context learner (scripted):**
    - a known token -> walks to its sector point;
    - an unknown token -> searches the sector points at the episode's distance, resuming where that token's last
      search stopped and skipping sectors already mapped (the code is a permutation);
    - it is TOLD d (never the direction), a generous ceiling.
    - **First half of life 85%, SECOND HALF 100%** (overall 87.5%).
    - **Correction (on the record):** the first version restarted every search at sector 0 and reached only ~4 sector
      points within the cap, so tokens in sectors 4-7 were never learned (second half 44%). That was a design error of
      mine, caught by tracing one environment; it was replaced before any memory was scored.
  - **(b) Controls on the ideal:** within-life shuffled code 34% -> 37%; memory wiped per episode 38% -> 41%. The
    instrument separates memory use from search.
  - **(c) The bar for a memory** therefore = second-half reach >= 90% (0.9 x the ideal's 100%) AND >= within-life
    shuffled + 30 points AND >= 2x it, on 3/3 seeds, with the first -> second-half rise reported. Reachable.
  - Running: T3 seed 0 for L2 (GRU), L1u and L2t (transformer). Mixed curriculum, harness cost, 3M steps; training
    saves weights, then modes 0 / 3 / 4 are evaluated in separate processes.

- **RESULT (Nov 15 ~00:40): TOY T3 (random code per life): FAIL for every memory** (comm-toy `54c72b0`; table in
  `docs/STAGE1_RETHINK.md`; files `docs/data/toy_grid/T3/`).
| memory (T3, seed 0, mixed curriculum, harness cost, 3M steps) | max d | at its d: true 1st->2nd half / within-life shuffled / wiped | d = 12: true / shuffled / wiped (2nd half) |
|---|---|---|---|
| ideal learner (scripted ceiling) | - | d 3: 83->100 / 34->35 / 38->41; d 2: 95->100 / 76->78 | 100 / 37 / 41 |
| L2 GRU | 4 | d 4: 37->37 / 37->38 / 37->38 | 0 / 0 / 0 |
| L1u (unfrozen navigator, its GRU) | 3 | d 3: 31->31 / 31->31 / 37->40 | 0 / 0 / 0 |
| L2t transformer (128-step window) | 5 | d 4: 0 / 0 / 0 | 0 / 0 / 0 |
| L2 GRU, life-level credit + 256-step BPTT (diagnostic, B 64) | 3 | d 3: 32->33 / 32->32 / 31->32 | 4 / 3 / 6 |
| L2e episode-level memory (64 slots) | 4 | d 2: 85->88 / 85->87 / 86->88; d 3: 60->64 / 60->63 / 60->64 | 0 / 0 / 0 |
  - No memory shows the in-context signature (first = second half = controls). The curricula stall at d = 3-5.
  - Where the code is unnecessary (d <= 2) code-free search succeeds 85-88%. Where it is necessary (d >= 3) no learner
    bootstraps find-then-recall; the ideal shows it is worth ~+60 points.
  - **Extra runs, labelled as mine:**
    - life-level credit (RL^2-style: GAE terminal only at life end) with 256-step BPTT on the GRU: changes nothing.
      It was underpowered at B 256 (46 updates), so it was re-run at B 64 (183 updates); still nothing;
    - Cam's 3(d) episode-level memory, built as 64 slots of RAW episode records (token, end displacement, ate) with a
      learned key/value read. A summary learned from within-episode states would need backprop hundreds of steps
      back. It fails too.
  - Per Cam's 3(d) the episode-level memory was the step before concluding. **All T3 memories fail.** Cam to rule.
  - The W2 port spec (Cam's item 4) is NOT drafted: it was conditional on a T3 pass.

- **Cam, Nov 15 ~00:55 (T3 rulings).**
  1. T3 FAIL accepted for all memories; nobody bootstraps find-then-recall from sparse RL reward in 3M steps. Credit
     setup and memory reach ruled out.
  2. Lever (i) needs no new approval: it is M's approved drive "hindsight: where my next meal was" (slow weights, no
     in-life gradient).
  3. **T3 ROUND 2** (laptop; L2e and the L2 GRU; mixed curriculum; harness cost; 3M; seed 0, then 3 seeds on a pass):
     - every arm gets a HINDSIGHT NEXT-MEAL HEAD (8-way sector of the next meal, target filled at episode end), whose
       softmax feeds the policy;
     - arm A: the head only;
     - arm B: the head + a DEMONSTRATOR on the FIRST hearing of each token in a life (a visible scripted parent walks
       from the agent to the food);
     - LEVER CHECK: the head's accuracy on the 2nd+ hearing vs the 1st (1st ~ chance);
     - BAR: the same T3 bar at d = 12 hidden.
  4. Reading:
     - A passes: the hindsight drive is the key piece;
     - only B passes: demonstration is needed;
     - the head shows the signature but the policy does not act: wiring or more steps;
     - no signature in either arm: one 10M-step scale-up for the better arm, then rethink.
     - On any pass: the one-page W2 port spec.
  - **Will's implementation (disclosed):**
    - head loss weight **0.5** (the harness's aux weight);
    - the head reads the memory's output (GRU state / L2e read + features);
    - the target is the sector of the meal that ENDS the episode; steps of episodes without a meal are masked;
    - labels only for episodes whose end falls in the same 32-step training chunk (earlier-chunk steps of a
      straddling episode lose their label);
    - demonstrator: starts beside the agent and steps greedily toward the food (stops on it), visible in the agent
      window within 3 cells; it appears when the episode's token has not been heard yet in this life;
    - lever check = the head's argmax at each episode's FIRST step vs the true sector, split by 1st vs 2nd+ hearing.

- **RESULT + CORRECTION (Nov 15 ~01:15): T3 round 2, first pass, is WITHDRAWN as uninformative (my instrument
  flaw).**
  - First-pass table (head trained at every step; seed 0):

| run | max d | eval d | true 1st->2nd | shuffled 2nd | wiped 2nd | head acc 1st / 2nd+ hearing | bar |
|---|---|---|---|---|---|---|---|
| L2_A_s0 | 3 | 3 | 38->42 | 41 | 42 | 12 / 13 |  |
| L2_A_s0 | 3 | 12 | 0->0 | 0 | 0 | 13 / 13 | - |
| L2_B_s0 | 4 | 4 | 52->39 | 39 | 40 | 12 / 13 |  |
| L2_B_s0 | 4 | 12 | 21->1 | 1 | 1 | 11 / 13 | - |
| L2e_A_s0 | 3 | 3 | 39->38 | 38 | 39 | 10 / 15 |  |
| L2e_A_s0 | 3 | 12 | 0->0 | 0 | 0 | 12 / 14 | - |
| L2e_B_s0 | 4 | 4 | 43->28 | 28 | 28 | 13 / 12 |  |
| L2e_B_s0 | 4 | 12 | 11->0 | 0 | 0 | 15 / 13 | - |

    No arm passes; the head is at chance (only L2e A: 10% -> 15%, z ~ 4). Arm B's first-half gain is following the
    demonstrator; its second half falls to the shuffled level.
  - **Positive control (mine):** the scripted true-sector walker acts (every episode finds food); only the L2e head
    is trained, supervised.
    - With the head trained at EVERY step: training-batch accuracy 93%, but at each episode's first step (t = 0)
      chance (14%); later-hearing accuracy at evaluation 14%.
    - **Cause:** mid-episode, the agent's own displacement (the beacon offset input) gives the sector away, so the
      loss is minimised from self-motion without reading memory. Only at t = 0, before moving, does predicting the
      meal's sector require memory.
    - **Fix (`--hind-at-start`): train the head only at each episode's first step.** Positive control then PASSES:
      later hearings **100%**, first hearings 5%, within-life shuffled 13%. The architecture can learn token ->
      sector from memory.
  - So the first-pass arm results were sunk by my per-step target, not by the learners. Also withdrawn: the 10M
    scale-up I had started for "L2e arm A" (same flawed head; stopped before results).
  - **Re-running arms A and B with the start-only head** (seed 0; L2e and the GRU).

- **RESULT (Nov 15 ~01:15): T3 round 2, corrected (head trained at episode start), seed 0:**

| run | max d | eval d | true 1st->2nd | shuffled 2nd | wiped 2nd | head acc 1st / 2nd+ hearing | bar |
|---|---|---|---|---|---|---|---|
| L2_A_s0 | 4 | 4 | 37->38 | 39 | 36 | 12 / 12 |  |
| L2_A_s0 | 4 | 12 | 0->0 | 0 | 0 | 12 / 12 | - |
| L2_B_s0 | 4 | 4 | 34->13 | 14 | 15 | 13 / 11 |  |
| L2_B_s0 | 4 | 12 | 20->1 | 1 | 1 | 13 / 13 | - |
| L2e_A_s0 | 5 | 5 | 3->5 | 2 | 0 | 12 / 12 |  |
| L2e_A_s0 | 5 | 12 | 2->5 | 2 | 0 | 12 / 13 | - |
| L2e_B_s0 | 7 | 7 | 16->18 | 8 | 3 | 5 / 19 |  |
| L2e_B_s0 | 7 | 12 | 17->25 | 8 | 2 | 7 / 31 | - |

  - **L2e arm B (head + first-hearing demonstrator) shows the IN-CONTEXT SIGNATURE, in both the head and the policy:**
    - head accuracy 7% on the 1st hearing -> **31%** on the 2nd+ (chance 12.5%);
    - d = 12 reach 17% -> 25% from the first to the second half of life, vs within-life shuffled 8% and wiped 2%;
    - its curriculum got furthest of any memory (d = 7).
  - No arm passes the bar (2nd half >= 90%).
  - L2e arm A and both GRU arms show no signature (head 12-13% on both hearings).
  - Reading against Cam's branches: only L2e WITH the demonstrator gets find-then-recall going, partially.
    - This is closest to "the head shows the signature, the policy only partly acts: wiring or more steps", and
      points toward the demonstrator being needed.
    - **Running (mine, flagged): a 10M-step scale-up of L2e arm B** (laptop, chunked): free, and it tests the
      "more steps" reading.

- **RESULT (Nov 15 ~01:30): 10M scale-up of L2e arm B (head at episode start + first-hearing demonstrator), seed 0:
  NEAR-PASS, still climbing.**

| run | max d | eval d | true 1st->2nd | shuffled 2nd | wiped 2nd | head acc 1st / 2nd+ hearing | bar |
|---|---|---|---|---|---|---|---|
| L2e_B_s0 | 19 | 12 | 70->85 | 12 | 1 | 15 / 82 | - |
| L2e_B_s0 | 19 | 19 | 43->57 | 8 | 1 | 7 / 51 |  |

  - At d = 12: second half **85%** vs within-life shuffled 12% and wiped 1%; head 15% (1st hearing) -> **82%** (2nd+).
  - Bar: >= shuffled + 30 PASS; >= 2x PASS; >= 90% of the ideal (90%) FAIL by 5 points.
  - The curriculum was still rising at the end (d 4 -> 7 -> 10 -> 15 -> 19 over 10M).
  - **In-context learning of a per-life code is obtained in the toy for the first time,** with the approved hindsight
    drive plus a first-hearing demonstrator, under the harness move cost.
  - **Running (mine, flagged; laptop, free):** seed 0 resumed to 20M; seed 1 at 20M (two heavy jobs; seed 2 after).
    Cam's 3-seed rule applies to the bar at the final step count.

- **RESULT (Nov 15 ~01:50): L2e arm B at 20M (seed 0, resumed from 10M): PASSES the T3 bar.**
  - At d = 12: 1st half 97% -> **2nd half 100%**; within-life shuffled 3%; wiped 1%; head 16% (1st hearing) -> **98%**
    (2nd+).
  - At d = 24 (the curriculum cap, reached): 81% -> 92% (shuffled 3%); head 13% -> 86%.
  - Bar (2nd half >= 90%, >= shuffled + 30, >= 2x): PASS on seed 0. Seeds 1-2 at 20M are running (3/3 required).
  - The W2 port spec is DRAFTED (`docs/W2_PORT_SPEC.md`), pending the seeds.
  - A notable match: the toy's winning memory record (token heard, displacement from the hearing place to the next
    meal) is the counting observer's evidence B. The port reuses evidence already measured in W2.
  - Files: `docs/data/toy_grid/T3_round2/scale20M/`.

- **Cam, Nov 15 ~02:05 (T3 round 2 rulings).**
  1. **CONFIRMATION REGISTERED:** the T3 pass is decided at 20M steps on seeds 0, 1, 2 with the same bar at d = 12
     hidden. No further step extensions; a failed seed is reported, not rerun. (The 10M / 20M scale-ups were Will's
     call after seeing data; fixing the count now with 3/3 covers that.)
  2. **ABLATIONS** (laptop, after seeds 1-2; seed 0, 20M, same bar): (a) L2e, head, NO demonstrator; (b) GRU, head +
     demonstrator; (c) L2e + demonstrator, head OFF.
  3. L2e's write is FIXED (raw record); only the read is learned. Put to M.
  4. **W2 port spec text after seeds 1-2.** Must include: the W2 "episode" (a record opens at each hearing and closes
     at the next meal or after T_max); the hindsight head trained ONLY at the hearing moment; a NECESSITY CHECK in the
     new W2 variant before any learner run (scripted follower vs the strongest code-free policy, premium >= 1.5x
     food); the oracle arm first; item caps and total cost.
  5. Budget: the port may fit the ~$6.8 left under the $41 guard; Cam decides after the seeds, the necessity check
     and M. Nothing on Modal until then.
  7. **M APPROVED (Nov 15):** the inborn episodic memory (each sound heard + where the agent ended up / next ate) is
     used now; a learned / evolved write replaces it later.
- **Ops (Nov 15 ~01:55):** at the operator's request (CPU / RAM load) seed 2 was paused (checkpointed) and queued
  behind seed 1. Laptop jobs now run one at a time.

- **RESULT (Nov 15 02:22): T3 CONFIRMATION (registered: 20M, seeds 0 / 1 / 2, the bar at d = 12 hidden): 2/3 ->
  NOT CONFIRMED.**

| run | max d | eval d | true 1st->2nd | shuffled 2nd | wiped 2nd | head acc 1st / 2nd+ hearing | bar |
|---|---|---|---|---|---|---|---|
| L2e_B_s0 | 24 | 12 | 97->100 | 3 | 1 | 16 / 98 | PASS |
| L2e_B_s0 | 24 | 24 | 81->92 | 3 | 1 | 13 / 86 |  |
| L2e_B_s1 | 24 | 12 | 92->100 | 4 | 3 | 15 / 94 | PASS |
| L2e_B_s1 | 24 | 24 | 69->89 | 2 | 2 | 13 / 78 |  |
| L2e_B_s2 | 5 | 5 | 31->14 | 7 | 27 | 17 / 31 |  |
| L2e_B_s2 | 5 | 12 | 5->2 | 1 | 1 | 15 / 13 | - |

  - Seeds 0 and 1 PASS (2nd half 100%; shuffled 3-4%; head 1st -> 2nd+ hearing 16 -> 98, 15 -> 94; the curriculum
    reaches d = 24).
  - **Seed 2 FAILS:** its curriculum stalled at d = 5. At d = 12: 5% -> 2%.
    - At d = 5 the head shows a weak signature (17% -> 31%), but the policy does not use it: second half 14%, below
      the wiped-memory control's 27%.
  - Per the registered rule: reported, not rerun.
  - Reading: the recipe CAN learn a per-life code, but is not robust. It either takes off (reaching the cap) or
    stalls early.
  - (Seed 2 was paused / resumed from its checkpoint at the operator's request for CPU load. Resume is exact
    (tested), so this is not a confound.)
  - The ablations (a)-(c) are running one at a time.

- **Cam, Nov 15 ~02:35 (T3 confirmation + next steps).**
  1. **RECORD: T3 NOT CONFIRMED** (2/3 at 20M). Status: "a per-life code is learnable in the toy, but the recipe is
     not reliable (2/3 seeds take off)." No claim beyond that.
  2. **Ablations, in the order (a) -> (c) -> robustness screen -> (b).** Reading rule: an ablation FAIL = keep the
     component; an ablation PASS = not needed on this seed (confirmed on a 2nd seed only if we would drop it).
  3. **STALL DIAGNOSIS** for seeds 0 / 1 / 2, at the moment the frontier first reaches 5 and at 2M / 5M / 10M:
     frontier, head accuracy on 2nd+ hearings, first-hearing meal rate, policy entropy, reach at d = 5 true vs wiped.
     Is a stall visible by 5M? Why did seed 2's head stay weak (its true 14% < wiped 27% at d = 5: the memory read
     misleads)?
  4. **ROBUSTNESS SCREEN:** ONE mitigation from the diagnosis, registered with its reason BEFORE launch:
     - low first-hearing meal rate -> the copying trait as an imitation loss toward the parent's action, or the
       demonstrator on the first 3 hearings;
     - entropy collapse -> an entropy floor;
     - follows fine but the head stays weak -> head weight 1.0;
     - otherwise Will's pick with a reason.
     - Design: full recipe + the mitigation, fresh seeds 3-7, 20M each, no early stops, the same T3 bar.
     - Reading: 5/5 -> joins the port recipe; 4/5 -> report (second mitigation or a 3/4 W2 bar); <= 3/5 -> no fix;
       the port learner stays on hold. No causal claim (no matched baseline).
  5. **W2 port spec approved in principle.**
     - NECESSITY CHECK (free): build the W2 variant and run it. Pass = scripted follower food >= 1.5x the best of
       v2-best and the navigator.
     - **ORACLE ARM APPROVED once the necessity check passes.** Register its bar before launch: oracle-input food
       >= 1.3x the best code-free policy, life-clustered bootstrap LB > 1.0x, same eval lives. Modal, cap $0.8, its
       own watch at $1.00 set before spawn, `git status -sb` before deploy, guard alive.
     - LEARNER x 3 + CONFIRM ($3.2) not approved yet.
  6. Budget: ~$6.8 left.
- **Will, on the diagnosis data (disclosed):** the 20M runs kept only their final weights and the latest rolling
  checkpoint; no weights exist at 2M / 5M / 10M, and the logs lack head accuracy, entropy and first-hearing meal
  rate. Training is deterministic (chunked resume == straight run, exactly), so seeds 0-2 are RE-RUN to 10M with
  those metrics logged and weights saved at the milestones. The logged frontier trajectory must match the originals
  (a determinism check). One job at a time, after ablation (c).

- **RESULT (Nov 15 ~03:15): W2 NECESSITY CHECK (Cam's port item 1; laptop, comm-toy `7cabc9a` `w2/necessity_w2.py`; no
  training).**
  - **Variant:** the picked W2 world (L 96, adults, no beacons). Each agent always has one personal named item at
    distance d from its bout start, announced every step through its life code (token, flag, offset to the bout
    start / 9). The item is visible only when adjacent, gives +0.1 energy, and is replaced when eaten or after 4d
    steps. 32 worlds x 4 agents x 3,000 steps, the same worlds and keys per policy.
  - **Policies:** the navigator; v2-best (top elite, rebuilt as in the harness, oracle input silent); a scripted
    true-code follower (ray-walk to the item, eat it, eat world food it stands on).

  | variant | navigator food / step | v2-best | follower | premium (follower / best code-free) | PASS (>= 1.5x) |
  |---|---|---|---|---|---|
  | **d ~ uniform{1..12} (the port's mixed design)** | 0.0019 | 0.0074 | 0.0124 | **1.68x** | **PASS** |
  | d = 12 fixed | 0.0018 | 0.0082 | 0.0079 | 0.97x | FAIL |

  - Named-item reach: follower ~100% (every bout); v2-best 0.9% (mixed) / 0.04% (d = 12); navigator 0.5% / 0.08%.
    (The first printout showed reach / (1 + reach) from a double-counted denominator; corrected in the code. Food
    numbers are unaffected.)
  - **Reading:**
    - in the port's design (mixed d) the code is necessary: 1.68x over the strongest code-free forager;
    - at a fixed far distance a single +0.1 item does not pay against v2-best's general foraging, so the item's size
      is a design knob for far named food;
    - the scripted follower is conservative (it chases items, ignores visible world food), so the premium is a
      lower bound.
  - Note: v2-best dies often in this adult-only variant (802 deaths vs the navigator's 450). It evolved under the
    juvenile top-up and parent, but it is still the registered "strongest code-free" reference.
  - **Gate: PASS on the design variant -> the ORACLE ARM is approved** (Cam, item 5). Next: register its bar, build
    the W2 port trainer, laptop smoke + price probe, then Modal.

- **REGISTERED (Nov 15 ~03:45, before launch): the W2 ORACLE ARM `oracle_w2`** (Cam item 5; approved once the
  necessity check passed, which it did on the mixed design).
  - Trainer `w2/port_w2.py` (comm-toy `b06dc6d`):
    - the necessity variant (picked W2 world; a personal named item at d ~ uniform{1..frontier}, visible only when
      adjacent, announced through the life code);
    - the registered mixed curriculum (frontier +1 at >= 80% item reach over the last 500 bouts; cap 24);
    - RecAgent with the navigator trunk UNFROZEN, KL 0; ORACLE input = the item's sector (one-hot);
    - minibatched PPO 8 x 4, entropy 0.01; the clipped log-ratio and the NaN guard; reward = x20 drive reduction
      including item energy;
    - lives respawn on death (new code, memory wiped). Adult lives only: a disclosed simplification for the oracle
      arm.
    - Resume verified bit-exact (curves and weights identical after 3 chunks).
  - **Budget:** 3e7 agent-steps (W 32 x N 4). Price probe: 4.7k steps/s steady on the laptop, about container
    speed. ~1.8 h, ~$0.65. Cap $0.8, its own watch at $1.00 set before the spawn. (1e8 would have been ~$2.1.)
  - **BAR (Cam):** evaluated with `w2/necessity_w2.py --policy-params --policy-oracle` on the SAME worlds and keys as
    the necessity check (32 worlds x 3,000 steps, d ~ uniform{1..12}).
    - Trained oracle agent's food per step >= 1.3x the best code-free policy (v2-best, 0.0074);
    - AND the world-clustered bootstrap 95% lower bound of that ratio > 1.0x.
    - (Life-clustering approximated by world clusters: each world carries 4 slots of many lives; conservative.)
  - Prediction: PASS p 0.4.

- **RESULT (Nov 15 ~03:05): ABLATIONS (a) and (c)** (toy T3, 20M, seed 0, the same bar at d = 12 hidden).

| run | max d | eval d | true 1st->2nd | shuffled 2nd | wiped 2nd | head acc 1st / 2nd+ hearing | bar |
|---|---|---|---|---|---|---|---|
| abla_L2e_s0 | 5 | 12 | 0->0 | 0 | 0 | 13 / 12 | - |
| ablc_L2e_s0 | 24 | 12 | 96->99 | 3 | 2 | - / - | PASS |

  - **(a) L2e + head, NO demonstrator: FAIL** (frontier stalls at 5). By Cam's rule a FAIL keeps the component: **the
    demonstrator stays in the port.**
  - **(c) L2e + demonstrator, head OFF: PASS** (2nd half 99%, shuffled 3%). The hindsight head is not needed on this
    seed. By Cam's rule it is confirmed on a 2nd seed only if it would be dropped from the port (Cam's call).
  - So far: the episode-level memory + the first-hearing demonstrator are the working pair. (b) (GRU + head +
    demonstrator) runs after the robustness screen.

- **RESULT (Nov 15 ~03:45): STALL DIAGNOSIS** (Cam item 3; seeds 0-2 re-run to 10M with the logging; **determinism
  check: the frontier matches the original 20M runs on 122/122 logged points per seed**).

  | seed | frontier 2M / 5M / 10M | head acc 2nd+ hearing (training) 2M / 5M / 10M | first-hearing meal rate | entropy | head at d = 5, 2nd+, at the frontier-5 moment | reach at d = 5 (final 10M): true 2nd half / wiped |
  |---|---|---|---|---|---|---|
  | 0 (took off) | 4 / 7 / 19 | 0.51 / 0.70 / 0.84 | 0.99 / 0.65 / 0.86 | ~0.25 | 0.25 | 0.97 / 0.01 |
  | 1 (took off) | 4 / 7 / 15 | 0.46 / 0.73 / 0.84 | 0.99 / 0.67 / 0.82 | 0.13 -> 0.04 | 0.28 | 0.99 / 0.01 |
  | **2 (stalled)** | 4 / **5 / 5** | 0.46 / **0.48 / 0.56** | 0.99 / 0.94 / 0.94 | 0.27-0.30 | **0.16** | **0.13** / 0.01 |

  - **Seed 2 follows the parent fine** (first-hearing meal rate 0.94-0.99) and its **entropy has not collapsed**.
    **Its memory read stays weak and flat** (head on 2nd+ hearings 0.46 -> 0.56 vs 0.84 for the take-off seeds).
  - **The stall is visible by 5M:** frontier 5 vs 7, head 0.48 vs 0.70-0.73.
  - **Why the read misleads:** when the frontier first reached 5, seed 2's head was at chance (0.16) while the
    take-off seeds were already at 0.25-0.28. The curriculum moved to d = 5, where acting on an uninformative read
    hurts; the read never caught up.
  - **DEFECT (mine, disclosed):** the 2M / 5M / 10M weight snapshots were overwritten on every resumed chunk
    (`--save-params-at` re-saved passed milestones), so reach at 2M / 5M is not available. Fixed in comm-toy. The
    curve diagnostics (logged live), the frontier-5 snapshots (saved once) and the final 10M weights are valid. A
    re-run for the 2M / 5M reach is possible if Cam wants it.
- **REGISTERED (Nov 15 ~03:45, before launch): ROBUSTNESS SCREEN mitigation = HEAD LOSS WEIGHT 1.0** (from 0.5).
  - Reason, by Cam's mapping: follows the parent fine (meal rate 0.94-0.99), entropy not collapsed (0.26-0.30), but
    the head stays weak. Recorded tension: ablation (c) passed with the head off on seed 0, so the head is not
    strictly needed there. A stronger head gradient is still the registered remedy for a weak read.
  - Design: the full recipe (L2e + hindsight head at hearing + first-hearing demonstrator + mixed curriculum,
    harness cost) with weight 1.0; fresh seeds 3-7; 20M each; no early stops; the T3 bar at d = 12 hidden; one job
    at a time.
  - Reading (Cam's): 5/5 -> joins the recipe; 4/5 -> report; <= 3/5 -> not fixed, the port learner stays on hold.
  - Prediction: 5/5 p 0.25; 4/5 p 0.3; <= 3/5 p 0.45.

- **PREDICTION (Nov 15 ~03:55, before the oracle-arm result): the W2 ORACLE ARM will FAIL (p 0.85).**
  - At 14.4M of 30M steps its frontier is still 1 and item reach about 10%.
  - Suspected design flaw (mine, in port_w2's spec mapping):
    - the reward is the homeostatic drive (E_set 0.8). For E >= 0.75 the +0.1 item gives zero or negative reward;
    - under the navigator-initialised policy the agent spends 47% of steps at E >= 0.75 (laptop probe, 150k steps);
    - the frontier rule (>= 80% reach over all bouts) therefore counts bouts in which ignoring the item is the
      reward-optimal choice. A homeostatic learner may never clear it.
  - Effect: the policy only ever trained at d = 1, where the item is already visible and the oracle input is
    redundant. It cannot show a premium on the necessity evaluation (d up to 12).
  - The necessity check used food and a follower that eats regardless of hunger, so the two instruments disagree
    on what the item is worth.
  - Test once the weights arrive: item reach split by energy at bout start (< 0.6 vs >= 0.75). The prediction is
    hungry-bout reach well above sated-bout reach.

- **CAM RULINGS (Nov 15 ~03:55):**
  - Ablations: (a) FAIL, so the demonstrator stays. (c) PASS, but the head stays anyway (an M-approved drive and the
    screen's mitigation), so there is no 2nd-seed check of (c). (b) stays last.
  - Screen: runs as registered. The report carries the full seed 0-2 diagnosis table (a weak head may be a symptom of
    poor records).
  - **REGISTERED SECOND MITIGATION:** if the screen scores < 5/5, then after (b) run fresh seeds 8-12, 20M, the same
    bar: the base recipe (head weight 0.5) + the demonstrator on the FIRST 3 hearings of each token. Cam then picks
    the port recipe.
  - **ORACLE ARM #1: VOID as an oracle test** (it never reached the regime it tests). The readout must also explain
    reach ~10%: hungry-bout reach at d = 1. If < 80%, find the second problem before any relaunch.
  - **The fix:**
    - REJECTED: reward eating regardless of hunger. The reward stays the setpoint reward.
    - **HUNGER-GATED CALLS:** a hearing (token + named item) only when E < H = E_set - item size.
    - **Item-size sweep** 0.1 / 0.2 / 0.3. Pick the smallest with premium >= 1.5x (mixed) AND >= 1.2x (fixed d = 12).
    - **Currency: PAID INTAKE per life** (energy gained below the setpoint), survival alongside.
    - **Follower:** on a hearing it walks to the item; otherwise it acts as v2-best.
  - **Order before oracle #2** (free, laptop):
    - (i) the oracle #1 readout, with no unexplained gap;
    - (ii) the world fix + the sweep + necessity in paid intake;
    - (iii) the CURRICULUM POSITIVE CONTROL: the scripted follower through the real gate pushes the frontier to the
      cap.
    - **NEW STANDING RULE:** every curriculum gate is checked with a scripted agent before any learner run.
    - If (i)-(iii) pass, **ORACLE #2 is APPROVED:** 3e7 steps, cap $0.8, watch $1.00; bar (registered before launch):
      paid intake >= 1.3x the best code-free policy, life-clustered bootstrap LB > 1.0x, on the necessity lives / keys.
  - Budget: ~$6.2 after oracle #1, ~$5.6 after #2. A learner > $0.8 per seed becomes a credit question for M.

- **CODE + PREDICTION (Nov 15 ~04:06, before the sweep):**
  - **The world fix is built.** The shared module `w2/named_item.py` (comm-toy) holds the hunger gate, the item size,
    paid intake and the follower with its v2-best fallback.
  - **Regression:** with the gate off, necessity_w2 (food, 2 worlds) and port_w2 (8 PPO iterations) reproduce the
    original code bit-exactly.
  - **Early sign (2-world regression run, gate off):** v2-best eats much food but little of it is paid (food
    0.0069 / step, paid 0.00026 / step) and it dies often. In paid intake per life the navigator may be the
    strongest code-free policy.
  - **Sweep predictions** (gated, paid per life; pass = >= 1.5x mixed AND >= 1.2x fixed d = 12):
    - S 0.1 fails fixed d = 12 (p 0.7);
    - S 0.2 passes both (p 0.5);
    - S 0.3 passes both (p 0.7).
    - The smallest passing size is 0.2 (p 0.4).

- **RESULT (Nov 15 ~04:20): (ii) WORLD FIX + ITEM-SIZE SWEEP: PASS at item size 0.1** (gated; 32 worlds x 4
  agents x 3000 steps; seed 0; `docs/data/necessity_w2/gated_sweep/`).

  | item size | design | follower paid / life | best code-free (navigator) | premium per life | premium per step | old food premium |
  |---|---|---|---|---|---|---|
  | 0.1 | mixed d 1-12 | 2.378 | 0.222 | **10.7x** | 2.4x | 1.43x |
  | 0.1 | fixed d = 12 | 3.287 | 0.204 | **16.1x** | 3.6x | 1.37x |
  | 0.2 | mixed / fixed | | | 8.6x / 11.8x | | 1.40x / 1.30x |
  | 0.3 | mixed / fixed | | | 8.4x / 11.2x | | 1.23x / 1.15x |

  - **The smallest passing size is 0.1.** My prediction (0.1 fails at fixed d = 12, p 0.7) MISSED.
  - **In paid intake the strongest code-free policy is the navigator, not v2-best.** v2-best eats a lot of unpaid
    food and dies about every 450 steps.
  - **Mechanism, a caveat for Cam:** paid intake per life is about the paid rate x the life length. The follower
    never starves: a hungry agent always gets a meal on demand. Its lives are capped by the 3000-step horizon
    (A_max), so the per-life premium is mostly survival and scales with the horizon. I report the per-step premium
    alongside; it passes too (2.4x mixed, 3.6x fixed).
  - **Two counting defects, found and fixed BEFORE these numbers** (comm-toy 3687a6a):
    - a final-step old-age death counted a zero-length extra life;
    - eats on a death step entered the reach numerator (reach 1.0005).
  - With the gate on, every bout opens at E < H (0 bouts at E >= H in the control below), so every item meal is
    paid (94-98% fully paid).
- **RESULT (Nov 15 ~04:15): (iii) CURRICULUM POSITIVE CONTROL: PASS.**
  - The scripted follower (v2-best outside bouts) ran through the real port_w2 gate (gated, size 0.1, W 32) and
    pushed the frontier to the cap of 24 by 2.05M agent-steps, with reach 1.0 throughout.
  - `docs/data/port_w2/curriculum_posctl_follower_gate_S0.1.json`.
- **REGISTERED (before launch): ORACLE #2 bar.**
  - Bar: trained (oracle input) paid intake per life >= 1.3x the best code-free policy, with a 2.5% bootstrap
    LB > 1.0x. The bootstrap resamples worlds, so each policy's lives stay paired by key.
  - Evaluation: the necessity lives / keys (gated, size 0.1, mixed d 1-12, 32 worlds x 3000 steps, seed 0).
  - Reported alongside: the per-step premium, the fixed d = 12 premium, item reach, survival, and the frontier
    reached in training.
  - **Comparator caveat for Cam:** v2-best and the navigator were not trained for paid intake in this world. A PPO
    learner could beat them through better homeostasis alone, without using the oracle. The frontier is the readout
    that cannot be faked: beyond d = 1 an item is invisible until adjacent, so >= 80% reach at d >= 3 requires the
    signal. A code-free PPO comparator would cost about $0.8; it is not run without approval.

- **RESULT (Nov 15 ~04:40): ORACLE #1 = VOID as an oracle test** (Cam). 30.0M steps, frontier stuck at 1 throughout,
  ~$0.49 by the item watch (stopped). `docs/data/port_w2/oracle1/`.
  - **(i) readout: no unexplained second gap.** Reach by start energy, eval-only, 1M steps at d = 1:

    | bout-start energy | trained agent reach | bouts |
    |---|---|---|
    | E < 0.6 | 0.81 | 16 |
    | 0.6 <= E < H = 0.7 | 0.88 | 935 |
    | 0.7 <= E < 0.75 | 0.86 | 23,359 |
    | **E >= 0.75 (sated)** | **0.036** | **235,515 (90% of bouts)** |

    - **Hungry-bout reach at d = 1: 87.6% (833 / 951), above Cam's 80% line.** The eat mechanics work.
    - **Positive control:** the scripted follower in the same world reaches 100% in every energy band.
  - **Why ~10% overall:** at d = 1 with the gate off, an item sits adjacent and is renewed every <= 4 steps. That is a
    free food fountain: eating one item in ten (0.1 energy per ~40 steps) out-feeds the drain. So the trained agent
    stays sated 90% of the time and rationally ignores most items. Overall reach = 0.9 x 0.036 + 0.1 x 0.87 ~ 0.11,
    as logged.
  - **The registered evaluation, for the record** (gate off, food): trained / v2-best = **0.08x**.
    - The agent lives off the d = 1 fountain. Where items are 1-12 away and unseen, it starves (mean life 182 steps
      vs 470 for v2-best).
    - Hunger-gated calls remove the fountain: no item while E >= H.
  - **(i)-(iii) all pass, so ORACLE #2 launches per Cam's pre-approval** (bar registered above).

- **LAUNCH (Nov 15 04:41): ORACLE #2** (`oracle2_w2`, comm-toy 3687a6a, gated world, size 0.1, 3e7 steps, W 32;
  call fc-01M7F9A29SQFQEMA7TFYWX7MW5).
  - Pre-launch checks: guard alive (metered $34.71); both repos show nothing ahead.
  - Watch: its own watch on throng-w2jobs at cap $0.8, stop at $1.0, with baseline C0 = $0.45 (oracle #1's spend on the
    same app id). A first start with C0 = 0 counted oracle #1's billing, so I killed it before the spawn.
  - Predictions:
    - the frontier reaches >= 12 by 3e7 (p 0.6) and the cap of 24 (p 0.35);
    - the paid-intake bar passes (p 0.55);
    - a pass with a frontier still <= 3, which would flag the comparator caveat (p 0.1).

- **SCREEN PARTIAL (Nov 15 ~04:45; registered design unchanged, mid-flight).** At d = 12 hidden, second half:
  - seed 3: true 0.798, shuffled 0.065, wiped 0.011, head on later hearings 0.89. **FAIL** (below 0.9 of ideal).
  - seed 4: true 0.999, shuffled 0.034, wiped 0.047, head 1.00. **PASS**.
  - 5/5 is no longer possible, so Cam's second mitigation runs after (b).
- **QUEUED, to run when the screen ends (registered before launch):**
  - (1) **Ablation (b):** GRU (L2) + head 0.5 at the hearing + first-hearing demonstrator; mixed curriculum; 20M;
    seed 0; the T3 bar at d = 12.
  - (2) **Second mitigation:** L2e + head 0.5 + the demonstrator on the FIRST 3 hearings of each token; seeds 8-12;
    20M; no early stops; the same bar.
  - New flag `--demo-hearings K` (comm-toy, swapped in at the gap so no running chunk sees it), tested on a 0.3M T3
    run:
    - K = 1 reproduces the original curve exactly (18/18 points);
    - the demonstrator is present in 13.3% of episodes at K = 1 vs 36.1% at K = 3 (expected ~12.5% and ~37.5%).
  - Predictions:
    - (b) FAIL (p 0.75): the GRU memories failed before;
    - the mitigation scores 5/5 (p 0.25), 4/5 (p 0.35), <= 3/5 (p 0.4).

- **RESULT (Nov 15 ~05:35): ORACLE #2: the REGISTERED BAR PASSES, but the bar is NOT DIAGNOSTIC. PPO does act on
  the signal, shown by the frontier and the deafened control.** `docs/data/port_w2/oracle2/`.
  - Training: 30.0M steps in 46 min. The frontier rose 1 -> 3 (2.5M) -> 11 (4.9M) -> 17 (7.4M) -> 22 (14.7M) and
    plateaued at 22 (cap 24). Late training reach was 0.57-0.84 per logged window. Spend ~$0.24 (watch estimate).
  - Evaluation (gated, size 0.1, 32 worlds x 3000 steps, the necessity keys):

    | policy | paid / life | paid / step | mean life (steps) | item reach |
    |---|---|---|---|---|
    | navigator (best code-free) | 0.222 | 0.00032 | 686 | 0.009 |
    | scripted follower | 2.378 | 0.00079 | 3000 | 1.00 |
    | **oracle #2, mixed d 1-12** | **6.381** | 0.00213 | 3000 | 0.71 |
    | oracle #2, fixed d = 12 | 6.337 | 0.00229 | 2763 | 0.63 |
    | **CONTROL: the same weights, oracle input zeroed** | 1.931 | 0.00191 | 1013 | 0.17 |

  - **Registered bar:** 28.8x the navigator, bootstrap 95% CI [24.3, 34.4]. **PASS.** Fixed d = 12: 31.1x.
  - **Not diagnostic:** the deafened control ALSO clears the bar (8.7x, LB 7.1x). PPO learned a far better
    homeostatic forager than the fixed code-free comparators, so beating them does not show that it uses the signal.
    This is the comparator caveat registered at launch, now confirmed.
  - **The evidence that it acts on the signal:**
    - the frontier reached 22. Items beyond d = 1 are invisible until adjacent, so >= 80% reach at those
      distances requires the oracle;
    - **deafening the same network** cuts item reach 0.71 -> 0.17, mean life 3000 -> 1013 steps, and paid per life
      6.38 -> 1.93 (**3.3x from the signal**).
  - **Metric caveat:** paid intake per step is nearly the same with and without the signal (1.12x). Among agents
    that survive, paid intake per step mostly tracks energy spent below the setpoint (moving costs 0.003 / step).
    The per-life premium is mainly survival. The trained agent's paid / step (0.0021) exceeds the follower's
    (0.0008) because it spends more energy, not because it gets more value.
  - **Proposed for the learner bar (Cam to rule):** compare against the SAME architecture trained code-free (deaf)
    in the same world, or against the deafened ablation, and use survival plus item reach by distance.
- **SCREEN UPDATE:** seed 5 **FAIL** (stalled, frontier 5; true 0.016 at d = 12). Seed 6 **PASS** (0.998). So far
  2/4; at most 3/5, which reads "no fix, the port learner stays on hold".

- **RESULT (Nov 15 05:39): SCREEN 1 (head weight 1.0, seeds 3-7): 3/5 bar passes, 4/5 TAKE-OFFS. By Cam's rule
  (<= 3/5), NOT A FIX.** `docs/data/toy_grid/T3_round2/screen1_head1/`.

  | seed | took off (frontier at the cap of 24) | d = 12 second half: true / shuffled / wiped | head 1st / later | bar |
  |---|---|---|---|---|
  | 3 | yes | 0.798 / 0.065 / 0.011 | 0.17 / 0.89 | FAIL (< 0.9) |
  | 4 | yes | 0.999 / 0.034 / 0.047 | 0.14 / 1.00 | PASS |
  | 5 | **no (stalled at 5)** | 0.016 / 0.004 / 0.005 | 0.15 / 0.20 | FAIL |
  | 6 | yes | 0.998 / 0.020 / 0.021 | 0.16 / 0.98 | PASS |
  | 7 | yes | 1.000 / 0.031 / 0.067 | 0.16 / 0.97 | PASS |

  - My predictions: 5/5 p 0.25; 4/5 p 0.3; <= 3/5 p 0.45. Landed in the <= 3/5 bin.
  - Ablation (b) started at 05:39 (queued, registered).
- **CAM RULINGS (Nov 15 ~05:50):**
  - **Oracle #1:** VOID, closed.
  - **Oracle #2:** PASS with a caveat. The first W2 PPO agent to act on a correct signal.
  - **STANDING RULE, tightened:** a premium is measured against the SAME ARCHITECTURE TRAINED WITHOUT THE SIGNAL.
    Never only against fixed policies or a deafened net (deafening measures reliance, not necessity).
  - **DEAF TWIN (Modal, APPROVED):**
    - oracle #2's recipe with the oracle input zeroed in training, and oracle #2's frontier schedule replayed from
      its log;
    - 3e7 steps; cap $0.4; own watch at $0.50.
    - Bar on the necessity lives / keys: oracle #2 mean lifespan >= 1.5x the twin's, life-clustered bootstrap
      LB >= 1.2x.
    - Also report paid per life, paid per step, and reach by distance 1..22.
    - FAIL -> the learner stays on hold; Cam rules on a world retune.
  - **Screen reports from now on** give TAKE-OFF separately from the bar.
  - **Before mitigation 2 (free check):** the read's attention at the hearing step on seeds 0, 1, 2, 5 (final weights):
    the mass on same-token records vs on the most recent record, each against its chance share.
    - Stalled seeds token-blind (same-token mass < 2x chance) while take-off seeds match tokens -> SWAP mitigation 2
      for a SHARED TOKEN EMBEDDING for query and keys (head 0.5, demo on 1 hearing, seeds 8-12, 20M, same bar),
      registered with the numbers.
    - Otherwise run mitigation 2 as registered.
    - A prediction goes in first.
  - **W2 LEARNER: build now (free).**
    - Apparatus checks:
      - (A1) memory positive control: head acc on 2nd+ hearings >= 90%, 1st and shuffled near chance;
      - (A2) a copy-the-parent agent reaches >= 90% of first hearings;
      - (A3) regression vs oracle #2's curve;
      - (A4) a price probe with the memory on.
    - Recipe: the screen with more passes, then more take-offs, then screen 2.
    - Bar per seed (d = 12 hidden, necessity keys, gated): second-half reach >= 0.9x oracle #2's at d = 12, AND
      >= shuffled + 30 pts, AND >= 2x shuffled; mean lifespan >= 1.3x the deaf twin's, LB > 1.0x. PASS = >= 2/3
      seeds.
    - Steps: 1e8 if the price fits $0.8 per seed, else the most that fits (minimum 5e7).
    - Caps $0.8 per seed, each with its own watch at $1.00.
    - EARLY STOP: frontier not past 5 by half the steps -> stopped, counted as FAIL.
    - PRE-APPROVED once the twin PASSES, A1-A4 pass, and the recipe is picked after screen 2.

- **REGISTERED (Nov 15 ~05:45, before launch at 05:49): DEAF TWIN** (`twin_w2`, comm-toy 29a8ecb).
  - Design: oracle #2's exact command without `--oracle` (the oracle slot is zero in training and in evaluation) and
    the same init seed.
  - Frontier: replayed from oracle #2's logged curve via `--frontier-schedule`. It uses the latest logged value at
    or before each step, so it lags oracle #2's by <= 20 iterations (164k steps). The lag gives the twin closer items,
    so the deviation favours the twin.
  - Tests: the schedule replay matches the log with that lag. The twin evaluation reproduces oracle #2's registered
    numbers exactly.
  - **Bar** (necessity lives / keys: gated, 0.1, mixed d 1-12, 32 worlds x 3000, seed 0): oracle #2 mean lifespan
    >= 1.5x the twin's, AND the 2.5% bootstrap LB >= 1.2x. Worlds are resampled; their lives are paired by key.
  - Also reported: paid per life / per step and reach by distance 1..22 (a separate eval with d-max 22).
  - **Caveat:** oracle #2 lives the whole 3000-step horizon, so the ratio is capped at 3000 / twin life. The twin
    passes for Cam's purpose only if it lives <= 2000 steps on average.
  - Predictions: the twin's mean life ~1200-2000 (the deafened oracle #2 net: 1013); **bar PASS p 0.55.**

- **PREDICTION (Nov 15 ~05:50, before the attention check).**
  - Method: final weights of seeds 0, 1, 2 (20M) and 5 (screen 1); eval mode 0 at d = 5, the distance where the
    stalled seeds sit; the hearing steps of the 2nd+ hearings in each life.
    - Measured: the read's attention mass on same-token records and on the most recent record, each over its chance
      share (same-token records / filled; 1 / filled).
  - The read is NOT already tied: q comes from the input through f1, and k is a separate projection of the raw
    record.
  - Predictions:
    - seeds 0 and 1 (took off) match tokens, mass >= 3x chance (p 0.75);
    - seeds 2 and 5 (stalled) are token-blind, < 2x chance (p 0.6);
    - therefore the SWAP to a shared token embedding (p 0.5).

- **RESULT (Nov 15 05:39-05:51): ABLATION (b) GRU + head + demonstrator: FAIL. The episodic memory is needed.**
  - Seed 0, 20M: frontier stalled at 4. At d = 12 the second half is true 0.015, shuffled 0.013, wiped 0.016; the
    head on later hearings 0.12 (chance). My prediction: FAIL, p 0.75.
  - `docs/data/toy_grid/T3_round2/ablations/b_gru/`.
- **RESULT (Nov 15 ~05:51): ATTENTION CHECK.**
  - Setup: final weights; eval mode 0 at d = 5, 3000 episodes; hearing steps of 2nd+ hearings with >= 2 records.
    Script and evals in `docs/data/toy_grid/T3_round2/attention_check/`.

    | seed | outcome | same-token mass / chance | most-recent mass / chance | control: a random OTHER token |
    |---|---|---|---|---|
    | 0 | took off | 1.000 / 0.205 = **4.88x** | 0.143 / 0.140 = 1.02x | 0.44x |
    | 1 | took off | 1.000 / 0.200 = **5.00x** | 0.137 / 0.135 = 1.02x | 0.45x |
    | 2 | stalled | 0.003 / 0.216 = **0.01x** | 0.134 / 0.148 = 0.91x | 1.17x |
    | 5 | stalled | 0.004 / 0.214 = **0.02x** | 0.147 / 0.149 = 0.98x | 1.16x |

  - **The take-off seeds attend only to same-token records.**
  - **The stalled seeds AVOID them:** the opposite of token-matching, not just blind. The query-key mapping
    settled with the wrong sign, a local optimum where the read pulls the other tokens' records (useless or
    misleading).
  - No seed shows a recency bias.
  - Below Cam's 2x line, so **SWAP mitigation 2 for the SHARED TOKEN EMBEDDING.**
  - Predictions scored: take-off seeds >= 3x (p 0.75) HIT; stalled seeds < 2x (p 0.6) HIT; swap (p 0.5) HIT.
    Honest note: I predicted "blind", but the stalled seeds are anti-matched.
- **REGISTERED (Nov 15 ~05:52, before launch at 05:53): SCREEN 2 = SHARED TOKEN EMBEDDING.**
  - Flag `--shared-tok`, comm-toy dfddd34. The query is [E(heard token), Wq z] and the keys are
    [E(record token), Wk record], with one shared E (8 -> 16, no bias).
  - Tests:
    - flag off reproduces the original curve (18/18 points);
    - at init the same-token attention is 1.21-1.25x chance over 5 init seeds vs 1.00x without. A weak prior, but
      it cannot settle anti-matched without the learned half overriding it.
  - Design: L2e + head 0.5 at the hearing + the demonstrator on the 1st hearing + mixed curriculum + harness cost,
    `--shared-tok`; seeds 8-12; 20M; no early stops; the T3 bar at d = 12; take-off reported separately.
  - Predictions: take-offs 5/5 p 0.35, >= 4/5 p 0.7; bar passes 5/5 p 0.2, 4/5 p 0.35, <= 3/5 p 0.45.

- **W2 LEARNER BUILD (Nov 15 ~06:20; work in progress, comm-toy, `w2/learner_w2.py` + `w2/ep_agent.py`).**
  - **A3 PASS (training):** `--learner rec` reproduces port_w2's curve bit-exactly (12/12 points).
  - **DEFECT FOUND in necessity_w2 (mine, disclosed):** for trained policies, its previous-reward input leaves out the
    item's energy, while training includes it.
    - Fixing that one input in a scratch copy makes necessity_w2 match learner_w2's evaluator exactly (oracle #2 at
      d = 12: mean life 2931.30 both).
    - Effect on reported numbers: oracle #2 mixed paid / life 6.38 either way (reach 0.714 vs 0.705); at d = 12, life
      2763 vs 2931.
    - No verdict changes: oracle #2's bar passes by 24x+.
    - The deaf-twin bar will be computed with BOTH evaluators and any disagreement reported. Learner evaluations use
      learner_w2 (consistent with training).
  - **Not yet done:** A1 (memory positive control), A2 (copy-the-parent >= 90%), A4 (price probe); the deaf-twin
    readout (Modal job twin_w2, launched 05:49); screen 2 (seeds 8-12, running on the laptop).

- **RESULT (Nov 15 ~06:58): DEAF TWIN: PASS. Listening pays against a trained forager in this world.**
  `docs/data/port_w2/twin/`.
  - Training: 30.0M steps, the frontier replayed to 22, training reach 5-11%, ~$0.31 (watch; stopped).
  - **Registered bar** (necessity_w2, necessity keys): oracle #2 mean life 3000 vs the twin's 706 = **4.25x**,
    bootstrap 95% CI [4.11, 4.40]. **PASS** (bar 1.5x, LB 1.2x).
    - Paid per life 12.2x [10.8, 13.7]; paid per step 2.87x.
    - learner_w2's evaluator (training-consistent reward input) agrees: 3000 vs 712 = 4.21x.
  - **Reach by distance** (eval d 1-22):
    - oracle #2: 0.96 (d 1), 0.98 (d 2), then 0.57-0.71 at every d from 3 to 22;
    - **the twin: 0.99 (d 1), 0.48 (d 2), then 0.00 at every d from 3 to 22.**
  - The twin survives like the navigator (706 vs 686). Without the signal, a trained forager cannot find a named item
    it cannot see.
  - Predictions: twin life 1200-2000 MISSED (706); PASS p 0.55 HIT.
- **SCREEN 2 partial:** seeds 8-11 all TAKE OFF and PASS (d = 12 second half 0.996-0.999; shuffled 0.018-0.035;
  wiped 0.007-0.083; head later 0.97-0.99). Seed 12 running. Screen 2 has >= 4 passes vs screen 1's 3, so by
  Cam's rule **the learner recipe is screen 2** (shared token embedding).

- **RESULT (Nov 15 ~07:00): W2 LEARNER CHECK A2 (demonstrator): PASS.** `docs/data/learner_w2/A2/`.
  - Setup: the scripted copy-the-parent agent with the demonstrator on first hearings, on the necessity keys
    (gated, 0.1, 32 worlds x 3000 steps).
  - It reaches the item on **100%** of demonstrated bouts: mixed d 1-12 (2380 bouts), fixed d = 12 (2436), d 1-22
    (2335).
  - Negative control: an untrained agent with the parent present reaches 0.2% (3727 bouts).
  - So the parent always shows the way, and following it is enough.
- **PREDICTION (before A1):**
  - Setup: the scripted true-code follower drives, and only the head's loss trains (the screen-2 recipe agent:
    `--shared-tok`, weight 0.5); 4M steps; then the evaluation on the necessity keys with the follower driving.
  - Prediction: head accuracy on 2nd+ hearings >= 90% (p 0.6). The 1st hearing and the shuffled-code mode stay
    near 1/8 (p 0.9).

- **RESULT (Nov 15 07:06): SCREEN 2 (shared token embedding, seeds 8-12): 5/5 TAKE-OFFS, 5/5 BAR PASSES. Joins the
  port recipe.** `docs/data/toy_grid/T3_round2/screen2_sharedtok/`.
  - d = 12 second half: true 0.996-0.999; shuffled 0.018-0.035; wiped 0.007-0.083; head on later hearings
    0.97-0.99, 1st hearing 0.17-0.18.
  - Compare screen 1 (head weight 1.0): 3/5 passes, 4/5 take-offs. The base recipe at 20M: 2/3.
  - Predictions: take-offs 5/5 (p 0.35) HIT; bar 5/5 (p 0.2) HIT. I underrated the fix.
  - Mechanism, consistent with the attention check: stalled seeds had settled on an anti-matched read; tying query
    and key token embeddings makes same-sound records look alike from the start.
  - **Learner recipe (Cam's rule: more passes): SCREEN 2**, i.e. L2e-style memory + `--shared-tok` + head 0.5 at the
    hearing + demonstrator on the 1st hearing + mixed curriculum.

- **RESULT (Nov 15 ~07:30): W2 LEARNER CHECK A1 (memory positive control): PASS at d = 12.**
  `docs/data/learner_w2/A1/`.
  - Setup: the scripted follower drove; only the head trained (screen-2 agent, 128 slots, `--shared-tok`, weight
    0.5); 4M steps, 9.1k steps/s on the laptop.
  - Evaluation on the necessity keys, d = 12 hidden:
    - true code: head on later hearings **0.999** (n 4003), 1st hearing 0.082;
    - shuffled code: later 0.129;
    - memory wiped: later 0.121 (chance 0.125).
  - **Disclosed:** at mixed d 1-12 the later-hearing accuracy is 0.82, and the 1st hearing and shuffled are 0.22.
    At d <= 2 the item is in view at the hearing, so its sector is visible; at short distances the stored
    displacement is small.
  - The registered learner bar is evaluated at d = 12, where the control is clean.
  - Prediction (>= 90%, p 0.6) HIT.
- **RESULT: A3 PASS** (above): learner_w2 in plain mode reproduces port_w2 bit-exactly.
- **RESULT (Nov 15 ~07:35): A4 PRICE PROBE: the 128-slot learner does NOT fit 5e7 steps in $0.8. By Cam's rule:
  REPORT, do not launch.** `docs/data/learner_w2/A4/`.
  - Method (free): laptop throughput, scaled by the measured Modal / laptop ratio for the same trainer (oracle #2:
    10.9k on Modal vs 18.95k on the laptop = 0.575), at $0.31 / h (measured from oracle #2 and the twin).

    | learner | laptop steps/s | Modal (est.) | steps per $0.8 | cost of 5e7 | cost of 1e8 |
    |---|---|---|---|---|---|
    | rec (oracle #2 trainer) | 18,950 | 10.9k (measured) | - | - | - |
    | **ep, 128 slots (spec)** | 5,225 | ~3.0k | **~2.8e7** | ~$1.43 | ~$2.87 |
    | ep, 64 slots | 9,303 | ~5.35k | ~5.0e7 | ~$0.80 | ~$1.61 |
    | ep, 32 slots | 11,388 | ~6.55k | ~6.1e7 | ~$0.66 | ~$1.31 |

  - The cost is in the PPO update: rollouts alone run at 60.6k steps/s. It grows with the slot count, because the
    replay recomputes the read over every slot at every step.
  - **A life fills ~36 records** (oracle #2: 35.9 bouts per life), so 64 slots hold a whole life. 128 slots
    are mostly empty but cost 1.8x.
  - Estimates carry +-20%; a real 2-minute Modal probe would cost ~$0.02.
  - **Budget flag:** metered $35.18 (guard). My standing notes carry a HARD CEILING of $37.0 metered, and three
    learner seeds at $0.8 would cross it. Cam's budget lines count against the $41 guard. **Which applies needs M's
    word before any learner spend.**

- **CAM RULINGS (Nov 15 ~08:15): LEARNER GO, conditional.**
  - Records: twin PASS, so necessity is settled for this world. Screen 2 is the recipe. (b) FAIL. A1-A3 PASS.
  - **Slots: 64 APPROVED,** after a free check of the MAX records per life in oracle #2's eval lives:
    - overwrite the oldest record first (the ring already does) and report the overwritten fraction;
    - the check BLOCKS the launch only if > 5% of lives overflow.
  - **Budget: the $37.0 hard ceiling is RETIRED** (it was Cam's, for the Nov 13 window). The limit is the guard at
    $41 (M, Nov 9).
  - **Learner: APPROVED.** First a 2-minute Modal probe at 64 slots. 5e7 steps per seed if the probe projects
    <= $0.9 per seed; the cap is the projection, with its own watch at cap x 1.25. Three seeds, one app each, in
    parallel. Bar, PASS rule and early stop as registered. Predictions before launch.
- **RESULT (Nov 15 ~08:25): SLOT CHECK: BLOCKS the 64-slot launch by Cam's rule.**
  - Records per life (one per closed bout) in oracle #2's eval lives (necessity keys, 32 worlds x 4 agents x 3000
    steps):
    - mixed d 1-12: max **90**; lives over 64: **17 / 128 = 13.3%**; records overwritten 1.7%;
    - fixed d = 12: max **99**; lives over 64: **7 / 131 = 5.3%**; records overwritten 2.9%.
  - The mean is ~36 per life (as reported), but the tail is long: agents that are often hungry hear often.
  - 128 slots hold every life seen (max 99).
  - Running the approved 2-minute Modal probe anyway (~$0.02): its price decides the alternatives (96 or 128 slots).

- **RESULT (Nov 15 ~08:20): MODAL PRICE PROBE (64 slots): 5e7 projects ABOVE $0.9, so NOT launched (Cam's rule).**
  `docs/data/learner_w2/probe/`.
  - Steady throughput **3,457 steps/s** on Modal (4 CPUs), from 41k to 492k steps over 131 s. Spend ~$0.024 (watch
    stopped).
  - Projection: 5e7 steps = **$1.25** at $0.31 / h (measured rate), $1.41 at the watch's $0.35 / h. $0.8 buys
    ~2.8-3.2e7.
  - My laptop-scaled estimate (5.35k/s) was too optimistic. For this learner Modal runs at 0.37x the laptop, not
    the 0.575x measured for the plain trainer.
  - **Laptop throughput (same short runs):** 32 slots 11.4k/s, 64 slots 9.3k/s, 96 slots 8.5k/s, 128 slots
    5.2-6.4k/s. The laptop is ~2.7x faster than a Modal container for this learner, and free.
  - Two blockers now hold the 64-slot Modal launch: the slot check (13.3% of lives overflow) and the price.

- **CAM RULINGS (Nov 15 ~08:30) + M's pick ("NOW", 08:22):**
  - Both blocks stand; 64 slots is out. Slots = 96 if <= 5% of oracle #2's eval lives overflow 96, else 128.
  - **LAPTOP RUN APPROVED, a ONE-OFF EXCEPTION to M's laptop rule, granted by M's pick:** 5e7 steps per seed, 3
    seeds, sequential, chunked with exact resume. Pause the moment M asks.
  - A GPU probe on Modal runs in parallel: T4 + L4, 2 minutes each, total cap $0.10, own watch $0.125. If one
    projects 5e7 at <= $0.9 per seed, the seeds not yet started move there (pre-approved; cap = projection, watch at
    cap x 1.25, one app per seed).
- **RESULT (Nov 15 ~08:35): SLOT CHECK at 96: PASS.** Lives over 96:
  - mixed d 1-12: 0 / 128 (max 90);
  - d = 12: 1 / 131 = 0.8% (max 99; 0.08% of records overwritten, oldest first).
  - **Slots = 96.**
- **REGISTERED + PREDICTIONS (before seed 0 starts): W2 LEARNER, laptop.**
  - Command: `learner_w2.py --learner ep --slots 96 --shared-tok --hindsight 0.5 --demonstrator --hunger-gate
    --item-size 0.1 --W 32 --steps 5e7 --early-stop-frontier 5 --seed S`; seeds 0, 1, 2; comm-toy 120ccc8.
  - Bar per seed (registered Nov 15 ~05:50), evaluated by learner_w2 on the necessity keys at d = 12 hidden:
    - 2nd-half reach >= 0.9x oracle #2's 2nd-half reach at d = 12 (0.6495 in the same evaluator, so >= 0.585);
    - AND >= shuffled + 0.30, AND >= 2x shuffled; wiped reported;
    - mean life >= 1.3x the deaf twin's at d = 12, bootstrap over worlds LB > 1.0x.
    - PASS = >= 2 / 3 seeds.
  - Predictions:
    - frontier passes 5 by half the steps (no early stop): p 0.8 per seed;
    - frontier >= 12 at the end: p 0.6 per seed;
    - per-seed bar PASS p 0.5; **learner PASS (>= 2 / 3) p 0.45**;
    - the head on 2nd+ hearings at d = 12 >= 0.8 for passing seeds (p 0.7).
  - Main risk: PPO must learn to follow the parent and to act on its read in a richer world than the toy's.

- **RESULT (Nov 15 ~08:52): GPU PRICE PROBE: neither GPU projects 5e7 at <= $0.9, so the seeds STAY ON THE LAPTOP.**
  `docs/data/learner_w2/gpuprobe/`.
  - Both containers ran on CUDA (jax.devices() = CudaDevice).
  - Steady throughput, registered config (96 slots, W 32, 8 x 4 PPO): **T4 7,447 steps/s; L4 5,936 steps/s.** The L4
    is slower than the T4: the learner is bound by the host-side loop (2 CPUs), not the GPU.
  - Projected 5e7 per seed, at Modal list prices (GPU + 2 CPU + 8 GB):
    - T4 ~$0.75/h -> 1.87 h -> **~$1.40**;
    - L4 ~$0.96/h -> 2.34 h -> **~$2.24**.
    - Billing for the GPU app is not yet in the hourly report; I will replace these with billed figures.
  - Laptop (CPU) for comparison: ~6.5-8.5k steps/s, $0.
  - **OVERSPEND (disclosed):** the item watch (RATE $1/h per task) estimated $0.145 at 08:36 and stopped the app
    above its $0.125 stop line. The probe item cap was $0.10. Causes:
    - the L4 container started 6 minutes after the T4 (GPU scheduling);
    - both containers had CUDA start-up and JIT time before the 120 s training window.
    - The L4 probe was cut at 450k steps; its rate is from 11 logged points.
  - The first watch started at the CPU rate ($0.35/h) and was restarted at $1/h before the spawn.
  - Stage-2 costing fact: for this learner a Modal T4 is ~2.2x a Modal CPU container per step, but ~2.4x the $/h,
    so no cheaper per step. GPU speed-ups need the host loop moved onto the device first (the replay batch
    construction, numpy round-trips).

- **CAM RULINGS (Nov 15 ~09:00):**
  - Slots 96 accepted. GPU stays off.
  - **New rule for GPU items:** the watch counts queue time + CUDA start-up from the spawn, uses the GPU's list
    $/h, and stops AT the cap (not cap x 1.25).
  - Timing (M agreed ~5 h): test 2 seeds in PARALLEL (seed 1 beside seed 0) over 10 minutes.
    - Combined >= 1.6x a single run -> keep 2 at a time; else back to one at a time.
    - Back to one at a time the moment M says the laptop is sluggish; pause on M's word.
  - While it trains (free, on a copy, never in files the running jobs re-read): move the replay's batch building
    on-device (the whole update jitted), with a regression on a short run. No Modal re-probe before the readout.

- **RESULT (Nov 15 ~09:15): 2-SEED PARALLEL TEST: 1.32x (< 1.6x), so back to ONE AT A TIME.**
  - Single seed 3,932 steps/s (250 s). Two in parallel over 600 s: 2,457 + 2,730 = 5,188 steps/s.
  - Seed 1 was stopped and resumes exactly from its checkpoint after seed 0.
- **RESULT (Nov 15 ~09:20): ON-DEVICE UPDATE** (`w2/learner_w2_dev.py`, a copy; the running jobs use learner_w2.py):
  - the replay batch (reshapes, GAE in jax, normalisation) is built on-device; the whole 8 x 4 PPO update is one jit;
    the host passes the same numpy permutations.
  - **Regression: not bit-exact; float32 rounding.** On one identical update from the same state: GAE max |d| 1.2e-7
    (W 4) and 3.6e-7 (W 32); parameters max |d| 8.6e-6 / 3.8e-6 (largest parameter 0.87). Over a 30-iteration
    run, the first 4 curve points match exactly, then the trajectories drift apart.
  - **Laptop speed: 1.08x** (5,452 -> 5,868 steps/s). On CPU the host round trips were not the cost; the replay's
    compute is (the read over every slot at every step).
  - The GPU gain is untested (no Modal re-probe before the readout, per Cam).
  - Next lever for stage 2: recompute the memory keys / values only where a record was written, not at every step.

- **CAM RULINGS (Nov 15 ~09:30):**
  - Parallel not adopted. The on-device update is parked.
  - **The real lever** (on the copy, a regression to float32): each record's key / value is computed once per
    gradient step (when it is written in the replayed sequence), masked by write time. Stage-2 cost item.
  - **If seed 0 is early-stopped at 2.5e7, it counts as FAIL and seed 1 does NOT start; report first.**
    (Implemented: hold files stop the runner from starting seeds 1-2 until the check passes.)
- **RESULT (Nov 15 ~09:36): SEED 0 DIAGNOSTICS at 12.8M** (frontier 3), free, from the checkpoint and logs.
  `docs/data/learner_w2/seed0_diag/`, `docs/data/toy_grid/T3_round2/hearings/`.
  - **(a) Reach by distance** (eval, mixed d 1-3): d = 1 **0.96**; d = 2 **0.61**; d = 3 **0.15**.
    - At d = 2 only the diagonal sectors are adjacent (in view); the cardinal ones sit 2 cells away, unseen. So
      0.61 ~ half in view (~1.0) + half recall (~0.2).
    - **Basic eating of items in view is fine; the slow part is RECALL.**
    - "Over training": per-distance history does not exist before 09:25 (no snapshots); since then, checkpoints are
      copied every 4 min. The logged overall training reach: 0.75 at frontier 1 (2.1M); 0.73 at frontier 2 (4.1M);
      0.48-0.62 at frontier 3 (6-12M).
  - **(b) At d = 3 fixed:**
    - demonstrated bouts reach **0.65** (n 2808), so following the parent mostly works;
    - the head on 2nd+ hearings is **0.33** vs 0.12 with a shuffled code: the read is forming (2.7x chance);
    - but 2nd-half reach (mostly undemonstrated bouts) is **0.019** vs 0.016 shuffled: the policy does not yet act
      on the read.
  - **(c) Hearings:**
    - W2 seed 0 has had 395,916 hearings in 12.9M steps (0.031 per step), ~1.5M projected by 5e7;
    - toy seeds 8-12 reached frontier 7 after **245k-450k hearings** (0.13-0.15 per step; replays bit-identical to
      the originals).
    - So W2 has ALREADY had as many hearings as the toy needed for frontier 7, at frontier 3. Per step W2 hears 4.5x
      less; per hearing it is also slower. The step budget is not the only limit.
  - **(d) Oracle #2 at the same steps:** frontier 3 at 2.5M, 11 at 4.9M, 17 at 7.4M, 20 at 12.3M (reach 0.63-0.74);
    final reach at d = 1 / 2 / 3: 0.96 / 0.98 / 0.70. No per-distance snapshots exist for oracle #2.

- **RESULT (Nov 15 ~09:54): THE STAGE-2 COST LEVER WORKS** (dev copy `w2/learner_w2_kv.py` + `w2/ep_agent_dev.py`; the
  running seeds are untouched). `docs/data/learner_w2/kv_lever/`.
  - The replay computes keys / values once per sequence: for the start-of-sequence memory (96 slots) plus the
    records written during the sequence (<= 64). A (T, 96 + 64) validity mask is rebuilt from write times, slots and
    death resets. The agent was rewritten in setup style with the SAME parameter tree (outputs identical: max |d| 0).
  - **Exactness:**
    - the rebuilt memory equals the stored memory at every replay step over 64 iterations (14,980 writes, 35
      deaths): record-count mismatch 0, content max |d| 4.8e-7 (summation order);
    - on the same batches, loss is equal to 7 significant digits and gradient max |d| <= 3e-8 (max |grad| 0.02-0.4).
    - Float32 rounding only; trajectories drift apart later, as with any reordering.
  - **Laptop speed: 1.90x** (2,653 -> 5,052 steps/s, back-to-back, seed 0 paused). The memory is no longer
    stored per step, so host / device traffic drops too.
  - Caveat: the laptop throughput varies by run (the same original measured 5,452 an hour earlier), so the ratio is
    the robust number. It is not yet measured on Modal (no probe before the readout).

- **CAM RULINGS (Nov 15 ~10:05):**
  - Recall is the gap; early stop as registered.
  - Compare the READ against cumulative hearings at an unseen distance (toy 8-12 vs W2 seed 0).
  - Check the generic-food suspect.
  - If seed 0 passes the check, **seeds 1-2 may run on learner_w2_kv.py** (registered before seed 1). Seed 0
    stays on learner_w2.py. The KV replay is accepted as the stage-2 implementation.
- **RESULT (Nov 15 ~10:05): THE GENERIC-FOOD SUSPECT: NOT THE CAUSE.**
  - Seed 0 snapshot at 19.5M steps, **frontier 6**: it has passed 5, and the frontier never drops, so the
    early-stop check will pass.
  - **Design fact, a disclosed deviation from the spec's "next meal" wording:** in the W2 world a bout's record
    closes only when (i) the named item is eaten, (iii) T_max passes, or the agent dies. Eating generic food does
    not close it, and the head's label is ALWAYS the named item's true sector. So case (ii) is 0% by construction,
    for records and for labels.
  - Closures (eval, the necessity keys; fixed d):

    | d | bouts: item / T_max / death | demonstrated bouts: item / T_max | generic food eaten during the bout (item-closed / T_max-closed) |
    |---|---|---|---|
    | 1 | 0.968 / 0.031 / 0.001 | 0.916 / 0.084 | 0.29 / 0.19 |
    | 2 | 0.882 / 0.117 / 0.000 | 0.840 / 0.160 | 0.28 / 0.22 |
    | 3 | 0.442 / 0.555 / 0.003 | **0.406 / 0.593** | 0.33 / 0.25 |

  - Generic eating during a bout is no more common in failed bouts than in successful ones, so it is not the
    distraction.
  - **Failures are T_max timeouts.** At d = 3, 59% of DEMONSTRATED bouts time out: the learner does not yet follow
    the parent well beyond view (the scripted copy-the-parent agent: 100%). The other 35-60% end at T_max, not at
    generic food.
  - The noise in the records is the T_max records (ate = 0, displacement = wherever the agent ended).
- **REGISTERED (before seed 1 starts): SEEDS 1-2 RUN ON `w2/learner_w2_kv.py`** (comm-toy 6619f95).
  - Same flags, bar and early stop. Seed 0 stays on learner_w2.py.
  - Seed 1 starts FRESH from step 0. Its 1.3M-step partial checkpoint from the parallel test (learner_w2.py) is
    discarded.
  - The readout names the implementation per seed.

- **RESULT (Nov 15 ~10:26): THE READ vs CUMULATIVE HEARINGS** (Cam's item 2). Head accuracy on 2nd+ hearings at
  d = 3, where the item is unseen in both worlds (toy hidden: visible only when adjacent).
  `docs/data/learner_w2/readcurve/`.
  - **Toy seeds 8-12** (bit-identical replays with weight snapshots; snapshot labels corrected for a file-name
    rounding: `at2e+06` holds the 2.5e6 save; the 1.5e6 and 2e6 saves were overwritten):

    | toy steps | hearings | frontier | head 2nd+ (seeds 8-12) |
    |---|---|---|---|
    | 0.25M | 55-57k | 3 | 0.10-0.13 (chance) |
    | 0.5M | 98-99k | 3-4 | 0.11-0.15 |
    | 1M | 160-170k | 4 | 0.14-0.18 (seed 8: 0.38) |
    | 2.5M | 314-347k | 6-7 | **0.72-0.90** |
    | 3M | 356-403k | 6-7 | 0.76-0.94 |

  - **W2 seed 0** (learner_w2.py; checkpoint snapshots):

    | steps | hearings | frontier | head 2nd+ | head 1st | reach at d = 3 |
    |---|---|---|---|---|---|
    | 12.6M | 389k | 3 | 0.27 | 0.09 | 0.11 |
    | 13.3M | 403k | 3 | 0.43 | 0.07 | 0.13 |
    | 14.3M | 424k | 3 | 0.54 | 0.08 | 0.27 |
    | 16.4M | 459k | 5 | 0.53 | 0.08 | 0.27 |
    | 17.9M | 484k | 5 | 0.47 | 0.11 | 0.35 |
    | 19.5M | 504k | 6 | 0.57 | 0.13 | 0.44 |

  - **Reading:** per hearing, the W2 read forms LATER and more slowly.
    - The toy read jumps from chance to 0.72-0.90 between ~165k and ~330k hearings.
    - W2's read is at 0.27 at 389k and 0.57 at 504k, still rising. There are no W2 snapshots before 12.6M, so
      when its read left chance is unknown.
    - The policy is now acting on it: reach at d = 3 went 0.11 -> 0.44 as the head went 0.27 -> 0.57.

- **RESULT (Nov 15 10:38): SEED 0 PASSES THE EARLY-STOP CHECK.** At 25.2M steps (half of 5e7), frontier 6 (> 5),
  training reach 0.69. It carries on to 5e7 on learner_w2.py, ETA ~12:30. Then seeds 1-2 on learner_w2_kv.py, one at
  a time (queued). My prediction "passes 5 by half" (p 0.8) HIT.

- **CAM RULINGS (Nov 15 ~11:05) + M (10:59):**
  - The generic-food records are honest noise; no change.
  - **Question B settled by M (stage 1 only):** records close on the CALLED item; from stage 2, at any meal.
  - **Sequential 2-of-3:** stop once the outcome is decided.
- **ANSWER TO QUESTION A + CORRECTION ON THE RECORD (Nov 15 ~11:15): the W2 learner's head label was PRIVILEGED.**
  - In `learner_w2.py` the head is trained at EVERY hearing against the named item's TRUE sector (`ce * bt["hear"]`),
    including bouts that ended at T_max or in death, where the agent never found the item. The world told it where
    the item was.
  - The toy did not: `toy_grid.py` labels only episodes that END IN A MEAL within the chunk (own-experience hindsight,
    `hmsk`). My W2 port deviated from the toy and from the approved drive, and I did not catch it.
  - **Consequence, by Cam's rule: SEED 0 IS A PILOT** (it finishes and is reported, NOT counted).
  - A1 also ran with unmasked labels. Its scripted follower ate every item (reach 1.0), so the masked and unmasked
    labels nearly coincide there. Not rerun; disclosed.
  - **Fix:** `--head-own-meal` (comm-toy 8e9f88e, learner_w2_kv.py). A hearing is labelled only if its bout's next end
    within the replayed sequence is the agent eating the item. T_max, death or no end within the chunk leave it
    unlabelled. Unit-tested on constructed sequences (eat -> labelled; T_max, death, unclosed -> not; no leak
    across a T_max end).
- **REGISTERED (before seed 1 starts): THE W2 LEARNER = SEEDS 1, 2, 3, own-meal head labels.**
  - Command: `learner_w2_kv.py --learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator
    --hunger-gate --item-size 0.1 --W 32 --steps 5e7 --early-stop-frontier 5 --seed S`; laptop, one at a time.
  - **Sequential 2-of-3:** two passes -> PASS; two fails -> FAIL; a split -> the third seed decides.
  - The bar (as registered Nov 15 ~05:50): second-half reach at d = 12 >= 0.9x oracle #2's (same evaluator),
    >= shuffled + 0.30, >= 2x shuffled; mean life >= 1.3x the deaf twin's, LB > 1.0x; early stop at
    frontier <= 5 by half the steps.
  - Predictions:
    - removing the privileged label slows the read a little (ablation (c) says the head is optional): per-seed
      pass p 0.4;
    - **learner PASS p 0.35**; early stop of at least one seed p 0.3.

- **NEW STANDING RULE (Cam, Nov 15 ~11:15): A5, a PRIVILEGED-INFORMATION AUDIT, before ANY learn arm.**
  - List every input and every loss target / mask, with its source.
  - Anything taken from world state the agent did not perceive in its own life is flagged and needs Cam's ruling.
  - Oracle arms are exempt by design.
  - Approved scaffolds: the scripted parent and its first-hearing gate; hunger-gated calls; the record's close
    triggers (item eaten, T_max, death; M-approved for stage 1).
- **RESULT (Nov 15 ~11:25): A5 on `learner_w2_kv.py --head-own-meal` (comm-toy 8e9f88e; the exact seed 1-3 command).
  NO FLAGS beyond the approved scaffolds.**

  | item | source in the code | perceived in its own life? |
  |---|---|---|
  | x[0:49] food view, 7x7 | `env.observe` window around the agent; the named item added ONLY when adjacent and a bout is open (`NI.observe`) | yes (own view) |
  | x[49:98] agent view, 7x7 | occupancy window; + the demonstrator when inside the 7x7 view (`NI.mark_demo`) | yes (own view); the parent = scaffold |
  | x[98:100] energy, age / A_max | own state | yes (interoception) |
  | x[100:108] heard token | `code[sector]` of the open bout's call; all zero between bouts (`NI.hear`) | yes (the sound) |
  | x[108] call flag | 1 while a bout is open | yes (the sound is on) |
  | x[109:111] offset to the hearing place / 9 | `torus(start - pos)`; start = own position when the bout opened | yes, exact path integration: positions change only by the agent's own moves (`env.step`: pos + MOVES[act]; respawn closes the bout) |
  | x[111:117] previous action | own | yes |
  | x[117] previous reward | own drive change (item energy included) | yes |
  | x[118:126] oracle slot | `NI.oracle(item, a.oracle)`; `--oracle` absent, so ZERO | n/a (zero) |
  | memory records | written by the world at bout close: [heard token, own displacement since hearing / 24, ate flag]; wiped at death | yes (own experience); close triggers = scaffold |
  | PPO reward / value / GAE | 20x own drive reduction; own death ends the trace | yes |
  | head target | `item["sec"]` at the hearing step, masked by `own_meal_mask` to bouts the agent ENDED BY EATING the item | yes: when labelled, the agent ate the item, so the item's sector equals the sector of its own displacement from the hearing place (item offset = round(d (cos, sin)) of that sector) |
  | head mask (own meal) | `closed & ate` (own eat) in the replayed sequence | yes |
  | curriculum frontier | world-side d sampler from population reach (not an input, not a target) | scaffold (the registered curriculum) |
  | hunger gate / first-hearing demo gate | world-side | approved scaffolds |

  - Flagged earlier and fixed: the unmasked head label (seed 0 = pilot).
  - So seed 1 proceeds as queued.

- **RESULT (Nov 15 11:43): PILOT (seed 0, learner_w2.py, PRIVILEGED head labels; reported, NOT counted): FAILS the
  registered bar.** `docs/data/learner_w2/pilot_s0/` (bar script `bar.py`).
  - 5.0e7 steps; frontier 1 -> 3 (8M) -> 6 (20M) -> **8 (32M), flat at 8 for the last 18M steps** (cap 24).
  - Bar at d = 12 hidden (necessity keys; oracle #2 and the deaf twin in the same evaluator):
    - second-half reach true **0.330**, need >= 0.585 (0.9 x oracle #2's 0.650): FAIL;
    - shuffled **0.198**, so true >= shuffled + 0.30 FAILS and >= 2x shuffled FAILS; wiped 0.142;
    - mean life 1761 vs the twin's 478 = **3.69x**, LB 3.31: passes (bar 1.3x).
    - Head at d = 12: 1st hearing 0.11, later hearings **0.76**.
  - Reach by distance (eval d 1-22): 0.91 (1), 0.90 (2), 0.65 (3), 0.52-0.57 (4-10), 0.47-0.55 (11-14),
    0.27-0.44 (15-22).
  - **Read vs hearings at d = 3:** head on 2nd+ hearings 0.27 (389k hearings) -> 0.57 (504k) -> 0.71 (586k) ->
    0.81 (659k) -> 0.85 (711k) -> **0.91 (778k)** -> 0.89 (834k). Reach at d = 3: 0.11 -> 0.80.
    - The toy reached 0.72-0.90 at ~330k hearings. W2 needed ~2.4x the hearings, and per step it hears 4.5x
      less.
  - **Reading:** the read and its use form at short range (d = 3: head 0.89, reach 0.79). But in 5e7 steps the
    frontier reached only 8, below the bar distance of 12. The learner never trained at d = 12, and the shuffled
    0.20 shows part of its d = 12 reach is search.
  - Within 5e7, the step budget limits even the privileged-label learner. Honest odds that the masked seeds 1-3
    pass at 5e7 are now low (p ~0.1).
  - My pilot prediction (per-seed pass p 0.5) MISSED.

- **CAM RULINGS (Nov 15 ~12:00):**
  - Pilot: FAIL as a reference. "The step budget decides" is NOT accepted: the frontier sat at 8 for 18M steps
    (~560k hearings), a PLATEAU. Reach is flat at ~0.55 over d 4-14 while the head is right 0.76-0.91.
  - **MASKED LEARNER AT 5e7: WITHDRAWN for futility, declared before any seed-1 result.**
  - Seed 1 is PAUSED at its checkpoint (`learner_kv2/s1.ckpt`, ~1.8M steps, 11:49; exact resume), not deleted.
  - Free diagnosis on the pilot's final weights at d = 4, 6, 8, 12:
    - (a) reach on first (demonstrated) vs later hearings;
    - (b) where first-hearing bouts fail (parent out of view, timeout, death);
    - (c) later-hearing reach when the head's top sector is right vs wrong;
    - (d) oracle #2's failure split at d = 12.
  - Decision tree: first-hearing cap -> "the parent waits" (max 2 cells ahead), then A2 + the curriculum positive
    control + one masked seed. A low later-hearing reach with a right head -> report. Oracle failures dominate ->
    report. More hearings per step is held in reserve (one change at a time).

- **RESULT (Nov 15 ~11:52): PILOT DIAGNOSIS (final weights; the necessity keys; fixed d).**
  `docs/data/learner_w2/pilot_diag/`; `w2/learner_w2_diag.py`, a copy with the extra splits.

  | d | FIRST hearing (demonstrated): reach | parent stays in view: share / reach | parent leaves view: share / reach (T_max) | LATER hearings: reach | head right: share / reach | head wrong: reach |
  |---|---|---|---|---|---|---|
  | 4 | 0.82 | 0.84 / **0.96** | 0.16 / **0.01** (0.99) | 0.63 | 0.82 / **0.77** | 0.02 |
  | 6 | 0.77 | 0.77 / 0.99 | 0.23 / 0.00 (0.99) | 0.59 | 0.84 / 0.70 | 0.02 |
  | 8 | 0.70 | 0.71 / 0.99 | 0.29 / 0.01 (0.99) | 0.48 | 0.82 / 0.58 | 0.04 |
  | 12 | 0.64 | 0.65 / 0.99 | 0.35 / 0.02 (0.96) | 0.34 | 0.76 / **0.44** | 0.03 |

  - **(d) Oracle #2 at d = 12:** item 0.647, T_max 0.344, death 0.008. Generic food was eaten in 45% of its T_max
    bouts.
  - **Reading (both mechanisms are real):**
    - **First hearings:** Cam's hunch holds. With the parent in view, reach is 0.96-0.99. Once it leaves the 7x7
      view, ~0.01 (all T_max). The parent leaves the view in 16% (d 4) to 35% (d 12) of demonstrated bouts.
    - **Later hearings:** the head is right in 76-84% of bouts, and the policy acts on a right read (right 0.44-0.77
      vs wrong 0.02-0.04). But acting at RANGE decays: 0.77 at d 4 -> 0.44 at d 12, below the ~0.7 of Cam's first
      branch.
    - The same range decay shows in the ORACLE itself (0.65 at d 12, 34% timeouts). Walking an unseen ray to
      d = 12 within 4d steps is hard for these PPO policies, with or without the code.
  - **By Cam's decision tree:** not the first branch alone (later-hearing reach is < 0.7 at d >= 8 even with a right
    head). It is the second branch, plus a weak oracle reference at d = 12. Reported for Cam's ruling; no runs.

- **CAM RULINGS (Nov 15 ~12:05):**
  - ADOPTED: THE PARENT WAITS (never more than 2 cells ahead of its young; the learner design only).
  - Reconcile training vs eval reach first, then the satiation split; decision tree on both.
  - Afterwards: A2 + the curriculum positive control under the final gate, then one masked seed (+ the waiting
    parent).
  - Seed 1's old-recipe checkpoint is kept, not resumed.
- **RESULT (Nov 15 ~12:06): (2) NO train / eval REACH MISMATCH. The CURRICULUM GATE fires on lucky windows.**
  `docs/data/learner_w2/gate_sat/`.
  - Oracle #2's logged training reach (one iteration per log point) averages **0.63-0.75** in every 1.5M-step
    block, frontier 1 to 22. The evaluator gives ~0.68 over d 1-22. They agree.
  - The gate is checked EVERY iteration on the last 500 closed bouts, only 2-8 iterations' worth (100-300
    correlated bouts per iteration), so it fires on the first lucky window.
  - Laptop replay of oracle #2's training (`port_gate.py`):
    - frontier 1 -> 2 at 2.66M with window mean 0.804, while reach since the start was **0.366**;
    - 2 -> 3 at 5.75M with window 0.800, while reach since the previous increase was **0.665**.
  - **A DEFECT in the curriculum gate (mine; it applies to every W2 run so far):** the frontier records the best lucky
    window, not 80% mastery. The scripted positive control (reach 1.0) could not reveal it. A gate check also needs a
    NEGATIVE control: an agent at ~70% must not pass.
  - The toy gate had the same form (last 500 episodes), but the toy logged reach well above 0.8 at its frontiers.
- **RESULT: (3) SATIATION SPLIT at d = 12: sated abandonment explains only a MINORITY of timeouts.**

  | policy, mode | reach (2nd half) | T_max bouts | ... in which E reached H during the bout | mean E at timeout | HUNGRY-bout reach (E < H until eaten or T_max) |
  |---|---|---|---|---|---|
  | oracle #2 | 0.653 (0.650) | 1327 | **0.26** | 0.590 | **0.716** |
  | pilot, true | 0.495 (0.330) | 1393 | 0.33 | 0.539 | 0.590 |
  | pilot, shuffled | 0.390 (0.198) | 1554 | 0.35 | 0.539 | 0.495 |
  | pilot, wiped | 0.343 (0.142) | 2279 | 0.16 | 0.486 | 0.380 |

  - Most timeouts happen while the agent is still hungry (mean E at timeout 0.49-0.59 < H = 0.7).
  - Hungry-bout reach raises everyone by ~0.06-0.10 and preserves the ordering true > shuffled > wiped.
- **By Cam's tree:**
  - The evaluator does not need fixing, but the GATE is defective.
  - Satiation is not the main cause.
  - So the range decay is a real skill gap, aggravated by a gate that advanced the curriculum before mastery.
  - Reported for Cam's ruling; nothing run.

- **CAM RULINGS (Nov 15 ~12:20):**
  - The gate defect is accepted. Every W2 frontier so far was inflated (oracles #1-2, the twin's replayed schedule,
    the pilot). The toy results stand (their bars were evaluations).
  - **NEW GATE, registered for every W2 run from here:**
    - score = HUNGRY-BOUT REACH (E < H until eaten or T_max; sated bouts count neither way);
    - advance only when TWO CONSECUTIVE NON-OVERLAPPING windows of 2,000 closed hungry bouts each score >= 0.80.
  - **STANDING RULE, upgraded:** every gate is validated with a POSITIVE control (the follower reaches the cap) AND
    a NEGATIVE control (a follower that gives up at random on 30% of bouts, ~0.70 true reach, must never advance).
  - **ORACLE REDO** (laptop): oracle #2's recipe + the new gate; 3e7 steps; predictions first.
    - The learner's bar distance D = the highest frontier the oracle masters, capped at 12.
    - D < 6 -> stop and report.
    - More than ~1.5e7 steps to reach D -> tell Cam before the learner.
  - **TWIN REDO** (laptop): oracle input zeroed, frontier replayed from the new oracle.
  - **LEARNER:** learner_w2_kv.py --head-own-meal + the waiting parent + the new gate; 5e7 steps.
    - Before it: A2 with the waiting parent, an A5 re-audit, predictions.
    - Bar at d = D hidden on 2nd-half hungry-bout reach (>= 0.9x the new oracle's at D, >= shuffled + 30, >= 2x
      shuffled); life >= 1.3x the new twin's, LB > 1.0x.
    - Early stop: frontier not past D/2 by 2.5e7. Seeds 1-3 sequential 2-of-3.

- **IMPLEMENTED + PREDICTIONS (Nov 15 ~12:18, before running):**
  - `w2/gate.py` HonestGate, in port_w2 `--gate honest`. Hungry bout = energy never reached H from the hearing until
    the bout closed (pre-step energy, so the item's own energy does not count).
  - Within an iteration the outcomes are laid out evenly, so window boundaries are unbiased.
  - NEGATIVE control: `--policy follower --giveup 0.3`. A given-up bout (drawn at open) is ignored: v2-best acts and
    never eats the item.
  - The old-gate path is bit-identical (12/12 curve points). Simulated gate: no advance at p 0.70 or 0.78; advances
    at 0.85 and 1.0.
  - Predictions:
    - positive control reaches the cap 24 (p 0.9); negative control never leaves frontier 1 (p 0.95);
    - ORACLE REDO: mastered frontier **D >= 6 p 0.5; D = 12 (cap) p 0.15; D < 6 (stop) p 0.5**;
    - steps to reach D <= 1.5e7: p 0.6.

- **RESULT (Nov 15 ~12:22): HONEST-GATE CONTROLS: BOTH PASS** (port_w2 `--gate honest`, gated, size 0.1, W 32,
  1.5e7 steps; `docs/data/port_w2/honest_gate/`).
  - POSITIVE (scripted follower): 23 advances, **frontier 24 (cap)**; all 47 windows 1.000.
  - NEGATIVE (follower giving up on 30% of bouts): **0 advances, frontier stays 1**; 49 windows, mean 0.703, max
    0.723.
  - Predictions HIT (p 0.9 / 0.95).
- **LAUNCH (Nov 15 ~12:23): ORACLE REDO** on the laptop: `port_w2.py --oracle --hunger-gate --item-size 0.1 --W 32
  --steps 3e7 --gate honest` (comm-toy, seed 0), chunked with exact resume.

- **LEARNER PREP (Nov 15 ~12:35; free; comm-toy cf69d5a, learner_w2_kv.py).**
  - Added `--gate honest` (the same HonestGate as port_w2), `--parent-waits`, and hungry-bout reach (all and 2nd
    half) in training and evaluation.
  - **A2 with the waiting parent: PASS.** Copy-the-parent reaches 100% of demonstrated bouts (mixed 2380, d = 12
    2436, d 1-22 2335).
  - **Waiting-parent check (untrained young, d = 12):** the parent is > 2 cells from its young in **91.4%** of
    demonstration steps without the rule, **17.5% with it**.
    - The rule stops the parent from walking AHEAD. When the young itself wanders away, the parent does not come
      back, so a young that never follows can still lose it.
    - For Cam: keep the literal rule, or add "the parent steps back toward its young when it is > 2 cells away"?
  - **A5 re-audit of the diff:** no new inputs or targets.
    - The waiting rule changes only the scripted parent's motion (a scaffold).
    - The gate's hungry flag (own energy vs H) is used only by the world-side curriculum and the evaluator.
    - **No flags.**

- **RESULT (Nov 15 13:01): ORACLE REDO (honest gate, laptop, 3e7 steps): MASTERS frontier 22, so D = 12 (cap).
  It reached D = 12 at 18.1M steps (> 1.5e7), so per Cam the learner's step budget needs his ruling.**
  `docs/data/port_w2/oracle3/`.
  - Advances: 1 -> 2 at 5.4M; 3 at 10.8M; 4-9 between 13.2M and 15.6M; 10-16 between 17.3M and 19.9M; 17-22 between
    20.4M and 23.2M. Each advance needed two consecutive 2000-hungry-bout windows >= 0.80 (window pairs printed in
    the log).
  - At frontier 22, the last 7M steps' windows are 0.65-0.78, so 23 was never mastered.
  - **Evaluation (learner_w2_kv evaluator, necessity keys):**
    - d = 12: reach 0.803, 2nd half 0.810; **hungry-bout reach 0.861, 2nd half 0.863** (n 1679); mean life 3000.
    - d 1-22 reach by d: 0.98 / 0.97 / 0.87 (d 1-3), 0.79-0.82 (d 4-10), 0.72-0.79 (d 11-22); hungry reach
      overall 0.857.
  - Far better than oracle #2 (0.65 at d = 12): the honest gate held the curriculum until mastery.
  - **Learner bar at D = 12:** 2nd-half hungry-bout reach >= 0.9 x 0.863 = **0.777**, AND >= shuffled + 0.30, AND
    >= 2x shuffled; life >= 1.3x the new twin's. Early stop: frontier not past 6 by 2.5e7.
  - Predictions scored: D >= 6 (p 0.5) HIT; D = 12 (p 0.15) HIT; <= 1.5e7 steps to D (p 0.6) MISSED (18.1M).
- **LAUNCH (13:03): TWIN REDO** (laptop): port_w2 without `--oracle`, frontier replayed from the oracle redo's log,
  3e7 steps; evaluations at d = 12 and d 1-22 follow.

- **CAM RULINGS (Nov 15 ~13:30) + M ("now, keep going overnight", 13:39):**
  - Bar reference 0.863, so the learner needs 2nd-half hungry-bout reach >= 0.777, >= shuffled + 0.30, >= 2x
    shuffled; life >= 1.3x the new twin's (LB > 1.0x).
  - **1e8 steps per seed;** early stop if frontier <= 6 at 5e7 (stop, FAIL, report before the next seed);
    sequential 2-of-3.
  - **Waiting parent + step-back:** the parent steps back toward the young when > 2 cells away, else leads on (never
    more than 2 ahead).
  - The learner launches only after the twin redo's evaluation. Seeds 2-3 are released back to back as 2-of-3
    needs, without waiting for M.
- **CHECKS (Nov 15 ~13:45; comm-toy a06e024):**
  - **Parent distance**, untrained young, d = 12: > 2 cells in **0.0000** of 146,695 demonstration steps (<= 5%:
    PASS; it was 17.5% without the step-back).
  - **A2: 100%** of demonstrated bouts (mixed 2380, d = 12 2436, d 1-22 2335): PASS.
  - **A5 re-audit of the diff:** the step-back changes only the scripted parent's motion (a scaffold). No new inputs
    or targets. No flags.
- **REGISTERED + PREDICTIONS (before seed 1): THE W2 LEARNER, final recipe.**
  - Command: `learner_w2_kv.py --learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator
    --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --steps 1e8 --early-stop-frontier 6 --seed S`;
    seeds 1, 2, 3 (fresh); laptop; queue `learner3/queue.sh`; bar by `docs/data/learner_w2/bar2.py`.
  - Predictions:
    - per seed: early stop p 0.3; frontier reaches 12 p 0.4; **bar PASS p 0.25**;
    - **learner PASS (2-of-3) p 0.15.**
    - The likely failure: the reach criterion (0.777), since the oracle redo itself is 0.86 and the pilot's read
      took ~800k hearings.

- **RESULT (Nov 15 13:38): TWIN REDO** (frontier replayed from the oracle redo, oracle input zeroed, 3e7 steps,
  laptop). `docs/data/port_w2/twin3/`.
  - d = 12: mean life **486**, reach 0.000 (hungry 0.000).
  - Reach by d: 1.00 (d 1), 0.51 (d 2: the diagonal sectors are in view), **0.00 at every d from 3 to 22**.
  - The oracle redo lives 3000, i.e. 6.17x the twin.
  - **The learner's life bar: >= 1.3 x 486 = 632 steps.**
- **LAUNCH (Nov 15 13:44): W2 LEARNER SEED 1** (final recipe; the queue started after the twin's evaluation had
  landed at 13:38). Seeds 2-3 follow by the 2-of-3 rule.

- **CAM (Nov 15 ~14:25):** twin, checks and predictions accepted.
  - Readout without a second round: a checkpoint every 1e7 steps per seed. Per seed: the bar; the frontier curve;
    head on 2nd+ hearings vs cumulative hearings at d = 3 and 12; the pilot-style table at d = 4 / 6 / 8 / 12.
  - If the 2-of-3 fails, the same table for the oracle redo.
  - **Implemented:**
    - `learner3/snap.py` copies each seed's checkpoint at every 1e7 mark (file name = exact steps).
    - **Disclosed:** seed 1 had already passed 1e7 when the watcher started, so its 1e7 mark is MISSED. Its first
      kept snapshot is at 24.4M (labelled the 2e7 mark).
    - The readout tool is `w2/learner_w2_diag2.py`, a copy of the final learner with the pilot splits plus
      hungry-bout variants.

- **RESULT (Nov 15 14:55): W2 LEARNER SEED 1: EARLY-STOPPED, so FAIL. The queue HALTED; seed 2 is not started
  (report first).** `docs/data/learner_w2/final_seed1/`.
  - Training: 5.0e7 steps in 71 min (~11.7k steps/s, kv replay). Honest gate: frontier 1 -> 2 at 10.8M, 3 at
    31.6M; still 3 at 5e7 (<= 6), so stopped.
  - **The read never formed.** Head accuracy on 2nd+ hearings stays at chance (1/8) from 24M to 50M steps:

    | steps | hearings | head 2nd+ (d = 3) | hungry reach (d = 3) | head 2nd+ (d = 12) | hungry reach (d = 12) |
    |---|---|---|---|---|---|
    | 24.4M | 443k | 0.123 | 0.054 | 0.105 | 0.025 |
    | 30.8M | 524k | 0.122 | 0.091 | 0.144 | 0.093 |
    | 40.3M | 650k | 0.128 | 0.113 | 0.118 | 0.104 |
    | 50.0M | 767k | 0.130 | 0.212 | 0.130 | 0.294 |

    (The pilot with privileged labels: 0.27 at 389k hearings, 0.57 at 504k.)
  - **Final weights, d = 3: true = shuffled = wiped** (hungry reach 0.212 / 0.216 / 0.215; later hearings
    0.10 / 0.10 / 0.10). There is no code use.
  - **First hearings:** the parent stays in view in 100% of demonstrated bouts (the step-back works). The young
    still follows only partly: first-hearing reach 0.85 (d 2), 0.64 (d 3), 0.53 (d 4), 0.33 (d 12).
  - **Later hearings:** at d = 2 the head is right 0.60 and reach is then 0.91. That is the VIEW: diagonal d = 2
    items are adjacent at the hearing. At d >= 3 the head is at chance.
  - **Likely mechanism (a hypothesis, not tested):**
    - Under the honest gate the learner sits at frontier 1-3 for the whole run. There, most bouts have the item in
      view, so own-meal labels mostly come from in-view eats that the head can solve from the view.
    - The memory read gets almost no training pressure.
    - The pilot's inflated gate pushed it to d 6-8 early (and it had privileged labels), where only memory
      predicts the sector.
  - My predictions: early stop p 0.3 (it happened); learner PASS p 0.15 (pending).

- **CAM (Nov 16 ~01:00): seed 1 FAIL recorded; the overnight plan.**
  - Noted: ~11.7k steps/s, so 1e8 steps is ~2.4 h, not 4.
  - **The registered 2-of-3 continues:** seed 2 now (same recipe, same early stop). A second FAIL means the
    registered learner FAILS: stop the queue there. If seed 2 passes its early stop, carry on as registered (seed 2
    to 1e8, then seed 3 if needed).
  - **Free analysis while seed 2 runs** (seed 1's and the pilot's snapshots; the running job untouched): own-meal
    labels per distance; MEMORY-ONLY labels = later hearings at d >= 3 with the item not in view at the hearing,
    per 100k hearings; compared with the pilot's privileged labels at d >= 3.
  - **Pre-registered next variant, LOOKAHEAD CURRICULUM** (runs only if the registered learner FAILS; queued
    behind seed 2): each bout, with p = 0.25, d is drawn from frontier+1 .. 12, otherwise from 1 .. frontier. The
    gate scores only in-range bouts (d <= frontier). Everything else unchanged. First both gate controls with
    lookahead on. Early stops: (a) head on 2nd+ hearings at d = 3 < 0.25 at 3e7; (b) frontier <= 6 at 5e7. A 1-seed
    EXPLORE screen; a confirm on fresh seeds needs Cam's go. Predictions first.
  - If the lookahead also fails, Cam will put an observed-meal label to M; not to be built yet. Nothing on Modal.
- **LAUNCH (Nov 16 00:54): W2 LEARNER SEED 2** (the registered recipe, `learner3/run.sh 2`; queue
  `learner3/queue2.sh` starts from 0 pass / 1 fail; a 1e7-step snapshot watcher `snap2.py` from step 0).
- **PREDICTIONS (Nov 16 00:57, before counting; first written as "~01:20", a clock error corrected here): the label count** (`w2/learner_w2_labels.py`, a copy of the
  final learner that loads a training checkpoint and runs 100 rollout iterations, 819k steps, with its weights,
  world state and frontier, no updates; the exact own-meal mask on the same 64-step sequences).
  - By construction a d = 3 item is never in view at the hearing (smoke test: 0 of 121), so at frontier 2 seed 1 has
    NO memory-only bouts at all.
  - Seed 1 (frontier 2-3): memory-only OWN-MEAL labels < 2,000 per 100k hearings (p 0.8).
  - Pilot (frontier 5-8): memory-only PRIVILEGED labels > 20,000 per 100k hearings (p 0.8).
  - The pilot / seed 1 ratio >= 10x (p 0.75). **The hypothesis is wrong if the ratio is < 3x.**
- **IMPLEMENTED + PREDICTIONS (Nov 16 ~01:05, before any lookahead run): THE LOOKAHEAD SCREEN.**
  - `w2/lookahead.py`: one shared sampler for port_w2 (the gate controls) and `w2/learner_w2_la.py` (a copy of
    `learner_w2_kv.py`, which stays untouched while seed 2 runs). With p a bout's d is drawn uniformly from
    frontier+1 .. 12, otherwise from 1 .. frontier with the same key as before. Above frontier 11 there are no
    lookahead bouts. The gate gets only hungry bouts with d <= frontier.
  - Unit test (20k draws x 4): p = 0 is bit-identical to the old sampler at frontiers 1, 3, 6, 11, 12, 15; with
    p = 0.25 the lookahead share is 0.249 and uniform over frontier+1 .. 12, and none at frontier >= 12.
  - `--stop-at 3e7` saves the checkpoint and weights at 3e7 and exits (PAUSE_AT). The queue then evaluates
    d = 3 (head on 2nd+ hearings) and d = 12, counts labels at that checkpoint, and applies early stop (a). Early
    stop (b) is the trainer's own (frontier <= 6 at 5e7).
  - Seed **4** (fresh; outside the registered 1-3). Queue `learner_la/queue_la.sh`: waits for queue2's decision;
    runs only on "DECIDED: FAIL" AND only if both lookahead gate controls passed. 1e7 snapshots by `snap_la.py`.
  - Still to run before it (laptop, after the label count): p = 0 bit-identity (port_w2 against the committed
    `ctl_gu0.json` curve; learner_w2_la against learner_w2_kv on a short run), then the two gate controls.
  - Predictions:
    - controls with lookahead 0.25: positive (scripted follower) reaches 24 (p 0.9); negative (gives up on 30%)
      never advances (p 0.95);
    - the screen: early stop (a) fires (head < 0.25 at d = 3 at 3e7) p 0.55; early stop (b) given it survives (a)
      p 0.3; the read forms (head >= 0.5 at d = 3) p 0.3; frontier reaches 12 p 0.2; **bar PASS p 0.1**.
    - Why low: lookahead bouts at d >= 4 are demonstrated only on a token's first hearing in a life. A later-hearing
      own-meal label at d >= 4 needs the young to find the item without the parent and without a working read, so
      the labels the read needs stay rare at the start (the chicken-and-egg Cam names in item 5).
- **RESULT (Nov 16 01:20): p = 0 IDENTITY + LOOKAHEAD GATE CONTROLS** (`docs/data/learner_w2/lookahead/checks/`).
  - Identity: port_w2 `--lookahead 0` reproduces the committed `ctl_gu0.json` exactly (18/18 curve points, all gate
    windows); learner_w2_la `--lookahead 0` reproduces learner_w2_kv exactly (8/8 curve points, short run, seed 9).
  - NEGATIVE (follower giving up on 30%, lookahead 0.25, 1.5e7): **0 advances, frontier 1**; 39 windows, mean
    0.705, max 0.739; 23% of hungry bouts were lookahead (unscored). PASS (prediction p 0.95 HIT).
  - POSITIVE (scripted follower, lookahead 0.25, 1.5e7): **frontier 20, not 24.** Prediction (reaches 24, p 0.9)
    MISSED. All 38 windows scored 1.000: no window ever failed. The run had 38 windows where the old one had 47,
    because the unscored lookahead bouts (15% of hungry bouts) slow the windows, and each advance needs 2 windows.
    So the shortfall is the step budget (MEASURED: 19 advances = 38 windows / 2), not a gate defect.
  - **Deviation, registered before running:** the positive control is rerun with 3e7 steps (the only change).
    Prediction: reaches 24 (p 0.95). The lookahead queue's `controls_pass` waits for it.
  - **RESULT (Nov 16 01:32): POSITIVE CONTROL at 3e7: frontier 24 (cap)**; all 107 windows 1.000. Prediction
    (p 0.95) HIT. **Both lookahead gate controls PASS**; `controls_pass` written, so the lookahead screen will run
    if the registered learner is decided FAIL.

- **CAM (Nov 16 ~07:30Z = 02:30 EST): rulings on the overnight report.**
  - Label analysis ACCEPTED: two causes, (1) frontier, (2) masking (~20x fewer memory-only labels). The lookahead
    targets (1) only. The positive-control deviation is ACCEPTED as recorded.
  - Queue unchanged: seed 2's 5e7 check decides (frontier <= 6 -> registered learner FAIL, seed 4 lookahead starts
    automatically; > 6 -> seed 2 continues to 1e8).
  - The lookahead's 3e7 pause report adds memory-only own-meal labels per 100k hearings by distance, next to seed 1's
    and the pilot's. **Registered reading: head < 0.25 at d = 3 AND memory-only labels < 10k / 100k -> masking is
    the live cause**, and the lookahead stops at its 3e7 early stop as planned.
  - **M APPROVED the observed-meal label, stage 1 only (07:27Z).** Build now (code + tests, no run): flag
    `--head-observed-meal` (default off). A hearing record also closes when the young SEES the parent eat the called
    item, if it has not eaten it first. The label = the young's own-frame displacement to that cell at that moment.
    The own meal wins if it comes later in the bout; never two labels per record. Own observation only.
    - Checks before any run: (a) unit tests (closes on a seen parent meal; not when unseen; own meal wins; flag off
      bit-identical to learner_w2_kv / learner_w2_la); (b) A5: every new label traceable to a frame where the
      parent's eating is in the young's obs; (c) label yield: memory-only labels per 100k hearings, own-meal vs
      own + observed, by distance. **Registered: if own + observed is still < 10k / 100k at d >= 3 under the
      lookahead curriculum, the flag alone cannot close the gap: report, don't run.**
    - Runs only if the lookahead screen fails, and only on Cam's go: then a 1-seed explore, lookahead + flag, same
      bar, caps and early stops. The flag is dropped at stage 2.
  - Nothing on Modal; guard $41.
- **FOUND IN THE CODE before building (Nov 16 02:30; for Cam):**
  1. **The parent never eats.** It walks to the item and stays on its cell (`NI.step_toward`, then still); the item
     stays for the young. The young sees the parent only as +1 in its 7x7 agent window (`NI.mark_demo`), with no
     eat signal. With the waiting rule, a parent that has stopped looks the same as one standing on the item. The
     item itself is visible only when adjacent.
     - So "sees the parent eat" has no event in the world. The closest event fully in the young's own obs is
       STRICT: the parent stands on the called item's cell AND that cell is adjacent to the young, so the item
       (food channel) and the parent (agent channel) are both in view.
     - A LOOSE reading (the parent on the item cell anywhere in the 7x7 view) uses a fact the young does not
       perceive (that the parent's cell holds the item). A5 would flag it as unperceived world state.
  2. **The parent appears only on a token's FIRST hearing in a life** (`--demo-hearings 1`, registered). A
     memory-only bout is a later hearing by definition, so under the registered recipe the flag adds ZERO
     memory-only labels, at any curriculum. It adds labels only to first-hearing bouts, where the head cannot use
     memory (no record of that token yet). It would also put correct displacements into those first records.
     - The existing `--demo-hearings K` (K > 1) would put the parent on later hearings too. The head is labelled at
       the hearing step, before the parent has moved, so those bouts still need memory for the head. That is a
       scaffold change for Cam to rule on.
  - **PREDICTIONS (before counting)** for the yield count (`learner_w2_labels.py`, extended additively; seed 1 and
    seed 2 final checkpoints; K = 1 and K = 3; lookahead 0 and 0.25):
    - K = 1: observed-only memory-only bouts = 0 exactly (structural, p 0.99). The positive control for the
      counter: observed-only FIRST-hearing bouts > 0 (p 0.95).
    - K = 3, lookahead 0.25, STRICT: own + observed memory-only < 10k / 100k (p 0.7). A strict event needs the young
      adjacent to the item, where it mostly eats it itself.
    - K = 3, LOOSE: > 10k / 100k (p 0.5).
- **RESULT (Nov 16 02:42): W2 LEARNER SEED 2: EARLY-STOPPED, so FAIL** (frontier 1 -> 2 at 26.1M, 3 at 41.8M; 3 at
  5e7). **THE REGISTERED W2 LEARNER IS DECIDED FAIL (0 pass, 2 fail; seed 3 not run).** My prediction (learner PASS
  p 0.15) did not come true. The queue then started the LOOKAHEAD screen (seed 4) at 02:42:52, as registered.
- **BUILT + CHECKED (Nov 16 ~03:00): the observed-meal flag** (comm-toy 5571918; `docs/data/learner_w2/observed_meal/`;
  no training run).
  - `w2/observed_meal.py` + `w2/learner_w2_obs.py` (a copy of learner_w2_la, which seed 4 is running), flag
    `--head-observed-meal`. Event = STRICT (see the finding above). Displacement = the young's inborn path
    integration from the hearing place (the same source as an own-meal record) + the parent's offset in its view.
    The choice is made at the bout close; own meal wins; one record and one label per bout; the observed record's
    bit = 1 (for Cam to confirm).
  - (a) **Unit tests: 18/18 PASS** (`w2/test_observed_meal.py`): sector of the observed displacement = the named
    sector in 12,288 placements (d 1-24); closes on a seen parent meal; not when the parent is on the item 2 cells
    away (in the 7x7 view, item not visible), not adjacent-but-off-item, not unshown; own meal wins; T_max and
    death unlabelled; with no observed closes the mask equals own_meal_mask exactly. Negative control: two
    deliberately broken versions (LOOSE event; own meal not winning) each fail their test.
  - **Flag off = bit-identical:** learner_w2_obs vs learner_w2_la at lookahead 0 and 0.25 (8/8 curve points and
    all gate windows each; 997 lookahead bouts exercised), and vs learner_w2_kv at lookahead 0.
  - (b) **A5 audit: PASS** (`w2/a5_audit_observed_meal.py`; a flag-on run, lookahead 0.25, seed 1's weights,
    3.3e5 steps). In all 1,073 event frames the parent is on the item's cell, adjacent to the young, with its mark
    in the young's agent window and the item in its food channel: all four in the young's own obs. All 15 observed
    records have displacement = item - hearing place and sector = the named sector; 0 target mismatches. The
    labels' other input, the displacement from the hearing place, is the inborn path integration the own-meal
    record already uses (an approved scaffold), not a new input.
  - Early yield signal (this short run at frontier 1): 15 observed labels vs ~2,600 own-meal labels. A young next to
    the item mostly eats it itself, so the STRICT event rarely adds a label. The yield count (c) follows.

- **CAM (Nov 16 ~08:05Z = 03:05 EST): rulings.**
  - Registered W2 learner FAIL recorded; seed 3 does not run.
  - Seed 4 at the 3e7 pause, head on 2nd+ hearings at d = 3: >= 0.5 -> continue to the 5e7 check, then the 1e8 bar
    (a confirm needs Cam's go); 0.25-0.5 -> continue to the 5e7 early stop; < 0.25 -> STOP.
  - Observed-meal flag ACCEPTED; STRICT only (LOOSE is an A5 violation, never built). Ate bit = 1 CONFIRMED ("the
    called item was located at this displacement"). The flag stays OFF; code kept; no run.
  - **`--demo-hearings K > 1` is Cam's ruling** (a scaffold parameter under M's approved copying trait): the head is
    labelled at the hearing step, before the parent moves, so on hearings 2..K the head needs memory while the young
    can still solve the bout by following and earn an own-meal label.
  - Free counts at K = 1/2/3 x lookahead 0/0.25: (a) own-meal labels per 100k hearings on hearings >= 2 with the
    item unseen at the hearing step, by distance; (b) share of hearings with index > K (what the bar can score);
    (c) LEAK CHECK: on demo hearings 2..K, a counting decoder of the item's sector from the parent's mark in the
    young's view at the hearing step must be <= chance + 0.05, else K > 1 is void.
  - **NEXT SCREEN** (lookahead 0.25 + `--demo-hearings 3`, observed flag off, 1 seed, explore) runs automatically
    only if: seed 4 stops at 3e7 or 5e7; 4a >= 10k / 100k at K = 3, lookahead 0.25; 4c passes. The gate and bar score
    ONLY hearings with index > K; both gate controls are rerun under that scoring first. Bar unchanged on those
    hearings. Early stops: head on hearings > K at d = 3 < 0.25 at 3e7; frontier <= 6 at 5e7. p(pass) and the
    expected label rate are registered before launch. If 4a misses or 4c fails: report and stop.
  - Laptop: one job at a time (training) under M's overnight grant; the free analyses run one after another
    beside it. Nothing on Modal.
- **MY READING, registered before counting:**
  - 4a's 10k threshold is applied to d >= 3 (the memory-only definition of Nov 16 01:00). The all-unseen sum
    (d = 2 off-diagonal included) is also reported.
  - The 4a decision uses the mean over the seed 1 and seed 2 final checkpoints. Caveat: these policies were trained
    at K = 1, frontier 3. Seed 4's pause checkpoint is reported next to them.
  - **4c by construction:** at the hearing step the parent stands on the young's own cell (it appears at the
    hearing place, where the young is, and has not moved yet). Its mark is always at the centre of the young's
    window, so a decoder from it can only reach chance. Predicted: 4c accuracy <= chance + 0.02 (p 0.95), both
    for a decoder on the parent's offset and for one on the full 7x7 agent-window pattern (other agents
    included), held out.
  - Predictions: (a) at K = 3, lookahead 0.25, d >= 3: >= 10k / 100k p 0.45; (b) share of hearings with
    index > 3 at frontier 3: 0.4-0.7 (p 0.6).
- **INCIDENT (Nov 16 ~03:10): the app was quit; every job I had started was killed**, including the spend guard.
  - Seed 4 at 5,242,880 steps; its checkpoint (atomic saves) loads and resumed exactly. The readout / yield
    analysis queue had produced nothing durable and was restarted from the start.
  - **The guard was down ~2 minutes** (last heartbeat 03:10, restarted 03:12 with the documented command at CAP $41;
    metered $35.33; nothing was running on Modal).
  - All jobs now run detached in their own sessions (`<scratchpad>/detach.py`: fork + setsid), so an app quit no
    longer kills them: the guard (pid 36792), seed 4's queue, the watchers and the analysis queues.
  - My half-done K-screen copy had not been written; it was rebuilt (below).
- **IMPLEMENTED (Nov 16 ~03:15; comm-toy 13def74; first written as "~03:25", corrected), not yet run: THE K-SCREEN.**
  - `w2/learner_w2_k.py`, a copy of learner_w2_la (which seed 4 is running), adds two flags:
    - `--score-after K`: the gate, the hungry-bout reach (training and evaluation, so the bar's
      `hungry_reach_2nd_half` and per-world counts) and `head_acc_gtK` score only bouts whose hearing index is > K.
      Life is unrestricted. K = 0 scores every bout.
    - `--giveup p`: the negative gate control, as in port_w2.
  - The launch condition script (`learner_k/conditions.py`) uses the readings registered above.
    4c passes only if both held-out decoders are <= chance + 0.05 at K = 2 and 3, for seeds 1 and 2, at lookahead 0
    and 0.25, AND the positive-control decoder (the parent's offset 2 steps into the bout) is > chance + 0.2.
  - The queue (`learner_k/queue_k.sh`) also waits for the K gate controls (`checks/summary.json`) and for my
    registration file, written only after the expected label rate below is filled in from 4a.
  - Seed **5** (fresh). Early stops as Cam ruled (head on hearings > 3 at d = 3 < 0.25 at 3e7; frontier <= 6 at
    5e7). Bar: `bar2.py` unchanged, fed the restricted fields.
  - Gate controls, registered before running: K = 0 identity vs learner_w2_la (lookahead 0.25, seed 9, 3.3e5);
    POSITIVE = scripted follower with `--demo-hearings 3 --score-after 3`, lookahead 0.25, 6e7 steps, reaches 24
    (p 0.8; the budget is the risk, since only hearings > 3 fill windows); NEGATIVE = the same with `--giveup 0.3`,
    3e7 steps, never advances (p 0.95).
  - **Predictions for the K-screen** (if it launches): early stop (a) fires p 0.45; the read forms (head on
    hearings > 3 at d = 3 >= 0.5) p 0.3; frontier reaches 12 p 0.25; **bar PASS p 0.12**. Expected label rate: to
    be registered from 4a before launch.

- **CAM (Nov 16 ~08:25Z = 03:25 EST): rulings.**
  - Incident recovery accepted; the handoff must say how to list and stop every detached job, guard last. Done:
    `scripts/laptop_jobs.sh`.
  - 4c PASS by construction; decoder validated. Extra check: is the head trained AND read only at the hearing step?
  - 4a: the 10k bar must hold on the AVERAGE and on at least ONE seed; per-seed values reported. Implemented in
    `conditions.py`.
  - K identity reference = seed 4's config (`--demo-hearings 1`, all bouts scored); already the queued check
    (learner_w2_k `--score-after 0`, lookahead 0.25, vs learner_w2_la on the same short run).
  - **Positive-control fallback, pre-registered:** 24 by 6e7 = normal pass; not 24 but mastered >= 13 = PASS as a
    recorded deviation; mastered < 13 = gate defect, no launch. "Mastered" = the last frontier the gate passed
    (final frontier - 1 below the cap). Implemented in `conditions.py`.
  - Eval power: the D = 12 bar eval must have >= 2000 2nd-half hungry bouts with index > K for the learner AND the
    shuffled control. `run_k.sh` lengthens the eval (6000, 12000, 24000 steps per world) until both hold, and
    logs the count.
- **RESULT (Nov 16 ~03:21; first written as "03:35", a clock error corrected here): HEAD CHECK (Cam item 2), from the code.**
  - LABEL: hearing step only. The cross-entropy is masked by `bt["hear"]` = the own-meal mask over
    `hear_now = item act & t == 0`. No head label ever comes from a later step.
  - APPLIED: at EVERY step. In `EpAgentDev._head` the head's softmax is a policy input (`feat = [y2,
    softmax(hl)]`, no stop_gradient), as registered since Nov 15 ("whose softmax feeds the policy").
    - So the head is read at later steps, including steps of demo bouts where the parent's offset is
      informative, and PPO's gradient reaches the head layer and the memory read at every step.
    - The hearing-step label cannot leak: the parent's offset there is (0, 0). But the head's weights are also
      shaped by policy gradient at later steps, where a head that tracks the parent helps the policy follow.
    - This is the "report before launch" case. **I am holding the K-screen launch for Cam's ruling** (I don't
      write `k_registered`). Seed 4 is unaffected: K = 1 has no demo later hearings.
- **CAM (Nov 16 ~08:30Z): STOP-LOSS, declared before any result.** The lookahead screen and the K-screen are the
  LAST single-tweak screens on this recipe. If both fail: no third tweak; a TOY -> W2 BISECTION instead, starting
  from toy screen 2. Plan written, no runs: **`docs/TOY_W2_BISECT.md`** (13 differences, each with a switch in the
  toy and a read-cost guess; ranked; bisection order; a READ FORMS criterion registered there).
  - Top of the ranking:
    1. hearings per step and per life, with memory-wiping deaths: W2 has ~5-45 hearings per life vs 64 in the toy;
    2. what one item is worth: ~0.4 reward in W2 vs 1.8 in the toy;
    3. the honest gate;
    4. terminal bout ends;
    5. the network (navigator prior + zero-initialised side head).
  - Also from the code: the toy's frontier reached 12 by 5-6M steps (screen 2, seeds 8 / 10 / 12); W2's seeds
    reached 3 only at 31.6M and 41.8M.
- **CORRECTION (Nov 16 03:27): three timestamps written ahead of the clock again** (the K-screen entry, the head
  check, and the handoff's pause test). They are fixed above against the git commit times (13def74 03:15, 486eac3
  03:22). The same error class as Nov 15 and Nov 16 00:57. From now on I take every time I write from `date`, not
  from memory.

- **CAM (Nov 16 ~08:40Z): rulings.** The head path is NOT a leak (the parent's position is in the young's own obs; A5
  clean); the K-screen may launch once its other conditions hold. If it runs: head accuracy at d = 3 and 12 split
  by hearing index (1 / 2..K / > K) at every pause; only > K counts; report if 2..K beats > K by more than 0.3 at
  3e7; no stop-gradient change. TOY_W2_BISECT.md accepted. Timestamps from `date`. laptop_jobs.sh accepted.

- **RESULT (Nov 16 04:24): LOOKAHEAD SCREEN (seed 4): EARLY STOP (a) at 3e7 -> STOP.** `docs/data/learner_w2/lookahead/seed4/`.
  - Frontier 1 -> 2 at 1.7M, 3 at 28.0M; paused at 30,007,296.
  - Head on 2nd+ hearings at d = 3: **0.120** (< 0.25); at d = 12: 0.106. First hearings 0.13-0.14.
  - Hungry reach 0.106 (d = 3), 0.258 (d = 12).
  - Predictions: early stop (a) p 0.55 HIT; read forms p 0.3 (no).
  - **The 3e7 label count (Cam 07:30Z item 4). Disclosed defect:** `run_la.sh` called the counter without
    `--lookahead 0.25` (the flag did not exist when I wrote it), so its pause count measured the in-range
    curriculum only (`s4_3e7_labels.json`: 115 per 100k). Rerun with the training mix at 05:00
    (`s4_3e7_labels_la25.json`):

    | run | frontier | memory-only bouts (d >= 3) / 100k hearings | memory-only OWN-MEAL labels / 100k | own-meal share |
    |---|---|---|---|---|
    | pilot (privileged), 16-50M | 5-8 | 51-60k | (privileged: all of them) | 0.36-0.53 |
    | seed 1, 40-50M | 3 | 26-28k | 1,667-2,705 | 0.06-0.10 |
    | **seed 4 (lookahead), 30M** | 3 | **44.5k** (d 4-12 ~500 each) | **109** | **0.002** |

  - **Registered reading (Cam 07:30Z): head < 0.25 at d = 3 AND memory-only labels < 10k / 100k -> MASKING is
    the live cause.** Both hold (0.120; 109).
    - Lookahead did raise the supply of memory-only bouts (44.5k vs 26-28k: cause (1) addressed).
    - But the young solves almost none of them without the parent, so own-meal masking leaves ~0.2%.

- **RESULT (Nov 16 ~05:00): Cam 08:05Z free counts (a) / (b) / (c)** (`docs/data/learner_w2/k_counts/`; seed 1 and
  seed 2 final checkpoints, 100 iterations each; the training mask).
  - **(a) memory-only own-meal labels per 100k hearings (d >= 3):**

    | K | lookahead | seed 1 | seed 2 |
    |---|---|---|---|
    | 1 | 0 | 2,705 | 3,023 |
    | 1 | 0.25 | 2,172 | 3,224 |
    | 2 | 0 | 6,108 | 5,379 |
    | 2 | 0.25 | 5,642 | 5,362 |
    | 3 | 0 | 8,622 | 6,763 |
    | **3** | **0.25** | **8,596** | **7,586** |

    - **K = 3, lookahead 0.25: mean 8,091 < 10k, and neither seed reaches 10k. 4a MISSES** (Cam 08:25Z: the
      average AND at least one seed). Prediction (>= 10k p 0.45): no.
    - Where K helps, it is almost all on DEMO hearings 2..K (following earns the label). For example seed 1, K = 3,
      lookahead 0.25: d = 3 568 labels, 458 of them on demo hearings; at d >= 4 nearly all are demo.
  - **(b) share of hearings with index > K:** K = 1 0.78-0.81; K = 2 0.55-0.64; K = 3 0.40-0.48. Prediction
    (0.4-0.7 at K = 3, p 0.6): HIT.
  - **(c) leak check: PASS.** At every demo hearing 2..K the parent's offset is (0, 0) (all-zero True in all 8
    runs). Held-out decoders: offset 0.107-0.128 and agent window 0.112-0.126, against chance 0.132-0.143 (none
    above chance). The positive control (offset 2 steps in) reaches 0.61-0.74 against chance 0.14-0.16.
    Prediction HIT.
  - The observed-meal yield (STRICT, bout level): 0 at K = 1 (structural); 72-536 per 100k at K = 2-3. LOOSE (an A5
    violation, never built): 804-2,639.
- **RESULT (Nov 16 ~04:50): K-screen gate controls: PASS** (`docs/data/learner_w2/k_screen_checks/`). Identity
  (`--score-after 0` = learner_w2_la, 8/8). POSITIVE (follower, K = 3, scoring index > 3, lookahead 0.25, 6e7):
  frontier **24**, all 142 windows 1.000 (normal pass; prediction p 0.8 HIT). NEGATIVE (give-up 0.3, 3e7): **0
  advances**, 98 windows, mean 0.699, max 0.722 (prediction HIT).
- **DECISION (Nov 16 05:01, by Cam's 08:05Z item 5): THE K-SCREEN DOES NOT LAUNCH.** `conditions.json`: seed 4
  stopped yes; 4a no (8,091 mean; 8,596 / 7,586); 4c yes; controls yes. "If 4a misses 10k at K = 3: report and
  stop; I rethink." `learner_k/stop` written; `k_registered` was never written. The bisection does NOT start: it
  needs both screens to have FAILED, and the K-screen did not run. That is for Cam.
- **RESULT: seed 2 readout** (`docs/data/learner_w2/final_seed2/`). Same picture as seed 1: head on 2nd+ hearings
  0.120-0.125 (d = 3) and 0.115-0.141 (d = 12) from 10M to 50M (344k -> 881k hearings). Final weights, d = 3:
  true / shuffled / wiped hungry reach 0.177 / 0.173 / 0.165. First-hearing reach 0.80 (d 2), 0.41 (d 3), 0.34
  (d 4), 0.17 (d 12), with the parent kept in view in 100% of demonstrated bouts.
- **RESULT: the oracle-redo table** (Cam 14:25: the 2-of-3 failed) (`docs/data/learner_w2/oracle_redo_table/`).
  Hungry reach 0.852 / 0.859 / 0.855 / 0.861 at d = 4 / 6 / 8 / 12 (2nd half 0.871 / 0.863 / 0.862 / 0.863); life
  3000 at every d. The oracle does not fall with distance. The learners' first-hearing reach falls 0.41 -> 0.17
  from d 3 to 12 (seed 2).
  - **Note for the eval-power rule:** the oracle's own d = 12 reference has only 1,679 2nd-half hungry bouts at the
    default eval length, below the 2,000 now required of the learner.

- **CAM (Nov 16 ~10:15Z): rulings.** Seed 4 FAIL; the K-screen FAIL by its precondition. **THE STOP-LOSS HAS FIRED.**
  - Diagnosis accepted, a BOOTSTRAP LOOP: a label needs a solved memory-only bout, and solving one needs a read.
    Supply is not the limit; yield is.
  - Bisection starts, step 0 only: toy screen 2 exactly as it was, 1 seed, plus one free count: memory-only own-meal
    labels per 100k hearings BEFORE take-off.
    - Cam's registered prediction: toy yield >= 100x W2's 109 (toy search solves memory-only episodes without a
      read).
    - If the toy's pre-take-off yield is < 10x W2's, the diagnosis is wrong: report, and the order stands.
  - CROSS-HEARING RELABEL `--head-relabel-token`: build as a flag (spec in the ruling), checks (a) unit tests +
    flag-off identity, (b) A5, (c) yield >= 30k / 100k on the average AND >= 1 seed.
  - Oracle d = 12 reference: lengthen to >= 2000 2nd-half hungry bouts (after step 0).
- **CAM (Nov 16 ~10:50Z): M APPROVED the cross-hearing relabel, stage 1 only.** If (a)-(c) pass, the relabel
  screen launches automatically after step 0: seed 4 config + relabel, new seed, 1-seed explore; early stops as
  ruled; bar unchanged; head split by hearing index at every pause; p(pass) and p(read forms) registered first. If
  (c) misses: report, don't run. The flag is dropped at stage 2.
- **REGISTERED + PREDICTIONS (Nov 16 05:48 from `date`; first typed as 05:50, corrected; before launch): BISECTION STEP 0.**
  - Command = toy screen 2 seed 8 exactly (every flag from its committed cfg, chunked 480 s with exact resume),
    plus `--count-labels`. That flag is logging only: two extra rollout outputs (the episode's d; food in view),
    counted per curve interval, with no effect on the rollout, the update or the curriculum.
    **Identity check:** every curve field other than wall time must equal the committed
    `screen2_sharedtok/L2e_B_s8_train.json`, point by point.
  - Then the toy evals at d = 3 and d = 12 (modes 0, 3, 4; 9000 episodes, as screen 2). READ FORMS (as in
    TOY_W2_BISECT.md) = head on 2nd+ hearings at d = 3 >= 0.5.
  - Count definitions:
    - toy hearing = an episode's first step;
    - MEMORY-ONLY = a later hearing of the token in this life, at d >= 3, food not in view;
    - label = the head's own-meal, hearing-step mask, exactly as trained.
  - "BEFORE TAKE-OFF", registered now: (i) PRIMARY = before the head's training-batch accuracy on later hearings
    first exceeds 0.25 (2x chance, the read's onset), summed over curve intervals; (ii) also by frontier band, and
    up to frontier 24 (the record's take-off definition).
  - Predictions:
    - step 0 reproduces the committed curve exactly (p 0.85; a JAX or BLAS difference is the risk);
    - READ FORMS (p 0.95);
    - pre-onset memory-only label yield >= 10.9k / 100k, Cam's 100x (p 0.45); >= 1.09k, 10x (p 0.9).
  - LAUNCH 05:48 (detached, `<scratchpad>/bisect/step0/`). **Identity check, partial: 28/28 curve points identical
    to the committed run through 2.3M steps.**
- **BUILT + CHECKED (Nov 16 06:01 from `date`): `--head-relabel-token`** (comm-toy b3fffe8; `docs/data/learner_w2/relabel_checks/`).
  - `w2/relabel.py` + `w2/learner_w2_rl.py` (a copy of learner_w2_la).
    - Inputs: the hearing mask, the heard token from the young's own input (`x[100:108]`), its record buffer at
      the sequence start, the records it writes, and its deaths.
    - Target = the sector of the most recent solved record of that token before the hearing, else the earliest
      solved one at or after it, before a death, within the 64-step sequence; masked otherwise.
  - (a) **Unit tests 11/11** (`w2/test_relabel.py`): masked when unsolved; most recent wins; earliest later; both
    death boundaries; start-of-sequence ring order and wrap; same-step write = 'later'; the signature has no code
    table or item sector. Three broken versions (no death wipe; oldest instead of most recent; no solved check)
    each fail a test.
    - **Flag off = learner_w2_la on seed 4's config: 8/8 curve points identical.** Flag-on training smoke run:
      clean, 0 disagreements.
  - (b) **A5: PASS.** Label = true sector on 10,255/10,255 (seed 1), 8,348/8,348 (seed 2) and 18,402/18,402 (seed 4)
    relabelled hearings (1.0000). 0 disagreements among 31,366 earlier-sourced labels. The label path cannot read
    the code table (not an input).
  - (c) **Yield** (lookahead 0.25, the training mix; 100 iterations per checkpoint): memory-only RELABEL labels per
    100k hearings (d >= 3) = **36,212 (seed 1), 34,335 (seed 2), 40,774 (seed 4); mean 37,107 >= 30k, and all three
    >= 30k. PASS.** The own-meal mask on the same checkpoints: 2,172 / 3,224 / 109. The relabel labels cover d 4-12
    evenly (~170-500 per d), close to the pilot's privileged 51-60k.
- **REGISTERED + PREDICTIONS (Nov 16 06:01 from `date`, before launch): THE RELABEL SCREEN.**
  - Seed **6** (fresh); seed 4's config + `--head-relabel-token`; `learner_rl/run_rl.sh`. Same early stops:
    (a) head on 2nd+ hearings at d = 3 < 0.25 at 3e7; (b) frontier <= 6 at 5e7.
  - Bar unchanged (bar2.py at D = 12, 1e8), against the LENGTHENED oracle reference `oracle3/eval_d12_long.json`
    (>= 2000 2nd-half hungry bouts; it must first reproduce the committed eval exactly). The learner's eval is
    lengthened until the true and shuffled modes each have >= 2000.
  - At every pause: head at d = 3 and d = 12 split by hearing index. At K = 1 that is index 1 vs >= 2 (no 2..K
    band).
  - Launches automatically after bisection step 0 and the oracle eval (`queue_rl.sh`, `relabel/conditions.json`
    LAUNCH true).
  - Expected label rate: ~37k memory-only labels per 100k hearings once the young is at frontier 3 (the
    checkpoints above); less before that.
  - **p(read forms: head on 2nd+ hearings at d = 3 >= 0.5) = 0.6; p(early stop (a)) = 0.3; p(frontier reaches 12)
    = 0.35; p(bar PASS) = 0.2.**
    - Why the bar stays low: the pilot, with a working read, still lost reach with distance (0.33 at d = 12), and
      the bar needs 0.777.
- **RESULT, partial (Nov 16 06:03 from `date`; first typed 06:05, corrected): BISECTION STEP 0 label counts** (the run is still going; the
  early intervals are final; identical to the committed run 152/152 through 12.5M; take-off, i.e. frontier 24, as
  in the original).
  - **My registered PRIMARY "before take-off" window FAILS AS DEFINED.** The onset (training-batch head accuracy on
    later hearings > 0.25) fires at the FIRST interval (0.407 at frontier 1). The reason: at d 1-2 the item is in
    view at the hearing, so that accuracy measures the view, not the read. The window before the onset is empty.
    A flaw in my definition; not redefined after the data.
  - The registered secondary measures (memory-only own-meal labels per 100k hearings, the training mask):
    - frontier band 3-4: **10,264 (94x W2's 109)**; 5-8: 29,177; 9-12: 36,289; 13-24: 33,098;
    - **up to take-off (frontier < 24): 28,169 (258x)**;
    - the first intervals at frontier 3 (0.16-0.41M steps): 1,167 -> 9,441.
  - **The direct comparison: the young SOLVES memory-only bouts.** Own-meal share of memory-only bouts at frontier
    3: toy **0.19-0.32** (from its first interval); W2 seed 1 0.06-0.10; W2 seed 4 0.002.
  - Cam's falsification line (< 10x -> the diagnosis is wrong) is not met on any working measure. His 100x holds up
    to take-off, and narrowly misses (94x) in the frontier 3-4 band.
  - **Caveat:** these counts cannot separate "search without a read" from "an early read".
- **REGISTERED (Nov 16 06:03 from `date`, before running): the separating test** (light, after step 0 finishes).
  - Rerun step 0 (it reproduces exactly) to 2.5e5 steps (frontier 3 was reached at 0.2M) and save the weights.
  - Toy eval at d = 3, modes 0 (true) / 4 (memory wiped) / 3 (shuffled), 9000 episodes.
  - If true ~ wiped (within 0.05), the young solves memory-only bouts by SEARCH, not by a read.
  - Prediction: true ~ wiped within 0.05, with reach >= 0.15 (p 0.7); head on 2nd+ hearings at d = 3 < 0.3 (p 0.7).
- **RESULT (Nov 16 06:09 from `date`): BISECTION STEP 0 = POSITIVE CONTROL PASS, EXACT REPRODUCTION.**
  `docs/data/toy_grid/bisect/step0/`.
  - The training curve is identical to the committed screen 2 seed 8 run: **244/244 points**; frontier 24 (take-off).
    The d = 12 evaluation is identical to the committed one, number for number.
  - **READ FORMS: PASS** (head on 2nd+ hearings at d = 3 = 0.900; d = 12 0.972).
    - d = 3 second half true / shuffled / wiped: 0.844 / 0.031 / 0.134.
    - d = 12: 0.999 / 0.020 / 0.053.
  - Label counts as in the 06:03 entry (final): frontier 3-4 band 10,264 / 100k (94x W2's 109); up to take-off
    28,169 (258x). Prediction "reproduces exactly" (p 0.85) HIT; READ FORMS (p 0.95) HIT.
- **RESULT (Nov 16 06:09): THE SEPARATING TEST** (the same run to 2.5e5 steps, frontier 3; identical curve 3/3).
  - d = 3, 9000 episodes: reach **true 0.324 / memory wiped 0.321 / shuffled 0.314**. Head on 2nd+ hearings
    **0.114** (chance), first 0.110.
  - **So the toy young solves ~32% of d = 3 bouts by SEARCH, with no read**: wiping the memory changes nothing, and
    the head is at chance. Those solved bouts give the own-meal labels (own-meal share of memory-only bouts
    0.19-0.32 at frontier 3) that bootstrap the read.
  - W2 at the same frontier: seed 1 solves 6-10% of memory-only bouts, seed 4 0.2%.
  - Predictions: true ~ wiped within 0.05 with reach >= 0.15 (p 0.7) HIT; head < 0.3 (p 0.7) HIT.
  - **Cam's bootstrap-loop diagnosis is supported (MEASURED):** the loop closes in the toy because search alone
    solves memory-only bouts often enough. In W2 it does not.
    - Which W2 difference cuts the search yield is exactly what bisection steps 1+ would locate. From the ranking
      (CONJECTURED): the hearing structure (#1), the item's worth (#2) and generic food (#6).
- **RESULT (Nov 16 06:10): THE ORACLE'S d = 12 REFERENCE, LENGTHENED** (Cam 10:15Z item 5; `docs/data/learner_w2/oracle_redo_long/`).
  - Reproduction at the default 3000 steps: identical to the committed eval (every field, every world).
  - At 6000 steps: 2nd-half hungry reach **0.8612 over 2,818 bouts** (>= 2000; the committed 0.8630 over 1,679). The
    learner's reach bar becomes 0.9 x 0.8612 = **0.775**.
- **DEFECT FOUND AND FIXED BEFORE USE (Nov 16 06:12): lengthened evals corrupt the LIFE criterion.**
  - The evaluator counts lives as N + deaths - old-age deaths. That assumes an old-age death can only fall on the
    final step, which is false once eval_steps > A_max = 3000. The 6000-step oracle eval reports mean life 6000.
  - Shown on seed 2's weights: bar2.py fed a 6000-step eval gives life 1,347 (ratio 2.77) against the correct
    1,046 (2.15).
  - Fix: `bar3.py` takes the REACH criteria (true, shuffled, 2x) from the lengthened eval and the LIFE criterion from
    the default 3000-step eval (as registered, and as the twin's reference was made). Thresholds unchanged.
    - Check: given the same default file for both, bar3 equals bar2 on every shared output (seed 2's weights).
  - The K-screen's `run_k.sh` has the same lengthening loop, but it never ran; fix it before any use.
- **INCIDENT (Nov 16 06:17 from `date`): TWO relabel trainings on one checkpoint, stopped; seed 6 restarts from 0.**
  - The relabel queue launched at 06:10:44, seconds before I stopped it to fix `run_rl.sh`. Killing the queue did
    not kill its child `run_rl.sh`, which kept training. My restarted queue launched a second copy at 06:16:15.
  - Both were stopped at 06:17, at ~2.6M steps. They had computed the same trajectory (exact resume, identical
    curve lines), but I don't build on a checkpoint two processes wrote to. The first copy was also executing a
    script file I had just edited.
  - The files were moved to `learner_rl/aborted_0610/` (no deletion). Seed 6 restarts from step 0 with the
    corrected `run_rl.sh` (bar3). Nothing had been read but the frontier (2 at ~2M).
  - Lesson: to stop a queue, stop its whole process group (`scripts/laptop_jobs.sh stop` does), and check that no
    child survives before editing what it runs.
- **LAUNCH (Nov 16 06:18:01 from `queue_rl.out`): THE RELABEL SCREEN, seed 6, from step 0** (one process group,
  checked). Registered as at 06:01, with the bar now computed by bar3.py against the lengthened oracle reference
  (need 0.775).
- **CAM RULINGS (received Nov 16 07:31:35 EST, stamped by `scripts/stamp.sh`; Cam's own message time ~12:30Z) on Will's report of
  the step 0 / relabel results.**
  - Bisection step 0: PASS; the diagnosis is CONFIRMED by the separating test. Cam's 100x: holds up to take-off
    (258x), MISSES in the frontier 3-4 band (94x), recorded as a partial miss. Onset-metric disclosure accepted, not
    redefined. Further bisection steps ON HOLD; the relabel screen decides.
  - Oracle reference 0.861 over 2,818 bouts (learner reach bar 0.775) and bar3.py accepted. run_k.sh: fix or retire.
  - Relabel (a)/(b)/(c) PASS accepted; seed 6 (restarted from 0) is the registered screen. Incident accepted; the
    process-group lesson goes into the handoff; the moved-aside files are never used.
  - At the 3e7 pause: head split by hearing index (1 / later) at d = 3 and 12, frontier, reach by d, relabel yield on
    its own training mix. Registered decision (head = later hearings at d = 3): >= 0.5 continue to 5e7 then the 1e8
    bar (fresh-seed confirm needs Cam's go); 0.25-0.5 continue to the 5e7 early stop; < 0.25 STOP and report. Read
    forms but frontier <= 6 at 5e7: report reach given head right vs wrong at d = 4/6/8/12 (the pilot table).
  - Protocol times are written only by a helper that inserts `date` itself. Modal nothing; guard $41.
- **DONE on those rulings (Nov 16 07:31:35 EST).**
  - `scripts/stamp.sh FILE ANCHOR_REGEX [--log-times] < entry`: replaces @NOW (with a trailing @) by `date` at
    insertion; the anchor must match exactly one line; an entry without the placeholder, or with a typed hh:mm, is
    refused (--log-times allows times copied from a named log or message). Tested: one insert, one append, and the
    three refusals (typed time, no placeholder, two-line anchor) each refused with nothing written.
  - `learner_k/run_k.sh` and `queue_k.sh` RETIRED: renamed `*.RETIRED`, and line 2 of each exits 3 with a message
    (checked: rc 3). No K-screen process exists.
  - The protocol entries of the step 0 / relabel report are all present: the separating test (registration and
    result), step 0 result, oracle lengthening, the life-count defect, the incident, the seed 6 launch.
- **RESULT (entry stamped Nov 16 07:31:51 EST): THE RELABEL SCREEN, seed 6, 3e7 PAUSE** (PAUSE_AT 30,007,296 steps; frontier
  **3**). `learner_rl/s6_3e7_d3.json`, `s6_3e7_d12.json`, `s6_3e7_labels.json`.
  - **Head, split by hearing index** (the registered evals, true mode):
    - d = 3: first hearing 0.134 (n 997, chance 0.125); **later hearings 0.802** (n 5,331).
    - d = 12: first 0.130 (n 1,315); **later 0.726** (n 1,594).
  - Reach (hungry bouts, all / second half of life): d = 3 **0.409 / 0.360** (n 2,527 in the second half);
    d = 12 0.469 / 0.258 (n 453). Demonstrated bouts: d = 3 0.786, d = 12 0.619. Training-mix hungry reach ~0.65,
    gate window 0.70 (< 0.8).
  - Relabel yield on its own training mix (100 iterations at the 3e7 checkpoint, lookahead 0.25, the check (c)
    metric): **34,990 memory-only relabel labels per 100k hearings**; 89% of all hearings get a label; 0
    disagreements. The own-meal mask on the same checkpoint: 14,371 per 100k (seed 4 at 3e7: 109).
  - **Registered decision: head 0.802 >= 0.5, so THE READ FORMED; continue to 5e7** (the frontier > 6 early stop),
    then the 1e8 bar. Prediction p(read forms) 0.6: HIT. p(early stop (a)) 0.3: did not happen.
  - **But the policy does not use it yet:** the head is right on 80% of later d = 3 hearings while hungry reach is
    0.41, and the frontier is still 3. This is the situation Cam's 5e7 branch anticipates (read forms, frontier
    stuck): the policy side.
- **REGISTERED (Nov 16 07:31:51 EST, before running): the 3e7 controls and an EARLY pilot table** (light eval beside the
  training; the registered 5e7 report is unchanged).
  - Tool: `w2/learner_w2_rl_diag.py`, an eval-only copy of learner_w2_rl with the pilot diagnosis's splits (parent
    kept / lost; later hearings with the head right / wrong; all bouts and hungry bouts).
  - (i) Identity: its d = 3 true-mode output equals `s6_3e7_d3.json` on every shared field (p 0.95). Fails -> the
    tool is wrong; nothing from it is used.
  - (ii) Memory controls at d = 3: head on later hearings with the memory WIPED <= 0.20 (p 0.85), SHUFFLED code
    <= 0.20 (p 0.8). **Wiped >= 0.40 -> the head is not reading memory: stop and report as a possible leak.**
  - (iii) Hungry reach at d = 3, true minus wiped: < 0.10 (p 0.55), i.e. the policy barely acts on the read yet.
  - (iv) Pilot table at d = 4/6/8/12: head right on 0.65-0.85 of later hearings (p 0.7); reach given head right
    <= 0.55 at d = 12 (p 0.75); reach given right minus given wrong >= 0.15 at d = 4 (p 0.5).
- **RESULT (entry stamped Nov 16 07:36:26 EST): seed 6 at 3e7, the CONTROLS and an EARLY PILOT TABLE** (eval only, the 3e7
  weights, the necessity keys, fixed d; `docs/data/learner_w2/relabel_screen/s6_3e7_diag/`).
  - (i) **Identity PASS:** the diag tool's d = 3 true-mode output equals `s6_3e7_d3.json` on all 26 shared fields.
  - (ii) **Memory controls at d = 3 PASS:** head on later hearings: true 0.802 / **wiped 0.115 / shuffled 0.124**
    (chance 0.125). The read comes from the memory.
  - (iii) Hungry reach at d = 3: true **0.409** / wiped 0.242 / shuffled 0.264. True minus wiped = 0.167, so the
    policy DOES act on the read. My prediction (< 0.10, p 0.55) MISSED.
  - (iv) **The pilot table (later = non-demonstrated bouts; reach = item eaten / bouts closed; hungry in brackets):**

    | d | head right: share | reach, head right | reach, head wrong | head right: share of bouts ending at T_max | demonstrated reach (parent kept in view: share) |
    |---|---|---|---|---|---|
    | 3 | 0.80 | **0.40** (0.41) | 0.02 (0.02) | 0.60 | 0.79 (1.00) |
    | 4 | 0.81 | **0.37** (0.39) | 0.02 (0.02) | 0.63 | 0.78 (1.00) |
    | 6 | 0.76 | 0.32 (0.35) | 0.01 (0.02) | 0.67 | 0.72 (1.00) |
    | 8 | 0.77 | 0.32 (0.36) | 0.01 (0.01) | 0.66 | 0.68 (1.00) |
    | 12 | 0.73 | **0.27** (0.33) | 0.03 (0.04) | 0.69 | 0.61 (1.00) |

    Predictions: head right on 0.65-0.85 HIT; reach given right <= 0.55 at d = 12 HIT; right minus wrong >= 0.15 at
    d = 4 HIT.
  - **Reading:** the read forms and the policy follows it: a wrong read gives ~2% reach, so the young goes where the
    head points. But on a RIGHT read it reaches the item only 0.27-0.40 of the time, timing out in 60-69% of those
    bouts, even at d = 3 (T_max 12 steps for a 3-cell walk). The privileged-label pilot (Nov 15) had 0.77 at d = 4
    and 0.44 at d = 12; here d = 4 is 0.37. With the parent the same young reaches 0.61-0.79.
  - **Not lag:** the training-batch head on later hearings has been 0.93-0.95 since ~6e6 steps, while the gate
    window has sat at 0.68-0.73 at frontier 3 from ~1.5e7 to 3.2e7. A plateau, as in the pilot.
  - Odd, not used: with the memory wiped, the ~12% of later bouts where the head is right by chance reach 0.64
    (n 869). Unexplained; a guess is that a chance-right head coincides with the policy's default search direction.
  - The run continues to 5e7 as registered. My odds of frontier > 6 at 5e7: **~0.05** (flat gate for 1.7e7 steps).
    At 5e7 the registered pilot table is rerun on the 5e7 weights.
- **CAM RULINGS (received Nov 16 12:02:06 EST; Cam's message time ~17:05Z) on seed 6's 3e7 report.**
  - RECORDED, MILESTONE: the first W2 in-life word learning from the young's own experience (later-hearing head d = 3
    0.802, d = 12 0.726; wiped 0.115, shuffled 0.124; the read is used, +0.17 reach at d = 3). Caveat: 1 seed, the
    stage-1 relabel scaffold; a confirm comes later. Will's p(read forms) hit; the < 0.10 miss is recorded.
  - Seed 6 continues to 5e7 as registered; the automatic pilot table on early stop stays.
  - POLICY-SIDE DIAGNOSIS, free, eval only, on the 3e7 weights, predictions first via stamp.sh: D1 head along the
    bout (accuracy vs the TRUE sector from the CURRENT position, steps 0-12, d = 3 and 8; share of moves into the head's
    sector); D2 code fact (what the oracle's policy gets, and what the learner's policy gets from the head after the
    hearing step); D3 right-head timeouts at d = 3/8/12: (i) never toward, (ii) within 1 cell of the item's arc but
    misses, (iii) diverted to generic food, (iv) dithers; minimum distance; the oracle's own (ii) rate; D4 the wiped
    oddity by item sector and previous heading, true vs wiped; D5 training-batch head (~0.94) vs eval (0.80).
    Note: reach <= h x reach|right; the 0.8 gate needs h >~ 0.93 plus oracle-level navigation.
  - PRE-REGISTERED BRANCHES (no runs until Cam has seen D1-D3): head decays (D1 < 0.5 by step 3 with a right step-0
    head) AND the oracle gets a per-step current-position signal -> PER-STEP RELABEL (target at every step of a
    labelled bout = sector from the CURRENT position to where the young ate; own record + own path integration).
    Head holds but (ii) dominates -> search-on-the-arc skill vs the oracle's (ii). (iii) dominates -> item value vs
    generic food (bisection #2). Report D1-D5 with the 5e7 result. Modal nothing; guard $41.
- **RESULT (entry stamped Nov 16 12:02:06 EST): THE RELABEL SCREEN, seed 6: EARLY STOP at 5e7, FRONTIER 4 -> FAIL as registered.**
  (`EARLY_STOP frontier 4.0 at 50,003,968`; the gate rose 3 -> 4 at 39,632,896.) My p(frontier > 6 at 5e7) was 0.05.
  - **The registered 5e7 pilot table** (ran automatically on the early stop; `learner_rl/s6.params`):

    | d | head right (later) | reach, head right | reach, head wrong | right-head bouts timing out | demonstrated reach |
    |---|---|---|---|---|---|
    | 3 | 0.885 | 0.53 | 0.03 | 0.47 | 0.87 |
    | 4 | 0.873 | 0.54 | 0.03 | 0.46 | 0.84 |
    | 6 | 0.910 | 0.48 | 0.04 | 0.51 | 0.85 |
    | 8 | 0.896 | 0.46 | 0.04 | 0.52 | 0.82 |
    | 12 | 0.888 | 0.43 | 0.03 | 0.53 | 0.78 |

  - d = 3 controls: head wiped 0.118, shuffled 0.127; hungry reach true 0.557 / wiped 0.305 / shuffled 0.292.
  - From 3e7 to 5e7 the head rose (0.73-0.81 -> 0.87-0.91) and reach given a right head rose (0.27-0.40 -> 0.43-0.54),
    but about half of the right-head bouts still time out. Hungry 2nd-half reach at d = 3 is 0.48 against the gate's
    0.8.
  - The wiped oddity does not recur at 5e7: reach given a chance-right head, wiped 0.43 < true 0.53.
- **D2, CODE FACT (entry stamped Nov 16 12:02:06 EST; `w2/named_item.py`, `w2/ep_agent.py`, `w2/learner_w2_rl.py` step()).**
  - Both policies get the same input vector x each step: the 7x7 view (100), then `NI.hear` = [token one-hot (8),
    bout flag (1), offset to the HEARING PLACE clip(torus(start - pos) / 9, +-1) (2)] on EVERY step of an open bout
    (all zero between bouts), the previous action (6), the previous reward (1), then `NI.oracle` = one-hot of the
    item's sector (8).
  - **The oracle's signal is the SECTOR as seen from the bout start, fixed for the whole bout, given on every bout
    step.** It is not a position and is NOT recomputed from the current position. To head for the item from where
    it is, the oracle's policy must combine it with the hearing-place offset (which saturates at 9 cells).
  - **The learner after the hearing step:** the token stays in the input every bout step, so the memory query, the
    read and the head are recomputed every step; softmax(head) feeds the zero-initialised side head every step. The
    head is trained only at hearing steps, with the start-frame sector as target; at later steps it is computed but
    never trained.
  - So for Cam's first branch: the oracle gets a PER-STEP signal, but a fixed start-frame one, not a current-position
    one. A per-step relabel with the START-frame sector would copy the oracle's input exactly; the current-position
    version is a different signal from the oracle's.
- **REGISTERED (Nov 16 12:02:25 EST, before running): D1, D3, D4, D5 on the 3e7 weights** (eval only).
  - D2 addendum: at the later bout steps the head gets no hindsight label, but the PPO gradient reaches it through
    the policy (its softmax is a policy input), as at every step.
  - Tools: `w2/learner_w2_rl_traj.py` (eval-only copy of the diag tool that saves every agent's per-step record;
    `--eval-mix-la F` draws d from the training sampler) and `w2/traj_analysis.py` (the definitions are in its
    docstring: bouts, "later", "head right", sectors, "move into a sector" = within 45 deg, the D3 flags and the
    exclusive class in Cam's order (i) > (ii) > (iii) > (iv) > other). Smoke-tested on a 200-step run (not data).
  - Runs: learner d = 3 (modes 0/3/4), d = 8, d = 12; the training mix (frontier 3, lookahead 0.25); the oracle
    (`oracle3/o3.params`, `--learner rec --oracle`) at d = 3, 8, 12.
  - Identity first: the learner's d = 3 output equals `diag_rl/d3.json` in modes 0, 3 and 4 on every shared field;
    the oracle's d = 12 output equals `oracle3/eval_d12_repro.json` on every shared field. A failure -> nothing from
    that tool is used.
  - **Predictions:**
    - D1: the head's accuracy against the START sector stays >= 0.7 through step 3 at d = 3 (p 0.65): the token, and so
      the read, persist. Against the CURRENT-position sector, at step 3: >= 0.5 at d = 3 (p 0.55), >= 0.6 at d = 8
      (p 0.65). Cam's branch condition (current-position accuracy < 0.5 by step 3 at d = 3): p 0.3. Moves into the
      head's sector at steps 1-3: >= 0.6 of moves (p 0.5).
    - D3 (right-head timeouts): flag (i) never-toward <= 0.2 (p 0.7); flag (iii) generic food >= 0.3 (p 0.6); flag (ii)
      arc >= 0.3 (p 0.5). Dominant exclusive class: (ii) 0.4, (iii) 0.25, (iv) 0.2, (i) 0.15. The oracle's (ii) rate
      among its own timeouts >= 0.5 (p 0.6).
    - D4: SELECTION explains the 3e7 wiped oddity (p 0.6): the wiped mode's right-head bouts are richer in a previous
      heading within 45 deg of the item sector, and within the match / no-match strata wiped reach is no longer above
      true.
    - D5: COMPOSITION explains the gap (p 0.65): on the training mix the eval head on later hearings is >= 0.90, with
      d <= 2 / item-visible hearings near 1.0 and unseen d = 3 near 0.8.
- **RESULT (entry stamped Nov 16 12:08:53 EST): THE POLICY-SIDE DIAGNOSIS D1-D5 on seed 6's 3e7 weights**
  (`docs/data/learner_w2/relabel_screen/policy_diag/`; tools comm-toy b58fa93).
  - **Identity PASS:** the trajectory tool equals the registered evals on every shared field (learner d = 3 modes
    0/3/4, 27 fields each; oracle d = 12 vs `eval_d12_repro.json`, 26 fields; and at 5e7, d = 3 vs `diag_rl5`).
  - **D1, THE HEAD HOLDS** (later bouts, head right at the hearing):
    - Against the START sector it stays at 0.88-0.99 over steps 0-12 (d = 3, 8, 12).
    - Against the sector from the CURRENT position: d = 3: 1.00 / 0.99 / 0.90 / **0.63** at steps 0-3, then
      0.65-0.74. d = 8: >= 0.85 through step 7, 0.61-0.70 after. d = 12: >= 0.78 through step 11.
    - Of the MOVES made at steps 0-3, 0.75-0.88 point into the head's sector. But only about half the steps are moves.
    - Cam's first-branch condition (< 0.5 by step 3) is NOT met.
  - **D3, RIGHT-HEAD TIMEOUTS** (flags overlap; exclusive class in Cam's order; min = minimum Chebyshev distance to the item):

    | | n | (i) never toward | (ii) arc | (iii) generic food | (iv) dithers | exclusive: i / ii / iii / iv / other | mean min |
    |---|---|---|---|---|---|---|---|
    | learner d = 3 | 2,556 | 0.78 | 0.03 | 0.28 | 0.69 | 0.78 / 0.03 / 0.07 / 0.03 / 0.10 | 2.4 |
    | learner d = 8 | 1,220 | 0.50 | 0.10 | 0.45 | 0.51 | 0.50 / 0.10 / 0.22 / 0.06 / 0.12 | 6.2 |
    | learner d = 12 | 798 | 0.40 | 0.09 | 0.55 | 0.46 | 0.40 / 0.09 / 0.32 / 0.08 / 0.11 | 8.6 |
    | oracle d = 3 | 845 | 0.85 | 0.09 | 0.26 | 0.87 | 0.85 / 0.09 / 0.05 / 0.01 / 0.01 | 1.9 |
    | oracle d = 8 | 807 | 0.72 | 0.12 | 0.35 | 0.82 | 0.72 / 0.12 / 0.14 / 0.02 / 0.00 | 5.3 |
    | oracle d = 12 | 813 | 0.66 | 0.15 | 0.44 | 0.75 | 0.66 / 0.15 / 0.19 / 0.01 / 0.00 | 6.9 |

  - **THE MECHANISM: a direction-specific FREEZE** (follow-up split, not registered; `reach_by_sector.txt`,
    `actions_by_sector.txt`).
    - Reach given a right head, learner at d = 3, by item sector 0-7 (sector k at k x 45 deg; 0 = +x, 2 = +y):
      **0.96 0.75 0.93 | 0.01 0.01 0.00 0.02 0.05**. Same shape at d = 12: 0.81 0.29 0.73 | 0.00 x 5.
    - In sectors 3-7 the young does not walk: on those bouts it stays or eats about 95% of the time and steps -x or
      -y 1-2% of the time. Outside bouts it steps -x 9% and -y 14% of the time; following the parent it steps
      -x 42% (sector 4) and -y 51% (sector 6). So it CAN make these moves; it does not make them from its own read.
    - **The oracle has the same failure in ONE sector:** reach by sector at d = 3 is 0.97 0.95 0.96 **0.01** 0.97
      0.81 0.97 0.97 (d = 12: sector 3 0.00). In sector 3 it stays 92% of the time. **Its 0.861 reference is
      therefore ~7/8 of a policy that reaches ~0.95 in each of its other sectors.**
    - **The learner acquires directions one at a time.** At 5e7 (eval at d = 3; identity checked) right-head reach by
      sector is 0.95 0.70 0.92 | 0.00 0.00 0.00 | **0.89 0.69**: the -y sectors (6, 7) were learned between 3e7 and
      5e7. Every sector that needs a -x step (3, 4, 5) is still 0.00, with 52-76% stay.
    - Parent-led (first-hearing) bouts have their own hole at 3e7 (sector 5: 0.06 at d = 3, 0.00 at d = 12; gone by
      5e7: 0.85).
  - **D4, the wiped oddity is SECTOR selection.** With the memory wiped the head defaults to sector 0, so 795 of the
    869 chance-right bouts are sector-0 bouts, where reach is high. By sector, wiped is not above true (sector 0:
    0.69 vs 0.96). My registered version (selection by previous HEADING) MISSED: within the heading strata wiped
    is still above true (match 0.70 vs 0.57; no match 0.51 vs 0.27).
  - **D5, the head gap is MEMORY CONTENT, not the d mix.**
    - On the training mix (frontier 3, lookahead 0.25) the eval head on later hearings is 0.972 (batch ~0.95). By
      d it is >= 0.92 everywhere, with unseen d = 3 at **0.954** inside the mix, against 0.802 in the fixed d = 3
      eval. So composition by d does not explain the gap: my prediction MISSED.
    - What does: head accuracy given that this life's previous bout of the same sector was SOLVED is 0.99, against
      0.67 after an UNSOLVED one (d = 3 eval). 59% of the fixed d = 3 eval's later hearings follow an unsolved bout,
      against 35% on the mix (where the unsolved case is still 0.93).
    - The freeze leaves unsolved latest records in 5 sectors, and those degrade the read: a knock-on of the policy
      failure.
  - **Predictions:**
    - D1: all HIT (start >= 0.7: 0.88; current >= 0.5 at d = 3: 0.63; >= 0.6 at d = 8: 0.99; branch condition did
      not occur, p 0.3; into-head >= 0.6 of moves: 0.75-0.88).
    - D3: (i) <= 0.2 MISSED (0.40-0.78); (iii) >= 0.3 hit at d = 8/12, missed at d = 3 (0.28); (ii) >= 0.3 MISSED
      (0.03-0.10); dominant class (i) (I gave it 0.15); oracle (ii) >= 0.5 MISSED (0.09-0.15).
    - D4 MISSED as registered; D5 MISSED.
  - **None of Cam's three pre-registered branches fits.** The head holds and the oracle has no current-position
    signal (D2); (ii) is rare; (iii) is a flag in 28-55% of timeouts but the exclusive class in only 7-32%. Class (i)
    dominates, and it is a FREEZE: in sectors whose move direction the policy has not learned to take from its read,
    the young stays put until T_max. The oracle shows the same failure in one sector.
  - Not established: why -x is the last direction (the navigator prior, the zero-initialised side head, or reward
    timing); whether more steps would add it. One seed.
- **CORRECTION (entry stamped Nov 16 12:10:54 EST) to the D1 line of "THE POLICY-SIDE DIAGNOSIS" above (found by review before
  reporting; the original line stands above, marked wrong here).**
  - The defect: in `traj_analysis.py` a step where the young stands ON the item counted in the denominator of the
    current-sector accuracy but could never count as right, so every arrival was scored as a wrong head. The dips
    sat exactly at step k = d, where walkers along cardinal sectors arrive.
  - Fixed (comm-toy, on-item steps excluded and reported separately) and rerun on the saved trajectories
    (`an_learner_d1fix.json`). Corrected current-sector accuracy:
    - d = 3, steps 0-3: 1.00 / 0.99 / 0.90 / **0.83** (was 0.63; 25% of step-3 bouts are on the item), then
      0.66-0.81;
    - d = 8: >= 0.85 through step 7, **0.77** at step 8 (was 0.61), 0.64-0.72 after;
    - d = 12: >= 0.78 through step 11, **0.72** at step 12 (was 0.59);
    - 5e7 weights, d = 3: 0.86 at step 3 (was 0.60).
  - Beyond k = d only the still-open bouts remain, mostly non-arrivers; the tail describes those bouts, not the
    whole set.
  - The verdict is unchanged (the head holds; Cam's < 0.5 by step 3 condition is not met), and my D1 prediction
    (current >= 0.5 at step 3, d = 3) remains a hit. Nothing else in the entry used this number.
- **CAM RULINGS (received Nov 16 12:17:20 EST; Cam's message time ~17:25Z) on seed 6 at 5e7 and D1-D5.**
  - Recorded: seed 6 EARLY STOP at 5e7, frontier 4 = FAIL. D1 hit; misses as listed; the D1 correction accepted.
    D2 accepted: **branch 1 is VOID**. D4 (sector selection) and D5 (knock-on of unsolved records) accepted.
  - The per-sector split is EXPLORATORY but decisive enough to steer: a DIRECTION-SPECIFIC FREEZE. Cam reads it as
    the toy-T1 move-cost freeze (stay is the safe default until a direction has paid once), now per direction, and
    present in the oracle (sector 3).
  - (2) APPROVED first, free, eval only: split the hearing-step move / stay / eat logits into the navigator part and
    the side-head part, frozen vs working sectors, on the 3e7 and 5e7 learner weights and the oracle. Prediction
    first.
  - ORACLE SCREEN (oracle-first rule) after that: port_w2.py, honest gate, 3e7 steps each, laptop, sequential. Two
    arms, one change each:
    - O-X, exploration during bouts (entropy coefficient or an action floor; the single number registered before
      launch);
    - O-T, topographic tie: move logits += g x P x s (s = the 8-way sector input; P = fixed 4x8, cos of the angle
      between sector and move clipped >= 0; g one learned scalar, init 0).
    - PASS per arm: min over 8 sectors of reach (later bouts, oracle sector) >= 0.85 at d = 3 and >= 0.75 at d = 12,
      AND frontier mastered >= 22 under the honest gate.
    - Pick: both pass -> X; only T -> T, which goes to M before any learner uses it; neither -> report with the logit
      split, Cam rules. Report the per-sector table and the dead-sector count per arm; p(pass) per arm first.
  - ORACLE REFERENCE re-derived: the bar's oracle must use the same architecture and levers as the learner it judges.
    After the screen: new reference = 0.9 x the winning arm's d = 12 reach (>= 2000 bouts, bar3.py). **The 0.861 /
    0.775 bar is RETIRED** (kept on record).
  - NEXT LEARNER SCREEN registered now, runs only after the pick: relabel + the winning lever, new seed, same early
    stops, bar from the re-derived reference, per-sector table at every pause.
  - Laptop: ~2 h of runs this afternoon; M may say pause (scripts/laptop_jobs.sh). Modal nothing; guard $41.
- **REGISTERED (Nov 16 12:18:12 EST, before running): THE LOGIT SPLIT** (Cam item 2; eval only).
  - Tool: `learner_w2_rl_traj.py --logits` records, every step, the total logits, the TRUNK's logits (Dense_0-2 on
    the 100-dim view, current params) and the PRETRAINED navigator's logits on the same view. Side-head part = total
    minus trunk.
    - Control PASSED: with fresh parameters (side head zero) total = trunk = pretrained exactly (max difference 0.0),
      for the learner and the oracle agent; with seed 6's 3e7 weights the side part is non-zero (mean |.| 1.5) and
      the trunk has moved from the pretrained navigator (max 13 nats). The trunk is NOT frozen in training.
  - Runs: d = 3, true mode, the full eval: learner 3e7, learner 5e7, oracle (o3). Identity vs the earlier evals first.
  - Bouts: later (non-demonstrated) right-head bouts for the learner; all bouts for the oracle. Sector classes from the
    same eval's reach: FROZEN <= 0.10, WORKING >= 0.5.
  - Measure at the hearing step: D = logit(stay) - logit(best toward move), where the toward move is the move within
    45 deg of the item sector with the highest TOTAL logit. D is split into trunk + side (and the pretrained trunk
    for reference). The same for eat. Positive = stay beats walking.
  - **Predictions:**
    - P1: total D > 0 in frozen sectors and < 0 in working ones (p 0.9).
    - P2: the frozen-minus-working difference in D comes mostly from the SIDE head (>= 2/3 of it) (p 0.6). The
      alternative is a trunk bias against the -x / -y moves, which the trunk can carry although it cannot see the
      sector (trunk >= 1/2 of the difference): p 0.35.
    - P3: the side head actively ADDS stay in frozen sectors (side D > +0.5) (p 0.35); otherwise it is ~0 there and
      the trunk's stay default wins.
    - P4: the oracle's sector 3 shows the same pattern as the learner's frozen sectors (p 0.6).
- **RESULT (entry stamped Nov 16 12:20:57 EST): THE LOGIT SPLIT** (`docs/data/learner_w2/relabel_screen/logit_split/`; comm-toy
  logit tools). Identity: all three evals equal the earlier ones on every shared field (27 each).
  - D = logit(stay) - logit(best toward move) at the hearing step; positive = stay wins. Mean D, frozen vs working
    sectors (frozen: reach <= 0.10):

    | weights | class (n) | D total | = trunk | + side head | pretrained navigator | p(stay) / p(eat) / p(toward) |
    |---|---|---|---|---|---|---|
    | learner 3e7 | frozen (2,403) | +2.74 | +1.62 | **+1.12** | +6.01 | 0.43 / 0.40 / 0.08 |
    | learner 3e7 | working (1,874) | -4.66 | -0.72 | **-3.93** | +5.98 | 0.02 / 0.08 / 0.88 |
    | learner 5e7 | frozen (1,438) | +4.59 | +2.18 | **+2.41** | +7.28 | 0.63 / 0.30 / 0.04 |
    | learner 5e7 | working (2,523) | -3.93 | +0.14 | **-4.07** | +6.14 | 0.07 / 0.09 / 0.82 |
    | oracle o3 | frozen = sector 3 (606) | +4.08 | +2.54 | **+1.53** | +8.06 | 0.62 / 0.27 / 0.07 |
    | oracle o3 | working (4,413) | -3.31 | +2.26 | **-5.57** | +6.13 | 0.11 / 0.06 / 0.81 |

  - **Reading:**
    - **The starting default is STAY.** The pretrained navigator prefers stay over the right move by +4 to +8 nats
      at the hearing step in EVERY sector. Every sector has to be overridden.
    - **The side head does the overriding, sector by sector.** In working sectors it pushes 4-6 nats toward
      walking. In frozen sectors it does not just fail: it pushes the OTHER way (+1.1 to +2.4 toward stay, +1.7 to
      +3.3 toward eat). So the freeze is a LEARNED per-sector stay / eat, a stable local optimum. That fits Cam's
      reading of the T1 move-cost freeze, per direction.
    - Share of the frozen-minus-working difference: side head 68% (3e7) / 76% (5e7) / 96% (oracle); trunk 32% / 24% /
      4%.
    - **The learner's trunk (not the oracle's) also carries a direction bias against -x.** The trunk is
      sector-blind, but its own move logits differ: D_trunk in sector 4 (pure -x) is +4.2 / +5.0 against about -1 in
      sector 0 (+x). The trunk is trained (not frozen), and it learned this.
  - Predictions: P1 HIT (all three); P2 HIT (side >= 2/3: 68% / 76% / 96%); P3 HIT (side actively adds stay, I gave
    0.35); P4 HIT (the oracle's sector 3 shows the same pattern).
- **REGISTERED (Nov 16 12:20:57 EST, before any build or run): THE ORACLE SCREEN** (Cam item 3).
  - Base = the oracle o3 recipe exactly: `port_w2.py --oracle --hunger-gate --item-size 0.1 --W 32 --gate honest`,
    seed 0, 3e7 steps. o3 itself is the no-change reference: dead sectors 1 (sector 3); frontier 22.
  - **O-X: in-bout entropy coefficient 0.05** (the single number; outside bouts it stays 0.01). "In bout" = the bout
    flag in the agent's own hearing input (x[108]).
  - **O-T: the topographic tie.** Move logits (moves 1-4 = -x, +x, +y, -y) += g x P x s, with s = the oracle one-hot
    (x[118:126]), P[m, k] = max(0, cos(angle of move m - k x 45 deg)), g one learned scalar initialised 0 (a parameter
    of RecAgent, flag `topo`; off = the param tree is unchanged).
  - Checks before launch: flag-off identity of port_w2 against o3's committed curve (first points); unit tests of
    the tie (P values, g = 0 gives the same logits, g != 0 changes only the move logits by g x P x s).
  - Eval per arm: the trajectory tool at d = 3 and d = 12 (necessity keys, true mode). Reach per sector = item eaten /
    bouts closed, all bouts (the oracle has no demonstrator).
  - PASS per arm (Cam): min over the 8 sectors >= 0.85 at d = 3 AND >= 0.75 at d = 12, AND final frontier >= 22.
    Reported: per-sector table, dead-sector count (reach <= 0.10), frontier curve.
  - o3 against the same PASS for reference: d = 3 minimum 0.007 (sector 3), and sector 5 is 0.815 < 0.85 too.
  - **p(PASS): O-X 0.2; O-T 0.4.** Why: the frozen sectors carry a learned +1.5 to +2.5 nat stay bias that an
    entropy bonus of 0.05 is unlikely to undo. The tie pushes every sector once g grows from the working ones. Both
    must also reach frontier 22 in 3e7 (o3 did at 23.2M), and the d = 3 minimum >= 0.85 is strict (o3's sector 5:
    0.815).
  - p(at least one dead sector): O-X 0.6; O-T 0.25.
- **BUILT + CHECKED (Nov 16 12:25:57 EST): the oracle-screen levers** (comm-toy, `w2/learnability.py` RecAgent `topo`,
  `w2/port_w2.py --topo / --ent-bout`, `w2/test_topo.py`).
  - Tie tests 4/4: P equals max(0, move . sector unit) for all 32 entries; the flag-off param tree has no g; g = 0
    gives identical logits and value; g = 0.7 adds exactly 0.7 x P x s to the four move logits only (stay, eat and
    the value unchanged); no sector input, no change. A mutant (P without the clip at 0) is caught.
  - **Flag-off identity: port_w2 with neither flag reproduces o3's committed curve, 3/3 points, every shared field**
    (wall time excluded). The run adds one key that o3's code predates (`n_hungry_lookahead`, 0).
  - Found and fixed in the smoke run: the scalar g broke the per-module copy of the parameter dict (port_w2 and the
    trajectory tool). After the fix: identity rechecked (3/3); a 3-update O-T smoke run trains g (0.0147); the eval
    tool loads O-T params.
  - `scripts/laptop_jobs.sh` now also lists / stops the new queues (`queue_os.sh`, `run_os.sh`), and the seed 6 /
    diagnosis script names that its pattern had missed.
- **LAUNCH (Nov 16 12:25:57 EST): THE ORACLE SCREEN** (`<scratchpad>/oscreen/queue_os.sh`, detached): O-X then O-T, sequential,
  each 3e7 steps at seed 0, then evals at d = 3 and 12 and the per-sector table. Registered as above.
- **CAM RULINGS (received Nov 16 12:34:42 EST; Cam's message time ~17:35Z) on the logit split and the screen launch.**
  - Logit split ACCEPTED (P1-P4 hit). Recorded: the pretrained navigator's STAY default (+4..+8 nats) is the root of
    the freeze; the side head learns per-sector overrides and, in frozen sectors, an active stay / eat habit; the
    learner's trunk drifted (up to 13 nats) into a -x bias, the oracle's did not.
  - The screen as launched; identity and the smoke fix accepted.
  - **SECONDARY PICK RULE, declared before any arm result.** If neither arm meets the registered PASS: an arm with
    0 dead sectors (every sector >= 0.30 at d = 3 and d = 12), min sector >= 0.75 at d = 3 and frontier >= 22 is
    still picked for the learner screen; if both qualify, the higher min sector; T still needs M's card. The
    registered PASS stays the headline verdict; the secondary pick only steers the next screen.
  - If no arm qualifies, Cam's next candidates (not built): (a) the navigator init with its stay / eat bias reset;
    (b) the learner trunk anchored to the pretrained navigator except the bias row. Report the arms' trunk drift and
    O-T's g trajectory.
  - Modal nothing; guard $41.
- **FACT for Cam's candidates (a) / (b) (entry stamped Nov 16 12:35:42 EST; exploratory, read-only, on existing files).**
  - **The navigator's stay default is NOT in its bias row.** Pretrained Dense_2 bias (stay, -x, +x, +y, -y, eat) =
    (0.02, -0.07, -0.04, -0.03, -0.03, 0.06). Its mean logits on o3's eval views: hearing steps (3.33, -4.57, -1.57,
    -4.70, -1.88, 3.05), i.e. stay minus mean move +6.51 nats, of which the bias is 0.06. In-bout +6.29, out of bout
    +3.60. **The default comes from the view FEATURES** (hidden layers and kernel). It is strongest in bouts.
  - The pretrained logits also favour +x / -y over -x / +y by ~3 nats at hearing steps: a direction preference in
    the navigator itself.
  - **Trunk drift** (relative L2 change from the pretrained navigator; Dense_0 / Dense_1 / Dense_2 kernels; Dense_2
    bias):
    - o3 final: 1.10 / 0.76 / 0.45; 0.42;
    - seed 6 3e7: 1.08 / 0.90 / 0.77; 0.56;
    - seed 6 5e7: 1.53 / 1.09 / 0.87; 1.03;
    - O-X at 6.2M: 0.54 / 0.56 / 0.34; 0.34.
    The output bias moved by <= 0.07 per action in all of them. The hidden layers were largely retrained.
  - So, as written: (a) resetting the stay / eat BIAS removes ~0.06 of the ~6.5-nat default, almost nothing. A
    working form would have to cancel it at the output (e.g. a bias offset of about -3 on stay and eat, or an
    output-layer re-init). (b) anchoring the trunk "except the bias row" anchors exactly the features that carry
    the default. Reported for Cam's choice; nothing built.
  - A light read-only watcher (`<scratchpad>/oscreen/snap_g.py` -> `snap_g.jsonl`) records each arm's steps,
    frontier, O-T's g and the trunk drift at every chunk checkpoint.
- **CAM RULINGS (received Nov 16 12:50:34 EST; Cam's message time ~17:55Z) on the stay-default finding.**
  - ACCEPTED: the stay default lives in the view features, not the bias row (0.06 of 6.51 nats). Cam records his
    (a) / (b) as his error.
  - **REVISED FALLBACKS** (not built; only if no arm qualifies under the PASS or the secondary rule), in this
    order, each as an oracle arm first with the same PASS and secondary rules:
    - (a') re-init the OUTPUT layer (Dense_2 kernel + bias) at the navigator's own init scale; hidden layers stay
      pretrained. It removes the learned stay default and the +x / -y preference without designing a preference.
    - (b') no navigator init: the trunk trains from scratch (toy L2 beat L1u on T2: 100/0 vs 84-93).
    - NOT allowed: a designed output offset (e.g. -3 on stay / eat). That designs behaviour.
  - O-X slower on the curriculum: noted, no action; the screen continues as registered. Modal nothing; guard $41.
- **RESULT (entry stamped Nov 16 13:16:26 EST): ORACLE SCREEN ARM O-X (in-bout entropy 0.05): FAIL; does not qualify under the
  secondary rule.** `docs/data/port_w2/oracle_screen/`.
  - Reach by sector (all bouts, necessity keys, true mode):

    | | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | min | dead (<= 0.10) |
    |---|---|---|---|---|---|---|---|---|---|---|
    | O-X d = 3 | 0.78 | 0.35 | 0.84 | 0.54 | 0.81 | 0.67 | 0.87 | 0.58 | **0.35** | 0 |
    | O-X d = 12 | 0.79 | 0.37 | 0.80 | 0.32 | 0.75 | 0.48 | 0.81 | 0.58 | **0.32** | 0 |
    | o3 d = 3 (reference) | 0.97 | 0.95 | 0.96 | 0.01 | 0.97 | 0.81 | 0.97 | 0.97 | 0.01 | 1 |
    | o3 d = 12 (reference) | 0.91 | 0.91 | 0.93 | 0.00 | 0.94 | 0.84 | 0.90 | 0.91 | 0.00 | 1 |

  - Final frontier **20** (< 22). Gate: 2 at 6.9M, 7 at 14.2M, 12 at 18.7M, 20 at 23.2M; no advance in the last
    6.8M steps.
  - Overall: d = 3 reach 0.679 (hungry 0.706); d = 12 reach 0.623 (hungry 0.745; 2nd half 0.696, n 1,163).
  - PASS (min >= 0.85 / 0.75, frontier >= 22): FAIL on all three. Secondary (0 dead sectors, min >= 0.75 at d = 3,
    frontier >= 22): 0 dead sectors holds, but min 0.35 and frontier 20 fail -> **does not qualify**.
  - Reading: the extra entropy removed the dead sector (no sector below 0.32), but reach is weaker everywhere. Its
    weakest sectors are now diagonals (1, 7) and -x ones (3, 5). Trading the freeze for spread, not for skill.
  - Predictions: p(PASS) 0.2 -> FAIL as expected. p(>= 1 dead sector) 0.6 -> MISSED (0 dead).
- **RESULT (entry stamped Nov 16 13:51:07 EST): ORACLE SCREEN ARM O-T (topographic tie): FAIL; does not qualify under the
  secondary rule. NEITHER ARM QUALIFIES.** `docs/data/port_w2/oracle_screen/`.
  - Reach by sector (all bouts, necessity keys, true mode):

    | | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | min | dead |
    |---|---|---|---|---|---|---|---|---|---|---|
    | O-T d = 3 | 0.99 | **0.01** | 0.99 | 0.98 | 0.99 | 0.93 | 0.99 | **0.01** | 0.01 | **2** |
    | O-T d = 12 | 0.93 | 0.03 | 0.93 | 0.89 | 0.93 | 0.85 | 0.93 | 0.00 | 0.00 | **2** |
    | O-X d = 3 | 0.78 | 0.35 | 0.84 | 0.54 | 0.81 | 0.67 | 0.87 | 0.58 | 0.35 | 0 |
    | o3 d = 3 | 0.97 | 0.95 | 0.96 | 0.01 | 0.97 | 0.81 | 0.97 | 0.97 | 0.01 | 1 |

  - **Frontier 24 (the cap) at 12.2M steps** (o3: 22 at 23.2M; O-X: 20). The gate rose 2 at 2.2M, 12 at 4.9M, 20 at
    8.5M. The tie roughly halved the curriculum time.
  - Overall: d = 3 reach 0.737; d = 12 0.698 (hungry 0.748, 2nd half 0.736, n 1,669). The 6 working sectors are at
    0.93-0.99 (d = 3) and 0.85-0.93 (d = 12).
  - **The dead sectors are the two +x diagonals (1 and 7).** There the oracle stays 70-79% of the time.
  - **g trajectory:** 0.09 (0.3M), 0.49 (2.9M), 0.99 (4.3M), peak 1.30 (12.5M), then a slow decline to 1.04 (30M).
  - **Trunk drift** (Dense_0 / Dense_1 / Dense_2 kernel; Dense_2 bias): O-T final 1.74 / 0.75 / 0.43; 0.70. O-X at
    6.2M: 0.54 / 0.56 / 0.34; 0.34 (`snap_g.jsonl` has every checkpoint).
  - **Logit split on O-T** (exploratory, d = 3, hearing step; identity vs the arm's eval; D = stay minus best
    toward move, split trunk + tie + side head):
    - dead sector 1: +3.87 = +2.68 + -0.74 + **+1.93**; dead sector 7: +4.02 = +2.47 + -0.74 + **+2.29**;
    - working sectors: side head -0.81 to -7.12; the trunk +2.2 to +3.0 everywhere.
    - **The same learned freeze, in two other sectors:** the side head actively adds stay where the policy never
      learned to walk, and the tie's push (0.74 nats there, g x cos 45) is smaller than that habit.
  - PASS: FAIL (min 0.01). Secondary: 2 dead sectors -> does not qualify.
  - Predictions: p(PASS) 0.4 -> FAIL. p(>= 1 dead sector) 0.25 -> MISSED (2 dead).
  - **By Cam's pre-declared order, the next candidate is (a') (output-layer re-init) as an oracle arm, then (b').**
    Not built and not run. The afternoon's laptop budget (~2 h) is mostly spent: the screen ran 12:25:59-13:49:14
    (from `queue_os.out`); each arm is ~35-50 min.
- **CAM RULINGS (received Nov 16 13:55:18 EST; Cam's message time ~19:00Z, two messages) on the oracle screen.**
  - Recorded: O-X FAIL, O-T FAIL (neither PASS nor secondary); no new reference yet; misses recorded; the stamp.sh
    refusal handling accepted.
  - Reading (Cam): three oracles, three different dead-sector sets (o3: 3; O-T: 1, 7; learner: 3-5). The freeze is
    not about a direction: it is an early per-sector LOCK-IN (move cost + the inborn stay default: stay pays early,
    then exploration stops). The tie fixes speed and precision but its diagonal push (~0.74) is too weak to break a
    lock.
  - NOW (free, <= 10 min): a GREEDY bout eval of O-X, O-T and o3 (argmax in bouts, sampled outside), per-sector at
    d = 3 and 12; diagnostic only.
  - NEXT ARM: greedy O-X min sector >= 0.85 at d = 3 -> **O-X'** (in-bout entropy annealed 0.05 -> 0.01 linearly over
    the first 2e7 steps, then 0.01; no tie). Else -> **(a')** (Dense_2 re-init at the navigator's init scale; no tie;
    entropy as in o3). Same PASS and secondary rules; per-sector table, dead-sector count, logit split on any dead
    sector; p first.
  - The tie is PARKED (not dropped): tie + a qualifying arm may come later as its own arm, only via M's card.
  - **M picked "Now, keep going"** (card at 18:54Z): laptop runs go back to back; pause on M's word.
  - **THE CHAIN** (each step registered with p before launch): (1) the greedy diagnostic; (2) the pre-registered
    arm; (3) if it does not qualify, the next untried fallback in the order O-X' / (a') / (b'); at most 3 oracle
    arms; none qualifies -> stop and report. (4) An arm qualifies -> re-derive the oracle reference from it (bar3.py,
    >= 2000 bouts, 0.9 x d = 12 reach), then launch the LEARNER SCREEN automatically: relabel + that lever, a new
    seed, early stops as registered, a per-sector table at every pause. Exception: inborn wiring (the tie) waits for
    M's card. Report at each arm's end and each learner pause. Modal nothing; guard $41.
- **REGISTERED (Nov 16 13:55:40 EST, before running): THE GREEDY BOUT EVAL** (chain step 1; diagnostic only).
  - `learner_w2_rl_traj.py --greedy-bout`: argmax actions while a bout is open, sampled outside; otherwise the
    registered eval (necessity keys, true mode). On O-X, O-T and o3 final weights, d = 3 and d = 12; per-sector reach
    over all bouts (`bysec_o.py`).
  - Predictions: greedy O-X min sector >= 0.85 at d = 3 (the branch to O-X'): **p 0.15**. Its weak sectors already
    put stay / eat first (sector 1: stay 0.29, eat 0.32, each move <= 0.15), so argmax should freeze them. Greedy
    keeps O-T's sectors 1 and 7 and o3's sector 3 dead: p 0.9. Greedy raises the working sectors (mean of
    sectors >= 0.5) in all three: p 0.7.
- **RESULT (entry stamped Nov 16 13:59:02 EST): THE GREEDY BOUT EVAL** (chain step 1; `docs/data/port_w2/chain/greedy_bysec.txt`).
  Argmax in bouts, sampled outside; reach by sector 0-7, all bouts:

  | | d | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | min |
  |---|---|---|---|---|---|---|---|---|---|---|
  | O-X greedy | 3 | 0.77 | 0.18 | 0.95 | 0.24 | 0.87 | 0.70 | 0.92 | 0.35 | **0.18** |
  | O-X greedy | 12 | 0.85 | 0.33 | 0.83 | 0.28 | 0.82 | 0.62 | 0.82 | 0.66 | 0.28 |
  | O-T greedy | 3 | 0.98 | 0.00 | 0.99 | 0.98 | 0.99 | 0.96 | 0.98 | 0.00 | 0.00 |
  | O-T greedy | 12 | 0.91 | 0.02 | 0.90 | 0.87 | 0.90 | 0.85 | 0.91 | 0.00 | 0.00 |
  | o3 greedy | 3 | 0.98 | 0.94 | 0.96 | 0.01 | 0.98 | 0.65 | 0.99 | 0.98 | 0.01 |
  | o3 greedy | 12 | 0.92 | 0.87 | 0.91 | 0.00 | 0.90 | 0.67 | 0.91 | 0.87 | 0.00 |

  - **Greedy O-X min at d = 3 = 0.18 < 0.85 -> the pre-registered next arm is (a').**
  - O-X's sampled spread (no dead sector) was partly sampling noise: under argmax its sectors 1, 3 and 7 fall to
    0.18-0.35 (from 0.35-0.58). Dead sectors stay dead under argmax (O-T 1, 7; o3 3).
  - Predictions: greedy O-X min >= 0.85 p 0.15 (did not happen); dead sectors persist p 0.9 HIT; greedy raises the
    working sectors in all three p 0.7 MISSED (O-T flat 0.978 -> 0.980; o3 0.943 -> 0.926; O-X 0.727 -> 0.686).
- **BUILT + CHECKED (Nov 16 13:59:02 EST): the chain's levers** (comm-toy 5d487f4): `port_w2 --ent-anneal S` (O-X': in-bout
  coefficient 0.05 -> 0.01 linearly over S steps, then 0.01: 0.05 / 0.03 / 0.01 / 0.01 at 0 / 1e7 / 2e7 / 3e7);
  `--reinit-out` (a'); `--no-nav` (b').
  - Init check: with `--reinit-out`, Dense_0 / 1 / 3 are the navigator's and Dense_2 is the fresh flax-default init
    (kernel std 0.087 = 1/sqrt(128), the scheme the navigator itself was initialised with; the trained navigator's
    std is 0.138). With `--no-nav` all four are fresh.
  - Flag-off identity vs o3's committed curve: 3/3 points, every shared field. O-X' smoke run clean.
  - `chain/decide.py` (automatic verdict: per-sector reach, PASS, secondary, dead sectors) reproduces the hand
    verdicts on O-X and O-T (both fail; dead O-T 1, 7). No positive control exists (no arm has passed); the logic
    is 6 lines.
- **REGISTERED (Nov 16 13:59:02 EST, before launch): THE CHAIN** (`<scratchpad>/chain/chain.sh`). Arms in order (a') -> O-X' ->
  (b'), each o3's recipe + one change, seed 0, 3e7 steps; stop at the first that qualifies (PASS or secondary).
  Then the oracle reference from it: d = 12 eval lengthened to >= 2000 2nd-half hungry bouts, bar = 0.9 x that
  reach. Any dead sector gets a logit split. The learner screen is launched after a qualifying arm (registered
  separately before it starts).
  - **p(PASS) / p(qualifies, PASS or secondary) / p(>= 1 dead sector):**
    - **(a') 0.15 / 0.3 / 0.55**: the stay default goes, but move cost still makes stay pay early, so per-sector
      locks can still form;
    - **O-X' 0.1 / 0.2 / 0.5**: annealing keeps the early exploration but greedy O-X showed it does not build skill
      in the weak sectors;
    - **(b') 0.15 / 0.3 / 0.5**: no prior at all, the toy's L2 result, but a slower curriculum (frontier >= 22 in 3e7
      is the risk).
  - p(at least one of the three qualifies): ~0.55.
- **REGISTERED (Nov 16 14:01:52 EST, before it can start): THE POST-CHAIN LEARNER SCREEN** (`<scratchpad>/learner_rl2/queue_rl2.sh`,
  waiting on the chain; runs only if an arm QUALIFIES).
  - `w2/learner_w2_rl2.py` = learner_w2_rl + the chain's levers (default off). **Flag-off identity vs seed 6's curve:
    3/3 points, every shared field** (a ~1-minute training check run beside the chain's arm, disclosed). The lever
    flags run cleanly (smoke run).
  - Seed **7** (new); seed 4's config + `--head-relabel-token` + the qualifying arm's lever ((a') `--reinit-out`;
    O-X' `--ent-bout 0.05 --ent-anneal 2e7`; (b') `--no-nav`).
  - Early stops as registered: (a) head on later hearings at d = 3 < 0.25 at 3e7; (b) frontier <= 6 at 5e7. Per-sector
    table (dem / later right / later wrong, d = 3 and 12) at the 3e7 pause and at the end or early stop; the d = 3
    pause eval also carries the wiped and shuffled controls; label count at 3e7.
  - Bar: bar3.py, reach criteria against the arm's re-derived reference (0.9 x its d = 12 2nd-half hungry reach,
    >= 2000 bouts). **The life criterion still uses the old twin (`twin3/eval_d12.json`, no lever).** Under Cam's
    deaf-twin rule the twin should arguably carry the lever too; flagged for Cam, unchanged until he rules.
  - **Predictions, if it runs:** p(read forms: head later at d = 3 >= 0.5 at 3e7) 0.75 (seed 6 had 0.80);
    p(0 dead sectors among later right-head bouts at 3e7) 0.35; p(frontier > 6 at 5e7) 0.3; p(bar PASS at 1e8) 0.1.
- **CAM RULINGS (received Nov 16 14:34:34 EST; Cam's message time ~19:15Z) on the chain launch.**
  - Greedy diagnostic accepted -> (a') first; builds, identities and the disclosed learner identity run accepted.
  - **THE DEAF TWIN MUST CARRY THE LEVER** (same-architecture rule): trained as before (input zeroed) with the
    qualifying arm's lever, replaying THAT arm's frontier schedule, queued right after the learner screen; the
    learner's bar verdict waits for it. Life bar = 1.3x the new twin, LB > 1.0. The old twin (486) stays on record,
    not used.
  - decide.py needs synthetic unit tests before it may auto-launch the learner: one PASS, one secondary-only, one
    single-dead-sector fail.
- **DONE (Nov 16 14:34:34 EST) on those rulings.**
  - `chain/test_decide.py`: runs the UNCHANGED decide.py as a subprocess on fabricated trajectory files.
    **5/5 as expected:** must-pass -> PASS; secondary-only -> SECONDARY only; one dead sector (3) -> fail; all
    sectors fine but frontier 21 -> fail; dead only at d = 12 (sector 7 at 0.25) -> fail. **A mutant** (no d = 12
    floor, no dead-sector check in the secondary rule) fails a case (4/5): the tests catch it.
  - `learner_rl2/run_rl2.sh` (not yet started; checked) now trains the lever-carrying twin after the learner's
    evals (port_w2 without --oracle + the lever, `--frontier-schedule` = the qualifying arm's train JSON, 3e7),
    evaluates it at d = 12 (default 3000 steps) and only then runs bar3.py against it. bar3 already applies ratio
    >= 1.3 and the bootstrap LB > 1.0.
- **TWIN PATH CHECKED (Nov 16 15:09:37 EST):** the eval tool on the old twin's weights reproduces `twin3/eval_d12.json` on all 26
  shared fields. A lever twin (port_w2 without --oracle, `--reinit-out`, `--frontier-schedule` from o3's train JSON)
  runs and saves params (smoke run, 2.5e4 steps, not data).
- **INCIDENT (entry stamped Nov 16 17:12:15 EST): the laptop slept; the chain paused and resumed exactly.** From `pmset -g log`:
  maintenance sleeps around 15:16, then a 'Low Power Sleep' (hibernate) from 15:44:32 until a power-button wake at
  17:10:10. Nothing ran in between. Arm (a') resumed from its chunk checkpoint (exact resume; `A.log` shows
  CHUNK_STOP / resumed at 27,688,960). The curve point spanning the sleep logs 5,276 s. No data is affected; only
  the timetable moved. Also seen: heavy swap use (7.7 of 9.2 GB) from other apps on the machine, which slows the
  runs but does not change them.
- **RESULT (entry stamped Nov 16 17:18:23 EST): CHAIN ARM (a') (`--reinit-out`, Dense_2 re-init): FAIL; does not qualify (one dead
  sector). The chain moved on to O-X'.** `docs/data/port_w2/chain/`.

  | (a') | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | min |
  |---|---|---|---|---|---|---|---|---|---|
  | d = 3 | 0.96 | 0.94 | 0.93 | 0.91 | 0.93 | 0.83 | 0.90 | **0.13** | 0.13 |
  | d = 12 | 0.91 | 0.82 | 0.89 | 0.85 | 0.86 | 0.74 | 0.75 | **0.01** | 0.01 |

  - Frontier **24** (the cap) at 16.1M steps; 22 at 14.6M (o3: 22 at 23.2M). Overall d = 3 reach 0.814 (hungry
    0.860); d = 12 0.731 (hungry 0.818, 2nd half 0.762).
  - The best oracle so far: 7 of 8 sectors at 0.83-0.96 (d = 3), and sector 3 (o3's dead one) at 0.91. But sector 7
    (+x -y) is dead (< 0.30 at both d; 0.01 at d = 12). PASS: fail (min 0.13 / 0.01). Secondary: fails (dead
    sector 7).
  - **Logit split (d = 3, hearing step):** the re-init removed most of the stay default from the trunk (+1.1 to +1.7,
    against +4 to +8 for the pretrained output layer). In the working sectors the side head pushes -1.5 to -5.6
    toward walking. **In sector 7 it does NOT add stay** (side -0.82; the logit eval scored sector 7 at 0.128, just
    over the 0.10 "frozen" line, so it is classed "mid"). It simply pushes too weakly: D_stay +0.25, p(stay / eat
    / toward) 0.27 / 0.41 / 0.29.
    - Unlike o3, O-T and the learner, this is a sector that was never fully learned, not an active lock.
  - Predictions: p(PASS) 0.15 FAIL; p(qualifies) 0.3, did not; p(>= 1 dead sector) 0.55 HIT.
- **RESULT (entry stamped Nov 16 17:45:50 EST): CHAIN ARM O-X' (in-bout entropy annealed 0.05 -> 0.01 over 2e7): FAIL; does not
  qualify (min sector 0.49 < 0.75 at d = 3). NO DEAD SECTOR. The chain moved on to (b'), its last arm.**

  | O-X' | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | min |
  |---|---|---|---|---|---|---|---|---|---|
  | d = 3 | 0.93 | 0.64 | 0.95 | 0.92 | 0.98 | 0.95 | 0.98 | **0.49** | 0.49 |
  | d = 12 | 0.91 | 0.72 | 0.89 | 0.70 | 0.88 | 0.75 | 0.88 | **0.43** | 0.43 |

  - Frontier **24** at 17.6M (22 at 16.3M). Overall d = 3 reach 0.859 (hungry 0.877); **d = 12 reach 0.779, hungry
    0.871, 2nd half 0.873** (already above o3's 0.861).
  - PASS: fail (min 0.49 / 0.43). Secondary: 0 dead sectors and frontier 24 hold, but min 0.49 < 0.75 -> fails.
  - The closest arm yet: 6 sectors at 0.92-0.98 (d = 3), the two +x diagonals weak (sector 1 0.64, sector 7 0.49)
    but alive. No logit split (no sector < 0.30).
  - Compared with constant entropy (O-X: frontier 20, min 0.35), annealing kept the early exploration and let
    precision come back.
  - Predictions: p(PASS) 0.1 FAIL; p(qualifies) 0.2, did not; p(>= 1 dead sector) 0.5 -> none (miss).
- **RESULT (entry stamped Nov 16 18:11:03 EST): CHAIN ARM (b') (`--no-nav`, the trunk trained from scratch): QUALIFIES under the
  SECONDARY rule** (headline PASS: fail, at d = 12 only). `docs/data/port_w2/chain/`.

  | (b') | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | min |
  |---|---|---|---|---|---|---|---|---|---|
  | d = 3 | 0.98 | 0.97 | 0.97 | 0.96 | 0.98 | 0.94 | 0.97 | 0.97 | **0.94** |
  | d = 12 | 0.89 | 0.84 | 0.85 | 0.82 | 0.89 | 0.81 | **0.66** | 0.87 | 0.66 |

  - Frontier **24** at 12.4M (22 at 10.8M); the fastest curriculum of any oracle. d = 3 reach 0.967 (hungry 0.991,
    2nd half 0.995); d = 12 reach 0.838 (hungry 0.953, 2nd half 0.983 at the default length).
  - PASS: min at d = 3 0.94 >= 0.85 holds, frontier holds, **min at d = 12 0.66 < 0.75 fails** (sector 6, -y).
    Secondary: 0 dead sectors, min at d = 3 0.94 >= 0.75, frontier 24 >= 22 -> **QUALIFIES**.
  - No navigator prior gives no inborn stay default, and no sector locks. This matches the toy's L2 > L1u, as Cam
    noted.
  - Predictions: p(PASS) 0.15 FAIL (narrowly, at d = 12); p(qualifies) 0.3 -> QUALIFIED; p(>= 1 dead sector) 0.5 ->
    none (miss).
- **THE NEW ORACLE REFERENCE (entry stamped Nov 16 18:11:03 EST; chain step 4).** (b')'s d = 12 eval lengthened to 6000 steps
  (`B_ref_d12_long.json`): **2nd-half hungry reach 0.9747 over 2,172 bouts (>= 2000) -> the learner's reach bar is
  0.9 x 0.9747 = 0.8772** (bar3.py; the old 0.861 / 0.775 is retired and stays on record).
  - Much higher than the old bar (0.775), because this oracle has no dead sector.
- **LAUNCH (from `learner_rl2/queue_rl2.out`, automatic, entry stamped Nov 16 18:11:03 EST): THE LEARNER SCREEN, seed 7,
  relabel + `--no-nav`** (registered earlier with p: read forms 0.75; 0 dead later right-head sectors at 3e7 0.35;
  frontier > 6 at 5e7 0.3; bar PASS 0.1). Training is running (frontier 2 at 0.66M; no errors). The twin with the
  lever (`--no-nav`, replaying (b')'s schedule) runs before the bar, if the screen reaches it.
- **RESULT (entry stamped Nov 16 18:50:20 EST): THE LEARNER SCREEN, seed 7 (relabel + `--no-nav`), 3e7 PAUSE: THE READ FORMED AND
  THE CURRICULUM MOVES. FRONTIER 15** (PAUSE_AT 30,007,296; seed 6 was at 3). `docs/data/learner_w2/relabel_screen/s7_3e7/`.
  - **Head, by hearing index** (registered evals; chance 0.125):
    - d = 3: first 0.152 (n 978), **later 0.933** (n 3,673); wiped **0.119**, shuffled **0.127**.
    - d = 12: first 0.125 (n 1,108), **later 0.911** (n 2,751).
  - Hungry reach: d = 3 **0.855** true (2nd half 0.834, n 1,778) / 0.309 wiped / 0.331 shuffled; d = 12 0.792 (2nd
    half **0.761**, n 1,090). Demonstrated bouts 0.905 (d = 3) / 0.818 (d = 12).
  - **Per-sector table** (later bouts, head right; reach by sector 0-7):
    - d = 3: 0.91 0.89 0.95 0.84 0.94 0.64 0.92 0.75 (min 0.64, sector 5);
    - d = 12: 0.79 0.59 0.86 0.45 0.85 0.41 0.83 0.30 (the -x sectors 3, 5 and the diagonal 7 are weakest);
    - head wrong: 0.00-0.25. **No dead sector** (none <= 0.10; d = 12 sector 7 is at 0.30).
  - Head after a solved vs an unsolved same-sector bout: 0.997 / 0.610 (d = 3). 83% of later hearings now follow a
    solved bout (seed 6 at 3e7: 41%).
  - Relabel yield on its own mix: **51,835 memory-only labels / 100k hearings**; 76% of hearings labelled. The
    own-meal mask now gives 31,499.
  - **Registered decision: head 0.933 >= 0.5 -> continue** (automatic; training resumed). Frontier 15 > 6, so early
    stop (b) cannot fire at 5e7; the run goes to 1e8, then the evals, the lever twin and bar3 against 0.8772.
  - Predictions: p(read forms) 0.75 HIT; p(0 dead later sectors at 3e7) 0.35 HIT; p(frontier > 6 at 5e7) 0.3 ->
    already 15 at 3e7.
  - What remains for the bar: d = 12 2nd-half hungry reach 0.761 against 0.877, and life against the new twin.
- **RESULT (entry stamped Nov 16 20:26:46 EST): seed 7 at 1e8 (relabel + `--no-nav`): THE REACH CRITERIA FAIL, so the bar FAILS
  whatever the twin gives** (the life criterion and the formal bar3 verdict wait for the lever twin, now training).
  `docs/data/learner_w2/relabel_screen/s7_final/`.
  - Final frontier **21** (21 at 49.2M; no advance in the last ~5e7 steps). TRAINED at 100,007,936.
  - d = 12 eval lengthened to 24,000 steps (true / shuffled each >= 2000 2nd-half hungry bouts): 2nd-half hungry
    reach **0.564** (n 6,684), shuffled 0.335, wiped 0.425. Criteria: >= 0.8772 FAIL; >= shuffled + 0.30 = 0.635
    FAIL; >= 2x shuffled = 0.671 FAIL. Head on later hearings 0.918 (default eval); wiped / shuffled 0.13.
  - **The diagonals COLLAPSED between 3e7 and 1e8.** Later right-head reach by sector:
    - d = 3: 3e7: 0.91 0.89 0.95 0.84 0.94 0.64 0.92 0.75 -> 1e8: **0.99 0.46 0.97 0.03 0.98 0.01 0.97 0.08**;
    - d = 12 at 1e8: 0.89 0.19 0.84 0.18 0.88 0.00 0.90 0.22.
    - The four cardinal sectors are at 0.97-0.99. Diagonals 3, 5 and 7 are dead and diagonal 1 is weak.
  - **Logit split on the final weights (exploratory; d = 3, hearing step; identity checked): the same learned LOCK.**
    In the dead diagonals the young stays 76-95% of the time. The side head ADDS stay there (+0.69 / +2.72 / +3.46 in
    sectors 3 / 5 / 7). The trunk, trained from scratch, learned its own stay margin too (+2.0 / +2.3 in sectors
    3 / 5). Working sectors: side head -3.6 to -5.6.
  - **Reading:** removing the inborn prior removed the EARLY lock (3e7: no dead sector, frontier 15). The lock still
    forms LATER, on the diagonals, while the frontier sits at 21 and long-range diagonal bouts keep failing. A
    diagonal item needs two alternating move types, so "stay" can win back sector by sector.
    - The oracle (b') kept its diagonals at d = 3 (0.94-0.97). The learner lost them. The difference is the
      learner's read and the relabel targets, the only things the two do not share (CONJECTURED).
  - Predictions: p(bar PASS) 0.1 -> FAIL (reach). "0 dead sectors at 3e7" held at 3e7 but not at 1e8.
- **RESULT (entry stamped Nov 16 20:49:13 EST): THE LEARNER SCREEN seed 7, FORMAL VERDICT: FAIL** (bar3.py, `s7_bar.json`).
  - Reach: 0.564 vs need 0.8772 FAIL; vs shuffled + 0.30 FAIL; vs 2x shuffled FAIL.
  - **Life: PASS.** Learner 2,510 vs the lever twin 484 (ratio 5.19, bootstrap LB 4.87 > 1.0; need >= 1.3).
  - The lever twin (`--no-nav`, input zeroed, (b')'s frontier schedule replayed to 24, 3e7 steps) lives 484, about
    the old twin's 486. Its d = 12 2nd-half hungry reach is 0.0 (deaf, as it should be).
  - Head on later hearings 0.918, first 0.140.
  - So the learner survives far better than its deaf twin (5x), and it reads (0.92), but it reaches the named item
    at d = 12 only 56% of the time: the diagonal lock.
- **STATE (entry stamped Nov 16 20:49:13 EST):** the registered chain is complete; nothing runs except the guard. Waiting for Cam.
- **RULINGS (Cam, message headed "~07:35Z Nov 17", time copied from that header; entry stamped Nov 17 02:28:14 EST):**
  - Recorded: (a') FAIL (sector 7 never learned, not locked); O-X' FAIL (min .49, 0 dead); (b') `--no-nav`
    QUALIFIES (secondary), picked; new reference .9747 over 2,172 bouts -> bar .8772 (old .861 / .775 retired).
    Seed 7 FAIL on reach (.564 vs .877, both shuffled criteria fail), LIFE PASS (5.19x the lever twin, LB 4.87).
    On record: the read formed on a 2nd seed with a 2nd recipe (later-hearing head .92-.93); at 3e7 frontier 15,
    d = 3 hungry .855 vs wiped .309, 0 dead sectors. Hibernate incident and memory pressure: no data effect.
  - Reading: the weak spot across arms is the DIAGONALS (o3: 3; O-T: 1, 7; (a'): 7; O-X': 1, 7 weak; seed 7 at 1e8:
    3, 5, 7 dead, 1 weak; cardinals .97-.99). Cam's suspect: with 4-way moves, diagonal bouts may be structurally
    harder (two-action mix, longer Manhattan paths against a d-based timeout, adjacent-only visibility). The late
    lock formed while the frontier sat at 21.
  - FREE DIAGNOSIS G1 (world facts from code), G2 (fairness: ideal and sector-only scripted followers by sector at
    d = 3, 12, 21; unfair if diagonals use >= 1.5x the cardinal steps-to-timeout ratio), G3 (seed 7's lock timing;
    per-sector head accuracy and confidence at 1e8). Then ONE RUN: oracle (b') continued from 3e7 to 1e8, same
    recipe, per-sector tables at 5e7 and 1e8.
  - Candidate levers, not built: (L1) timeout by shortest-path length; (L2) 8-way movement; (L3) a held in-bout
    entropy floor .02. Ruling after G1-G3 + the run. Laptop on AC; Modal nothing; guard $41.
- **REGISTRATION (entry stamped Nov 17 02:28:14 EST): G1-G3 and the oracle continuation, before any of them is run.**
  - **Disclosure.** Before writing this I read `named_item.py` (place / close_and_open / observe / follower) and
    `port_w2.py`'s eat rule, so G1 below is a record, not a prediction. I also looked at seed 7's training curve
    (overall hungry reach per 5M window): .79 at 45-50M, .66 at 50-55M, i.e. the drop coincides with the frontier
    reaching 21 at 49.2M. No prediction is registered on that curve.
  - **G1 (from the code).**
    - d is the EUCLIDEAN radius: item cell = start + (round(d cos 45k deg), round(d sin 45k deg)), d an integer
      (uniform 1..frontier in training; fixed in the evals).
    - Placement: exactly on the sector's central ray, rounded to a cell. There is no spread inside the wedge.
    - Timeout: the bout closes when its step count reaches 4d (Euclidean d), so a bout has 4d actions, the final
      EAT included.
    - Eating: the item counts only when the agent stands on its cell AND takes EAT.
    - Visibility: 8-neighbour (Chebyshev <= 1), shown in the food channel of the 7x7 view.
    - Moves: 4-way (+-x, +-y), plus stay and eat. No diagonal step.
    - Arithmetic consequence (not data): shortest path = Manhattan + 1 actions, i.e. d + 1 on a cardinal and
      2 round(d / sqrt2) + 1 on a diagonal. Steps / timeout, cardinal vs diagonal: d = 3 .333 vs .417 (1.25x);
      d = 12 .271 vs .354 (1.31x); d = 21 .262 vs .369 (1.41x).
  - **G2 predictions.** A pure-geometry simulation with the world's own placement, timeout, eat and visibility rules
    (no food, energy or other agents, none of which depend on the sector).
    - IDEAL follower (shortest path to the true cell, then EAT): reach 1.000 in every sector at d = 3, 12 and 21;
      steps / timeout exactly as above. Any deviation means a simulation bug: stop and report.
    - SECTOR-ONLY follower (the code's own scripted rule: walk the sector's ray from the start, step to the item when
      it is adjacent, then EAT): reach 1.000 in all sectors, because the item lies on the ray; steps within +2 of
      the ideal.
    - Verdict: the diagonal / cardinal ratio is < 1.5 at every d, so the world is NOT unfair to diagonals by Cam's
      criterion. P(>= 1.5x at any d) = 0.03.
    - Positive control for the tool: the same followers with the timeout cut to 1.2 d must fail the diagonals at
      every d while keeping the cardinals, i.e. the simulator can see an unfair world.
  - **G3.** Only two checkpoints of seed 7 were kept (3e7 and 1e8; `s7.ckpt` is overwritten every chunk). Both
    per-sector reach tables are already on record. So G3 = those two tables next to the frontier curve, plus NEW at
    1e8 from the existing `s7_final_traj_*` records (eval-only, no new rollouts): per-sector head accuracy on later
    hearings and mean head confidence (max softmax at the hearing), at d = 3 and 12.
    - Predictions: head accuracy >= .88 in every sector at d = 3 (p .75); the diagonal-vs-cardinal gap in mean
      confidence < .05 (p .65).
    - Meaning: if both hold, the read is intact on the diagonals and the lock is on the action side (where the logit
      split already points).
  - **ONE RUN: oracle (b') continued, 3e7 -> 1e8.**
    - Exactly the chain's arm B flags, resumed from a COPY of `chain/B.ckpt` (the original stays as evidence).
    - Leg 1 to 5e7: params, then the chain's per-sector evals (d = 3 and 12, `decide.py`).
    - Leg 2 to 1e8: from the same checkpoint copy. port_w2 saves no checkpoint at the end, so leg 2 replays <= 19
      iterations from the last saved state and RNG. Then the same per-sector evals.
    - ETA: (b') ran 3e7 in 23 min, so ~55 min of training plus ~5 min of evals.
    - At 3e7: diagonal mean at d = 12 = .837 (.840 / .822 / .811 / .874); min d = 12 = .661 (sector 6, a cardinal).
    - Outcome classes at 1e8, on the same tables:
      - LOCK = >= 1 diagonal < .30 at d = 3 or d = 12, OR the diagonal mean at d = 12 <= .637 (a drop >= .20);
      - KEEP = 0 sectors < .30, the diagonal mean at d = 12 >= .737, and min d = 3 >= .85;
      - anything else = PARTIAL, reported as such for Cam.
    - p(LOCK) .30, p(KEEP) .45, p(PARTIAL) .25. The same classes are reported at 5e7.
- **RESULT (entry stamped Nov 17 02:31:30 EST): G1-G3** (`docs/data/port_w2/fairness_g/`: g2.py / g2.json, g3.py / g3.json).
  - **G1** as registered (code facts), plus one fact added after registration:
    - The in-bout position input is `clip(torus(start - pos) / 9, +-1)` per axis (`named_item.hear`).
    - On a DIAGONAL both axes reach 9 at d = 13 (round(13 / sqrt2) = 9). Beyond that the input cannot tell an
      x-heavy path from a y-heavy one; only adjacent visibility and the GRU's own count remain. On a CARDINAL only
      the along-axis component saturates; the perpendicular one stays readable, so drift off the axis is always
      visible.
    - Seed 7 sat at frontier 21 from 49.2M: with d uniform on 1..21, 9 of the 21 values (13..21) are in the
      saturated diagonal regime.
    - The d = 3 / 12 tables never probe that regime: the d = 12 diagonal item is at (8, 8).
    - This is code plus arithmetic, not a measured cause. Oracle (b') trained at frontier 24 from 12.4M and held
      its diagonals at 3e7; the oracle continuation tests whether it does so late.
  - **G2: all predictions hit.**
    - Ideal and sector-only reach 1.000 in all 8 sectors at d = 3, 12 and 21.
    - Steps, cardinal / diagonal: 4 / 5, 13 / 17, 22 / 31. Steps / timeout .333 / .417 (1.25x), .271 / .354
      (1.31x), .262 / .369 (1.41x).
    - Slack (timeout - shortest path), cardinal / diagonal: 8 / 7, 35 / 31, 62 / 53. The 4d timeout never binds
      for a competent follower, which is evidence against L1.
    - Positive control (timeout 1.2 d): every diagonal fails and every cardinal passes, at all three d. The tool sees
      an unfair world.
    - Honest limits:
      - Under 4-way moves with a Euclidean d, the ratio tends to sqrt2 = 1.414, so Cam's 1.5x criterion cannot
        fire in this geometry at any d; "not unfair by the criterion" is close to true by construction.
      - Both followers are deterministic and know the exact ray. The sector-only follower is the code's own
        ray-tracker, and its search branch never triggers because the item is placed exactly on the ray.
      - So G2 cannot see what Cam actually suspects: noise in the two-action mix, and steering through a
        saturated offset with adjacent-only visibility.
    - Offered, NOT run: G2b. A noisy follower, and one that steers only through the clipped offset, by sector at
      d = 3 / 12 / 21. Pure geometry, seconds. Predictions to be registered first if Cam wants it.
  - **G3: both predictions hit.**
    - Seed 7 at 1e8, later hearings: head accuracy >= .88 in every sector at d = 3 (min .914, sectors 3 and 6).
    - Mean confidence: cardinals .960 vs diagonals .948, gap .012 < .05.
    - The stronger point (not registered): from 3e7 to 1e8 at d = 12, diagonal head accuracy ROSE while reach fell:
      - sector 5: head .851 -> .952, reach given right head .41 -> .00;
      - sector 7: head .831 -> .913, reach given right head .30 -> .22.
    - At d = 3 the right-head diagonals at 1e8 are .46 / .03 / .01 / .08 with head .93-.95 and confidence .90-.98.
      So the read improved while reach collapsed: the lock is on the ACTION side, as the logit split showed.
    - Observation, not registered: d = 12 sector 6 (a cardinal) has head .873.
    - Timing: only the 3e7 and 1e8 checkpoints exist. At 3e7 the diagonals were already weaker at d = 12 (right-head
      reach .59 / .45 / .41 / .30 vs cardinals .79-.86) and sectors 5, 7 at d = 3 (.64, .75). So the lock was
      seeded by 3e7 and completed later.
    - The training curve's overall hungry reach falls .79 -> .66 between the 45-50M and 50-55M windows, when the
      frontier reached 21. That drop is confounded with the three new long distances (19-21) entering the mix, so
      it does not time the lock.
  - **The oracle continuation runs** (`oc/run_oc.sh`, detached, registered in `laptop_jobs.sh` QUEUES). It resumed
    from the checkpoint copy at 29,982,720 steps (3 iterations before B's 3e7 end; within the registered <= 19).
- **RULINGS (Cam, message headed "~07:45Z Nov 17", time copied from that header; entry stamped Nov 17 02:46:22 EST):**
  - G1-G3 accepted. L1 DROPPED (the timeout never binds). The lock is action-side. The curve-peek disclosure is
    accepted.
  - NEW LEAD HYPOTHESIS, OFFSET-CLIP BLINDNESS:
    - beyond d ~ 13 on a diagonal the agent cannot sense x-vs-y drift, so long diagonal bouts fail;
    - those failures make "move" negative in diagonal contexts, and the stay lock spreads down to every diagonal
      distance;
    - the timing fits: seeded once the frontier passed ~13, completed at 21.
  - G2b approved (below). The oracle continuation runs on as registered.
  - L4 (not built): widen the offset sense (clip >= 32 per axis, or a non-saturating encoding). Also: report from
    the code whether the memory RECORD stores the clipped displacement.
  - STANDING: checkpoints every 1e7 in all runs from now on.
- **REGISTRATION (entry stamped Nov 17 02:46:22 EST): G2b, before it is run.**
  - Setup: pure geometry with the world's rules (G2). By sector, at d = 3, 9, 13, 17, 21; 200 bouts per cell.
    The follower is the code's own `named_item.follower` rule, reimplemented in numpy for speed and cross-checked
    against the original on random states before use:
    - EAT on the item;
    - step to the item when it is adjacent (8-neighbour, what the view shows);
    - else the move maximising (offset + move) . u - 2 |(offset + move) x u|, where u is the sector direction.
  - Arms:
    - (a) OFFSET-ONLY: the offset the follower uses is the agent's input, `clip(off / 9, +-1) x 9` per axis. No
      hidden counter. Ties are broken by the first move in action order, as `argmax` does.
    - (b) (a) with 10% random actions (uniform over the 6 actions).
    - (c) CONTROL: (a) with the unclipped offset. Also (c') = (c) + 10% noise, the matched control for (b).
    - (d) EXTRA, not in Cam's list: (a) with random tie-breaking. On the diagonal ray +x and +y tie exactly. Once
      the offset saturates, (a)'s first-in-order tie rule walks along one axis forever, so (a) fails by a
      systematic drift. (d) shows how much of the failure is that rule, not the blindness itself.
  - My reading before the run (from the arithmetic): the diagonal item at d = 13 is at (9, 9), exactly where
    saturation starts, so d = 13 should still pass; d = 17 (12, 12) and d = 21 (15, 15) need steering blind.
  - Predictions:
    - (a): cardinals 1.0 at every d; diagonals 1.0 at d = 3, 9, 13 and 0.0 at d = 17, 21 (deterministic, so all
      200 bouts per cell are identical). p .85.
    - (b): cardinals >= .95 at every d; diagonals >= .85 at d <= 9, >= .5 at d = 13, <= .15 at d >= 17. p .65.
    - (c): 1.0 everywhere (it must). (c'): >= .95 everywhere. p .9.
    - (d): cardinals 1.0; diagonals 1.0 at d <= 13, .5-.95 at d = 17, .3-.85 at d = 21. p .6.
  - Reading rule:
    - Cam's bar: (a) and (b) pass the cardinals at every d and fail the diagonals at d >= 17 = the hypothesis is
      confirmed for a memoryless offset-steerer.
    - Limit: this shows the input CANNOT support blind diagonal steering without a counter. It does not show that
      the network's lock comes from it; the oracle continuation and an L4 run would.
    - If (d) recovers much of the diagonal reach, the blindness costs a memoryless policy only partially.
  - Code answer (Cam item 5): the memory RECORD stores the UNCLIPPED displacement. `disp =
    torus(s3.pos - start)` at the bout's close, written as disp / 24 (`learner_w2_rl2.py`; `mem_write` in
    `named_item.py`). Only the in-bout offset INPUT is clipped at 9.
  - Standing rule (checkpoints every 1e7) applied to the running oracle continuation: a light watcher
    (`oc/snap_oc.py`, in QUEUES) copies the atomic checkpoint at the first save >= each 1e7 from 5e7. 3e7 is
    chain/B.ckpt. 4e7 was missed: the watcher started at ~4.6e7.
- **RESULT (entry stamped Nov 17 02:48:24 EST): G2b, OFFSET-CLIP BLINDNESS: every prediction hit; Cam's bar is met**
  (`docs/data/port_w2/fairness_g/g2b.py`, `g2b.json`).
  - Tool check: the numpy follower matched `NI.follower` on 4,000 random in-bout states (4000 / 4000), after one fix.
    The first version computed in float64 and disagreed on 27 states. All 27 were exact diagonal ties, which the
    JAX original breaks by float32 rounding. The fix computes in float32 with JAX's own u.
  - Reach by sector (0..7), 200 bouts per cell; cardinals = 0, 2, 4, 6:

    | arm | d = 3 | d = 9 | d = 13 | d = 17 | d = 21 |
    |---|---|---|---|---|---|
    | (a) offset-only (the agent's clipped input) | all 1.00 | all 1.00 | all 1.00 | card 1.00, diag 0.00 | card 1.00, diag 0.00 |
    | (b) (a) + 10% random actions | all 1.00 | 0.99-1.00 | 0.99-1.00 | card 1.00, diag 0.00-0.01 | card 0.99-1.00, diag 0.00 |
    | (c) CONTROL: unclipped | all 1.00 | all 1.00 | all 1.00 | all 1.00 | all 1.00 |
    | (c') unclipped + 10% noise | all 1.00 | 0.99-1.00 | 0.99-1.00 | all 1.00 | 0.99-1.00 |
    | (d) offset-only, random tie-break | all 1.00 | all 1.00 | all 1.00 | card 1.00, diag .78-.81 | card 1.00, diag .59-.64 |

  - Scored: (a) hit exactly. (b) hit (d = 13 diagonals 1.00 against the predicted >= .5). (c) / (c') hit. (d) hit
    (.79 in .5-.95; .62 in .3-.85).
  - Reading:
    - With the offset the agent actually has, a memoryless steerer reaches every cardinal at every d and every
      diagonal up to d = 13 (the item at (9, 9) is where saturation starts).
    - It loses ALL diagonals at d >= 17 when it resolves the blind tie systematically, and 20-40% when it resolves
      it at random.
    - The same steerer with the unclipped offset reaches everything, with or without noise. So the clip alone makes
      long diagonal bouts unsolvable for a policy without a counter. Cam's bar is met: the hypothesis is CONFIRMED
      at the input level.
  - Limit: this shows the input cannot support blind diagonal steering. It does not show that seed 7's lock came
    from it. A GRU can count, and the learner's diagonals also failed at d = 3 / 12, where the offset is
    unsaturated; Cam's "spread down" step is the untested link. The oracle continuation and an L4 arm test that.
  - The memory record stores the UNCLIPPED displacement (code fact, registered entry). The clip is only on the
    in-bout offset input.
- **RULINGS (Cam, message headed "~07:55Z Nov 17", time copied from that header; entry stamped Nov 17 03:06:48 EST):**
  - G2b CONFIRMED and accepted. The caveat is recorded: causation for seed 7's lock (incl. d = 3 / 12) is untested.
  - **L4 ADOPTED as a world / sense fix**, whatever the oracle continuation shows. Spec: in-bout offset input =
    clip(off, +-48) / 24 per axis, behind `--offset-wide`.
  - SEQUENCE after the clipped continuation ends:
    - (i) oracle (b') + L4 fresh to 1e8, tables at 3e7 / 5e7 / 1e8; reference from 1e8 if PASS or secondary;
    - (ii) lever twin, `--no-nav` + L4, (i)'s schedule, 3e7;
    - (iii) learner seed 8, relabel + `--no-nav` + L4, to 1e8, per-sector tables at every 1e7 at d = 3, 12, 21;
      bar = 0.9 x (i)'s reference, life vs (ii).
    - A late diagonal lock in (i) despite L4 -> STOP before (iii) and report (then L3).
  - The clipped continuation is now a diagnostic only.
- **BUILD (entry stamped Nov 17 03:06:48 EST): L4 `--offset-wide`** (throng-toy e91353f).
  - `w2/offset_wide.py` `hear_wide`: token and flag as `NI.hear`; offset = clip(torus(start - pos), +-48) / 24.
  - Flag in `learner_w2_rl2.py` (edited in place, not running). `port_w2.py` and `learner_w2_rl_traj.py` are re-read
    by the running continuation, so they were built as copies (`*_ow.py`); the queue folds them into the
    originals (mv) only after the continuation ends.
  - Checks (`w2/test_offset_wide.py`, all pass):
    - unit: 5,000 random states; token and flag identical; offset = exact torus offset / 24, and equal to `NI.hear`
      x 9 / 24 within 9 cells.
    - G2b follower (a) fed the WIDE input reaches 8 / 8 sectors at every d = 3..24.
    - Fed the original input it fails every diagonal at d = 15..24 and no cardinal.
    - A mutant (wide, but clipped at 9 cells) is caught.
  - Flag-off identity:
    - `port_w2_ow` vs (b')'s curve: 3 / 3 rows;
    - `learner_w2_rl2` vs seed 7's curve: 3 / 3 rows;
    - `learner_w2_rl_traj_ow` vs chain B's d = 3 eval: 27 / 27 keys.
    - Flag-on changes the first curve row (reach .539 vs .602), so the flag does act.
- **RESULT (entry stamped Nov 17 03:06:48 EST): clipped oracle continuation at 5e7** (`oc_5e7_verdict.json`; 02:51:39 / 02:52:38
  copied from `oc/run_oc.out`).
  - d = 3: .961 / .767 / .942 / .932 / .956 / .922 / .896 / .966.
  - d = 12: .892 / .589 / .692 / .796 / .833 / .777 / .853 / .860.
  - Still qualifies (secondary).
  - Registered class at 5e7: **PARTIAL**: 0 dead; diagonal mean d = 12 .756 (>= .737); min d = 3 .767 (< .85).
  - Sector 1 (a diagonal) slipped from 3e7 (d = 3 .968 -> .767, d = 12 .840 -> .589), and so did sector 2 at d = 12.
- **REGISTRATION (entry stamped Nov 17 03:06:48 EST): the L4 sequence**, before it runs (`scratchpad/l4/run_l4.sh`, queued
  behind the continuation by `queue_l4.sh`; both in `laptop_jobs.sh` QUEUES).
  - Disclosure: the continuation's 5e7 table above was seen before these predictions.
  - (i):
    - legs of 1e7 (params + a checkpoint copy at every 1e7; port_w2 has no pause, so each leg replays <= 19
      iterations from its last save);
    - tables at 3e7 / 5e7 / 1e8 with the chain's evals + `decide.py`, plus d = 21 by sector (info);
    - late-lock class at 1e8 vs (i)'s OWN 3e7 table, with the registered rules (`l4/lockcheck.py`, 5 synthetic
      cases pass): LOCK = a diagonal < .30 at d = 3 or 12, or the diagonal d = 12 mean down >= .20; KEEP = 0 dead,
      the diagonal mean within .10, min d = 3 >= .85; else PARTIAL.
    - Proceed to (ii) and (iii) only if NOT LOCK and 1e8 QUALIFIES; otherwise stop and report.
    - The reference = the 1e8 params, lengthened to >= 2000 2nd-half hungry bouts.
  - (ii): exactly the seed 7 twin recipe + `--offset-wide`, `--frontier-schedule` = (i)'s curve, 3e7 (legs of 1e7).
  - (iii): seed 7's recipe + `--offset-wide`, seed 8.
    - Pauses at every 1e7 (exact checkpoint + params), each with a per-sector table at d = 3, 12, 21.
    - Early stop A: head on later hearings at d = 3 < .25 at 3e7. Early stop B: frontier <= 6 at 5e7.
    - Then the d = 12 evals, lengthened, and bar3.py vs (i)'s reference and (ii).
  - Predictions:
    - (i): frontier 24 by 2e7 (p .8); 3e7 qualifies (p .7); 1e8 class KEEP .45 / PARTIAL .30 / LOCK .25;
      1e8 qualifies (p .6); the d = 21 diagonal reach within .10 of the cardinals at 1e8 (p .6).
    - (ii): life 380-600 (p .7); d = 12 hungry reach <= .05 (p .9).
    - (iii):
      - no early stop A (p .8); head on later hearings at d = 3 >= .5 at 3e7 (p .7); no early stop B (p .85);
      - frontier >= 22 at 1e8 (p .4);
      - every diagonal later-right reach at d = 3 >= .30 at 1e8 (p .45);
      - bar reach PASS (p .2); life PASS (p .85).
  - ETA: the continuation ends ~40 min after this entry; (i) ~90 min; (ii) ~25 min; (iii) ~4 h.
- **RULING (Cam, message headed "~08:25Z Nov 17", time copied from that header; entry stamped Nov 17 03:19:05 EST): accepted, no changes.**
  - The L4 build, the checks, the fold-in and the watcher fix are accepted.
  - The clipped continuation runs to 1e8 as registered. Reading rule: clipped LOCK / PARTIAL plus L4 KEEP = causal
    evidence that the cap drives the late diagonal lock.
  - Report at (i)'s 3e7 and 1e8 tables and at seed 8's 3e7 and 5e7 pauses. Other 1e7 tables are logged only, unless
    a sector drops >= .3 between two consecutive tables.
- **RESULT (entry stamped Nov 17 04:37:21 EST): clipped oracle continuation at 1e8** (`docs/data/port_w2/oc_clipped/`; times copied
  from `run_oc.out` and `queue_l4.out`: leg 2 started 02:52:38, trained 04:34:29, table and OC_DONE 04:35:05; the L4
  copies were folded in and (i) started 04:35:57).
  - d = 3: .983 / .895 / .981 / .969 / .988 / .878 / .964 / .979.
  - d = 12: .913 / .820 / .889 / .823 / .924 / .753 / .797 / .859.
  - `decide.py`: **PASS** (min d = 12 .753), and so also secondary and qualifies.
  - Registered class at 1e8 vs the 3e7 base: **KEEP** (p .45, hit). 0 dead; diagonal mean at d = 12 .814 (base .837,
    down .023); min d = 3 .878.
  - The 5e7 PARTIAL was a transient dip. Sector 1 recovered (d = 3 .767 -> .895, d = 12 .589 -> .820), and no
    sector dropped >= .3 between consecutive tables.
  - Checkpoints every 1e7 kept from 5e7 (`oc_ckpt_{5..10}e7.ckpt`, scratch; 4e7 missed, disclosed earlier).
  - ETA miss: leg 2 took 102 min for 5e7 steps, not the ~33 min registered. On AC power throughout. The cause is not
    known. (i)'s ETA is likely too short by the same factor.
  - **Reading under Cam's rule.** The clipped run is KEEP, so the pair (clipped, L4) cannot give the registered
    causal evidence that the cap drives the late diagonal lock, whatever L4 shows.
  - What is shown: with the same flags, the clipped oracle does NOT late-lock its diagonals at d = 3 or 12 between
    3e7 and 1e8.
  - What is not shown: anything about the saturated regime. The d = 3 / 12 tables never probe it (diagonal
    saturation starts at d = 13). So the cap's effect on the oracle at d >= 13 is still unmeasured.
  - Seed 7's late lock (a learner) is not explained by this run. The cap remains a candidate there only through its
    frontier-21 training mix (9 of 21 d values saturated on the diagonals).
- **REGISTRATION (entry stamped Nov 17 04:37:21 EST): clipped oracle at 1e8, d = 21 by sector** (eval only on `oc_1e8.params`, the
  chain's flags without `--offset-wide`, `oscreen/bysec_o.py`; light, beside (i)).
  - Why: (i) reports d = 21 by sector at 1e8 with the wide input. Without a clipped d = 21 table, that number has
    no baseline.
  - Prediction: diagonal mean reach at d = 21 below the cardinal mean by >= .10 (p .5).
  - Meaning: a gap >= .10 here plus L4 within .10 = the cap matters in the saturated regime, for the oracle.
- **RESULT (entry stamped Nov 17 04:38:08 EST): clipped oracle at 1e8, d = 21 by sector** (`oc_clipped/oc_1e8_d21_bysec.txt`).
  - Reach by sector: .78 / .72 / .84 / .63 / .87 / .58 / .71 / .72 (n 217-274 per sector).
  - Cardinal mean .80; diagonal mean .66. The gap is .14 (>= .10): **the prediction hit (p .5).**
  - The network is far above the offset-only follower's 0.00 on the diagonals at d = 21. It compensates partly, but
    it pays about .14 on the diagonals in the saturated regime, which the d = 3 / 12 tables cannot see.
  - This is the baseline for (i)'s d = 21 table at 1e8. If (i)'s diagonals come within .10 of its cardinals, the cap
    costs the oracle reach in the saturated regime. That is a weaker claim than "the cap drives the late lock",
    which this pair can no longer test.
- **RESULT (entry stamped Nov 17 05:03:50 EST): L4 (i) oracle + `--offset-wide` at 3e7: does NOT qualify; sector 7 DEAD**
  (`docs/data/port_w2/l4/`; times copied from `queue_l4.out`: frontier 20 at 1e7 04:44:49, 24 at 2e7 04:53:04,
  table 05:02:02).

  | O4 3e7 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
  |---|---|---|---|---|---|---|---|---|
  | d = 3 | .979 | .907 | .973 | .896 | .958 | .516 | .883 | **.003** |
  | d = 12 | .879 | .780 | .860 | .699 | .841 | .489 | .832 | **.000** |
  | d = 21 | .75 | .65 | .79 | .32 | .57 | .25 | .70 | **.00** |

  - `decide.py`: PASS no, secondary no, QUALIFIES no (dead sector 7, +x -y).
  - Predictions: frontier 24 by 2e7 (p .8) **hit**; 3e7 qualifies (p .7) **miss**.
  - Extra, unregistered, eval only (d = 3 on the saved 1e7 / 2e7 params, `o4_1e7_2e7_d3_bysec_extra.txt`): sector 7
    is .00 at 1e7 and .00 at 2e7. So it was **never learned**; this is not a late lock. Sector 5 (the other -y
    diagonal): .65 -> .91 -> .52 at 1e7 / 2e7 / 3e7, a drop of .39 between the last two.
  - Precedent: chain arm (a') (clipped) also had sector 7 dead and "never fully learned", and O-X' had sector 7 the
    weakest (.49). (b') clipped happened to learn all eight. Every arm is one seed, so this table cannot separate
    "L4 hurts sector 7" from the oracle's known run-to-run fragility on the +x -y diagonal.
  - The sequence continues as registered: (i) trains to 1e8; (ii) and (iii) run only if 1e8 is not LOCK and
    qualifies. My odds that it qualifies at 1e8: .15 (a sector at 0.00 for 3e7 steps rarely comes back).
- **LOG (entry stamped Nov 17 05:19:38 EST): L4 (i) at 5e7** (table 05:19:07 copied from `queue_l4.out`). This one is logged, not
  reported: no sector dropped >= .3 from 3e7.
  - d = 3: .933 / .812 / .927 / .916 / .943 / .925 / .945 / .005.
  - d = 12: .921 / .719 / .803 / .894 / .892 / .862 / .890 / .000.
  - d = 21: .80 / .55 / .72 / .57 / .80 / .77 / .85 / .00.
  - Still does not qualify: sector 7 is dead (5e7 steps at 0.00). Sector 5 has recovered (.52 -> .93 at d = 3).
- **RESULT (entry stamped Nov 17 06:01:59 EST): L4 (i) at 1e8: does NOT qualify; registered class LOCK (by the rule, on a sector that
  was never learned); the sequence STOPPED before (ii) / (iii) as registered** (table and STOP 06:00:09 copied from
  `queue_l4.out`; `docs/data/port_w2/l4/`; checkpoints at every 1e7 kept in scratch, `o4_ckpt_{1..10}e7.ckpt`).

  | O4 1e8 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
  |---|---|---|---|---|---|---|---|---|
  | d = 3 | .986 | .585 | .591 | .915 | .975 | .954 | .969 | **.002** |
  | d = 12 | .898 | .553 | .778 | .787 | .858 | .805 | .821 | **.000** |
  | d = 21 | .77 | .43 | .73 | .49 | .68 | .60 | .75 | **.00** |

  - `lockcheck.py` vs (i)'s own 3e7 table: **LOCK**. The trigger was sector 7 < .30. The other LOCK test did not
    fire: the diagonal mean at d = 12 ROSE, from .492 to .536.
  - Sector 7 was at 0.00 from 1e7 onward, so this is an early never-learned sector, not a LATE lock. The registered
    rule does not tell the two apart. The script's STOP message ("late diagonal lock despite L4; L3 next") follows
    the rule's wording; it is not a finding about late locking. The stop itself is right either way: 1e8 does not
    qualify.
  - **Report rule fired (>= .3 between consecutive tables, 5e7 -> 1e8):** sector 2 (+y, a CARDINAL) at d = 3,
    .927 -> .591 (-.34). Sector 1 also fell, .812 -> .585 (-.23), as did sector 3 at d = 21 (.57 -> .49).
  - d = 21: cardinal mean .73; diagonal mean .38 (.51 without the dead sector 7). Clipped baseline at 1e8: .80 / .66.
  - Predictions for (i): frontier 24 by 2e7 (p .8) **hit**; 3e7 qualifies (p .7) **miss**; 1e8 class LOCK (p .25)
    **by the rule**; 1e8 qualifies (p .6) **miss**; d = 21 diagonals within .10 of the cardinals (p .6) **miss**.
  - **Reading (one seed each; not established).**
    - On this seed the wide-offset oracle is worse than the clipped (b') on every summary: a dead diagonal from the
      start, a late slump on sectors 1 / 2 at d = 3, and a larger diagonal deficit at d = 21.
    - So widening the input did not buy the diagonals in the saturated regime, even though the information is
      provably in the input (the G2b follower on the wide input is 8/8).
    - Two explanations are open:
      (1) run-to-run fragility on the +x -y diagonal: (a') also never learned sector 7;
      (2) a cost of L4 itself. The wide scale shrinks one cell from .111 to .042 of input range, a 2.7x loss of
      near-field resolution, and the slumps are at d = 3.
    - Neither is tested.
  - Nothing runs now except the guard. Waiting for Cam's ruling.
- **CORRECTION AND ADDITIONS (entry stamped Nov 17 06:03:19 EST) to "L4 (i) at 1e8" above.**
  - **Corrected (withdrawn wording):** "one cell from .111 to .042 of input range".
    - In absolute input units one cell is .111 (clipped, /9) vs .042 (wide, /24): the 2.7x stands.
    - The wide input spans +-2, not +-1. As a share of its range a cell is 1/18 vs 1/96, about 5x.
    - The wide channel also feeds values up to 2 where the clipped one never exceeds 1. That is a second, untested,
      possible cost.
  - **Scored:** my added odds of .15 that (i) qualifies at 1e8: it did not.
  - **Reworded:** "run-to-run fragility" is the wrong name for explanation (1).
    - Sector 7 was dead in (a'), the weakest in O-X' (.49) and dead in L4 (i): 3 of 4 oracle arms. That is a
      systematic +x -y deficit.
    - Every oracle arm ran with `port_w2.py`'s default `--seed 0` (argparse default; no command passes one), and so
      did every eval. The deficit may be tied to seed 0's init or world, or to a code-level asymmetry.
    - A second-seed pair should be read for WHICH sector dies: sector 7 again on a new seed = structural (look for a
      code asymmetry); a different sector = seed-tied.
  - **Selection caveat:** the clipped (b') was continued BECAUSE it qualified at 3e7; L4 (i) is a fresh draw. That
    biases "worse than clipped on every summary" against L4. A fresh pair removes it.
- **RULING (Cam, message headed "~13:00Z Nov 17", time copied from that header; entry stamped Nov 17 07:54:40 EST).**
  - Recorded:
    - Clipped (b') at 1e8: KEEP, PASS. The 5e7 PARTIAL was transient. The d = 21 baseline is .66 / .80.
    - L4 (i) FAIL: sector 7 never learned; sectors 1 / 2 slumped 5e7 -> 1e8; the >= .3 alerts are recorded.
    - The "LOCK -> L3" branch does NOT apply: it was written for a late lock, and this sector was never learned.
    - Caveats (a) seed 0 systematic, (b) selection and (c) near-field resolution are accepted, and so is the
      correction. The leg-2 slowness is noted, cause unknown.
  - Reading: the clip hypothesis for the late lock is WEAKENED. **L4 DROPPED**; the /9 offset stays. **L4' parked.**
  - STEP A (free, now):
    - A1, a code audit for any sector asymmetry, +x -y especially: MOVES order and action indexing; argmax
      tie-breaks; item placement rounding on each ray; torus wrap at the item cell; eat / visibility checks; sector
      binning of the head label; the scripted parent's path rule. Show the sector-7 item cells at d = 3 / 12 / 21
      next to sectors 1 / 3 / 5.
    - A2, eval only: d = 3 by-sector tables on o4 6e7..9e7, and a logit split of sector 7 at 1e8.
  - STEP B (laptop, under "keep going", p first):
    - If A1 finds a defect: fix it, then clipped (b') fresh on seeds 0 AND 1 to 3e7, nothing else changed. Report.
    - If A1 is clean: **L2, 8-WAY MOVEMENT**. Add 4 diagonal steps at a cardinal step's energy cost; timeout,
      visibility, the /9 offset and everything else unchanged.
      - Checks: flag-off identity; a scripted sector + offset-only follower (no counter) reaches 8/8 at d = 3..24.
      - Then oracle (b') + 8-way on seeds 0 and 1, 3e7 each, by-sector tables at d = 3 / 12 / 21.
      - If both qualify: reference from seed 0 (bar3, >= 2000 bouts), then the twin + learner seed 8 (relabel +
        no-nav + 8-way) to 1e8, as previously queued. Otherwise report.
    - Why 8-way: under 4-way moves a diagonal splits "toward" over two actions while "stay" is one action. That is
      a structural stay advantage in exactly the sectors that keep dying. Diagonal steps also remove the cap
      blindness on the ray.
  - Modal nothing; guard $41; laptop on AC.
- **REGISTRATION (entry stamped Nov 17 07:54:40 EST): Step A, before the A2 evals and before the A1 write-up.**
  - Disclosure: while reading the ruling I had already re-read `named_item.py`, `port_w2.py`, `env.py` (MOVES, step,
    observe) and `RecAgent` (`learnability.py`). In them I saw no sector-specific defect so far.
    - In particular, the oracle one-hot is x[118:126] and sector 7 is x[125], the LAST column. RecAgent's side input
      is x[100:] + x[98:100], so x[125] does reach the network; no off-by-one slice drops it.
    - So the A1 odds below are partly informed.
  - A1: P(a defect that makes some sector structurally harder for the network) .12; P(one that singles out sector
    7) .06.
  - A2:
    - sector 7 < .05 at d = 3 at every one of 6e7..9e7 (p .95);
    - the sector 1 / 2 slump is GRADUAL, i.e. no single 1e7 interval has a drop >= .2 in sector 1 or 2 at d = 3
      (p .45);
    - logit split, sector 7 at 1e8, d = 3, hearing step: p(toward) < .2 (p .8); p(eat) > p(stay) (p .55, from the
      (a') precedent of .41 eat vs .27 stay).
- **RESULT (entry stamped Nov 17 07:56:30 EST): Step A.** A1 is CLEAN: no sector asymmetry in the code. A2: sector 7 has an ACTIVE
  learned stay; the oracle policy is volatile per sector. Files: `docs/data/port_w2/stepA/` (`a1_audit.py` /
  `.json`, `bysec_6to9.txt`, `o4_1e8_logit_split.json`).
  - **A1**, tested numerically with the code's own functions (`a1_audit.py`; FAILS = []):
    - Placement: a helper matching `NI.place` (4000 / 4000 draws) puts every sector's item at d = 1..24 exactly
      symmetric. Cardinals (+-d, 0) / (0, +-d); diagonals (+-m, +-m) with m = round(d / sqrt2). No d / sqrt2 lies
      within 1e-3 of a half, so half-to-even rounding never acts.

      | sector | d = 3 | d = 12 | d = 21 |
      |---|---|---|---|
      | 1 (+x +y) | (2, 2) | (8, 8) | (15, 15) |
      | 3 (-x +y) | (-2, 2) | (-8, 8) | (-15, 15) |
      | 5 (-x -y) | (-2, -2) | (-8, -8) | (-15, -15) |
      | **7 (+x -y)** | **(2, -2)** | **(8, -8)** | **(15, -15)** |

    - Torus wrap: starts at all four corners, two edges and the centre give the same offsets for every sector.
    - MOVES = stay, -x, +x, +y, -y, eat. Every diagonal has exactly 2 toward moves (sector 7: +x, -y); every
      cardinal has 1. Stay and eat do not move (checked through `env.step`).
    - Eat: item open AND position == item cell AND action == EAT, evaluated before the step. No sector term.
    - Visibility: with the agent at each of the 49 offsets around the item, for every sector at d = 3 / 12 / 21, the
      mark is in the right window cell exactly when Chebyshev <= 1, and nowhere else.
    - Sector binning: `learnability.sector`, `relabel.sector_of` (with the record's /24 round trip) and
      `traj_analysis.sector_of` all return k on every placed item. Over a 49 x 49 box the cells per sector are
      248 / 352 alternating (cardinal / diagonal), identical across the four of each kind.
    - Tie-breaks:
      - The policy samples (categorical); argmax is used only under `--greedy-bout`, which no eval here passes.
      - The scripted parent (`step_toward`) breaks |dx| = |dy| ties x-first, so every diagonal alternates x, y.
        Sector 7's path is +x, -y, ...; all four diagonals take 16 moves at d = 12.
    - The oracle one-hot is x[118:126]; sector 7 = x[125] reaches RecAgent's side input (x[100:]).
    - Sector draw: `randint(0, 8)`, counts 459-536 in 4000.
    - Prediction P(defect) .12: none found, as expected.
  - **A2 (1), d = 3 by sector on o4 6e7..9e7** (with 3e7 / 5e7 / 1e8 from the run):

    | o4 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
    |---|---|---|---|---|---|---|---|---|
    | 5e7 | .93 | .81 | .93 | .92 | .94 | .93 | .95 | .01 |
    | 6e7 | .97 | .92 | .93 | .92 | .97 | **.23** | .97 | .01 |
    | 7e7 | .99 | .94 | .97 | .95 | .95 | .81 | .98 | .00 |
    | 8e7 | .96 | .88 | .92 | .95 | .97 | .95 | .93 | .00 |
    | 9e7 | .99 | .96 | .97 | .97 | .98 | .97 | .97 | .00 |
    | 1e8 | .99 | **.59** | **.59** | .92 | .98 | .95 | .97 | .00 |

    - Sector 7 < .05 throughout (p .95): **hit**.
    - The sector 1 / 2 slump is ABRUPT and late: .96 / .97 at 9e7 -> .59 / .59 at 1e8. "Gradual" (p .45): **miss**.
    - New: sector 5 collapsed to .23 at 6e7 and recovered by 8e7. The policy loses and regains whole sectors
      within 1e7. Any single table, including the 1e8 verdicts of every arm so far, is a snapshot of a volatile
      policy.
  - **A2 (2), logit split at 1e8, d = 3, hearing step** (D = logit minus the best toward move; trunk + side):

    | sector | reach | D_stay (trunk + side) | D_eat | p(stay) | p(eat) | p(toward) |
    |---|---|---|---|---|---|---|
    | **7** | .00 | **+4.18** (-.02 + 4.20) | +2.55 | **.62** | .28 | .08 |
    | 1 | .59 | -2.11 (+.09 - 2.20) | -1.12 | .18 | .28 | .49 |
    | 2 | .59 | -.86 (+.72 - 1.59) | -.19 | .26 | .38 | .32 |
    | 5 | .95 | -4.55 | -6.43 | .05 | .03 | .91 |
    | 0 | .99 | -6.02 | -8.16 | .01 | .01 | .97 |

    - p(toward) < .2 for sector 7 (p .8): **hit**. p(eat) > p(stay) (p .55): **miss** (.28 vs .62).
    - Sector 7's stay is ACTIVE and comes from the side path (the GRU, which sees the oracle sector): +4.2. The
      trunk is neutral (-.02). This is unlike (a''s) sector 7, where the side pushed toward too weakly. Here the
      network has learned "stay" for that sector.
    - The slumped sectors 1 / 2 show the same pattern in a mild form: the side still pushes toward, but stay and eat
      take about half the mass.
  - A1 is clean, so Step B is **L2, 8-way movement**, as ruled.
- **BUILD + REGISTRATION (entry stamped Nov 17 08:00:59 EST): L2, 8-way movement (`--moves8`), and Step B's oracle runs, before they
  run.**
  - Build (comm-toy, flag default off):
    - `env.Cfg.moves8` + `env.MOVES8`: actions 6..9 = (+1, +1), (-1, +1), (-1, -1), (+1, -1), the diagonal steps
      toward sectors 1 / 3 / 5 / 7. `env.step` charges `d_move` for any move, so a diagonal step costs exactly what
      a cardinal step costs.
    - `RecAgent(n_act=10)`: Dense_2 and side_head get 10 outputs; `--topo` refuses 8-way.
    - The previous-action one-hot keeps its 6 columns in place; columns 6..9 are APPENDED at x[126:130], so the
      oracle slot stays x[118:126].
    - `port_w2.py` / `learner_w2_rl_traj.py --moves8` (rec learner, `--no-nav` only; asserted). Timeout, visibility,
      the /9 offset, eat and placement are unchanged.
  - Checks:
    - Flag-off identity: `port_w2` (b') flags 3 / 3 curve rows identical to the earlier identity run
      (`l4id/port_off.json`, itself identical to (b')'s); `learner_w2_rl_traj` on chain/B.params at d = 3, 27 / 27
      keys identical.
    - Flag-on acts: first curve row differs (hungry reach .623 vs .613); the trained net uses actions 6..9 (a 1.6e5
      step net at d = 3: 31k / 15k / 23k / 14k of 384k actions); logits are (.., 10).
    - `w2/test_moves8.py`, ALL PASS:
      - env: actions 0..5 move as 4-way; 6..9 are the diagonals; per-step energy cardinal = diagonal (stay is
        cheaper).
      - The scripted sector + offset-only follower (no counter, the CLIPPED /9 input) with 8 moves reaches 8 / 8
        sectors at every d = 3..24.
      - Negative control: the same follower with 4 moves fails 40 (sector, d) cells, all diagonals at d >= 15.
      - Mutant (action 9 = (+1, +1)) is caught: sector 7 fails.
  - Geometry note (arithmetic): with 8 moves a diagonal item at d is m = round(d / sqrt2) steps away, a cardinal one
    d steps. The follower used 3 / 9 / 16 actions on sector 7 vs 4 / 13 / 22 on sector 0 at d = 3 / 12 / 21. The
    diagonals become the SHORTER paths. Also every sector now has exactly 3 moves within 45 deg of it (4-way:
    diagonals 2, cardinals 1), against 1 stay and 1 eat.
  - Run: `scratchpad/m8/run_m8.sh` (in `laptop_jobs.sh` QUEUES).
    - Seeds 0 then 1, (b') flags + `--moves8`, legs of 1e7 (params + checkpoint copy every 1e7). d = 3 by-sector
      tables at 1e7 / 2e7 are logged.
    - At 3e7: the chain's evals (eval seed 0 for both), `decide.py`, d = 21 by sector.
    - Both qualify -> the seed 0 reference (3e7 params, >= 2000 2nd-half bouts), then the lever twin (8-way,
      `--no-nav`, seed 0's curve, 3e7) and its d = 12 eval. Otherwise STOP and report.
    - The learner (seed 8, relabel + no-nav + 8-way, to 1e8) needs an 8-way build of the ep learner. It is built as
      copies while the oracles run and queued only after its own checks pass.
  - Predictions (each seed at 3e7):
    - frontier 24: s0 .75, s1 .7;
    - qualifies: s0 .55, s1 .5, both .35;
    - >= 1 dead sector (< .30) in either seed: .4; sector 7 dead in seed 0: .15;
    - d = 21 diagonal mean >= cardinal mean - .10: s0 .65; diagonal mean > cardinal mean at d = 21 (shorter paths):
      .5 per seed.
  - Report rule: report at each seed's 3e7 table and at a STOP. 1e7 / 2e7 tables are logged unless a sector drops
    >= .3 between consecutive tables.
- **BUILD + REGISTRATION (entry stamped Nov 17 08:06:28 EST): the 8-way ep learner (seed 8), before it runs.**
  - Build: comm-toy branch `moves8-learner`, in a separate worktree so that no file the running oracle jobs re-read
    was touched.
    - `EpAgent` / `EpAgentDev` take `n_act` (Dense_2, side_head).
    - `learner_w2_rl2.py --moves8`: Cfg, Dx + 4, appended prev-action columns; learner policy with `--no-nav` only.
    - `learner_w2_rl_traj.py`: the ep path accepts `--moves8`.
    - The scripted parent stays 4-way ("everything else unchanged").
  - Checks (`docs/data/port_w2/m8/learner_identity/`):
    - flag-off `learner_w2_rl2` (seed 7 recipe, 3 rows): 3 / 3 identical to `l4id/rl2_off.json`;
    - flag-off ep traj eval on seed 7's params at d = 3: 27 / 27 keys identical between the old and new code;
    - flag-on (seed 8, 1 row) acts: actions 6..9 are used (28k / 29k / 28k / 24k of 384k);
    - the traj evaluator and rl2's own evaluator agree on the flag-on net's d = 3 reach (.181 / .181).
  - Queue: `scratchpad/m8/queue_m8l.sh` (in QUEUES).
    - It waits for `run_m8.sh`. Only if both oracles qualify and the twin is done does it fast-forward merge the
      branch into comm-toy (nothing running) and run `run_m8l.sh`.
    - `run_m8l.sh` is the L4 (iii) script with `--offset-wide` -> `--moves8`, the reference `o8_ref_d12_long.json`
      and the twin `tw8_eval_d12.json`. Pauses at every 1e7 with d = 3 / 12 / 21 tables; early stops A (3e7) and
      B (5e7) as before.
  - Predictions (seed 8 + 8-way, if it runs):
    - no early stop A (p .8); head on later hearings at d = 3 >= .5 at 3e7 (p .7); no early stop B (p .85);
    - frontier >= 22 at 1e8 (p .45);
    - every diagonal later-right reach at d = 3 >= .30 at 1e8 (p .55); every sector, diagonal or cardinal, >= .30
      (p .4);
    - bar reach PASS (p .2); life PASS (p .85).
  - Reports: at the 3e7 and 5e7 pauses, and at any >= .3 drop between consecutive tables.
- **RESULT (entry stamped Nov 17 08:28:20 EST): 8-way oracle, seed 0, at 3e7: does NOT qualify; sector 2 (+y, a CARDINAL) DEAD,
  collapsed between 2e7 and 3e7** (times copied from `m8/run_m8.out`: frontier 17 at 1e7 08:09:58, 24 at 2e7
  08:18:13, table 08:27:06; `docs/data/port_w2/m8/`).

  | O8 s0 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
  |---|---|---|---|---|---|---|---|---|
  | d = 3, 1e7 (log) | .77 | .87 | .84 | .88 | .85 | .93 | .79 | .88 |
  | d = 3, 2e7 (log) | .78 | .85 | .79 | .80 | .76 | .69 | .71 | .80 |
  | d = 3, 3e7 | .774 | .908 | **.052** | .893 | .907 | .902 | .896 | .923 |
  | d = 12, 3e7 | .470 | .859 | **.000** | .857 | .844 | .846 | .780 | .892 |
  | d = 21, 3e7 | .33 | .69 | **.00** | .75 | .74 | .71 | .59 | .69 |

  - The >= .3 rule fired: sector 2 at d = 3, .79 -> .05 (2e7 -> 3e7).
  - Diagonals are all >= .89 at d = 3; sector 7 is at .92 (.89 at d = 12). The weak sectors are now cardinals:
    sector 2 dead, sector 0 .77 / .47.
  - d = 21: diagonal mean .71 vs cardinal mean .42.
  - Predictions (s0):
    - frontier 24 (p .75): **hit** (at 2e7);
    - qualifies (p .55): **miss**;
    - >= 1 dead sector in either seed (p .4): **hit**;
    - sector 7 dead (p .15): no;
    - d = 21 diagonal >= cardinal - .10 (p .65): **hit**;
    - diagonal > cardinal at d = 21 (p .5): **hit**.
  - **Extra, eval only (the chain's standing rule: a logit split on any dead sector).** At 3e7, d = 3, hearing step,
    toward = the 3 moves within 45 deg (an 8-way-aware copy, `logit_split8.py`; toward sets checked, e.g. sector 2
    = +y, (+1, +1), (-1, +1)):
    - sector 2: p(stay / eat / toward) .42 / .29 / .13; D_stay +1.76 (trunk +.23, side +1.53).
    - every other sector: p(toward) .71-.92, D_stay -2.5 to -5.5, with the side pushing toward.
  - **Reading (one seed; not established).**
    - With 8-way moves every sector has 3 toward actions, yet one sector again collapsed into a learned stay
      driven by the side path. The collapse is abrupt and late (after the frontier hit 24), the same kind as
      sector 5 at 6e7 and sectors 1 / 2 at 1e8 in o4.
    - This time it is a cardinal. So the "split toward vs one stay" asymmetry is not needed for a sector to die. It
      may still raise the rate on diagonals.
    - Seed 1 is running. The sequence stops after it, because seed 0 does not qualify.
- **RESULT (entry stamped Nov 17 08:54:20 EST): 8-way oracle, seed 1, at 3e7: does NOT qualify (no dead sector; min d = 3 .64).
  Step B STOPPED as registered; the learner did not start** (times copied from `m8/run_m8.out`: frontier 16 at
  1e7 08:35:10, 23 at 2e7 08:43:24, table and STOP 08:52:19).

  | O8 s1 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
  |---|---|---|---|---|---|---|---|---|
  | d = 3, 1e7 (log) | .75 | .82 | .76 | .85 | .85 | .87 | .83 | .80 |
  | d = 3, 2e7 (log) | .65 | .66 | .51 | .60 | **.31** | .68 | **.42** | .73 |
  | d = 3, 3e7 | .701 | .788 | .636 | .780 | .718 | .787 | .717 | .792 |
  | d = 12, 3e7 | .411 | .776 | .316 | .718 | .316 | .678 | .410 | .737 |
  | d = 21, 3e7 | .20 | .59 | .12 | .62 | .12 | .50 | .20 | .60 |

  - The >= .3 rule fired on the logged tables: sector 4 .85 -> .31 and sector 6 .83 -> .42 (1e7 -> 2e7). Both came
    back by 3e7 (.72 / .72).
  - `decide.py`: no dead sector, but min d = 3 .64 < .75, so it is not secondary and does not qualify.
  - All four cardinals are weak at long range: d = 12 .32-.41, d = 21 .12-.20. The diagonals are .68-.78 and
    .50-.62.
  - Predictions (s1): frontier 24 (p .7) **hit** (at 3e7); qualifies (p .5) **miss**; both qualify (p .35)
    **miss**; d = 21 diagonal >= cardinal - .10 (p .65) **hit**; diagonal > cardinal (p .5) **hit**.
  - **Reading across Step B (two seeds; not established).**
    - 8-way movement removed the diagonal deficit and reversed it: on both seeds the diagonals are the strong
      sectors, and the cardinals are weak (seed 1) or dead (seed 0, sector 2).
    - Neither seed qualifies, while clipped 4-way (b') on seed 0 did.
    - The sector collapses persist: s0 sector 2 dead into a learned stay; s1 sectors 4 / 6 fell .4-.5 within 1e7
      and recovered.
    - Across o4, (a'), O-X' and both 8-way seeds, the common thread is abrupt, sector-specific collapse and
      recovery of the oracle policy. The geometry decides WHICH sectors are vulnerable, not WHETHER one is.
  - Nothing runs except the guard. Branch `moves8-learner` is unmerged (kept). Waiting for Cam's ruling.
- **RULING (Cam, message headed "~14:10Z Nov 17", time copied from that header; entry stamped Nov 17 09:15:38 EST).**
  - Recorded:
    - A1 clean; A2 accepted (o4 sector 7 = an active learned stay; any single table is a snapshot).
    - Step B: the 8-way oracle FAILS on both seeds; stopping was correct.
    - The 4-way "split toward" asymmetry is NOT necessary for a sector to die. Cam's 8-way rationale is refuted as
      the cause; geometry sets WHICH sectors are exposed.
  - Cam's added reading to test, **H-COST**. The sectors that die are the ones weakest at LONG d beforehand
    (4-way: diagonals; 8-way: cardinals). The hearing-time policy can't see d, and a move costs 3.3x a stay. So in
    a sector whose long bouts mostly fail, "go" can pay less on average than "stay". Stay is then locally right and
    absorbing: no practice, so no recovery.
  - Option (3) as worded (random rotation of the frame) is a no-op: the world is isotropic. A real tie needs a
    D4-equivariant policy: new inborn wiring (M's card first), and it ties cardinals to cardinals only. Parked as
    the fallback.
  - STEP C (free, eval / log only, beside D):
    - C1: PPO logs around each collapse event vs quiet windows: approx KL, clip fraction, entropy, LR. Events: o8
      s0 sector 2 (2e7 -> 3e7); o8 s1 sectors 4 / 6 (1e7 -> 2e7); o4 sector 5 (5e7 -> 6e7); o4 sectors 1 / 2
      (9e7 -> 1e8); clipped (b') sector 1 (4e7 -> 5e7). Skip any not logged. Cam p(no collapse-specific spike) .6.
    - C2: at the checkpoint BEFORE each event, per sector, >= 300 hungry bouts with d from that run's training
      distribution at the time. Report success, mean extra move energy per bout, net payoff (food gained minus
      extra move energy) and d = 21 reach. Cam p(the sector that dies next has the lowest net payoff, or the
      lowest d = 21 reach, in >= 3 events) .55.
    - Also: the training d-distribution at frontier 24, and one meal's energy relative to the move cost.
  - STEP D (launch now): D1 = oracle (b') + 8-way + **d_move = 0**, seeds 0 and 1, 3e7 each, tables at 1e7 / 2e7 /
    3e7 at d = 3 / 12 / 21. The controls are the 8-way s0 / s1 tables.
    - Checks first: flag-off identity; flag-on changes energy on move steps only.
    - Collapse event = a sector dropping >= .3 between consecutive tables, or falling < .30 after having been
      >= .60. The controls had 3 events in 2 seeds.
    - Outcomes:
      - (a) 0 events and both qualify: H-cost SUPPORTED. Continue s0 to 1e8 (tables every 1e7) as the reference
        candidate. Then the twin (8-way + d_move 0, 3e7): if free movement does not keep listening worth it (life
        >= 1.3x, LB > 1.0), STOP before seed 8. Otherwise merge moves8-learner and run seed 8 (relabel + no-nav +
        8-way + d_move 0) to 1e8.
      - (b) <= 1 event but a seed does not qualify: report.
      - (c) >= 2 events or a dead sector: H-cost not sufficient. Report. Next candidates: the D4 tie, or LR
        annealing if C1 shows spikes.
      - Cam p: (a) .35, (b) .30, (c) .35.
  - **MEASUREMENT RULE (registered before any reference or learner verdict):**
    - A verdict uses the last three 1e7 tables, not one snapshot; reach = the mean of the three.
    - A sector < .30 in the final table = FAIL whatever the mean.
    - The reference is measured the same way: the bar3 long eval on each of the last three checkpoints, averaged.
      The bar stays 0.9 x reference.
  - Modal nothing; guard $41; laptop on AC; moves8-learner stays unmerged unless (a).
- **BUILD + REGISTRATION (entry stamped Nov 17 09:21:12 EST): D1 (H-cost test), before it runs.**
  - Build (comm-toy):
    - `port_w2.py` / `learner_w2_rl_traj.py --d-move X` overrides `env.Cfg.d_move`.
    - `port_w2.py --ppo-log`: after each iteration's updates, ONE extra forward pass on that iteration's batch logs
      approx KL (two estimators), clip fraction (|ratio - 1| > .2), entropy (all steps and in-bout) and LR. It never
      enters the gradient.
  - Checks (`docs/data/port_w2/d1/identity_check/`):
    - `test_dmove.py` ALL PASS: d_move 0 removes exactly .003 of energy on move steps (4-way actions 1..4; 8-way also
      6..9) and nothing elsewhere; position and food are identical. World: a move costs .0043, a stay .0013; with
      d_move 0 both cost .0013.
    - Flag-off identity: (b') 3 / 3 rows; traj 27 / 27 keys.
    - `--moves8 --ppo-log`: 3 / 3 rows identical to the 8-way control seed 0's own first three rows, so logging
      does not change training; 60 PPO lines (one per iteration).
    - d_move 0 acts: row 1 has fewer hungry bouts (229 vs 406) and lower reach (.48 vs .62). With cheaper moves
      energy falls more slowly, so fewer bouts open (hunger gate).
  - Run: `scratchpad/d1/run_d1.sh` (QUEUES). Seeds 0 then 1, legs of 1e7, tables at every 1e7 at d = 3 / 12 / 21
    with `decide.py`, `--ppo-log` on.
    - Outcome by `d1_outcome.py`. EVENTS are counted on the d = 3 tables, as the controls' 3 were (only d = 3 exists
      for the controls at 1e7 / 2e7); d = 12 events are listed for information. Self-test: on the controls' tables
      it finds exactly the 3 registered events plus the dead sector, giving class (c); flat tables give (a).
    - The case "1 event and both qualify" is not covered by (a) / (b) / (c). The script stops and reports it as
      unregistered.
    - (a) -> s0 to 1e8. Then the 3-table rule (`decide3.py` on 8e7 / 9e7 / 1e8). If it qualifies, the reference =
      the mean of the long d = 12 evals at 8e7 / 9e7 / 1e8, then the twin (3e7) + its eval. The life gate and the
      learner are done by hand.
    - Qualification at 3e7 is `decide.py` on the 3e7 snapshot, as for the controls. The three-table rule is applied
      to the reference (1e8); the 3e7 three-table version is reported as information.
  - Predictions:
    - (a) .25, (b) .30, (c) .45. The 8-way controls collapsed with cheap stays; with d_move 0, stay still pays the
      same basal cost as go, so H-cost predicts fewer collapses. But o4 / 8-way collapses also hit sectors that were
      not the weakest (sector 2 at .79 -> .05).
    - Frontier 24 by 3e7: s0 .6, s1 .6 (fewer bouts per step, so a slower gate).
    - The PPO log shows a KL or clip-fraction spike (> 2x the run's median) within the 1e7 window of any D1
      collapse event, if events occur: .35.
- **C1 RESULT + C2 REGISTRATION (entry stamped Nov 17 09:22:04 EST).**
  - **C1: all five events SKIPPED, none was logged.** `port_w2.py` never logged approx KL, clip fraction or
    entropy before `--ppo-log` (built today for D1). The logs of the runs concerned (`m8/o8s0.log`, `o8s1.log`,
    `l4/o4.log`, `oc/oc.log`) contain only CURVE rows (reach, frontier, food, bout share). LR was a constant 3e-4
    (Adam, no schedule) in every run. D1 carries the new log, so any D1 collapse can be checked.
  - **C2 design** (`scratchpad/c2/run_c2.sh`, `c2.py`; eval only, beside D1):
    - The checkpoint BEFORE each event, with the run's own flags:
      - o8 s0 2e7 (sector 2 dies; F = 24);
      - o8 s1 1e7 (sectors 4 / 6; F = 16);
      - o4 5e7 (sector 5);
      - o4 9e7 (sectors 1 / 2);
      - clipped (b') at **3e7** for its sector 1 event. Its 4e7 checkpoint was missed (disclosed earlier), so the
        checkpoint before spans 3e7 -> 5e7.
    - d ~ uniform{1..F}. That IS the oracle's training distribution: `LA.sampler` with no lookahead = floor(U x F) +
      1. At frontier 24, uniform on 1..24: half the bouts have d > 12, and 9 / 24 have d >= 16.
    - Plus a d = 21 eval. Per sector, hungry bouts (closed, not by death, never sated): success, moves per bout,
      extra move energy (.003 x moves), net payoff (.1 x eaten - extra move energy; generic intake is not recorded
      per bout, so the share of bouts with a generic meal is reported instead), success at d <= 12 vs > 12, and
      d = 21 reach.
    - Hit = the dying sector is the lowest on net payoff OR on d = 21 reach. For two-sector events, either sector.
  - Meal vs move cost (arithmetic): an item is +.1 energy; a move costs .003 more than a stay. One meal pays for 33
    extra moves. At d = 21 a 4-way diagonal needs ~31 moves, an 8-way cardinal 21. In reward units at a typical
    bout-opening E = .65: a meal is about +.40 (20 x (.15^2 - .05^2)); one extra move costs about .018.
  - Predictions:
    - Cam's (lowest net payoff or d = 21 reach in >= 3 of 5 events) .45;
    - the dying sector has NEGATIVE mean net payoff in >= 2 events .2;
    - >= 300 hungry bouts per sector in every eval .8 (else the eval is lengthened and that is disclosed).
- **DEVIATION (entry stamped Nov 17 09:28:35 EST): D1 restarted once, before any table.** The first launch (09:21:16, copied from
  its `run_d1.out`) ran at ~11k steps/s against the control's ~19k: a 40% loss to D1.
  - Two causes: the C2 evals running beside it, and `--ppo-log` doing a forward pass on all 128 sequences.
  - It was stopped at 1.5M steps (frontier 2; no table, nothing read beyond the speed). The partial files are in
    `scratchpad/d1_aborted1/`.
  - `--ppo-log` now uses 16 of the 128 sequences. Alone, 3 rows: 34.1 s with the log vs 32.1 s without (+6%). The
    training rows are still identical to the 8-way control (3 / 3).
  - D1 was relaunched from scratch, unchanged otherwise. Evals beside D1 (C2, the fun pack) now run with XLA held to
    one thread. The fun pack is paused if D1 slows by > 20%.
- **FUN PACK (Cam, message headed "~14:20Z Nov 17", time copied from that header; entry stamped Nov 17 09:31:13 EST): registration
  of F2 / F3 before any run.** Eval only, lowest priority beside D1, run at macOS background QoS (`taskpolicy -c
  background`); paused if D1 slows by > 20%. Files under `docs/fun/`. Tool: `scratchpad/fun/traj_fun.py`, a copy of
  `learner_w2_rl_traj.py` with two flags:
  - `--implant-rot R`: at every LATER, undemonstrated hearing, before that step's forward pass, rotate the stored
    displacement of every record of the heard token by R degrees (R = 0 is the control: same path, no change).
  - `--dump`: adds the GRU state, input, energy, parent position, head softmax and the top attended slot.
  - **F2 false memory**, seed 7 at 3e7, d = 6 (long enough for a clear heading, short enough for many solved
    records), conditions R = 0 / 90 / 180.
    - Unit: hearings with at least one record of the heard token, >= 300 per condition. Implanted sector = true
      sector + R / 45; the share of edited records that were solved is reported.
    - Heading = sector of (position - start) at the first step with Chebyshev distance >= 3.
    - Reported: heading to implanted / true / other, head argmax vs each, reach.
    - Predictions: control head accuracy vs true >= .8 (p .7); at 90 deg the head points to the implanted sector
      >= .5 (p .6); heading to the implanted sector >= .4 (p .5); reach drops by >= .3 vs control (p .6); 180 deg
      behaves like 90 (heading to implanted >= .4, p .5).
  - **F3 odometer probe.** Nets: oracle (b') at 1e8 (`oc_1e8.params`, clipped, 4-way) and learner seed 7 at 3e7.
    - d = 21, 8 eval worlds, `--dump`.
    - Steps: in-bout steps where the true displacement since the hearing exceeds 9 on an axis. Target = the
      MAGNITUDE on that axis.
    - Probe: ridge, fitted separately on each (axis, sign) subset, trained on worlds 0-5 and tested on worlds 6-7.
      Held-out R^2, averaged with n weights. The sign alone is readable from the clipped input, so it is factored
      out.
    - Features: the GRU state after the step's input (h2_t) vs the displacement at t.
    - Controls: the same inputs replayed through a random-init net of the same architecture; and the raw input x_t.
    - Predictions: oracle R^2 >= .5 (p .55); learner s7 R^2 >= .5 (p .4); random-init R^2 < .2 (p .75); raw input
      R^2 < .1 (p .85).
  - F1 (video) has no prediction.
- **RESULT (entry stamped Nov 17 09:34:37 EST): C2. Net payoff / d = 21 reach before each collapse predicts the dying sector in 1
  of 5 events (2 of 5 if already-dead sectors are excluded). Cam's p .55 and my .45: miss. H-cost as a SELECTION
  rule is not supported.** Files: `docs/data/port_w2/c2/`.
  - Hungry bouts per sector >= 300 in every table used: the two 8-way evals were lengthened to 6000 steps
    (320-437 per sector; the first, 3000-step versions had 174-255 and are kept but not used). "Every eval >= 300"
    (p .8): miss.
  - Per event, at the checkpoint before (net = .1 x eaten - .003 x moves, per hungry bout):

    | event | dying | its success / net / r21 | lowest net (living) | lowest r21 (living) | hit |
    |---|---|---|---|---|---|
    | o8 s0 2e7 | 2 | .70 / +.004 / .59 | **2** (+.004) | 6 (.41) | yes (net) |
    | o8 s1 1e7 | 4, 6 | .91 / +.057 / .81; .84 / +.044 / .80 | 0 (+.023) | 2 (.24) | no |
    | o4 5e7 | 5 | .99 / +.046 / .97 | 7 dead (+.006); living: 1 (+.028) | 7 dead (.00); living: 1 (.79) | no |
    | o4 9e7 | 1, 2 | .96 / +.041 / .88; .97 / +.057 / .95 | 7 dead; living: **1** (+.0407; sector 5 +.0408) | 7 dead; living: 6 (.83) | registered: no; excluding dead: yes (a tie) |
    | clipped (b') 3e7 | 1 | .94 / +.038 / .94 | 6 (+.027) | 3 (.86) | no |

    - The registered computation ranked ALL sectors, so o4's long-dead sector 7 is "lowest" in both o4 events.
      Excluding it is post hoc and is shown as such.
  - No dying sector had a negative mean net payoff (the short eval gave -.005 for o8 s0 sector 2; the lengthened one
    gave +.004). "Negative in >= 2 events" (p .2): did not happen.
  - **What it shows.**
    - Three of the five collapses hit sectors that were healthy just before: o4 sector 5 at .99 success, o8 s1
      sectors 4 / 6 at .91 / .84, clipped sector 1 at .94. They were not the weakest at long d, and not the lowest
      payoff.
    - Only o8 s0 sector 2 fits H-cost: the weakest, net about 0, 22 moves per bout.
    - A class-level pattern does hold, post hoc. In 4-way every diagonal costs ~18-19 moves against ~12-13 for a
      cardinal, so the diagonals are the lowest-payoff CLASS. Every 4-way collapse was a diagonal.
  - Training d-distribution: the oracle's `LA.sampler` without lookahead = uniform{1..frontier}; at frontier 24,
    P(d > 12) = .5, P(d >= 16) = .375.
  - Meal vs move: +.1 per item = 33 extra moves. Measured extra-move energy per hungry bout is .02-.07, so 20-70% of
    a meal goes to moving.
  - D1 runs on. A collapse at d_move = 0 would test the cost part directly.
- **F2 ANALYSIS RESTRICTION (entry stamped Nov 17 09:38:51 EST), written before any F2 number was read.**
  - `--implant-rot` edits the memory in place and the edit persists. A token's records are therefore rotated AGAIN
    at each of its later hearings: 90 + 90 = 180, and 180 + 180 = 0.
  - The analysis therefore uses only each token's SECOND hearing in a life (counted from the last death). There the
    edited record set is exactly the record of the first, parent-led bout, edited once.
  - Bouts after it in that life are contaminated and are not used. The unit "hearings with >= 1 record" becomes
    "second hearings with >= 1 record". The predictions are unchanged.
- **RESULT (entry stamped Nov 17 09:43:52 EST): FUN PACK** (`docs/fun/`, README there). Eval only, background QoS. D1's rows stayed
  at ~7.9 s per 20 iterations while it ran (the control alone: ~8 s).
  - Identity: the copy `traj_fun.py` with no new flag reproduces `learner_w2_rl_traj.py` (27 / 27 keys).
  - **F1:** two clips. (1) Seed 7 at 3e7: first hearing with the parent, later hearing alone, guided by its own
    record of that word. (2) Seed 7 at 1e8: a sector-3 bout where record and head say sector 3 with full
    confidence and the young sits until timeout.
  - **F2 false memory (causal):** at the second hearing, the head follows the implanted record (.92 / .91 at 90 /
    180 deg vs .02 / .01 true). The heading follows it (.61 / .62, the same rate as the control's heading to the
    true sector, .61). Reach .71 -> .00.
    - Predictions: control head >= .8 (p .7) **hit** (.90); 90-deg head to implanted >= .5 (p .6) **hit**;
      heading to implanted >= .4 (p .5) **hit**; reach drop >= .3 (p .6) **hit**; 180 like 90 (p .5) **hit**.
    - The memory record is causal for both the head and the walk.
  - **F3 odometer:** no net decodes distance past the clip (held-out R^2 <= .10 for every feature set).
    - Predictions: oracle >= .5 (p .55) **miss**; learner >= .5 (p .4) **miss**; random-init < .2 (p .75) **hit**;
      raw < .1 (p .85) **hit**.
    - Disclosed changes after the first pass, which had broken numbers (R^2 down to -10514):
      - the target is capped at |d| <= 30 (agents that time out wander past the torus wrap at 48);
      - the ridge uses a std floor and alpha chosen by CV on the training worlds;
      - added: a within-9 POSITIVE CONTROL (raw input R^2 1.00, so the probe works) and two post-hoc controls, raw
        input without energy / age, and energy / age only.
    - A reading I gave in chat after the first pass, "energy acts as a step counter", is WITHDRAWN: energy alone
      decodes nothing (R^2 ~0).
    - Also: the trained GRU state carries even the in-range offset poorly (R^2 .15-.28 vs .97 for a random GRU).
      The policy reads the offset from the input directly, so there is no internal path-integration state to
      extend past the clip.
- **RESULT (entry stamped Nov 17 10:02:42 EST): D1 seed 0 (8-way + d_move 0) at 3e7: frontier only 17, so it cannot qualify
  (decide.py needs >= 22). No d = 3 event.** Times copied from `d1/run_d1.out`: frontier 5 at 1e7 09:43:11, 12 at
  2e7 09:52:38, 17 at 3e7 10:01:20.

  | D1 s0 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
  |---|---|---|---|---|---|---|---|---|
  | d = 3, 1e7 | .68 | .75 | .65 | .61 | .44 | .68 | .83 | .89 |
  | d = 3, 2e7 | .92 | .81 | .75 | .79 | .74 | .85 | .79 | .91 |
  | d = 3, 3e7 | .96 | .92 | .76 | .93 | .89 | .87 | .98 | .88 |
  | d = 12, 2e7 | .72 | .66 | .79 | .75 | .68 | .74 | .78 | .87 |
  | d = 12, 3e7 | .51 | .67 | .55 | .89 | .43 | .64 | .77 | **.50** |
  | d = 21, 3e7 | .54 | .51 | .41 | .79 | .33 | .50 | .68 | .43 |

  - Events on d = 3 (the registered count): 0. For information, on d = 12 sector 7 fell .87 -> .50 (2e7 -> 3e7), a
    drop >= .3. That is outside the registered count, which follows the controls' d = 3 tables.
  - The curriculum is much slower than the control (frontier 17 vs 24 at 3e7): d_move 0 halves the bouts that open.
    "Frontier 24 by 3e7" for s0 (p .6): **miss**.
  - PPO log (median / max per 1e7 window):
    - approx KL .009 / .045 -> .015 / .050 -> .020 / .071;
    - clip fraction .10 / .26 -> .15 / .43 -> .18 / .29;
    - in-bout entropy .72 -> .47 -> .15.
    - As the in-bout policy becomes nearly deterministic, each update moves it more, at a constant LR of 3e-4.
  - Seed 1 is running. The outcome is decided after it; with s0 not qualifying it cannot be (a).
- **RESULT (entry stamped Nov 17 10:29:03 EST): D1 OUTCOME = (c) by the registered rule: 2 d = 3 events (both in seed 1), no
  dead sector; seed 0 does not qualify (frontier 17), seed 1 does. H-cost is NOT sufficient. STOPPED; waiting for
  Cam.** Times copied from `d1/run_d1.out`: s1 frontier 10 at 1e7 10:10:05, 21 at 2e7 10:18:43, 24 at 3e7 10:27:21;
  outcome 10:28:06. Files: `docs/data/port_w2/d1/` (incl. `d1s{0,1}_ppo.jsonl`).

  | D1 s1 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
  |---|---|---|---|---|---|---|---|---|
  | d = 3, 1e7 | .89 | .91 | .69 | .77 | .67 | .95 | .93 | .92 |
  | d = 3, 2e7 | **.57** | .72 | .68 | .75 | .62 | **.61** | .64 | .70 |
  | d = 3, 3e7 | .84 | .95 | .92 | .97 | .91 | .93 | .93 | .94 |
  | d = 12, 3e7 | .50 | .89 | .75 | .94 | .82 | .95 | .94 | .88 |
  | d = 21, 3e7 | .31 | .84 | .64 | .85 | .73 | .79 | .87 | .60 |

  - Events (registered, d = 3): s1 sector 0, .89 -> .57, and sector 5, .95 -> .61, both 1e7 -> 2e7. Both recovered by
    3e7. s0 had 0 d = 3 events (its d = 12 sector 7 drop is listed for information). The controls had 3 events in
    2 seeds; D1 has 2.
  - Kind of event: in s1 the 2e7 table is a BROAD dip (mean d = 3 .84 -> .66, every sector down) while the frontier
    jumped 10 -> 21. The control s1 events (sectors 4 / 6) were also inside a broad dip while the frontier went
    16 -> 23. The registered event rule does not separate broad dips from single-sector collapses; both arms are
    counted the same way.
  - Seed 1 qualifies at 3e7 (secondary: d = 3 .84-.97, min d = 12 .50 on sector 0), so with free moves seed 1
    learned all eight sectors. Seed 0's curriculum (frontier 17) kept it from qualifying.
  - PPO log, s1 per 1e7 window (median KL .009 -> .016 -> .020; max .064 / .058 / .062; clip fraction .11 -> .15 ->
    .19; in-bout entropy .70 -> .51 -> .35). The event window (1e7 -> 2e7) has no larger KL maximum than the window
    before it. "A spike > 2x the median within an event window" (p .35): **no** at window level. The KL maximum is
    above 2x the median in EVERY window, events or not. Finer timing is not possible: the tables are 1e7 apart.
  - Predictions: Cam (a) .35 / (b) .30 / (c) .35, mine .25 / .30 / .45. Outcome (c). s1 frontier 24 by 3e7 (p .6):
    **hit**; s0 (p .6): **miss**.
  - **Reading.**
    - Making moves free removed the late single-sector lock seen in the 8-way controls (no dead sector, s0 sector 2's
      learned stay did not recur).
    - It did not remove the transient dips, and on seed 0 it slowed the curriculum (frontier 17).
    - So the move cost plausibly contributes to a sector locking into stay, but a cheap stay is not needed for
      dips to happen.
    - Across D1 the policy's in-bout entropy falls steadily while the per-update KL and clip fraction rise at a
      constant LR.
- **REGISTERED (entry stamped Nov 17 11:46:46 EST): Cam Nov 17 ~16:40Z rulings; refined EVENT RULE + re-score; E1 (8-way + TARGET-KL
  early stop) design, checks and predictions. Written before any E1 training data.**
  - Recorded from Cam:
    - C1 skipped; C2 missed (long-d trigger REFUTED); D1 = (c), closed with no extension; d_move 0 NOT adopted.
    - The PPO trend is the main new fact.
    - Working model: TRIGGER = optimization (the policy hardens while per-update change grows at a fixed LR); PERSISTENCE =
      move cost.
  - Refined event rule (`docs/data/port_w2/e1/events_v2.py`, d = 3 tables, consecutive):
    - BROAD dip = mean drop >= .10, or >= 5 of 8 sectors drop >= .10 (logged).
    - SECTOR EVENT = drop >= .3, or < .30 after >= .60, while the mean drops < .10 (counted). This is the literal reading; a
      'strict' count that also excludes 5-of-8 broad transitions is reported beside it.
    - DEAD = d = 3 sector < .30 in a table taken after the frontier reached 24.
    - Positive control: the O8 s0 sector 2 lock is caught as 1 event + 1 dead.
  - Re-score (`e1/rescore_v2.jsonl`; the 8-way 1e7 / 2e7 d = 3 values are the 2-decimal ones printed in `m8/run_m8.out`):

    | arm | sector events | broad dips | dead |
    |---|---|---|---|
    | O8 s0 | 1 (sector 2, .79 -> .05) | 0 | 1 (sector 2 at 3e7) |
    | O8 s1 | 0 | 1 (1e7 -> 2e7, mean -.25, 6/8 sectors) | 0 |
    | D1 s0 | 0 | 0 | 0 (never reached 24) |
    | D1 s1 | 0 | 1 (1e7 -> 2e7, mean -.18, 5/8 sectors) | 0 |

    Under the refined rule the old (c) for D1 becomes 0 events, 0 dead. The controls have 1 event and 1 dead.
  - E1 code (throng-toy `w2/port_w2.py`, `--target-kl`, default off):
    - Before applying each minibatch step, the k3 approx KL (mean of (r - 1) - log r over that minibatch's steps, current
      params vs the rollout policy; the SB3 estimator, computed in the same forward pass as the gradient) is compared with
      .015. If above, that step is NOT applied and the batch's remaining epochs and minibatches are skipped. There is no
      1.5x factor.
    - It logs one `TKL` line per iteration (mb_done of 32, kl_stop, dparam).
    - The flag-off path is untouched code: a separate `seq_loss_kl` / `upd_kl` is used only with the flag.
  - E1 checks (running; `scratchpad/e1id/`):
    - (1) flag-off identity vs `d1/identity_check/port_m8_log16` (HEAD 97cb49a, the same config, 60 iterations);
    - (2) `--target-kl 1e9` vs the same (information: the upd_kl path; bitwise identity not required);
    - (3) a synthetic high-KL batch (old log-probs shifted by -1; k3 is about .72) must give mb_done 0 and dparam 0 in every
      iteration;
    - (4) real `--target-kl .015` for 60 iterations: the fraction of steps cut and the time cost.
  - E1 run (`e1/run_e1.sh`):
    - oracle (b') + 8-way + target-KL .015 + `--ppo-log`, normal move cost;
    - seeds 0 then 1, to 5e7 each, in legs of 1e7;
    - tables at d = 3 / 12 / 21 every 1e7.
    - Gate per seed (`e1/e1_outcome.py`): final frontier 24; QUALIFIES by decide3 on the 3e7 / 4e7 / 5e7 tables; 0 DEAD;
      <= 1 sector event (literal).
    - (a) both pass -> s0 to 1e8, then the reference (3-table rule), then the twin (8-way + target-KL, 3e7) + eval, then a
      STOP. The learner merge (moves8-learner + target-KL in its script) is done by hand after.
    - (c) any dead; (b) events and 0 dead, not (a); anything else 'unregistered'. All three -> stop and report.
    - A d = 12 sector < .30 in the final table fails QUALIFIES (measurement rule); earlier d = 12 < .30 is reported.
  - Predictions (mine): (a) .25, (b) .30, (c) .40, unregistered .05. Cam: (a) .35, (b) .35, (c) .30.
    - Fraction of minibatch steps cut: < 10% over the first 1e7; 25-50% over 3e7-5e7.
    - Wall time per leg within +10% of D1's.
    - If < 5% of steps are cut over 3e7-5e7, the target never bound, and E1 says little about the trigger whatever its
      outcome. I would flag that.
- **RULING RECORDED (entry stamped Nov 17 11:50:54 EST): Cam Nov 17 ~16:55Z, E1 accepted with no changes.**
  - Accepted: the re-score; the rule readings (the literal count with the strict count beside it; DEAD on d3); the
    target-KL implementation and checks.
  - The "< 5% cut over 3e7-5e7 = uninformative" flag is reported with the outcome.
  - (a) branch: after the twin, I merge by hand. If the learner identity checks pass, I launch seed 8 (relabel + no-nav +
    8-way + target-KL) to 1e8 without waiting, and report at 3e7 and 5e7.
  - Reporting: E1 at each seed's 5e7 outcome. Other tables are logged only, unless a sector event or a dead sector appears.
- **RESULT (entry stamped Nov 17 12:24:05 EST): E1 seed 0 PASSES its gate at 5e7.**
  - Gate: frontier 24; QUALIFIES (SECONDARY) on the 3e7 / 4e7 / 5e7 mean; 0 dead; 0 sector events (strict count also 0);
    0 broad dips.
  - Times copied from `e1/run_e1.out`: 5e7 leg done 12:22:39. Files: `docs/data/port_w2/e1/` (verdicts, d21 by sector,
    `e1s0_rule3.json`, `e1s0_ppo_tkl.jsonl`).

  | E1 s0, d = 3 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | frontier |
  |---|---|---|---|---|---|---|---|---|---|
  | 1e7 | .69 | .60 | .22 | .67 | .53 | .66 | .64 | .62 | 20 |
  | 2e7 | .66 | .70 | .66 | .78 | .67 | .70 | .62 | .74 | 24 |
  | 3e7 | .85 | .89 | .90 | .90 | .88 | .86 | .85 | .90 | 24 |
  | 4e7 | .87 | .83 | .74 | .89 | .83 | .83 | .61 | .92 | 24 |
  | 5e7 | .92 | .94 | .93 | .95 | .92 | .96 | .93 | .94 | 24 |
  | mean 3-5e7, d = 3 | .88 | .89 | .86 | .91 | .88 | .88 | .79 | .92 | |
  | mean 3-5e7, d = 12 | .79 | .82 | .73 | .83 | .71 | .80 | .62 | .78 | |

  - Not counted (registered readings):
    - sector 2 at .22 at 1e7 came before frontier 24;
    - sector 6's 3e7 -> 4e7 slide was .85 -> .61 at d = 3 (under .3), .77 -> .29 at d = 12, and .63 -> .01 at d = 21. It
      recovered to .93 / .80 / .74 at 5e7.
    - The d = 12 values under .30 after frontier 24 (sector 6 .20 at 2e7, .29 at 4e7) are information only.
    - A real wobble on sector 6 exists, but nothing abrupt or absorbing.
  - Target-KL cut, by 1e7 window: .12 / .33 / .37 / .44 / .45; .42 over 3e7-5e7.
    - The limit binds, so the "uninformative" flag does not apply.
    - My predictions: first-1e7 < 10% MISSED (.12); late 25-50% HIT.
  - PPO log medians per 1e7 window:

    | window | KL | clip fraction | in-bout entropy |
    |---|---|---|---|
    | 1e7 | .0095 | .10 | .85 |
    | 2e7 | .0128 | .14 | 1.20 |
    | 3e7 | .0133 | .15 | 1.11 |
    | 4e7 | .0146 | .17 | .96 |
    | 5e7 | .0142 | .16 | 1.03 |

    In-bout entropy did NOT collapse; in D1 s0 it went .72 -> .15 at constant per-update size. One seed; seed 1 is next.
  - Wall time per leg ~6.5-7 min (vs ~8.5 min in D1).
- **RESULT (entry stamped Nov 17 12:57:31 EST): E1 OUTCOME = (a). Both seeds pass: 0 sector events (strict 0), 0 dead, 0 broad dips,
  both frontier 24 and QUALIFY (SECONDARY) on the 3e7-5e7 mean. The script continues per the registered (a) branch: s0
  to 1e8, then reference, then twin, then stop. Then the learner merge by hand.**
  - Times copied from `e1/run_e1.out`: outcome 12:56:47. File: `e1/e1_outcome.json`.

  | E1 s1, d = 3 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | frontier |
  |---|---|---|---|---|---|---|---|---|---|
  | 1e7 | .78 | .85 | .80 | .79 | .77 | .82 | .79 | .77 | 18 |
  | 2e7 | .84 | .90 | .81 | .87 | .81 | .84 | .80 | .88 | 24 |
  | 3e7 | .85 | .88 | .86 | .90 | .87 | .87 | .87 | .85 | 24 |
  | 4e7 | .84 | .92 | .83 | .86 | .84 | .87 | .79 | .85 | 24 |
  | 5e7 | .89 | .96 | .89 | .96 | .91 | .96 | .90 | .95 | 24 |
  | mean 3-5e7, d = 12 | .78 | .81 | .78 | .84 | .81 | .85 | .76 | .82 | |

  - s1 had no d = 12 value < .30 after frontier 24. Its 1e7 -> 2e7 frontier jump (18 -> 24) came with NO broad dip (mean
    d3 .79 -> .84). In the controls, O8 s1 dipped -.25 and D1 s1 dipped -.18 at their jumps.
  - s1 cut by 1e7 window: .23 / .38 / .50 / .49 / .48; .49 over 3e7-5e7 (binds; at the top of my predicted 25-50%).
  - s1 PPO medians by window: KL .0117 -> .0150; clip fraction .12 -> .15; in-bout entropy .91 / 1.14 / .95 / 1.05 / .99.
    No collapse in either seed (D1: .70 -> .35 for s1, .72 -> .15 for s0).
  - Prediction scoring: Cam (a) .35, mine (a) .25 -> (a). My first-1e7 cut < 10% MISSED on both seeds (.12, .23).
  - Caveats:
    - n = 2 seeds; the controls are n = 2 (one lock, on s0).
    - E1 tables run to 5e7, the controls only to 3e7.
    - s0 sector 6 wobbled hard at 4e7 (d21 .01), uncounted by the registered rule but real; it recovered by 5e7.
    - The ~40-50% cut also lowers the effective number of updates. Part of the effect may be "fewer/smaller updates" in
      general rather than KL control specifically (an LR-anneal arm would separate them).
- **RULING RECORDED + REGISTERED (entry stamped Nov 17 13:30:39 EST): Cam Nov 17 ~18:35Z. E1 (a) accepted; the trigger model is
  SUPPORTED; target-KL .015 is STANDARD for every PPO run (oracle, twin, learner). KL-control-vs-smaller-updates is PARKED
  (an LR-matched arm only if the mechanism claim is needed, or on a regression). Seed-8 watch registered before launch.**
  - Seed 8 (`e1/run_e1l.sh`): relabel + --no-nav + 8-way + target-KL .015, to 1e8, launched after the twin and the merged
    learner checks.
  - Added watch: every 1e7 the script logs the target-KL cut fraction for that leg (TKL lines; a chunk restart replays
    <= 20 iterations) and the later-hearing head accuracy at d = 3 / 12 / 21.
    - The accuracy comes from `e1/head_later.py` on the traj npz files. Positive control: seed 7 3e7 d = 3 gives .933, the
      same as rl2's head_acc_later. Negative control: a 163840-step 8-way net gives .123, near chance (1/8).
  - At 3e7, if rl2's head_acc_later at d = 3 is < .50 (seed 7: .93), the script prints WATCH_REPORT and I report at once.
    The recipe is NOT changed mid-run.
  - Early stops (A: head < .25 at 3e7; B: frontier <= 6 at 5e7) and the bar3 verdict are unchanged.
    - The bar compares against the E1 reference (`e1_ref_mean.json`) and the E1 twin (`tw_eval_d12.json`).
  - Reports at 3e7, 5e7 and the 1e8 verdict.
  - My prediction for seed 8, registered now:
    - later-hearing head d = 3 at 3e7 >= .50: p .80;
    - cut fraction over the run: 30-50%;
    - passes bar3 at 1e8: p .40.
- **RESULT (entry stamped Nov 17 13:57:46 EST): E1 s0 at 1e8 does NOT qualify under the 3-table rule. The (a) branch STOPPED before
  the reference: no reference, no twin, no learner. One late SECTOR EVENT: sector 2 at d = 3 went .89 -> .52 between 9e7
  and 1e8 (mean d3 drop .03). The final-table d = 12 sector 2 is .275 < .30, so decide3 FAILs. Waiting for Cam.**
  - Times copied from `e1/run_e1.out`: STOP 13:55:57.
  - Files:
    - `e1/` (verdicts 6e7-1e8, `e1s0_rule3.json`, `e1s0_1e8_events_v2.json`, `e1s0_ppo_tkl.jsonl`);
    - `e1/diag_1e8/split.json`: the logit split of the 1e8 params. It is a light eval with nothing training; it reproduces
      the table reach exactly.

  | E1 s0 d = 3 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | mean |
  |---|---|---|---|---|---|---|---|---|---|
  | 6e7 | .96 | .95 | .93 | .96 | .94 | .95 | .87 | .96 | .94 |
  | 7e7 | .94 | .93 | .90 | .96 | .90 | .97 | .74 | .95 | .91 |
  | 8e7 | .91 | .93 | .90 | .95 | .88 | .97 | .89 | .97 | .93 |
  | 9e7 | .94 | .94 | .89 | .95 | .89 | .93 | .70 | .90 | .89 |
  | 1e8 | .90 | .92 | **.52** | .92 | .91 | .90 | .89 | .95 | .86 |

  - 3-table means 8e7-1e8:
    - d3 .92 / .93 / .77 / .94 / .89 / .93 / .83 / .94;
    - d12 .83 / .84 / .62 / .87 / .76 / .72 / .58 / .84;
    - final dead [2] (d12) -> neither PASS nor SECONDARY.
  - Across all ten tables (events_v2): 1 sector event (sector 2, 9e7 -> 1e8), 0 broad dips, 0 DEAD (d3).
    - Sector 6 dipped below .75 at d = 3 three times (4e7 .61, 7e7 .74, 9e7 .70), each recovering.
    - d = 12 dips: sector 5 .42 at 8e7; sector 6 .53-.62.
  - What sector 2 is doing at 1e8 (logit split, hearing step, every bout):

    | | p(toward) | p(stay) | p(eat) | p(other) | side D_stay |
    |---|---|---|---|---|---|
    | sector 2, d = 3 | .54 | .10 | .12 | ~.24 | -1.3 (side pushes AGAINST stay) |
    | sector 2, d = 12 | .55 | .09 | .12 | ~.24 | |
    | healthy sector 0 | .94 | .02 | .03 | | |

    This is NOT the learned-stay lock of O8 s0 (there the side pushed stay, +1.53). It is a spread-out, uncertain policy
    on one sector.
  - PPO medians per 1e7:
    - in-bout entropy .85 / 1.20 / 1.10 / .96 / 1.02 / .98 / .91 / .89 / .82 / .86: slow drift down late, no collapse;
    - KL .014-.015;
    - cut .45-.48 per leg.
    - Leg 6 ran ~2x slower (machine load; noted).
  - Reading:
    - Target-KL removed the collapse-and-lock pattern within the registered 5e7 window.
    - Over the longer horizon, seed 0 still shows recurrent single-sector wobbles (sector 6) and one late event (sector 2,
      the same sector that was .22 at 1e7 here and locked in O8 s0).
    - It is a softer failure than before (no stay lock, entropy kept), but it fails the measurement rule.
  - Not done (needs Cam): any reference, the twin, the learner. Nothing is running but the guard.
- **REGISTERED (entry stamped Nov 17 14:03:47 EST): Cam Nov 17 ~19:10Z rulings. G1 = E1 s1 from its 5e7 checkpoint to 1e8 (target-KL
  only). G2 = --lr-anneal (code + checks). Branches (i) / (ii). Written before any G1 data.**
  - Recorded from Cam:
    - s0 fails at 1e8 (stopping was correct);
    - the spread-policy reading is accepted;
    - s0 sector 2 is a chronic weak spot;
    - choosing s1 as the reference is accepted (it raises the bar, which is conservative for the learner).
  - G1 (`e1/run_g1.sh`):
    - It aborts unless `e1s1.ckpt` is byte-identical to `e1s1_ckpt_5e7.ckpt`.
    - Legs 6e7..1e8, tables at d = 3 / 12 / 21 every 1e7.
    - decide3 on 8e7 / 9e7 / 1e8; events_v2 on all ten tables (logged).
    - (i) qualifies -> reference = mean of the long d = 12 evals at 8e7 / 9e7 / 1e8 (>= 2000 hungry bouts each) -> twin
      (8-way + target-KL, s1's curve, 3e7) + eval -> STOP. Then the merged-learner checks and seed 8 (target-KL, no anneal,
      Cam's head watch) by hand, reporting at 3e7 / 5e7 / 1e8.
    - (ii) fails -> STOP. Then G3 by hand (target-KL + --lr-anneal from both seeds' 5e7 checkpoints to 1e8) after the G2
      checks pass.
  - G2 is written in a separate worktree (the G1 job re-reads comm-toy's port_w2.py). Rule: LR linear 3e-4 -> 3e-5 over
    5e7 steps, starting at max(5e7, the step where the frontier first reaches 24), then held.
    - Checks (the runs happen after G1, one training job at a time; the pure-Python unit test runs beside it): flag-off
      identity; an LR schedule unit test incl. the frontier-triggered start; resume reproduces the schedule.
  - Predictions:
    - Cam: G1 qualifies .5; (ii) with anneal, both qualify .55.
    - Mine: G1 qualifies .55; >= 1 v2 sector event in s1 over 6e7-1e8 .45; (ii) both qualify .50.
- **RESULT (entry stamped Nov 17 14:35:34 EST): G1 = branch (i). E1 s1 QUALIFIES at 1e8 with a full PASS on the 3-table rule (8e7 / 9e7 /
  1e8). 0 sector events, 0 broad dips, 0 dead across all ten tables. The script continues with the reference (s1 long
  evals) and the twin.**
  - Times copied from `e1/run_g1.out`: verdict 14:35:20.

  | E1 s1 d = 3 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
  |---|---|---|---|---|---|---|---|---|
  | 6e7 | .95 | .97 | .94 | .98 | .92 | .97 | .95 | .95 |
  | 7e7 | .90 | .94 | .88 | .94 | .91 | .94 | .91 | .97 |
  | 8e7 | .94 | .96 | .91 | .96 | .92 | .95 | .90 | .95 |
  | 9e7 | .91 | .95 | .91 | .96 | .95 | .91 | .94 | .96 |
  | 1e8 | .93 | .94 | .93 | .96 | .93 | .97 | .83 | .95 |
  | mean 8e7-1e8, d = 12 | .83 | .88 | .85 | .91 | .87 | .93 | .82 | .85 |

  - Mean d3 over 8e7-1e8: .93 / .95 / .92 / .96 / .94 / .94 / .89 / .96.
  - Cut per leg .45-.54.
  - Predictions: Cam .5, mine .55 -> qualifies (HIT for both). My ">= 1 v2 event over 6e7-1e8, p .45": none occurred.
  - Reading: under target-KL, s1 is clean over 1e8. s0's late event looks seed-specific (its chronic sector 2), not
    general. n = 1 vs 1.
- **CORRECTION (entry stamped Nov 17 15:26:48 EST): the slow legs were the laptop SLEEPING ON BATTERY, not "machine load".**
  - Source: `pmset -g log`. "Maintenance Sleep ... Using Batt" at 13:00:04 and 13:00:18 (E1 s0 leg 6 was the slow leg),
    sleep again from ~14:48 to the lid wake at 15:25:22 (the G1 twin's 1e7 leg took 46 min).
  - Power now: Battery 30%, discharging. This breaks the standing "laptop on AC" rule.
  - The owner is notified (desktop notification; mobile push was not sent because Remote Control is inactive).
  - Results are unaffected: legs are checkpointed and resume, and the per-iteration computation does not depend on wall
    time. Only the timing is lost.
  - My two earlier "machine load" attributions (the E1 s0 1e8 result entry and the chat note) are WITHDRAWN.
- **RESULT (entry stamped Nov 17 17:56:51 EST): G1 (i) reference and twin done.**
  - Reference = E1 s1, the long d = 12 evals at 8e7 / 9e7 / 1e8: hungry reach .988 / .980 / .978 (n 2461 / 2660 / 2689);
    mean .982; bar = .884 (`e1/G1_QUALIFIED`, `e1/e1_ref_mean.json`).
  - Twin (8-way + target-KL, s1's curve, 3e7; times from `e1/run_g1.out`, done 17:28:38): at d = 12, item reach 0.0, mean
    life 485 steps, 77 hungry bouts in the second half (`e1/tw_eval_d12.json`). The earlier 4-way lever twin lived 706.
    It is the comparator for the life criterion.
  - Twin legs ran slowly because the laptop slept on battery (correction entry above); it was on AC again by the time of
    this entry.
  - Next: the G2 + merged-learner run checks (`e1/g2_checks/`, running). If they pass, comm-toy is fast-forwarded to
    moves8-learner and seed 8 (`e1/run_e1l.sh`: relabel + no-nav + 8-way + target-KL, no anneal, Cam's head watch) goes
    to 1e8.
- **CHECKS RUN 1 (entry stamped Nov 17 18:17:23 EST): G2 + merged-learner checks 12/14 (`e1/g2_checks/RESULT_run1.txt`). Two FAILs, one
  real. Fixed; the rerun is in progress. Seed 8 is NOT launched until the rerun passes.**
  - FAIL 1 (real; my design claim WITHDRAWN): "the scale is exactly 1.0 otherwise, so the target-KL-only path is
    unchanged" is false at bit level. With the x1.0 scale inside the jitted update, XLA compiles a different graph:
    - kl3 differed at 1e-9 at iteration 0;
    - the 60-iteration run then diverged (item reach .599 vs .592).
    - Fix: the target-KL-only path uses the ORIGINAL upd_kl; a separate upd_kl_sc is used only with --lr-anneal (both
      port_w2 and rl2).
    - Algorithmically the two are the same; the rule here is bitwise identity, so the fix is required.
  - FAIL 2 (test design): the anneal check expected LR to reach lr_end within 60 iterations. t24 fired at 344,064, so the
    anneal had not finished by the last iteration (LR 7.05e-5). The rerun uses len 81,920 for the port check.
  - Passed in run 1:
    - the unit test;
    - port flag-off identity;
    - logged LR == schedule at every iteration;
    - chunked resume == continuous (2 resumes);
    - resume from an old E1 5e7 checkpoint (t24 15,892,480 from its curve, LR 3e-4 at 5e7);
    - rl2 flag-off and 8-way identity vs pre-merge;
    - rl2 target-KL 1e9 == pre-merge;
    - rl2 synthetic batch (0 steps);
    - rl2 target-KL .015 cut .098 over 60 iterations;
    - rl2 anneal + stop at start + len (614,400 as expected);
    - traj ep 8-way eval == pre-merge.
- **RESULT (entry stamped Nov 17 18:30:05 EST): checks run 2 ALL PASS 14/14 (`e1/g2_checks/RESULT_run2.txt`), including the bitwise
  identity of the target-KL-only port path with the E1 check run. comm-toy was fast-forwarded to moves8-learner (393558d:
  comm-toy + learner 8-way + rl2 target-KL + lr-anneal, with nothing running at the time) and pushed. Seed 8 LAUNCHED.**
  - Launch time from `scratchpad/e1l/run_e1l.out`: 18:29:49.
  - Recipe: relabel + no-nav + 8-way + target-KL .015, no anneal, to 1e8.
  - Watch: cut + later-hearing head every 1e7; head < .50 at 3e7 -> report.
  - Early stops A / B; bar3 vs reference .982 (bar .884) and the twin.
  - The E1 reference and twin were trained with pre-merge code. The merged oracle / target-KL path is bitwise identical to
    it (check 3), so they are the same levers.
- **RESULT (entry stamped Nov 17 19:05:55 EST): SEED 8 at 3e7 (relabel + no-nav + 8-way + target-KL). The head watch is CLEAR:
  later-hearing head at d = 3 = .884 (rl2 eval; seed 7 .933; threshold .50). Early stop A passed. The curriculum is SLOW:
  frontier 6 at 3e7 (seed 7: 13).**
  - Times copied from `scratchpad/e1l/run_e1l.out`: 3e7 leg 19:04:42. Files: `e1/learner_s8/`.
  - Watch (`head_later.py` on the traj npz; d = 3 / 12 / 21) and cut fraction per leg:

    | | d = 3 | d = 12 | d = 21 | cut |
    |---|---|---|---|---|
    | 1e7 | .33 | .21 | .23 | .33 |
    | 2e7 | .51 | .32 | .31 | .47 |
    | 3e7 | .88 | .79 | .41 | .49 |

  - Frontier: 2 at 0.43M, 3 at 0.72M, then flat until 4 at 22.8M; 5 at 26.7M; 6 at 30.0M. Seed 7 reached 3 at 10.2M and
    13 by 28.1M.
  - rl2 eval at d = 3 (modes 0 / 3 / 4):
    - head .884 / .121 / .131;
    - hungry reach .73 / .25 / .30.
    - Seed 7 at 3e7: head .933 / .127 / .119; hungry reach .83 / .20 / .20.
  - d = 3 reach in later right-head bouts, by sector: .55 / .85 / .54 / .88 / .64 / .86 / .52 / .84.
    - Diagonal sectors (odd) are .84-.88; cardinals (even) are .52-.64.
    - The same diagonal-strong / cardinal-weak split showed in the 8-way oracle at Step B.
  - Head by the previous same-sector bout (d = 3): .99 if that bout was solved, .64 if unsolved.
  - Predictions: head >= .50 at 3e7 p .80 -> HIT. Cut 30-50% -> on track (.33 / .47 / .49).
  - Early stop B (frontier <= 6 at 5e7) is now the live risk. At the recent pace (about +1 per 3.5M) the frontier would be
    about 11 at 5e7. Not a prediction change; reported for Cam.
- **RESULT (entry stamped Nov 17 19:24:40 EST): SEED 8 at 5e7. Early stop B is NOT triggered (frontier 10 > 6). The head is strong
  (later-hearing .91 / .90 / .81 at d = 3 / 12 / 21). The curriculum is still slow (frontier 10; seed 7: 21 by 4.9e7).
  The CARDINAL sectors are weak even with the head right.**
  - Times copied from `scratchpad/e1l/run_e1l.out`: 4e7 19:14:52 (frontier 8), 5e7 19:24:09 (frontier 10).
  - Frontier steps: 7 at 34.2M, 8 at 35.1M, 9 at 40.3M, 10 at 47.0M.
  - Watch: head d3 / d12 / d21 = .94 / .94 / .86 at 4e7, .91 / .90 / .81 at 5e7. Cut .46 / .46.
  - Later right-head reach by sector at 5e7 (cardinals = even sectors):

    | | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
    |---|---|---|---|---|---|---|---|---|
    | d = 3 | .59 | .88 | .46 | .91 | .56 | .88 | .57 | .90 |
    | d = 12 | .37 | .77 | .28 | .72 | .18 | .75 | .18 | .66 |
    | d = 21 | .21 | .56 | .13 | .36 | .11 | .44 | .00 | .45 |

  - Reading:
    - Listening works: the head names the sector .9 of the time.
    - The walk fails on the four cardinal directions: at d = 3, within the curriculum, .46-.59 vs .88-.91 for the
      diagonals.
    - d = 12 / 21 are beyond the current frontier (10), so part of their deficit is untrained distance.
    - It is the same diagonal-strong / cardinal-weak split as the 8-way oracle at Step B. The E1 oracles had removed it by
      3e7; this learner has not by 5e7.
  - The run continues to 1e8 (bar3 vs reference .982, bar .884). No change to the recipe or the registered predictions.
    My own reading, not a registered number: bar3 at 1e8 now looks less likely than my registered .40.
- **RESULT (entry stamped Nov 17 20:24:53 EST): SEED 8 FAILS bar3 at 1e8.**
  - Times copied from `scratchpad/e1l/run_e1l.out`: 20:22:54.
  - Files: `e1/learner_s8/` (`s8_bar.json`; diagnostics in `diag_1e8/`, light evals with nothing training).
  - The bar (`s8_bar.json`):

    | criterion | value | threshold | result |
    |---|---|---|---|
    | hungry reach at d = 12 (long eval, 4788 bouts) | .698 | .884 (.9 x ref .982) | FAIL |
    | true minus shuffled (.449) | .249 | .30 | FAIL |
    | true vs wiped (.310) | | c_2x | FAIL |
    | life vs twin | 2743 vs 485 (5.65x, LB 5.28) | 1.3x, LB > 1 | PASS |

    head later .94, first .13.
  - Frontier 11 at 1e8 (10 at 4.7e7, 11 at ~8e7): the d = 12 eval sits beyond the curriculum.
  - Later right-head reach by sector at 1e8:
    - d3: .35 / .85 / .31 / .92 / .83 / .92 / .54 / .82;
    - d12: .12 / .86 / .05 / .87 / .80 / .81 / .20 / .78.
    - Sectors 0 (+x), 2 (+y) and 6 (-y) fail; sector 4 (-x) and all four diagonals work.
  - MECHANISM (`diag_1e8/walk8.json`, later right-head bouts by sector): move mix in the bouts.

    | sector | reach d3 | diagonal moves | cardinal moves |
    |---|---|---|---|
    | 0 (+x), d3 / d12 | .35 | .60 / .69 | .08 / .04 |
    | 2 (+y), d3 / d12 | .31 | .41 / .50 | .08 / .05 |
    | 6 (-y), d3 / d12 | .54 | .48 / .53 | .12 / .14 |
    | 4 (-x, works), d3 / d12 | .83 | .12 / .14 | .44 / .70 |
    | diagonals | .82-.92 | .52-.73 | .02-.18 |

    - Timed-out bouts on the failing sectors never get close: min Chebyshev distance 2.1-2.2 at d3, 5.1-5.4 at d12, and
      visible-but-not-eaten only .00-.05.
    - The hearing-step logit split shows no stay lock: p(toward) .63 / .35 / .54 for sectors 0 / 2 / 6, with the side
      pushing AGAINST stay. Sector 2 alone has a high p(stay) .30 and p(eat) .29.
    - Reading: the learner's MOVE REPERTOIRE collapsed onto the four diagonals plus one cardinal action (-x). It walks to
      +x / +y / -y items with diagonal steps and drifts off. Listening is intact (head .94). The failure is motor.
    - This in turn keeps the honest gate (mean hungry reach .80) from advancing past 10-11, so d = 12 is never trained.
  - Predictions: bar3 PASS p .40 -> MISS. Head >= .50 at 3e7 HIT; cut 30-50% HIT (.33-.49).
  - Nothing is running but the guard. Waiting for Cam.
- **CORRECTION (entry stamped Nov 17 20:27:24 EST) to the seed 8 verdict entry above. "The move repertoire collapsed onto the four
  diagonals plus -x" is WITHDRAWN: walk8 lumped actions 1-4, and "collapsed" implies a loss that was not shown.**
  - Per-action counts (`e1/learner_s8/diag_1e8/acts8.txt`; later right-head bouts at d = 3, at 3e7 / 5e7 / 7e7 / 1e8).
    Actions: 1 -x, 2 +x, 3 +y, 4 -y, 6 (+1,+1), 7 (-1,+1), 8 (-1,-1), 9 (+1,-1).
    - The cardinal actions are NOT gone: over all steps, +x / +y / -y are .10 / .07 / .08 at 1e8 (.14 / .11 / .09 at 3e7).
    - In bouts to a CARDINAL item, the policy takes an ADJACENT DIAGONAL instead of the cardinal step, already at 3e7:

      | sector | cardinal step share (3e7 -> 1e8) | adjacent diagonals at 1e8 |
      |---|---|---|
      | 0 (+x) | action 2: .06 -> .05 | action 9 .43, action 6 .10 |
      | 2 (+y) | action 3: .07 -> .03 | action 7 .29, plus stay .36 |
      | 6 (-y) | action 4: .10 -> .05 | action 8 .19, action 9 .23 |
      | 4 (-x) | action 1: .09 at 3e7, .08 at 5e7 -> .42 at 7e7 | (used diagonals 7 / 8 at .18 / .24 at 3e7) |

    - Sector 4 SWITCHED from diagonals to -x between 5e7 and 7e7, and its d3 reach rose .56 -> .89.
    - Corrected reading: a 45-degree-off action choice for cardinal targets, present from 3e7. It was corrected for one
      sector (late) and never acquired for the other three. Sectors 0 and 2 declined further at the end (d3 .58 -> .35,
      .58 -> .31 between 7e7 and 1e8). Not a stay lock.
  - For comparison, seed 7 (4-way, no target-KL; protocol entry stamped Nov 16 20:26:46, time copied from that entry) also
    FAILED the bar at 1e8: reach .564 vs .877. Its mechanism was different: a learned STAY LOCK on the diagonals (cardinals
    .97-.99, side adds stay +0.7 to +3.5).
  - So the handoff 2z phrase "8-way is what created the learner's asymmetry" is NOT established (2z is corrected in place,
    with the withdrawal marked). What the data support:
    - with 8-way + target-KL, the learner shows no stay lock (unlike seed 7);
    - it fails a different way, by choosing an adjacent diagonal for cardinal targets, a choice 4-way moves cannot make.
- **REGISTERED (entry stamped Nov 17 22:50:36 EST): H1 = option (A) step 1, on the owner's "go" (Cam has not ruled on (A) / (B); this is
  the recommended option). A 4-WAY oracle (b') + target-KL .015 lock check. Written before any H1 data.**
  - Why: 8-way was adopted because the 4-way oracle / learner locked on diagonals. Target-KL removed the lock pattern (E1,
    G1, seed 8). If a 4-way oracle with target-KL shows no locks, 4-way can return. That would rule out the learner's
    45-degree mis-map for cardinal targets, which 4-way moves cannot make.
  - Control: the clipped 4-way oracle (one seed, no target-KL) PASSED at 1e8, with d21 diagonals .66 vs cardinals .80.
    The 4-way runs that locked a sector were the offset-wide (L4) variant, and seed 7's learner locked its diagonals.
    There is no 2-seed 4-way control under the v2 rule; this is noted as a limit.
  - Code: none new. In-script pre-check: merged comm-toy (393558d), 4-way, flag off, 60 iterations == the pre-merge
    `d1/identity_check/port_off` curve, or ABORT.
  - Run (`docs/data/port_w2/h1/run_h1.sh`): seeds 0 then 1 to 5e7; tables every 1e7 at d = 3 / 12 / 21; --ppo-log.
    - Gate = E1's: `e1_outcome.py` (frontier 24; decide3 on 3e7-5e7; 0 dead on d3 after 24; <= 1 v2 sector event).
    - (a) both pass -> s0 to 1e8 with the 3-table rule; if s0 fails, s1 to 1e8 (the G1 precedent Cam accepted). The first
      that qualifies gives the reference (long d12 evals at 8e7 / 9e7 / 1e8). Then the twin (4-way + target-KL, 3e7) +
      eval -> STOP. Learner seed 9 (relabel + no-nav + 4-way + target-KL, the seed-8 watch and stops) by hand.
    - (b) / (c) / unregistered -> STOP and report.
  - Predictions (mine): (a) .45, (b) .20, (c) .30, unregistered .05.
    - If (a): the first reference seed qualifies at 1e8, p .55.
    - d21 diagonal mean within .10 of cardinals at 5e7, p .5.
- **RESULT (entry stamped Nov 18 00:03:34 EST): H1 seed 0 (4-way + target-KL) PASSES its gate at 5e7, with a full PASS on the 3-table
  mean. 0 sector events, 0 broad dips, 0 dead.**
  - Times copied from `scratchpad/h1/run_h1.out`: start 23:21:33 (after IDCHECK True; attempt 1 failed with Permission
    denied and produced no data), 5e7 leg 23:55:35.
  - Frontier 22 at 1e7, 24 from 2e7.
  - d3 tables: all sectors >= .96 (1e7), >= .89 (2e7), >= .92 (3e7), >= .94 (4e7), >= .96 (5e7).
  - 3e7-5e7 mean: d3 .97 / .96 / .97 / .94 / .97 / .97 / .98 / .96; d12 .91 / .86 / .90 / .82 / .92 / .88 / .94 / .83.
  - d = 21 by sector (not counted by any rule):
    - 1e7 diagonals .60-.67 vs cardinals .78-.82;
    - 2e7-4e7 within about .10;
    - 5e7: .67 / .58 / .52 / **.08** / .71 / .65 / .81 / .55, a broad d21 drop, with sector 3 down from .81.
    - Information; it is the kind of long-range wobble seen before.
    - My prediction "d21 diagonal mean within .10 of cardinals at 5e7" (p .5): diagonals mean .47 vs cardinals .68 ->
      MISS.
  - Cut 3e7-5e7: .46.
  - In-bout entropy .57 / .56 / .55 / .47 / .46. Lower than 8-way (fewer actions: max ln 6 = 1.79 vs ln 10 = 2.30) and
    drifting down slowly.
  - Seed 1 is running.
- **LOG (entry stamped Nov 18 00:10:53 EST; information, not a counted event): H1 seed 1 at 1e7 (frontier 8, below 24, so not DEAD by
  rule).**
  - Diagonal sectors 1 and 3 are at d3 .10 / .11 and d12 .00 / .00 (others d3 .88-.96). Time from `run_h1.out`: 00:03:09.
  - Logit split at the hearing step (light eval run beside training at background priority; `h1/diag_s1_1e7/split.json`):
    - p(stay) only .02 / .01;
    - p(EAT) .36 / .55;
    - p(toward) .56 / .19 (healthy sectors: toward .92, eat .04).
  - The side pushes against stay (-5.4 / -4.6).
  - Reading: an EAT-at-hearing habit on two diagonals, not the classic stay lock. It is early (pre-24); it counts as DEAD
    only if it is still < .30 once the frontier reaches 24.
- **RESULT (entry stamped Nov 18 00:22:41 EST): H1 seed 1 has a DEAD sector -> H1 outcome is (c) by the registered rule. Sector 3
  (diagonal) is at d3 .01 / d12 .00 at 3e7, with the frontier at 24 (3e7 leg 00:17:04 from `run_h1.out`). It is a
  LEARNED EAT/STAY LOCK. The script finishes seed 1 to 5e7 (registered) and then stops; there is no reference chain.**
  - Seed 1, d3 sector 3: .11 (1e7) -> .02 (2e7) -> .01 (3e7). Diagonal sector 1 went .10 -> .76 -> .96 (recovered).
    Other sectors .94-.99 at 3e7.
  - Sector 3 at 3e7 (`h1/diag_s1_3e7/split3e7.json`; light eval at background priority):
    - in its bouts the young EATS .77 and stays .16 of all steps, toward moves .03;
    - at the hearing step p(eat) .49, p(stay) .35, p(toward) .12;
    - the side head ADDS eat (+3.75) and stay (+1.04); the trunk is against eat (-1.87).
    - It is the same learned-lock shape as seed 7's diagonal stay lock, with eat as the absorbing action here.
  - Seed 0 passed (full PASS, 0 events).
  - Reading:
    - target-KL does NOT prevent a 4-way diagonal lock. It formed early, during the curriculum (1e7-2e7), not by a late
      flip.
    - With 8-way + target-KL, neither oracle seed locked (E1 / G1), but the learner mis-mapped cardinals (seed 8).
  - Predictions: (c) p .30 (mine) -> (c). The (a)-branch predictions are void.
- **RULINGS RECORDED + SIDE-PATH REPORT (entry stamped Nov 18 11:08:20 EST): Cam Nov 18 ~16:06Z and ~16:15Z (times copied from Cam's
  message headers).**
  - Recorded:
    - H1 accepted. Cam's reading: target-KL fixes the late flips but not an early PRIVATE lock, and every dissected lock is
      a side-path private stay/eat bias on one sector.
    - DECISION: a D4 tie on the SIDE PATH only (--d4-side).
    - M APPROVED it on the card: "Yes, for stage 1 only" (permanent for stage 1; revisit at stage 2).
    - J1 chain: 4-way oracle (b') + target-KL + --d4-side, s1 then s0 to 5e7 (E1 gate) -> reference -> twin -> merged
      learner checks -> learner seed 9 to 1e8 without waiting. Reports at 3e7 / 5e7 / 1e8.
    - Seed 8 is PARKED (checkpoints kept).
    - Cam p: both pass .55; s1 sector 3 not dead .70.
  - Seed 8, eval-only (Cam's item 4; existing --logits evals, no new runs; `e1/learner_s8/diag_1e8/card_split.txt`):
    - The mis-map is on the POLICY side, not the head side: these are right-head bouts, with head accuracy .94.
    - Within the policy it is the SIDE path. For +x / +y / -y targets, logit(cardinal) - logit(best adjacent diagonal) is
      trunk +1.15 to +1.51 (the trunk prefers the cardinal) and side -3.84 to -5.13 (the side overrides it) at d3.
    - For -x the side is +2.45. The same private per-sector side-path mapping, here on moves, that the tie rules out.
  - WHAT THE SIDE PATH TAKES (code: `w2/learnability.py` RecAgent, `w2/ep_agent.py` EpAgent). 4-way x layout:

    | slice | content |
    |---|---|
    | 0:49 | food 7x7 window (item mark when within Chebyshev 1) |
    | 49:98 | occupancy 7x7 |
    | 98:100 | energy, age |
    | 100:108 | heard token one-hot (per-life random code) |
    | 108 | bout flag |
    | 109:111 | in-bout offset clip((start - pos) / 9) |
    | 111:117 | prev action one-hot (6) |
    | 117 | prev reward |
    | 118:126 | oracle sector one-hot |
    | 126:130 (8-way only) | prev-action diagonal columns |

    - TRUNK (Dense_0/1 -> lg_nav, v_nav): x[0:100] only. **The sector does NOT enter the trunk.** Direction reaches it only
      through the view; the item is marked only when adjacent.
    - SIDE PATH (oracle): side_enc(concat(x[100:], x[98:100], t)) -> GRU (128) -> side_head (policy) and side_value.
      Here t = the trunk's 128 VIEW features.
    - Learner: the same, plus an episodic memory read (query f1(full x); keys = token embedding + records; records
      [token (8), disp / 24 (2), ate]) -> f2 -> the head hl (8 sector logits) -> side_head(y2, softmax(hl)).
  - Transform under g, all practical:
    - oracle one-hot and head logits: permute the sectors;
    - offset and record disp: 2x2 signed permutation;
    - prev action: permute the moves (stay / eat fixed);
    - view windows: a D4 permutation of the 7x7 grid;
    - token, bout flag, reward, energy, age, ate: unchanged. The code is random per life, so the code distribution is
      D4-invariant.
  - Not cheap:
    - (1) the side path reads the trunk's view features t, so each g needs the trunk re-run on g.view;
    - (2) the GRU (and the learner's memory read) are recurrent, so exact averaging needs 8 hidden streams, each fed
      g-transformed inputs from life start (h: 128 -> 8 x 128).
  - Choice (mine, proceeding; Cam can overrule): EXACT averaging as specified.
    - 8 streams over the whole side path incl. trunk(g.view), the GRU and the memory read;
    - tied logits = mean_g pi_g^-1 side_g; the side value = the mean over streams (invariant); the learner head hl
      averaged equivariantly (sector permutation).
    - Rejected: tying only the readout. It is cheap, but h can then carry a private per-sector state, which is what the
      tie must rule out.
    - The flag-off path is untouched code (a separate module), so identity holds by construction; it will be checked.
    - Speed cost: measured in the checks. If it is above ~5x per leg, I report before J1. A fallback would drop t from the
      side input under the tie (no trunk re-runs), which is an architecture change and needs Cam's ruling.
- **REGISTERED (entry stamped Nov 18 11:25:58 EST): --d4-side built and checked (oracle); J1 design and predictions. Written before any
  J1 data.**
  - Code: throng-toy comm-toy 195fab8.
    - `w2/d4.py` RecAgentD4: exact 8-stream group averaging of the whole side path (side_enc on [g . x side inputs,
      trunk(g . view)] -> GRU per stream -> side_head), untied by pi_g; side value = the mean over streams.
    - The trunk is unchanged on the original view.
    - Same parameter names as RecAgent. port_w2 + traj rec eval take --d4-side.
  - Checks (`docs/data/port_w2/j1/d4_checks/RESULT.txt`), ALL PASS:
    - equivariance over all 8 g through 6 recurrent steps: max err <= 9.5e-7 (4-way and 8-way);
    - the mutant is caught (err 2.4 / 3.5);
    - stay / eat equal across each orbit for one-hot oracle inputs (spread <= 4.8e-7);
    - semantic check: each transform follows the world turned by M;
    - positive control: the untied agent's orbit spread is 3.80;
    - flag-off identity for port_w2 and for the traj eval;
    - cost x1.82 per iteration.
  - J1 (`docs/data/port_w2/j1/run_j1.sh`): 4-way oracle (b') + target-KL .015 + --d4-side.
    - s1 first, then s0, 5e7 each; E1 gate; logit split on any d3 sector < .5.
    - (a) -> reference (s0 to 1e8, s1 if s0 fails) -> twin (tie, 3e7) -> STOP.
    - Then by hand: the ep-learner D4 module (written during J1), the merged-learner checks with --d4-side, and learner
      seed 9 (relabel + no-nav + 4-way + target-KL + --d4-side) to 1e8 without waiting if the checks pass. Same watch,
      early stops and bar.
  - Predictions:
    - Cam: both pass .55; s1 sector 3 not dead .70.
    - Mine: both pass .55; s1 sector 3 not dead .75; no learned private lock in any sector (orbit-equal side stay / eat by
      construction) .80.
    - Leg time x1.6-2.0 of H1's on AC.
- **INCIDENT + RESTART (entry stamped Nov 20 19:10:56 EST): Nov 18 J1 run and `/private/tmp` scratchpad lost; J1 relaunched on
  persistent paths (no code, seed, flag or gate change).**
  - What happened: the Nov 18 J1 run (launched on battery at 11:29 EST) and `cap_guard_r3.sh` (last heartbeat
    Nov 18 12:20 from `cap_guard_r3.log`, metered $35.39) stopped; `/private/tmp/claude-501/.../scratchpad/` was
    subsequently wiped (no J1 outputs survived; dead `/private/tmp` worktrees pruned; `comm-toy` `195fab8` and
    `d4-learner` `a7087f2` are intact in `.git`).
  - Modal checked (`MODAL_PROFILE=roadtoagi111`): metered $35.44, 0 running tasks. Fixed empty-JSON crash in
    `~/throng-smoke/cap_guard_r3.sh` `live()` and restarted detached (`CAP=41.0`; `guard_check.sh` ALIVE).
  - J1 relaunched (`docs/data/port_w2/j1/run_j1_restart.sh`, copied to `~/throng-backup/scratch/j1/run_j1.sh`,
    detached via `~/throng-backup/scratch/detach.py`, logging to `~/throng-backup/scratch/j1/run_j1.out`).
    - Exact `comm-toy` `195fab8`, identical flags / seeds / gate / predictions as registered Nov 18 (`6c1cb6d`);
      only `SP` moved from `/private/tmp` to `~/throng-backup/scratch`, and helper scripts point to committed copies
      under `docs/data/`.
    - Pre-check passed: `J1 IDCHECK 4-way flag-off == pre-merge port_off: True`; `J1 start 19:10:26` (copied from
      `run_j1.out`).
  - Prepared persistent-path `run_j1l_restart.sh` and `learner_checks/run_restart.sh` (replaces lost `s7.params` in
    the traj flag-off identity check with pre-merge `195fab8` vs post-merge `a7087f2` on freshly saved `l_off.params`).
  - Power at launch: laptop on BATTERY (40%, discharging); owner notified to plug in AC power.
- **RESULT (entry stamped Nov 21 09:12:39 EST): J1 OUTCOME = (a) CLEAN SWEEP; s0 QUALIFIES at 1e8 (10/10 FULL PASS); reference
  .9954 (bar .8959); twin done (life 497.4).** Files: `docs/data/port_w2/j1/` (`run_j1.out`, `j1_outcome.json`,
  `j1_events_v2.jsonl`, `j1s0_rule3.json`, `J1_QUALIFIED`, `j1_ref_mean.json`, `tw_eval_d12.json`, verdicts, d21
  tables). All times copied from `j1/run_j1.out`.
  - **s1 (H1's lock seed) to 5e7** (19:10:26 -> 22:17:08; 0 sector events, 0 broad dips, 0 dead):
    - frontier: 22 (1e7), 24 (2e7..5e7);
    - d = 3 min across all 5 tables: .948 / .980 / .952 / .976 / .945;
    - d = 12 min across all 5 tables: .891 / .903 / .883 / .889 / .871;
    - every table 1e7..5e7 = **FULL PASS**. H1's sector-3 eat/stay lock is completely gone.
  - **s0 to 5e7** (22:17:08 -> 01:02:28; 0 events, 0 broad dips, 0 dead):
    - frontier: 22 (1e7), 24 (2e7..5e7);
    - d = 3 min: .961 / .974 / .978 / .974 / .934;
    - d = 12 min: .884 / .915 / .887 / .874 / .880;
    - every table 1e7..5e7 = **FULL PASS**.
  - **J1 OUTCOME (01:02:28): (a)**, 0 events, 0 dead, `pass: {'s0': True, 's1': True}`.
  - **s0 continued to 1e8** (01:02:28 -> 03:41:16; 10/10 tables FULL PASS; `j1_events_v2.jsonl`: 0 sector events,
    0 strict events, 0 broad dips, 0 dead across all 10 tables):
    - 3-table rule (8e7 / 9e7 / 1e8, `j1s0_rule3.json`):
      - `mean_d3`: .987 / .980 / .974 / .988 / .981 / .983 / .982 / .982;
      - `mean_d12`: .911 / .885 / .918 / .915 / .920 / .905 / .923 / .889;
      - **FULL PASS, QUALIFIES: true, final_dead: []**.
    - d = 21 info (s0 1e8): cardinals .75 / .74 / .75 / .79 (mean .76) vs diagonals .60 / .68 / .66 / .70
      (mean .66; tight within each orbit).
  - **Reference (`J1_QUALIFIED`, 03:43:39):** s0 long d = 12 evals at 8e7 / 9e7 / 1e8: 2nd-half hungry reach
    .9909 (n 2,205) / .9979 (n 2,349) / .9974 (n 3,819) -> **ref_mean = .9954 -> learner reach bar = .8959**.
  - **Twin (`tw_eval_d12.json`, 05:41:42):** 4-way + target-KL + `--d4-side`, s0's curve, 3e7 -> d = 12 2nd-half
    hungry reach 0.0, **mean life 497.4 steps**.
  - **Predictions scored:**
    - Cam & Will `both pass` (.55): **HIT**; `s1 sector 3 not dead` (.70 / .75): **HIT**; `no learned private lock`
      (.80): **HIT** (0 locks, 0 events across 15 tables).
    - Will `leg time x1.6-2.0 of H1 on AC`: **MISS** (actual legs 29-48 min vs H1's 6-8 min = **~4.5-6x**, because
      Nov 18 `d4_checks` `x1.82` was measured on battery where non-D4 was 6x throttled).
- **CHECKS + LAUNCH (entry stamped Nov 21 09:12:39 EST): J1 learner fold-in checks ALL PASS 6/6 (`j1/learner_checks/RESULT.txt`);
  `comm-toy` fast-forwarded to `d4-learner` (`a7087f2`); SEED 9 LAUNCHED (`j1l/run_j1l.sh`).**
  - Checks (`j1/learner_checks/run_restart.sh`, pre-merge `195fab8` vs `d4-learner` `a7087f2`):
    - unit tests (`test_d4.py`, `test_d4_learner.py`): ALL PASS;
    - `rl2` flag-off seed 7 == committed pre-merge `m8/learner_identity/rl2_off.json` (curve): PASS;
    - `traj ep` flag-off post == pre on `l_off.params` d = 3 (modes): PASS (replaces lost `/private/tmp/.../s7.params`);
    - `--d4-side` smoke (`l_d4`, `traj_d4`, `l_d4_eval`): PASS; head_later at 20 iters `[0.124, 0.128, 0.120]` (chance);
    - AC speed: `rl2` target-KL `18.1 s` vs `+ --d4-side` `66.2 s` -> **x3.66** (20 iters).
  - Launch: `~/throng-backup/scratch/j1l/run_j1l.sh` (copy of `j1/run_j1l_restart.sh`), detached via `detach.py`,
    logging to `~/throng-backup/scratch/j1l/run_j1l.out` and `s9.log`.
    - Recipe: relabel + `--no-nav` + 4-way + target-KL .015 + `--d4-side`, seed 9, to 1e8; bar3 vs ref .9954
      (bar .8959) and twin life 497.4; watch + early stops A (3e7 head < .25, report if < .50) and B (5e7 frontier <= 6).
  - **Predictions for Seed 9 (registered before any Seed 9 data is read):**
    - later-hearing head at d = 3 at 3e7 >= .50: p .85;
    - frontier > 6 at 5e7 (no early stop B): p .85;
    - 0 dead sectors (< .30) at d = 3 and d = 12 at 1e8: p .80;
    - bar3 reach + shuffled + wiped PASS at 1e8 (bar .8959 is tight given ~.93-.95 head ceiling): p .55;
    - life PASS (>= 1.3x twin 497.4, LB > 1.0): p .90.
- **SEED 9 THROUGH 6e7 (entry stamped Nov 21 15:48:58 EST): 3e7 watch CLEAR, 5e7 early-stop B not fired, 6e7 diagonal reach dip with the read intact. Run still going. Recipe unchanged.** Table clock times are copied from `~/throng-backup/scratch/j1l/run_j1l.out` (the script prints `date` when it writes each table). Sectors are 0..7; even = cardinals, odd = diagonals. Three `later_right` lines per checkpoint are d = 3, then d = 12, then d = 21. Snapshot of the tables and the official 3e7 eval: `docs/data/port_w2/j1/learner_s9/`.
  - **1e7 (10:21:14) frontier 7.0.** d = 3 reach .95 .94 .92 .97 .95 .96 .96 .95. Head later d3/d12/d21 .943 / .65 / .50 (n 2714 / 2702 / 1075).
  - **2e7 (11:23:09) frontier 23.0.** d = 3 .98 .92 .98 .97 .97 .91 .99 .91. Head .968 / .958 / .894.
  - **3e7 (12:22:51) frontier 24.0. WATCH CLEAR.** Official `s9_3e7_d3.json`: mode 0 (true code) head_acc_later 0.8247, 2nd-half hungry reach 0.6650; mode 3 (a new shuffled code at every bout) head 0.1143, hungry 0.1608; mode 4 (memory wiped at every bout) head 0.1195, hungry 0.0353. The log line printed head later d = 3 as 0.8246581554412842. No `WATCH_REPORT` (that fires below .50) and no early stop A (below .25).
    - d = 3 later_right .89 .77 .88 .70 .87 .73 .87 .72 (diagonals .70-.77, none below .30).
    - d = 12 .86 .79 .91 .77 .88 .82 .86 .83.
    - Traj head .825 / .938 / .884 (n 4534 / 2573 / 1563).
  - **4e7 (13:17:22) frontier 24.** The 3e7 diagonal dip recovered: d = 3 .97 .91 .96 .92 .97 .92 .97 .94. Head .969 / .96 / .901.
  - **5e7 (14:09:09) frontier 24.0.** Early stop B not fired (it needs frontier <= 6). d = 3 .98 .94 .97 .95 .96 .96 .95 .94. d = 12 .89 .91 .93 .91 .92 .89 .92 .91. Head .963 / .917 / .876 (n 3522 / 2329 / 1749).
  - **6e7 (15:02:10) frontier 24. Not a registered stop.** d = 3 later_right .90 .50 .76 .48 .88 .50 .84 .61: diagonals .48 / .50 / .50 / .61, cardinals .76-.90, no sector below .30. d = 12 diagonals .71 .74 .72 .69 (all >= .69). d = 21 diagonals .53 .55 .58 .53. Head later still .979 / .940 / .903 (n 4911 / 2080 / 1090). The read is intact; the close-range diagonal walk dropped. Same shape as this seed's own 3e7 dip, which had recovered one checkpoint later, and the same shape as seed 7's later diagonal reach drop. The mixed training curve does not show it: hungry_reach on `s9.log` stayed about .82-.91 from 60M to 65M steps.
  - **Predictions scored:** later-hearing head at d = 3 at 3e7 >= .50 (p .85): **HIT** (0.825). Frontier > 6 at 5e7 (p .85): **HIT** (24). The 1e8 predictions (0 dead sectors, bar3, life) stay open.
  - **Still running at this stamp.** Shell `run_j1l.sh` pid 26766, in the 7e7 leg (`--stop-at 7e7`). Last flushed CURVE on `s9.log` before the stamp: 68,157,440 steps, frontier 24, head_acc_later 0.890, hungry_reach 0.829. Legs have been about 50-60 min, so the morning estimate for the 1e8 verdict is stale; four legs plus the long evals remain. Laptop on AC, battery 100%. Guard heartbeat 15:48 from `cap_guard_r3.log`: cap 41.0, metered 35.47. Do not change the recipe. Do not launch seed 10 or Modal.
- **NOTE (entry stamped Nov 21 15:54:02 EST; Will resumes from the Nov 20-21 Carbon sessions).**
  - Re-checked against the raw logs (`~/throng-backup/scratch/j1/run_j1.out`, `j1l/run_j1l.out`,
    `j1/learner_checks/RESULT.txt`); Carbon's records match:
    - J1 OUTCOME a (01:02:28); s0 RULE3 PASS; reference .9954, bar .8959; twin life 497.4 (05:41:42);
    - learner checks 6/6, x3.66;
    - seed 9 tables 1e7-6e7 as logged.
  - Pushed: throng master (3 commits were local) and throng-toy comm-toy (fast-forwarded to a7087f2, already on
    origin/d4-learner). Neither changes a file the live seed-9 job reads.
  - Seed 9's d = 3 later-right tables scored with the v2 rule (information; that rule was registered for oracle tables;
    `j1/learner_s9/s9_ev_input.json`):
    - 0 sector events, 0 dead;
    - BROAD dips at 2e7 -> 3e7 (mean -.15, 5 / 8 sectors) and 5e7 -> 6e7 (mean -.27, 6 / 8 sectors).
    - The 6e7 dip is ORBIT-WIDE: the four diagonals are .50 / .48 / .50 / .61 together. This is the shape the side tie
      allows. A private single-sector lock is ruled out by construction; a whole orbit can still weaken together.
  - Carbon's `carbon.md` proposals (lg_nav / trunk tie; 8-way + D4; projective offset scaling) are recorded as PROPOSALS
    for Cam. None are applied. The --d4-side spec ("trunk unchanged") was Cam's; the untied lg_nav is by design, not a bug.
- **RULINGS RECORDED + REGISTERED (entry stamped Nov 21 16:15:01 EST): Cam Nov 21 ~21:20Z (time copied from Cam's message header).
  Written before seed 9's 8e7 table (none in `run_j1l.out` at stamping).**
  - Recorded:
    - the incident fixes; scratch lives in ~/throng-backup/scratch/ from now on;
    - NEW STANDING RULE: work done by another agent is re-verified against the raw logs before Cam rules;
    - J1 = (a), clean; seed 8 mis-map = side path (parked);
    - seed 9 to 7e7: 6e7 was a BROAD orbit dip; the trunk is untied BY SPEC.
  - Carbon proposals:
    - (1) trunk tie: NOT for stage 1 (revisit only on a trunk-side private lock);
    - (2) 8-way + D4: PARKED fallback;
    - (3) projective offset: PARKED as the first fallback if seed 9 fails policy-side on diagonals. It needs the full
      sense-change route: flag-off identity, G2b follower 8/8 at d = 3..24, oracle requalification, new reference + twin.
  - SEED 9 VERDICT procedure (`docs/data/port_w2/j1/verdict3.sh`, `verdict3.py`), run after the registered script:
    - For each of 8e7 / 9e7 / 1e8: the default d = 12 rl2 eval (modes 0 / 3 / 4) + a lengthened eval (>= 2000 2nd-half
      hungry bouts in modes 0 and 3), then bar3.py vs `j1_ref_mean.json` and `tw_eval_d12.json`. The 1e8 pair reuses the
      registered script's own evals.
    - Reach criteria on the MEANS of the three: mean true >= .8959; >= mean shuffled + .30; >= 2 x mean shuffled.
    - Life: the mean life ratio >= 1.3 (vs 497.4) AND every checkpoint's LB > 1.0 (my reading of "LB > 1.0" for three
      checkpoints; the conservative one).
    - Final-table rule: any sector of the 1e8 later right-head reach at d = 3 or d = 12 < .30 -> FAIL.
    - Controls on verdict3.py: seed 8's bar file reproduces seed 8's FAIL (true .698); a synthetic passing bar gives PASS;
      a final table with one sector at .20 gives FAIL.
  - d12 DECOMPOSITION (`decomp_d12.py`, on each checkpoint's table npz, later bouts, per sector):
    P(head right) x reach|right + P(head wrong) x reach|wrong. Check at 7e7 (information): later reach .804 =
    .931 x .863 + .069 x .000. Per sector, P(right) .87-.97 and reach|right .80-.92 (lowest on the diagonals 3 / 5 / 7).
  - CONFIRM chain (`queue_confirm.sh`; `run_seed.sh` = run_j1l.sh with only the seed and the dir changed; diff checked):
    - wait for seed 9's script, then its 3-table verdict;
    - PASS -> seeds 10 then 11 back to back, each with its 3-table verdict; CONFIRMED if >= 2 of 3 (9 / 10 / 11) pass;
    - FAIL -> stop, report, launch nothing.
  - Predictions:
    - Cam: reach PASS .40; life PASS .90.
    - Mine: reach PASS .25; life PASS .92. The limit, if it fails, is POLICY-side (reach|right < .896 on the diagonals),
      p .70.
    - If seed 9 passes: >= 2 of 3 pass, p .55.
  - Item 5 (tie profiling): code only, beside seed 9. Short microbenchmarks only, at background priority; no training runs.
    Any faster implementation must pass test_d4 / test_d4_learner and match current outputs to 1e-6. Not swapped in
    mid-confirm.
- **RULING RECORDED + BUILT (entry stamped Nov 21 16:20:11 EST): Cam Nov 21 ~21:25Z (time copied from Cam's message header).**
  - Accepted: verdict3 / decomp / the confirm chain incl. controls; the life reading (mean ratio >= 1.3 AND every LB
    > 1.0) as THE registered reading; the item 5 profile (no swap; architecture savings PARKED). Cam's p stays .40 / .90.
  - Fallback (3) --offset-proj BUILT, code only: throng-toy branch `offset-proj` (worktree
    `~/throng-backup/scratch/opwt`, pushed, NOT merged). Nothing the live queue reads was changed.
    - `w2/offset_proj.py`: off / max(9, ||off||_inf), with --offset-proj in port_w2 / rl2 / traj, exclusive with
      --offset-wide.
  - Checks (`w2/test_offset_proj.py`, function level, background priority; `j1/offset_proj/test_offset_proj.txt`):
    ALL PASS.
    - (1) named_item.hear untouched vs comm-toy;
    - (2) within 9 cells BITWISE equal to the /9 clip (all 361 offsets, all 11 columns);
    - (3) D4 equivariance proj(M off) == M proj(off), all g, |off| <= 47, bitwise; the tie's input tables carry the
      proj input of a world to that of the turned world;
    - (4) the G2b follower on the new input reaches 8/8 at every d = 3..24 (22 / 22 per sector). Negative control: the
      old clipped input fails 40 diagonal cells, min failing d = 15, cardinals all pass;
    - (5) mutants caught: the L2 denominator (by 2) and the x-only denominator (by 3).
  - Run-level flag-off identity (oracle + learner) is a prepared script (`j1/offset_proj/run_flagoff.sh`). NOT run:
    "code only" while seed 9 and the queue run. It runs on Cam's ruling, before any --offset-proj launch.
  - If (3) is used: the full sense-change route (requalify the oracle; new reference and twin).
- **RULING RECORDED (entry stamped Nov 21 16:31:31 EST): Cam Nov 21 ~21:40Z (time copied from Cam's message header). NEW MODAL ACCOUNT
  bazingagi1 ($42; M authenticated the CLI himself).**
  - Security (standing): the account is used only through the modal CLI / SDK. ~/.modal.toml and any token are never
    opened, printed, copied or committed. `modal profile current` (name only) is allowed. The old account stays at
    $35.47; nothing more runs there.
  - Fallback (3) build accepted (abed942). run_flagoff.sh runs NOW at background QoS.
  - GUARD FIRST: the spend guard on bazingagi1 (CAP $41, this account's own billing); a kill-switch test (a dummy app
    with a test cap below the current spend is stopped within one poll); a per-item spend watch at the item's cap +25%.
  - SPEED SMOKE (cap $1.00 total; p registered before launch): the exact seed-9 recipe, 2e6 steps each, on (a) one CPU
    container (8 cores) and (b) one L4 GPU.
    - Report steps/s, $ per 1e8, and the first 3 iterations' losses vs the laptop on the same seed (1e-3 relative).
    - Pick: the lowest $ per 1e8 among options finishing 1e8 in <= 4 h; else the faster one under $6 per 1e8.
    - No batch changes. Checkpoints and logs go to a Modal volume and are copied back to ~/throng-backup/.
  - After seed 9's verdict:
    - PASS -> seeds 10 and 11 IN PARALLEL on Modal (each cap = projection +25%; total <= $15), verdict3 each, and the
      laptop confirm chain DISARMED.
    - FAIL -> fallback (3) on Modal: oracle s0 / s1 in parallel to 5e7, then reference + twin, then learner seed 10
      (total <= $20).
    - Report before launching if any projection exceeds the totals.
  - Laptop: on AC until seed 9's verdict, then free for M.
- **RESULT + REGISTERED (entry stamped Nov 21 16:36:09 EST): bazingagi1 guard live and kill-switch tested; SPEED SMOKE design and
  predictions, written before any smoke launch.** Times copied from `~/throng-smoke/b1/*.log` and `cap_guard_b1.log`.
  - Guard `~/throng-smoke/cap_guard_b1.sh` (a copy of cap_guard_r3 with MODAL_PROFILE=bazingagi1, an app prefix and a
    test mode):
    - live at CAP $41.0 (metered $0.00, pid 40906; check with `guard_check_b1.sh`);
    - refuses CAP <= metered; its test mode refuses any prefix but throng-guardtest.
  - Kill-switch test: a dummy app `throng-guardtest` (cpu 0.125, sleeping) was live at 16:32:39. A test guard with CAP -1
    (below the $0.00 spend) started at 16:32:46, saw it on its first poll at 16:32:47 and stopped it at 16:32:48 (state
    stopped at 16:32:53). That is within one poll (3 s after start).
  - Per-item watch `~/throng-smoke/item_watch_b1.sh NAME RATE CAP` (standing rule, cap +25%). The estimate is runtime x
    the hourly rate of the requested resources, because the billing report is hourly and lags.
    - Kill test: the dummy at rate 1000 $/h, cap .001 (stop .00125), live 16:34:09, stopped at 16:34:10 on the first poll.
    - Metered after both tests: $0.00.
  - Old account: its guard (cap_guard_r3, pid 49440) was found DEAD (last heartbeat 16:10; cause unknown; no cap event).
    It was restarted at 16:33 (CAP 41, metered 35.47). The old account is idle: 4 deployed apps, 0 tasks.
  - SPEED SMOKE (`scripts/modal_s9smoke.py`, two apps `throng-s9smoke-cpu` / `throng-s9smoke-l4`):
    - Code: a clone of the pushed throng-toy comm-toy at EXACTLY a7087f2 (the seed-9 code).
    - Recipe: the seed-9 recipe, seed 9, 2e6 steps, the same batch / minibatches / epochs / target-KL / --d4-side.
      The --early-stop-frontier stopping rule is OMITTED: it is not a dynamics change, and it would end a 2e6 run at 1e6.
    - jax 0.10.0 / flax 0.12.7 / optax 0.2.8 (laptop versions); jax[cuda12] on L4.
    - Outputs go to the Modal volume `throng-runs-b1` and are copied back to `~/throng-backup/modal_b1/`.
    - Resources:
      - (a) CPU: 8 cores, 8 GiB -> $0.4424/h; item cap $0.30 (watch stop $0.375); timeout 45 min.
      - (b) L4 + 4 cores + 8 GiB -> $1.053/h; item cap $0.48 (stop $0.60); timeout 27 min.
      - Total worst case $0.975 <= $1.00.
    - Identity measure: rl2 does not log losses, so the per-iteration dparam (the total |parameter change|, a function of
      the losses' gradients) and mb_done are compared for iterations 0-2 vs the laptop's own seed-9 run (s9.log:
      553.881 / 536.822 / 633.067, 32 / 32 / 32), at 1e-3 relative.
    - Laptop reference speed: ~3,100 steps/s (seed 9, ~53 min per 1e7).
  - Predictions:
    - CPU-8: 1,500-3,000 steps/s, so 1e8 in 9-18 h ($4-8 per 1e8); finishes 1e8 <= 4 h, p .02.
    - L4: 3,000-12,000 steps/s ($2.4-9.7 per 1e8); <= 4 h, p .35.
    - If neither is <= 4 h, one is under $6 per 1e8, p .6.
    - CPU dparam within 1e-3 relative of the laptop, p .85. L4 within 1e-3, p .6 (GPU reduction order).
- **INCIDENT + FIXES (entry stamped Nov 21 16:50:24 EST): seed 9's script DIED ~16:10 with no output; the 16:16 "Q FAIL seed 9" is
  VOID; seed 9 RESUMED exactly; both guards are now under launchd KeepAlive. Cam ~21:50Z / ~21:55Z (times copied from
  Cam's message headers) recorded.**
  - Seed 9's script and the old guard died in the same window. The script's last log line was the 7e7 table (16:05); s9.ckpt
    was written at 16:10 (70,451,200 steps, it 8600); the old guard's last heartbeat was 16:10.
    - Neither left stderr (the guard's .out was last written Nov 17).
    - Both had been started by the Carbon session through `detach.py` (setsid double fork), so setsid did not protect them.
    - Cause: NOT FOUND in any log. Most likely an external teardown of that session's processes (the owner switched
      agents around then). Unproven.
  - VOID: the confirm queue's `pgrep -f run_j1l.sh` saw no script at 16:15:20 and ran verdict3 on non-existent 8e7 / 9e7
    / 1e8 files. Its "V3 S9 VERDICT" (empty) and "Q FAIL seed 9 (3-table) 16:16:13" are artifacts, NOT a verdict. The files
    were moved to `~/throng-backup/scratch/j1l/void_v3_1616/`. Nothing was launched or reported on them.
  - Resume: `run_j1l_resume.sh` = run_j1l.sh with the leg loop limited to K = 8 9 10 (diff: those two lines only, so
    1e7-7e7 params / tables are not overwritten).
    - It was launched under launchd (one-shot `com.throng.s9resume`; plists in `~/throng-backup/launchd/`, NOT in
      LaunchAgents, so nothing reruns at login).
    - s9.log: "resumed at 70,451,200 steps, frontier 24.0" (16:46:10). The checkpoint write is atomic (tmp +
      os.replace); it loaded cleanly.
  - The verdict queue is re-armed as `queue_verdict9.sh` (launchd one-shot):
    - it waits on `run_j1l(_resume)?[.]sh`;
    - it runs verdict3 ONLY if run_j1l.out has the script's own "J1L S9 PASS|FAIL" line, else ALERT;
    - it stops after seed 9 (the laptop seeds 10 / 11 chain is DISARMED: Cam 21:40Z sends them to Modal).
    - Fixed in passing: the first re-armed pattern also matched my own tail of run_j1l.out.
  - Guards (Cam 21:50Z item 2):
    - both are under launchd KeepAlive (`com.throng.guard.r3`, `.b1`) through `guard_run.sh`, which logs every (re)start
      to `~/throng-smoke/guard_restarts.log`;
    - a heartbeat watchdog (`com.throng.guard.wd`) alerts and kills a guard whose heartbeat is > 2 polls (120 s) stale,
      for a launchd restart;
    - the per-item watch also alerts on a stale b1 heartbeat;
    - restart test: kill of b1 at 16:46:58 -> launchd restart at 16:47:28 (throttle 30 s), logged, heartbeat fresh.
  - Per-item watch fixed: runtime is counted only while the app has a running task (the first version counted from app
    creation, which charged GPU queue time).
  - Smoke so far:
    - CPU UNPINNED (cpu=8, JAX saw 24 cores): ~800 steps/s (iterations 20 -> 39 in 193 s), about 4x slower than the
      laptop (~3,100); stopped after 39 iterations.
    - Its first 3 iterations' dparam 553.8809814453125 / 536.8223876953125 / 633.067138671875 and mb_done 32 / 32 / 32 are
      BITWISE equal to the laptop's seed-9 run.
    - The first L4 app never got a container in ~12 min and was stopped unbilled.
    - Relaunched: CPU PINNED (taskset 0-7, OMP 8; 1e6 steps; cap .25) and L4 with nvidia-smi sampling every 5 s
      (`throng-s9smoke-l4b`; cap .40).
    - Cam's prior art (Nov 15 pre-relabel W2 learner): Modal CPU ~3.5k steps/s (2.7x slower than the laptop); GPU
      host-loop bound (T4 ~$1.40, L4 ~$2.24 per 5e7). A T4 leg is added if L4 GPU util < 30%.
    - Metered $0.06.
- **RESULT (entry stamped Nov 21 16:51:04 EST): --offset-proj run-level flag-off checks ALL PASS** (`j1/offset_proj/run_flagoff.sh`,
  run at background QoS per Cam 21:40Z; `j1/offset_proj/run_flagoff_RESULT.txt`).
  - Port (4-way oracle, flag off, 60 iterations) == `d1/identity_check/port_off` (curve): TRUE.
  - rl2 (learner seed 7, flag off) == `m8/learner_identity/rl2_off` (curve): TRUE.
  - Smoke runs with --offset-proj (oracle + target-KL + tie; learner + target-KL + tie): both ran clean.
  - Fallback (3) is fully checked and waits for Cam's ruling after seed 9's verdict.
- **RESULT (entry stamped Nov 21 17:02:20 EST): SPEED SMOKE, L4 leg done; the pinned CPU leg is still running (its result is pending).**
  Files: `docs/data/modal_b1/s9smoke/`. Times copied from the container log (UTC).
  - L4 (+4 cores, 8 GiB): 2e6 steps, exit 0, wall 368.8 s (21:57:09 UTC).
    - ~6,682 steps/s after compile. The laptop, within one 8-minute chunk, is ~2,440 steps/s (it also recompiles each
      chunk), so the L4 is ~2.7x faster.
    - GPU util: median 48.5%, mean 40.3% (n 74; the mean includes compile zeros); > 30%, so NOT host-loop bound and no T4
      leg.
    - First 3 iterations' dparam 553.836 / 536.759 / 633.095 vs laptop 553.881 / 536.822 / 633.067: max relative diff
      1.2e-4 (< 1e-3; GPU reduction order). mb_done 32 / 32 / 32.
  - CPU pinned (taskset 0-7, affinity 8 confirmed): dparam BITWISE equal to the laptop. Speed pending (1e6 steps).
    CPU unpinned: ~800 steps/s.
  - Projection (L4): 1e8 in ~3.5-4.2 h (early-phase speed; the laptop's later legs ran ~25% faster than its first), i.e.
    ~$4.0-4.4 per 1e8 incl. evals at $1.053 / h. It is the only option near the 4 h line, so it is the tentative PICK.
    For two parallel seeds the cap would be ~$5.0 each (+25% stop $6.25), total <= $12.5 (Cam's limit is $15).
  - Metered (bazingagi1) $0.34, incl. image builds.
- **RESULT + INCIDENT 2 (entry stamped Nov 21 20:56:55 EST): SPEED SMOKE complete -> PICK = L4. Second teardown at 17:37: the Claude
  desktop app UPDATED and took every launchd job it had bootstrapped with it. Seed 9 resumed again; the guards are under a
  supervisor loop.**
  - CPU PINNED (taskset 0-7, affinity 8): 1e6 steps, exit 0 (wall 1075.7 s). ~1,020 steps/s after compile (unpinned:
    ~800). First 3 dparam BITWISE equal to the laptop.
  - Comparison:

    | option | steps/s | 1e8 | $ per 1e8 |
    |---|---|---|---|
    | CPU-8 pinned | ~1,020 | ~27 h | ~$12 |
    | L4 | ~6,700 | ~4.2 h at early-phase speed (later legs ran ~25% faster on the laptop, so ~3.5-4.2 h) | ~$4.4 incl. evals |
    | laptop (within one chunk) | ~2,440 | | |

  - PICK by Cam's rule: no option is clearly <= 4 h (L4 is borderline); the faster one under $6 per 1e8 is the L4. The L4
    is the pick on either branch.
    - For seeds 10 / 11 in parallel: cap ~$5.5 each (projection +25%), total ~$11 <= $15.
    - Smoke spend: metered $0.35 incl. image builds (cap $1.00). No live apps.
  - INCIDENT 2. From the system log (`log show`), 17:37:29:
    - "Queried 6 attributed services: caller=loginwindow[422], coalition=12321": com.anthropic.claudefordesktop.ShipIt
      plus all five com.throng.* launchd jobs. The Claude desktop app updated (ShipIt), and loginwindow tore down the
      services ATTRIBUTED to it.
    - launchd jobs bootstrapped from the app's shell are attributed to the app, so KeepAlive did not help.
    - The same mechanism very likely explains the 16:10 deaths: the Carbon app's processes were taken down with that app.
      Inference, not shown.
    - Lost: seed 9 at ~76.3M steps (s9.ckpt 17:36, atomic), the verdict queue, both guards, the watchdog. Nothing ran on
      Modal meanwhile (b1 metered $0.35 unchanged; the old account $35.47 unchanged).
  - Recovery (20:54-20:55):
    - seed 9 resumed again from 76,349,440 steps (s9.log). `run_j1l_resume.sh` now SKIPS legs whose params and table
      exist, so a resume can never overwrite a finished leg;
    - the guards run under `~/throng-smoke/guard_supervise.sh`: it restarts a missing guard every 30 s, and alerts / kills /
      restarts at a heartbeat > 120 s once the guard has been up >= 90 s;
    - restart test: kill b1 at 20:55:21 -> restart at 20:55:51, logged.
    - An earlier watchdog race (it killed the new guards on the old stale heartbeat files) is why the supervisor has the
      90 s grace.
  - NOT done (needs the owner): a crontab line running an idempotent `ensure.sh` every minute. cron is not attributed to
    any app, so it would survive app quits and updates. The permission system DENIED installing a crontab. The current
    supervisor and the seed-9 resume are still app-attributed: another Claude update / quit would stop them again.
  - The verdict queue is not re-armed yet (it would also be app-attributed). Seed 9's verdict will be run by hand once
    its script prints PASS / FAIL.
- **RULINGS RECORDED + CRON KEEP-ALIVE INSTALLED AND TESTED (entry stamped Nov 21 22:33:39 EST): Cam Nov 22 ~03:32Z / ~03:35Z (times
  copied from Cam's message headers). M's card: "Yes, Will installs it".**
  - Recorded:
    - incident 2 and the recovery accepted;
    - L4 accepted as the pick (smoke $0.35);
    - NEW STANDING RULE: every Modal function gets a SERVER-SIDE timeout = item cap / its hourly rate (incl. CPU +
      memory), and bounded retries whose time counts toward the same cap; the laptop guard + item watch stay as a second
      layer;
    - an in-container smoke of modal_seeds.py (cap $0.30) is required before the first real launch;
    - the post-verdict branches are pre-authorized (PASS -> seeds 10 / 11 on L4 if the smoke passed; FAIL -> build + smoke
      fallback (3) on Modal and launch oracle seeds 0 / 1 to 5e7 if the flag-off identity passed; chain <= $20).
  - INSTALLED: the user crontab has exactly ONE line, `* * * * * /Users/overlord/CascadeProjects/throng/scripts/ensure_running.sh`
    (there was no crontab before).
    - REMOVE WITH: `crontab -l | grep -v ensure_running.sh | crontab -`.
    - ensure_running.sh (in the repo) uses a lock dir so runs never overlap, logs every start to
      `~/throng-backup/logs/ensure.log`, and (re)starts ONLY:
      - (1) the guard supervisor (which starts / restarts both guards);
      - (2) the ONE laptop run named in `~/throng-backup/logs/active_run` (now seed 9; copy at
        `j1/active_run.seed9`), and only if that run's done-pattern (J1L S9 PASS|FAIL|EARLY_STOP|CRASH) is NOT in its log
        and none of its processes is alive.
    - It never starts a finished run or anything on Modal.
  - Test 1: killed the supervisor + both guards at 22:31:32 -> cron restarted the supervisor at 22:32:00 -> both guards
    up at 22:32:00, heartbeats fresh. All back in 30 s.
  - Test 2: killed seed 9's resume script + trainer at 22:32:18 -> cron restarted the resume at 22:33:00.
    - "8e7 leg already done", "9e7 leg already done" (no leg re-run).
    - s9.log "resumed at 94,044,160 steps" (the last checkpoint; <= 20 iterations replayed, deterministic).
    - Seed 9 and the guards are now cron-owned (not app-attributed).
  - offset-proj run-level flag-off identity: ALL PASS (reported earlier; restated for the verdict report).
- **RESULT (entry stamped Nov 21 22:56:54 EST): IN-CONTAINER SMOKE of scripts/modal_seeds.py PASSES (Cam 03:35Z item 4), after one fix.
  One accidental launch was stopped before any container started.** Times copied from the container log (UTC).
  Files: `docs/data/modal_b1/seeds_smoke/`; full copy in `~/throng-backup/modal_b1/seeds_smoke/files/`.
  - Smoke = the seed-9 recipe with smoke-only overrides (legs of 163,840 steps, 2 legs, 60 s chunks, --early-stop-step 1e12;
    the defaults reproduce the registered `--steps 1e8` / `--stop-at Ke7` strings exactly).
    - Call 1 was HARD-KILLED (SIGKILL to the process group) 30 s into leg 2 at 03:46:13.
    - Call 2 (03:46:15): "1e7 leg already done (idempotent)". s9.log: "resumed at 163,840 steps" (the end of leg 1; no
      leg re-run). Leg 2 finished at 03:51:07.
    - The verdict step on a SYNTHETIC table: verdict3.py -> PASS=True (as constructed). The decomposition on the real leg-2
      npz: n 3540.
    - Volume writes: params / ckpt copies / tables / ledger all present. Copied back to ~/throng-backup/.
    - Spend: metered $0.35 -> $0.61 incl. the image build (~$0.26 <= cap $0.30); per-item watch estimate $0.20.
  - BUG FOUND + FIXED: the in-container LEDGER read the default cap ($5.5): the cap env var was set only on the laptop. The
    SERVER-SIDE timeout was right (1025 s, computed when the app was defined), so the smoke stayed bounded.
    - Fix: the cap is baked into the image env.
    - Verified (03:56:24): a ledger already at 1100 s with cap $0.30 (= 1025 s) -> "LEDGER: cap time used up; not
      starting".
  - SLIP (on the record): while preparing that check I started `modal_seeds.py::main --seed 9` by mistake (app
    throng-seedcapcheck, cap $0.30). It was stopped within ~2 min, before any container started: no seeds/s9 dir on the
    volume, no task, metered unchanged ($0.57).
  - Rule applied: server-side timeout = cap / $1.053 per h; at most 1 retry; the ledger makes all attempts count toward
    one cap. Laptop guard + item watch as the second layer.
  - Ready for the PASS branch: seeds 10 / 11, each SEED_CAP 5.5 (server-side 18,803 s = 5.2 h), total $11 <= $15.
- **RULING RECORDED + BUILT (entry stamped Nov 21 23:17:34 EST): Cam Nov 22 ~04:20Z (time copied from Cam's message header).**
  - Accepted: the smoke ($0.26), the cron install + tests, and the accidental launch ($0, nothing written).
  - NEW GUARD (built): `scripts/modal_seeds.py::main` needs `--run-id`, which must match EXACTLY ONE protocol line of the
    form `RUN-ID: <id> | seed <S> | recipe seed9-recipe@a7087f2 | cap $<C>`, with that seed, this recipe and the cap in
    effect (SEED_CAP). Otherwise it prints REFUSED and returns before `.remote()`, so no container is created.
    - Controls: no id / unknown id / wrong seed / wrong cap all REFUSE; a matching line passes.
    - Smoke / test entrypoints (`smoke`, `capcheck`) stay separate.
  - Standing check: the first container log line prints the cap; it is checked within 2 min of every real launch.
- **RESULT (entry stamped Nov 22 21:15:50 EST): SEED 9 FAILS the 3-table verdict.** Times copied from `run_j1l.out` / `verdict3_s9.out`:
  trained to 100,007,936 steps (1e8 leg 00:13:45; the script's 1e8-only bar FAIL at 00:39:28); verdict3 at 21:15:14.
  Files: `docs/data/port_w2/j1/learner_s9/` (v3_s9_*).
  - Per checkpoint (long d12 eval, true / shuffled / wiped hungry reach; life ratio, LB):
    - 8e7: .845 / .457 / .291; 5.98, 5.75;
    - 9e7: .805 / .427 / .226; 5.76, 5.46;
    - 1e8: .816 / .468 / .232; 5.94, 5.69.
  - 3-table: mean true .822 vs need .8959 -> FAIL. mean shuffled .451: + .30 = .751 -> PASS; 2x = .902 -> FAIL.
    Life mean 5.89 (every LB > 1) -> PASS. Final-table dead: none. Head later .93-.95; first .18.
  - d12 DECOMPOSITION (later bouts, `v3_s9_{8,9,10}e7_decomp.json`):

    | | P(head right) | reach given right | reach given wrong | reach |
    |---|---|---|---|---|
    | 8e7 | .951 | .875 | .037 | .834 |
    | 9e7 | .931 | .866 | .019 | .808 |
    | 1e8 | .934 | .848 | .000 | .792 |

    - Per sector at 1e8 (P right / reach given right): 0 .94/.86; 1 .94/.80; 2 .96/.91; 3 .91/.80; 4 .97/.90; 5 .93/.84;
      6 .96/.91; 7 .88/.76. Cardinals .86-.91; diagonals .76-.84.
    - Reading: the limit is POLICY-SIDE first. reach given right (.85-.88 overall) is below the bar on its own, so even a
      perfect head would miss. It is lowest on the diagonals, at every checkpoint.
    - The head-side loss is secondary: about 5-7% of later bouts, which reach ~0. This is Cam's "policy-side diagonal
      limit" -> fallback (3).
  - Predictions: Cam reach PASS .40 / mine .25 -> FAIL. Life PASS (.90 / .92) -> HIT. "If it fails, the limit is
    policy-side", mine p .70 -> HIT (diagonals lowest).
  - Per Cam 03:35Z (pre-authorized): FAIL -> build + smoke fallback (3) on Modal (built: `scripts/modal_oracle.py`,
    offset-proj abed942; the offset-proj flag-off identity passed). Then launch oracle seeds 0 / 1 to 5e7 (E1 gate),
    each item's cap = projection +25%, chain total <= $20.
  - The laptop is free for M: the seed-9 entry was removed from ~/throng-backup/logs/active_run; cron now keeps only the
    guards alive.
- **RESULT + REGISTERED (entry stamped Nov 22 21:37:02 EST): fallback (3) oracle in-container smoke PASSES (2 runs, $0.295 total by the
  billing report: $0.170 + $0.125, within the $0.30 cap). Oracle seeds 0 / 1 are registered for launch.** Times copied from
  the container logs (UTC). Files: `docs/data/modal_b1/f3_smoke/`.
  - Smoke 1 (20-iteration legs):
    - hard kill 30 s after the leg-1 table (02:21:17) -> rerun: "1e7 leg already done"; volume, tables, logit split and
      copy-back all OK.
    - GAP: port_w2 checkpoints every 20 iterations only when it continues, so a 20-iteration leg left NO checkpoint ("cp:
      cannot stat f3s0.ckpt"), and leg 2 retrained from scratch. The resume was untested.
    - Real legs (1,221 iterations) checkpoint throughout.
  - Smoke 2 (25-iteration legs, cap $0.12):
    - kill 20 s into leg 2 -> rerun: leg 1 skipped; f3s0.log "resumed at 163,840 steps" (the iteration-20 checkpoint).
      Iterations 20-24 were replayed, then the run went on to 49. RESUME VERIFIED.
    - The LEDGER then stopped the run at 415 s >= 410 s (cap $0.12): "LEDGER cap time reached". Ledger enforcement verified
      too.
  - Speed (L4, early phase): ~10k steps/s (163,840 steps in 16 s after compile); a table (3 traj evals) takes ~2.4 min.
  - Projection per oracle seed to 5e7, on the CONSERVATIVE learner L4 rate of 6.7k steps/s: ~2.07 h training + 5 tables
    ~0.2 h -> ~$2.4; cap = +25% -> $3.0 (server-side timeout 2.85 h).
    - Chain (<= $20): oracle s0 + s1 $6.0, + reference (s0 to 1e8) ~$3.0, + twin 3e7 ~$1.5, + learner seed 10 ~$5.5 =
      ~$16.0, plus the smokes ~$0.6.
  - REGISTERED RUNS (the launch guard in scripts/modal_oracle.py matches these lines):
    - RUN-ID: F3-ORACLE-S0 | seed 0 | recipe fallback3-oracle@abed942 | cap $3.0
    - RUN-ID: F3-ORACLE-S1 | seed 1 | recipe fallback3-oracle@abed942 | cap $3.0
  - Each is 4-way oracle (b') + target-KL .015 + --d4-side + --offset-proj, legs of 1e7 to 5e7, tables every 1e7, in
    parallel on L4 (apps throng-f3o0 / throng-f3o1, per-item watch at $3.75).
  - Gate (computed locally after copy-back): E1's `e1_outcome.py` on both seeds' 5 tables. Report at the gate.
  - Predictions: both seeds pass the E1 gate p .55; d21 diagonal mean within .10 of cardinals at 5e7, p .55 (offset-proj
    targets this; H1 4-way missed it).
- **LAUNCHED (entry stamped Nov 22 21:40:40 EST): F3-ORACLE-S0 and F3-ORACLE-S1 on Modal L4 (apps throng-f3o0 / throng-f3o1),
  in parallel.**
  - The first attempt launched nothing: modal run needs `::main` named when a file has two entrypoints.
  - First container log lines, within 2 min of launch (times from the container logs, UTC): s1 at 02:38:42 and s0 at
    02:39:59 both read "cap $3.0 = 10256s used 0s". The cap print is checked.
  - Item watches at $3.75 each. b1 guard live (CAP $41).
  - Copy-back: `~/throng-backup/modal_b1/f3/` (run.out polled every 2 min; full volume copy at the gate).
- **RESULT (entry stamped Nov 22 23:05:50 EST): FALLBACK (3) ORACLE GATE = (a). Both seeds pass the E1 gate: 0 sector events, 0 dead,
  both frontier 24, both full PASS on the 3e7-5e7 3-table rule.** Times copied from the container logs (UTC): s0 done
  03:53:09, s1 done 04:03:24. Files: `docs/data/modal_b1/f3/` (f3_outcome.json, verdicts, d21 tables, logs).
  - s0:
    - frontier 23 / 24 / 24 / 24 / 24;
    - mean d3 (3-5e7) .946-.984; mean d12 .877-.922;
    - no broad dips;
    - the 4e7 diagonals at d3 dipped to .89-.92, uncounted.
  - s1 (H1's lock seed):
    - frontier 19 / 24 / 24 / 24 / 24;
    - mean d3 .951-.981; mean d12 .879-.931;
    - one BROAD dip 1e7 -> 2e7 (mean -.103; diagonals at d3 .74-.86), healed by 3e7 (diagonals .94-.96).
  - d21 at 5e7 (information; the offset-proj target):

    | seed | cardinals | diagonals | gap |
    |---|---|---|---|
    | s0 | .84-.86 (mean .85) | .76-.79 (mean .77) | .08 |
    | s1 | .83-.88 (mean .85) | .66-.72 (mean .69) | .16 |

    - s1's 4e7 d21 diagonals dipped to .44-.65 and recovered at 5e7.
    - For contrast, H1 (4-way + target-KL, no tie, no proj) s0 at 5e7: diagonal mean .47 vs cardinals .68.
  - Predictions:
    - both pass, p .55 -> HIT;
    - "d21 diagonal mean within .10 of cardinals at 5e7", p .55 -> s0 HIT (.08), s1 MISS (.16).
  - Spend: b1 metered $0.92 -> $3.84 = $2.92 for both seeds (~$1.46 each; caps $3.0). Item watches never fired.
  - NEXT (the pre-authorized chain, Cam 21:40Z item 5 / 03:35Z item 6):
    - the reference: s0 legs 6-10 to 1e8 on Modal, the 3-table rule, long d12 evals at 8e7 / 9e7 / 1e8;
    - then the twin (target-KL + tie + proj, s0's curve, 3e7);
    - then learner seed 10 (relabel + no-nav + 4-way + target-KL + tie + --offset-proj) to 1e8.
    - Each gets a registered run-id and a cap of projection +25%. Chain total so far ~$3.5 of $20.
- **REGISTERED (entry stamped Nov 22 23:07:04 EST): the fallback (3) REFERENCE + TWIN item, the next step of the pre-authorized chain
  after the (a) gate.**
  - `scripts/modal_oracle.py --chain reftwin`, seed 0, in the same volume dir as its gate run:
    - legs 1-5 are skipped (idempotent); legs 6-10 resume from the 5e7 checkpoint to 1e8, with tables every 1e7;
    - then the 3-table rule (decide3 on 8e7 / 9e7 / 1e8). If s0 does not qualify, STOP and report (s1 would be next, by
      a new registered item);
    - then the long d12 evals at 8e7 / 9e7 / 1e8 (>= 2000 2nd-half hungry bouts) -> f3_ref_mean.json (bar = .9 x mean);
    - then the twin: port_w2 non-oracle + target-KL + tie + --offset-proj, s0's 1e8 frontier curve, 3e7, + its d12
      eval -> tw_eval_d12.json.
    - The item has its own ledger (ledger_reftwin.json), so the gate run's time does not count toward it.
  - Projection: legs 6-10 ~1.4 h + reference evals ~0.25 h + twin ~0.8 h + eval ~0.05 h = ~2.6 h x $1.053 = ~$2.75;
    cap +25% -> $3.4 (server-side timeout 11,623 s).
  - RUN-ID: F3-REFTWIN-S0 | seed 0 | recipe fallback3-reftwin@abed942 | cap $3.4
  - Predictions: s0 qualifies at 1e8 under the 3-table rule, p .70; reference >= .98, p .6.
- **RESULT + REGISTERED (entry stamped Nov 22 23:20:35 EST): fallback (3) LEARNER in-container smoke PASSES ($0.155 by the billing
  report); learner seed 10 registered.** Times copied from the container log (UTC). Files: `docs/data/modal_b1/f3l_smoke/`.
  - Code: `scripts/modal_seeds.py` with SEED_VARIANT=f3: offset-proj abed942, XT + --offset-proj, and the reference / twin
    read from the volume (/mnt/runs/oracle/o0/f3_ref_mean.json, tw_eval_d12.json). The registered seed-9 defaults are
    unchanged.
  - Smoke:
    - hard kill 30 s into leg 2 (04:15:31) -> rerun: "1e7 leg already done", s9.log "resumed at 163,840" (no leg re-run);
    - the synthetic verdict step ran (PASS=True as constructed);
    - the ledger carried 544 s (cap 1025 s).
    - The saved cfg confirms the recipe: offset_proj True, d4_side True, target_kl .015, 4-way, no_nav True.
  - RUN-ID: F3-LEARNER-S10 | seed 10 | recipe fallback3-learner@abed942 | cap $5.5
    - Learner seed 10 = relabel + no-nav + 4-way + target-KL .015 + --d4-side + --offset-proj, to 1e8.
    - The same watch (head later d = 3 at 3e7: report if < .50) and the registered early stops (A: < .25 at 3e7;
      B: frontier <= 6 at 5e7).
    - The 3-table bar vs the F3 reference (f3_ref_mean.json, bar .9 x) and the F3 twin.
    - Cap $5.5 (server-side 18,803 s).
    - LAUNCH only after F3-REFTWIN-S0 has written f3_ref_mean.json + tw_eval_d12.json (and only if s0 qualified).
  - Predictions:
    - head later d3 >= .50 at 3e7, p .85;
    - 3-table reach PASS, p .35;
    - d12 reach given head right, on the diagonals >= .85 at 1e8, p .5 (seed 9: .76-.84).
- **RULINGS RECORDED (entry stamped Nov 23 00:16:43 EST): Cam Nov 23 ~05:10Z (time copied from Cam's message header). Plus: F3 s0
  QUALIFIES at 1e8 (full PASS on 8e7 / 9e7 / 1e8: mean d3 .960-.982, d12 .880-.938, no final dead).**
  - Recorded:
    - seed 9 FAIL (policy-side on diagonals, head secondary);
    - offset-proj flag-off ALL PASS;
    - both smokes accepted (the 20-iteration gap closed);
    - F3 oracle gate (a).
  - CAVEAT (Cam), registered for reading seed 10: a d12 diagonal item sits at ~(8,8), INSIDE the 9-cell range where
    --offset-proj is bitwise the old input. Any d12 gain must come indirectly: long diagonal bouts are now steerable, so
    training sees fewer diagonal failures.
  - Seed 10: launch after F3_REFTWIN_DONE (s0 qualified). Bar = .9 x the NEW reference, life vs the NEW twin, verdict3 +
    decomposition, cap line checked within 2 min.
    - Cam p: reach PASS .30, life .90.
    - Mine, revised for the caveat (registered before launch): reach PASS .25 (was .35); life PASS .92; d12 diagonal
      reach given head right >= .85 at 1e8, p .40 (was .5).
  - Item 3 (eval only, laptop, running): seed 9 at 1e8, d12 later bouts.
    - Split reach given right by head-confidence tercile and orbit; head mass on the true sector and its two neighbours;
      move shares into true vs neighbouring sectors (`j1/item3/conf_split.py`).
    - The eval needs the head's full softmax: a new eval-only flag `--head-probs` (throng-toy comm-toy 6a10612, flag off
      unchanged).
  - After seed 10's verdict:
    - PASS -> seeds 11 and 12 in parallel on L4 ($5.5 each), CONFIRMED if >= 2 of 3;
    - FAIL -> report with the decomposition + item 3, launch nothing.
  - Item 5 (code only): 8-way + D4 on a branch, with function checks; no runs.
  - Budget: the b1 chain <= $20, plus $11 for confirm seeds on PASS. Guard CAP $41.
- **RESULT (entry stamped Nov 23 00:25:33 EST): ITEM 3 (eval only): seed 9's DIAGONAL walk loss is MOTOR, not a soft read. ITEM 5:
  8-way + D4 built and checked (code only). For the report with seed 10's verdict.**
  - Item 3 (`j1/item3/`: conf_split.py / .json, diag_motor.py / .json): seed 9 at 1e8, d12, later bouts (n 2171; head
    right .934).
    - Control: the new `--head-probs` eval's modes are IDENTICAL to the original 1e8 d12 table eval.
    - Read: on FAILED right-head diagonal bouts the head puts .983 on the true sector and .015 on its two neighbours
      (successful: .998 / .001). Not split between neighbours.
    - The cardinal failures are the softer read: .866 true / .049 neighbours.
    - Motor, diagonal timeouts (n 194):
      - 71% of moves still point toward the item (x .37, y .34), axis imbalance .20; away .10, stay .08, eat .10;
      - at timeout the item is 12.2 cells away (Chebyshev), with CROSS-track error 4.65 cells and ALONG-track -9.1 (the
        agent has walked PAST it along the ray);
      - item within sight (Chebyshev <= 1) at the end: 1.5%.
      - So the walk heads the right way but drifts a few cells off the diagonal ray, never comes within sight, and
        overshoots.
    - Cardinal timeouts (n 101) are a STALL instead: stay .34 + eat .17 + away .27 of moves; ends 9.5 cells away.
    - Confidence terciles DEGENERATE: the head saturates (float16 p = 1.0 on most bouts), so the split is p < 1 vs
      p = 1. Cardinal reach given right: .686 (p < 1, n 194) vs .945 (p = 1, n 832); diagonal: .793 (n 726) vs .815
      (n 275).
    - Reading: the diagonal loss is a motor precision limit in 4-way ray following; the read is sharp. This favours
      8-way + D4 (Carbon's (2): a diagonal step follows the diagonal exactly, and the stabiliser forbids a chiral
      preference) over a read-confidence fix. The cardinal stalls are a smaller, read-linked share.
  - Item 5 (throng-toy branch `moves8-d4` 1d567f6 + check fix, pushed, NOT merged; `j1/moves8_d4/test_moves8_d4.txt`):
    ALL PASS. No trainer change was needed; --moves8 + --d4-side already wire 10 actions + the 8-way layout.
    - (1) only the test file differs from offset-proj;
    - (2) equivariance, all 8 g, 10 actions: oracle max err 4.8e-7, learner (test_d4_learner) PASS;
    - (3) STABILISER: for a one-hot sector, the tied side path gives EQUAL logits (|diff| 6e-8) to the two moves the
      fixing reflection swaps (cardinal ray -> its two neighbouring diagonals; diagonal -> its two cardinals); the
      untied agent breaks it (8.3); table check passes;
    - (4) the follower reaches 8/8 at every d = 3..24 with 8-way on the proj input (and on clip); 4-way on clip fails 40
      diagonal cells;
    - (5) the mutant is caught (2.0);
    - (6) a real 8-way + proj observation runs through the tie.
    - No runs.
  - F3 chain: the reference qualified (ref mean .9943 from 8e7 / 9e7 / 1e8: .9880 / .9977 / .9971; bar .8949); the twin
    is training.
- **RESULT + LAUNCHED (entry stamped Nov 23 01:10:05 EST): F3-REFTWIN-S0 done; learner seed 10 (F3-LEARNER-S10) launched on Modal L4.**
  Times copied from the container logs (UTC). Files: `docs/data/modal_b1/f3/` (F3_QUALIFIED, f3_ref_mean.json,
  tw_eval_d12.json, f3s0_rule3.json, o0_reftwin_run.out).
  - s0 to 1e8: tables 6e7-1e8 all clean (d3 >= .936; d12 >= .843). 3-table rule (8e7 / 9e7 / 1e8): FULL PASS (mean d3
    .960-.982, d12 .880-.938, no final dead).
  - REFERENCE = mean of the long d12 evals .9880 / .9977 / .9971 (n 4004 / 2194 / 2403) = .9943 -> bar .8948.
  - TWIN (target-KL + tie + proj, s0's curve, 3e7): d12 reach 0.0, life 492.9 steps (06:07:18).
  - A container PREEMPTION mid-twin (the first container ended with no exit line after 05:35). The single retry
    (05:49:08) ran correctly:
    - the ledger carried 6070 s;
    - legs 1-10 and the reference evals were skipped;
    - the twin resumed at 19,169,280 steps;
    - exit 0 at 06:07:21 within its cap.
  - Seed 10 launched 01:08:44 EST (laptop clock). First container line 06:09:16 UTC: "cap $5.5 = 18803s used 0s", env
    XT_EXTRA --offset-proj, REF / TWIN = the F3 files. Cap line checked within 2 min.
  - Spend: b1 metered $6.02 before seed 10; the F3 chain so far ~$5.6 incl. smokes (<= $20). Seed 10 cap $5.5.
- **RESULT (entry stamped Nov 23 02:17:06 EST): SEED 10 (fallback (3) learner) at 3e7. Head watch CLEAR (head later d3 .971; early stop
  A passed). Frontier 24 since 2e7. d12 reach given right .89-.94 incl. the DIAGONALS .89-.91.** Times copied from the
  container log (UTC): 1e7 06:30:26, 2e7 06:51:14, 3e7 07:13:27 (~21 min per leg).
  - Later right-head reach by sector (d3 / d12 / d21):
    - 1e7: .97-.99 / .76-.88 / .24-.70 (frontier 11);
    - 2e7: .90-.97 / .86-.92 / .62-.82 (frontier 24);
    - 3e7: .92-.96 / .89-.94 / .73-.84.
  - Head later (traj d3 / d12 / d21): .965 / .914 / .522 -> .977 / .944 / .919 -> .971 / .951 / .930.
  - Cut per leg .44 / .43 / .36.
  - rl2 d3 eval at 3e7 (modes 0 / 3 / 4): head .971 / .123 / .119; hungry reach .918 / .246 / .059. Shuffled and wiped
    fall to chance, so the read is causal.
  - Comparison: seed 9 at 3e7 had head .825, a 3-3 frontier stall to 22.8M, and d12 diagonals given right .77-.83; at 1e8
    .80-.84.
  - Under Cam's d12 caveat (the d12 diagonal is inside the 9-cell bitwise range), this d12 diagonal gain is indirect, as
    predicted possible.
  - Predictions: head >= .50 at 3e7 (p .85) -> HIT. Spend estimate $1.17 so far (cap $5.5).
- **RESULT (entry stamped Nov 23 03:02:36 EST): SEED 10 at 5e7. Early stop B NOT fired (frontier 24). Head .974 / .957 / .919 (d3 / d12
  / d21). Later right-head reach d3 .89-1.00, d12 .88-.95, d21 .77-.87.** Times copied from the container log (UTC): 4e7
  07:37:54, 5e7 08:01:04.
  - 4e7: d3 diagonals .85-.88 (cardinals .98-.99), a small orbit dip, healed at 5e7 (diagonals .89-.96); d12 .87-.94.
  - 5e7 d12 by sector: .93 / .88 / .92 / .91 / .93 / .90 / .95 / .90 (diagonals .88-.91).
  - Cut per leg .34 / .32.
  - Predictions: frontier > 6 at 5e7 -> HIT. Spend so far within the $5.5 cap (item watch). Next: the verdict at 1e8
    (3-table, in the container).
- **RESULT (entry stamped Nov 23 05:45:50 EST): SEED 10 (fallback (3) learner) FAILS the 3-table verdict, closer than seed 9. Mean
  reach .852 vs bar .8948 (seed 9: .822 vs .8959).** Times copied from the container log (UTC): 1e8 leg 09:59:36; the
  1e8-only bar FAIL at 10:14:01; verdict at 10:42:53. Files: `docs/data/modal_b1/f3l/s10/`.
  - Per checkpoint (long d12 eval, true / shuffled / wiped hungry reach; life, LB; head later):
    - 8e7: .852 / .473 / .254; 6.09, 5.88; .929;
    - 9e7: .851 / .475 / .256; 6.09, 5.88; .947;
    - 1e8: .854 / .480 / .301; 6.09, 5.88; .935.
    - All lives reached the 3000-step horizon (life ratio capped at 6.09).
  - 3-table: mean true .852 vs need .8948 -> FAIL. Shuffled + .30 = .776 -> PASS; 2x shuffled = .952 -> FAIL. Life 6.09
    (LB 5.88 x3) -> PASS. Final dead: none.
  - d12 DECOMPOSITION (later bouts):

    | | P(head right) | reach given right | reach given wrong | reach |
    |---|---|---|---|---|
    | 8e7 | .929 | .878 | .007 | .816 |
    | 9e7 | .947 | .888 | .023 | .842 |
    | 1e8 | .935 | .894 | .018 | .837 |

    - At 1e8, reach given right by sector: cardinals .91-.92, diagonals .85-.90 (seed 9: .86-.91 / .76-.84).
    - Reading: reach given right is now ~.89, just at or below the bar. The head misses (~5-7% of later bouts, ~0 reach)
      cost ~.05. The remaining gap is SPLIT between the head side and the policy side; it is no longer mainly the
      diagonal walk.
  - Predictions:
    - reach PASS (Cam .30 / mine .25) -> FAIL;
    - life (.90 / .92) -> HIT;
    - head >= .50 at 3e7 -> HIT; frontier > 6 at 5e7 -> HIT;
    - d12 diagonal reach given right >= .85 at 1e8 (p .40) -> HIT (.85-.90).
  - Trajectory: frontier 24 at 2e7 (seed 9: ~3e7); 6e7 d3 diagonal orbit dip (.62-.70), healed by 9e7 (.89-.91).
  - Spend (billing report): seed 10 $4.816 (cap $5.5). F3 chain total $10.22 (oracle $2.81, reference + twin $2.10,
    smokes $0.49, seed 10 $4.82) <= $20. b1 metered $10.85.
  - Per Cam 05:10Z item 4: FAIL -> report with the decomposition + item 3; launch NOTHING.
    - The next candidate is 8-way + D4 (item 5, built and checked) or a read-confidence fix.
    - Item 3 (seed 9) found the diagonal loss MOTOR with a sharp read. Seed 10 shrank that motor share, and the head-side
      share is now comparable.
- **RULING RECORDED (entry stamped Nov 23 20:01:39 EST): Cam Nov 23 ~17:10Z (time copied from Cam's message header).**
  - Seed 10 = FAIL, recorded; nothing launched (correct). The decomposition and items 3 / 5 are accepted.
  - Cam: reach .30 MISS (his 3rd learner-pass miss in a row; he will quote lower).
  - FLAG, NO RULE CHANGE YET: "2x shuffled" now binds harder than the bar. Shuffled reach rose .25 (3e7) -> .48 (1e8), so
    2x = .95 = .955 x ref, above .895.
    - If D3 shows benign code-free search (no leak), FUTURE seeds only swap 2x-shuffled for head necessity: later head d12
      true >= .85 AND shuffled, wiped <= .25; "shuffled + .30" is kept.
    - Seeds 9 / 10 stay FAIL on the primary bar either way.
  - D1-D3, eval only, on seed 10 at 1e8, d12, later bouts (laptop if < 10 min each, else Modal CPU, cap $0.5 total):
    - D1 head-miss anatomy: (a) wrong sector = neighbour / opposite / other; (b) clustered by word in a life (bad record)
      or scattered (misread); (c) memory audit at each miss (is there a record, is its label right, how was a wrong one
      written); (d) which of a-c carries P(right)'s fall .97 / .94 / .92 at d3 / 12 / 21.
    - D2: item 3 repeated on seed 10 (timeouts by orbit; reach given right for p < 1 vs p = 1 per orbit).
    - D3: control anatomy. What modes 3 / 4 do; shuffled-mode reaches split into right head by chance / found while
      walking toward another sector / found after a miss (sweep) / first hearing / other; the reference oracle's own
      shuffled / wiped at 1e8 if logged.
    - Cam p: D1 bad records .55, misreads .30, missing records .15; D3 benign search .75, leak .15.
  - In parallel on Modal: the 8-WAY + D4 ORACLE chain (oracle (b') + --moves8 + target-KL .015 + --d4-side +
    --offset-proj; branch moves8-d4).
    - Run IDs registered first; an in-container smoke (25-iteration legs, resume); the cap line checked within 2 min.
    - Gate: s0 + s1 to 5e7 under E1 rules. Report the d21 cardinal-diagonal gap both ways; flag |gap| > .20.
    - Both pass -> s0 to 1e8 (3-table) -> reference -> twin (3e7) -> STOP. One fails -> report.
    - Caps: gate $3.5; ref + twin $3.5 (only after a gate pass). Guard CAP $41.
    - Cam p: gate passes both .60; reference >= .98 .80.
  - NO LEARNER until Cam rules on D1-D3 + the 8-way gate.
  - My reading of "gate $3.5": the TOTAL for both seeds, i.e. $1.75 each (projection ~$1.45 each from F3's $1.29 /
    $1.47 to 5e7; +21%, under the +25% rule, which Cam's explicit cap overrides).
  - My p: gate passes both .55; |d21 gap| > .20 on either seed .20; reference >= .98 .75. D1: bad records .45, misreads
    .35, missing records .20. D3: benign search .80.
- **REGISTERED (entry stamped Nov 23 20:02:39 EST): the 8-way + D4 oracle gate (Cam 17:10Z item 3).**
  - Code: `scripts/modal_oracle.py` with F3_VARIANT=m8, on throng-toy moves8-d4 bac4cd7 (offset-proj abed942 + the
    8-way + D4 checks; no trainer change). The recipe is fallback (3)'s plus --moves8 in training, tables, twin and twin
    eval. Outputs to /oracle/m8o<S>.
  - Smoke first: 25-iteration legs, a hard kill and resume, cap $0.20.
  - RUN-ID: M8D4-ORACLE-S0 | seed 0 | recipe m8d4-oracle@bac4cd7 | cap $1.75
  - RUN-ID: M8D4-ORACLE-S1 | seed 1 | recipe m8d4-oracle@bac4cd7 | cap $1.75
  - Gate = E1 rules (e1_outcome.py) on both seeds' 5 tables, computed locally. Plus the d21 cardinal-diagonal gap both
    ways, flagged if |gap| > .20.
- **REGISTERED BEFORE DATA (entry stamped Nov 23 20:27:39 EST): D1 counterfactual, eval only, laptop, free (my addition to Cam 17:10Z item 2; no learner, no training).**
  - Why: the D1 audit (result entry to follow) puts about 95% of the bar's lost reach on words whose demonstrated FIRST bout failed (the young ate world food and became sated), so memory holds only failed records and the word stays lost for the life.
  - Test: the same seed-10 1e8 eval (d12, mode 0, 24,000 steps, diag worktree 9bd3dc5) with `--demo-hearings 2` (an existing flag; trained with 1). The parent then also demonstrates each word's second hearing in a life. This is an eval-only change to a world rule, not a candidate recipe.
  - Read on the bar's own population (hungry, 2nd half of life), split as in bar_pop.py. Demonstrated bouts reach about 1 by construction, so the headline is NOT the bar reach. The quantities that matter are the failed-only share and the reach of non-demonstrated later bouts.
  - My p: the failed-only share falls from .137 to <= .05: .70. Non-demonstrated later-bout reach rises from .84 to >= .93: .65. A second demonstration fails at about the first one's rate (~.2 in reborn lives): .60.
  - Stop / read: if the failed-only share does not fall, then the stuck state is not just "no solved record" and the D1 reading is wrong.
- **RESULT (entry stamped Nov 23 21:01:36 EST): D1-D3 + the D1 counterfactual, seed 10 (F3 learner) at 1e8, eval only, laptop, $0.** Files: `docs/data/port_w2/j1/d1/` (scripts `d1_anatomy.py`, `bar_pop.py`, `life_sat.py`; JSON per eval). Code: throng-toy `diag-d1` 9bd3dc5 = offset-proj abed942 + `--head-probs` + `--mem-audit`. The audit is a read-only look at the memory the head sees at each step. Evals: 24,000 steps (the bar's horizon) at d3 / 12 / 21; also 3,000-step runs.
  - CONTROLS (all pass).
    - Flag-off and audit runs are bitwise equal on all 20 shared traj fields.
    - Reach, 2nd-half reach and hungry 2nd-half reach rebuilt from the traj equal the eval's own numbers in every file (d3 .9007, d12 .8578, d21 .8427, mode 3 .4556, mode 4 .3085, CF .9925).
    - 0 of 120,630 solved matching records carry a stored label other than the true sector. A solved record stores item - start exactly.
    - The laptop gives d12 reach .860 vs L4 .857: CPU vs GPU numerics, not bitwise.
    - Two of my own analysis errors were caught and fixed before any number was used: the rebuilt reach counted bouts closed by death (the eval excludes them), and the item's sight radius is Chebyshev 1, not 3.
  - D1, d12, 24k steps: 15,585 later hearings; P(right) .873; 1,985 misses.
    - (c) audit: 99.5% of misses occur when memory holds ONLY FAILED (ate = 0) records for the heard word. The stored label of such a record is where the young stood at the timeout, so it is not the true sector. With a solved record present, P(right) = .9992.
    - Every later hearing had at least one record for its word ("no record" = 0).
    - (b) clustered by word: P(miss at the next hearing | miss) .93 vs .011 after a hit.
    - (a) type of wrong sector: neighbour 605, opposite 229, other 1,151. The head follows some failed record's label in 53% of misses.
    - How the failed state is written: all 760 such words began with a demonstrated FIRST hearing that timed out, and 759 / 760 of those bouts had the young eat world food.
      - Of the failed first bouts, 1,206 / 1,210 ended SATED (energy reached H during the bout). Successful first bouts also eat world food (1,867 / 5,456) but stay hungry. Read: the young eats world food, is sated, stops following, and times out.
      - The word then never recovers: 739 / 760 are never solved in that life. At d12 there is no search: wrong-head bouts reach ~0.
    - (d) P(right) given a solved record is d-blind: .995 / .999 / .999 at d3 / 12 / 21. The fall in P(right) (.932 / .873 / .828) is carried by the failed-only share (.074 / .147 / .209). That share follows the first-bout failure rate, which rises with d (8.1% / 18.2% / 27.8%).
  - THE BAR'S OWN POPULATION (hungry bouts, 2nd half of life; d12; 9,562 bouts; reach .8578).
    - First hearings (demonstrated): share .147, reach .999.
    - Later hearings with a solved record and a right head: cardinal .364 / .994, diagonal .352 / .989.
    - Later hearings with failed records only: .137, reach about .01, which LOSES .136 of the .142 gap to 1.
    - So the bar's gap is about 95% the failed-demonstration state. There is NO motor deficit on hungry bouts (diagonals .989).
  - CORRECTION ON THE RECORD (to my seed-10 decomposition, accepted at 17:10Z; I withdraw it as an explanation of the bar).
    - It used the 3,000-step evals, which see LIFE 0 ONLY. Life 0 starts from env.reset and is easier: first-bout failure 9.8% vs 19-20% in reborn lives; P(right) .941 vs ~.86. Reset energy = E0 = .6, the same as a newborn's, so the cause of the life-0 difference is not yet known.
    - It also used ALL later bouts, including SATED ones, which the bar excludes. Of right-head failures, 485 / 632 (cardinal) and 666 / 921 (diagonal) are sated. Without them, reach given a right head is .977 / .959 (24k, d12, all later bouts) and .994 / .989 on the bar population.
    - The "diagonals .85-.90" motor reading is therefore sated bouts, not walking. D2 agrees: seed-10 timeouts are stalls (stay + eat about 45-50% of moves; the item still ahead at the end, along-track +3.6 / +4.0), not seed 9's drift and overshoot. Reach given a right head: diagonal p < 1 .639 (n 1,003) vs p = 1 .904; cardinal .901 / .925.
    - The 8-way + D4 gate now running was premised on a motor deficit of about .03-.04. On the bar's population that deficit is <= .006. The gate continues as ordered (capped $3.5); this is Cam's call.
  - D3: what the controls measure.
    - Mode 3 = a fresh random code at every bout open: memory is kept, but a record's token no longer names the sector.
    - Mode 4 = memory h[HG:] zeroed at every bout open; the code and the GRU state are kept.
    - In both, every first hearing is demonstrated and no later bout is (K = 1).
    - Bar population, 24k: shuffled .456 = demonstrated first hearings (85.1% of eaten items, reach .998) + a chance-right head (share .088, reach .75) + wrong head 0 (no search). Wiped .309 = demonstrated first hearings 95.5% of eaten; right-head reach .012, so the walk needs a solved record, not just the head.
    - Neither benign code-free search nor a leak: the controls' reach is the demonstrator. Over later, non-demonstrated bouts only: shuffled .111, wiped .020.
    - "2x shuffled" binds because demonstrated first hearings put a floor under the shuffled reach.
    - The reference oracle's own shuffled / wiped reach at 1e8 was never logged (its evals are mode 0 only). No new run.
  - COUNTERFACTUAL (registered before data, stamp above): `--demo-hearings 2`, eval only (an existing world flag; trained with 1).
    - The failed-only share of later, non-demonstrated bar bouts fell .160 -> .0034. P(right) on later hearings .998. Non-demonstrated later-bout reach .834 -> .989 (bar reach .9925, but that includes demonstrations).
    - A second demonstration fails at .078 (.068 after a failed first; all 379 failures sated) vs .178 for a first.
    - Read: the trained head and walk are fine once ONE solved record exists. The gap is the curriculum's single demonstration.
  - SCORES.
    - D1, Cam: bad records .55 / misreads .30 / missing .15. Mine: .45 / .35 / .20. The misses are clustered by word and the record's label is wrong, so "bad records" HITS in D1(b)/(c)'s terms (both of us). But no record is corrupted: the words simply never got a solved record. Misreads with a solved record present: .5% of misses (MISS). No record at all: 0 (MISS).
    - D3, Cam: benign search .75 / leak .15. Mine: benign search .80. The outcome was neither: the demonstrator. Benign search MISS for both; Cam's leak .15 correctly low.
    - Counterfactual, mine: HIT (.70), HIT (.65), MISS (.60; the second demonstration fails less).
  - Nothing launched on the strength of this. NO LEARNER until Cam rules. Every lever (the demonstrator rule, the memory write, satiety) is a world or inborn change: Cam's ruling, and M's card for the memory write.
- **ADDENDUM to the D1-D3 RESULT entry (entry stamped Nov 23 21:04:10 EST; after an independent check of the reading).**
  - The counterfactual's ".834 -> .989" compares DIFFERENT populations. In the baseline, non-demonstrated later bouts are the 2nd and later hearings of a word; under `--demo-hearings 2` they are the 3rd and later. The clean CF number is the failed-only share, .160 -> .0034. The baseline itself already shows reach .994 / .989 (cardinal / diagonal) once a solved record exists, against the oracle reference .9943.
  - Any demonstrator-based lever inflates the bar through demonstrated bouts (bar .9925 in the CF). A bar for such a lever would have to be read on non-demonstrated bouts only, or it passes trivially.
  - D3 vs Cam's rule-swap condition ("if D3 shows benign code-free search"): NOT met as written. D3 showed neither search nor a leak; the control reach is the demonstrator. The rule is Cam's call.
  - The life-0 vs reborn difference (first-bout failure 9.8% vs ~20%) is OPEN. It does not change the correction, because the bar is read on the 24k-step population.
  - SPEND HOLD: the gate continues as ordered. But I will NOT launch M8D4-REFTWIN ($3.5) on a gate pass unless Cam says go: its pre-authorization rested on the motor premise withdrawn above.
- **RESULT (entry stamped Nov 23 21:33:19 EST): 8-WAY + D4 ORACLE GATE = (a). Both seeds pass: 0 events, 0 dead, frontier 24 from 2e7, 3-table QUALIFIES.** Run-ids M8D4-ORACLE-S0 / S1 (bac4cd7). Files: `docs/data/modal_b1/m8/` (m8_outcome.json, verdicts, d21 tables, run.out, ledgers).
  - Ledgers: s0 3,932 s, s1 3,919 s of 5,982 s = $2.30 of the $3.5 gate cap. Smoke $0.17. No preemption. Metered b1 $13.44.
  - The cap lines were checked within 2 min of each container start (from run.out): s0 $1.75 = 5982 s with --moves8; s1 the same.
  - d21 cardinal minus diagonal (the gap both ways), 3e7 / 4e7 / 5e7: s0 -.052 / -.045 / -.157; s1 -.103 / -.118 / -.047.
    - |gap| <= .20 on both seeds: no flag. But the sign has FLIPPED vs 4-way: diagonals now lead. This is the old 8-way pattern.
    - s0's d21 cardinals fell .785 -> .670 from 3e7 to 5e7 (no sector event under the literal rule).
  - vs 4-way F3 on the same gate tables (mean of 3e7-5e7), cardinal / diagonal:
    - d3: s0 .982 / .950 -> .886 / .957; s1 .975 / .958 -> .882 / .957.
    - d12: s0 .921 / .892 -> .852 / .908; s1 .922 / .885 -> .835 / .917.
    - So 8-way buys +.01-.03 on diagonals and costs -.07 to -.10 on cardinals. Net, the oracle is WORSE at this stage (d12 mean s0 .906 -> .880).
  - Read, with the D1 result: the learner's hungry-bout diagonals are already .989, and the 4-way oracle reference is .9943. So this motor lever has no measured gap to close, and it costs cardinals in the oracle.
  - A lower 8-way reference would also LOWER the learner bar (.9 x ref), which is not a real gain. The reference step would measure exactly that.
  - Scores: gate passes both, Cam .60 / me .55: HIT. |d21 gap| > .20, me .20: did not happen. Reference >= .98: not run.
  - REFTWIN (M8D4-REFTWIN, $3.5) HELD, as recorded in the addendum: it launches only if Cam says go. Nothing is running on Modal.
- **RULING RECORDED (entry stamped Nov 24 19:02:54 EST): Cam ~23:55Z Nov 24 on D1-D3 + the 8-way gate (time copied from Cam's message header).**
  - D1-D3 accepted; the reftwin hold was right.
    - Cam's errors (his words, condensed): he accepted a decomposition not computed on the bar's population and built the .88 / .89 / .91 estimates on it; he bought the 8-way gate ($2.30) alongside the diagnostics that removed its premise. "Diagnose before buying."
    - Cam's scores: D1 clustering HIT, but the mechanism was a MISSING solved record (his .15), not a wrong label (.55): MISS on mechanism. D3 search .75 MISS; leak .15 correctly low. Gate .60 HIT.
    - My D1 scoring is corrected accordingly: I scored "bad records" a HIT by D1(b)/(c)'s wording. By mechanism it is the missing-solved-record case: my .20 / Cam's .15, so a low-probability HIT, and "bad records" a MISS.
  - NEW STANDING RULE: any decomposition offered as the explanation of a verdict is computed on that verdict's own population and horizon (here d12, hungry 2nd half, 24k steps, sated bouts excluded as the bar does).
  - 8-way + D4 PARKED: no reftwin; branch moves8-d4 kept.
  - MEASUREMENT RULE v3 (future seeds only; register before any new run): every reach criterion (bar = .9 x ref; shuffled + .30; 2x shuffled; final sector < .30) is computed on NON-DEMONSTRATED bouts.
    - Population: hungry, 2nd half, d12, 24k horizon, hearing index > K for that word in that life.
    - The reference is measured on the same class. The life criterion is unchanged (vs the twin of the same world).
    - The D3-conditional head-necessity swap is withdrawn. Seed 10 under v3 is ~.834: still FAIL.
  - WORLD CHANGE: the parent demonstrates each word on its first K = 2 hearings (`--demo-hearings 2`, an existing flag). Parent-side only; no card.
    - Parked: "no record when sated" and satiety rules. Stage-2 note: "repeat until the young eats the called item".
    - Recipe F3-K2 = relabel + no-nav + 4-way + target-KL .015 + --d4-side + --offset-proj + --demo-hearings 2.
  - CHAIN: (a) REFERENCE, free: F3 oracle s0 8e7 / 9e7 / 1e8 at K = 2 on the v3 class, mean; flag a move > .01 from .9943. (b) TWIN-K2 on L4: deaf twin, same world incl. K = 2, 3e7, cap $1.5. (c) Learner seeds 11 + 12 in parallel on L4, $5.5 each, to 1e8; in-container v3 verdict (3-table, life vs TWIN-K2); watches at 3e7 / 5e7. (d) Both PASS -> CONFIRMED (stage 1 done); split -> seed 13 ($5.5); both FAIL -> report with the v3-population decomposition.
    - Budget <= $31.5 b1; guard CAP $41.
    - Cam's p: each seed PASS .60; CONFIRMED .55; life PASS .95; later P(right) >= .97 at 1e8 .70; TWIN-K2 life > 493 .70.
  - FREE, parallel: D4. Why does first-demonstration failure double in reborn lives? At each birth, life 0 vs reborn: world food within 12 cells of the hearth, the young's start position and energy, the parent's position.
- **OBSERVATIONS ON THE CHAIN'S PREMISES (same entry; from the configs on the volume, copied back to ~/throng-backup/modal_b1/f3/files/o0/).**
  - The F3 REFERENCE and the F3 TWIN had NO DEMONSTRATOR, in training (port_w2.py has no demonstrator code; its docstring says "Adult lives only (no parent / juvenile phase)") and in eval (tw_eval_d12.json and f3_ref_10e7.json: demonstrator False).
    - So every past life ratio (seed 10's 6.09, for example) compared a demonstrated learner against an undemonstrated twin. Cam's "TWIN-K2 life > 493" assumed the old twin already had one led meal per word.
  - The F3 reference's long d12 evals ran 6,000 steps (the lengthening loop stops at >= 2000 bouts), not 24k.
  - TWIN-K2 needs TRAINER CODE, not a flag. rl2 (which has the demonstrator; `--learner rec` reproduces port_w2 bit-exactly, check A3) refuses `--d4-side` for rec and has no `--frontier-schedule`; the twin used both.
  - Plan: build rl2 rec + D4 + frontier-schedule behind a bit-exact positive control against port_w2 (demonstrator off), plus a mutant; then add `--demonstrator --parent-waits --demo-hearings 2` for training and for the twin's life eval. The paid twin run waits for Cam's go on this design.
- **REGISTERED BEFORE DATA (entry stamped Nov 24 19:17:02 EST): the F3-K2 chain under rule v3 (Cam ~23:55Z Nov 24), code, checks, run IDs, predictions.**
  - CODE: throng-toy `v3-k2` 52d53b6 = offset-proj abed942 + the v3 eval metric (93959e3) + rl2 rec D4 / frontier-schedule (52d53b6). Checks (files `docs/data/port_w2/v3/`):
    - v3 metric ALL PASS: old JSON keys bit-equal (traj + rl2, modes 0 / 3); the new non-demonstrated reach equals the offline rebuild from the traj exactly (bouts 824 / 192, per sector to 1e-8); the negative control differs from all-bouts.
    - `dem` <=> hearing index <= K for that word in that life, and constant within a bout: PASS (K = 2 mode 0; K = 1 modes 0 / 3). A wrong-K mutant fails. Mode 3 at K = 2 is checked in the D4 eval.
    - rl2 rec + D4 + proj + target-KL + frontier schedule (demonstrator off) = port_w2's twin, params BITWISE equal: 3 iterations at a synthetic frontier 12, and 25 iterations on the real F3 schedule incl. the iteration-20 checkpoint. Mutants (no D4; no schedule) differ. The K = 2 twin path trains and life-evals.
    - ep learner training bitwise unchanged vs abed942 (X flags + --demo-hearings 2, 3 iterations).
  - MY v3 READING (flagged to Cam):
    - Reach criteria on hungry, 2nd-half, d12, non-demonstrated bouts at a FIXED 24k horizon (`--eval-steps 24000`, modes 0 / 3 / 4); no lengthening loop.
    - Life: the 3000-step eval vs the twin, both in the K = 2 world.
    - Final-sector rule: any sector of the 1e8 table's non-demonstrated d12 reach (ALL heads) < .30 -> FAIL.
    - Reference: F3 s0 8e7 / 9e7 / 1e8 at 24k on the v3 class, mean, in two eval worlds: (i) as trained (no demonstrator) and (ii) + `--demonstrator --parent-waits --demo-hearings 2`. My default is (ii), pending Cam. Laptop evals ran on 93959e3, whose traj eval is identical to 52d53b6.
  - SCRIPTS: `scripts/modal_twin.py` + `scripts/modal_seed/run_twin_modal.sh` (TWIN-K2: rl2 rec, --d4-side --offset-proj --demonstrator --parent-waits --demo-hearings 2, --gate honest --no-nav --target-kl 0.015, the F3 s0 1e8 frontier schedule, 3 x 1e7 legs, life eval 3000 steps). `scripts/modal_seeds.py` SEED_VARIANT=f3k2 (XT_EXTRA "--offset-proj --demo-hearings 2", VERDICT=v3 -> `bar3v3.py` / `verdict3v3.py`). Server-side timeout = cap / $1.053 per h, 1 retry, ledger, item watches as before.
  - SMOKES (cap $0.30 each): the twin smoke (2 x 20-iteration legs, hard kill + resume, life eval) and the f3k2 learner smoke (2 tiny legs, kill + resume, the REAL v3 block on 3000-step evals; the old twin file for plumbing only).
  - RUN-ID: TWIN-K2 | seed 0 | recipe twin-k2@52d53b6 | cap $1.5
    - HELD until Cam's go on the twin design (see the observations entry).
  - RUN-ID: F3K2-LEARNER-S11 | seed 11 | recipe f3k2-learner@52d53b6 | cap $5.5
  - RUN-ID: F3K2-LEARNER-S12 | seed 12 | recipe f3k2-learner@52d53b6 | cap $5.5
    - Both launch only when the reference file (/k2/ref_k2_mean.json) and the twin file (/twin/k2/tw_k2_eval_d12.json) are on the volume. Watches at 3e7 (stop A) / 5e7 (stop B) as before.
  - MY p (before any of the reference data was looked at):
    - Reference (i) mean >= .985: .85. |reference (ii) - .9943| <= .01: .75.
    - TWIN-K2 life > 493: .65 (Cam .70).
    - Each seed PASS: .70 (Cam .60); CONFIRMED (both pass): .55 (Cam .55); life PASS: .90 (Cam .95); later P(right) >= .97 at 1e8: .75 (Cam .70).
  - D4 (free, eval only; seed-10 1e8 params, K = 1 as in D1, d12, 24k; diag worktree 50260b3 `--birth-audit` + `--mem-audit`).
    - "Hearth" does not exist in the code. I read it as the young's BIRTH position (a reborn agent appears where its predecessor died; life 0 at uniform random positions, with food = capacity everywhere).
    - Table, life 0 vs reborn: food within 12 cells at birth and at each first hearing; energy at birth (E0 = .6 for both by construction) and at each first hearing; age at first hearings. The parent exists only during demonstrations (it appears at the young's position at bout open), so I report the demonstrator's mean distance during failed first demonstrations instead of a position at birth.
    - My hypothesis: reborn agents are born where their predecessor grazed, inside a food patch. They eat more world food, are sated more often, open bouts later and abandon more first demonstrations.
    - My p: food within 12 cells at birth higher for reborn than for life 0 (despite life 0's full capacity): .65. Energy at first-hearing open higher for reborn: .60.
- **RESULT (entry stamped Nov 24 19:34:43 EST): the v3 REFERENCE (chain a) and D4. Eval only, laptop, $0.** Files `docs/data/port_w2/v3/ref/`, `docs/data/port_w2/v3/d4/`, `D4_birth.json`, `D4_food_bins.json`.
  - REFERENCE: F3 oracle s0 at 8e7 / 9e7 / 1e8, d12, 24k, v3 class (non-demonstrated hungry 2nd half).
    - (i) eval world as trained (no demonstrator): .9882 / .9956 / .9955, mean .9931 (bar .8938), 7,861-10,028 bouts each. Moves -.0012 from .9943: no flag.
    - (ii) + `--demonstrator --parent-waits --demo-hearings 2`: .9379 / .9965 / .9892, mean .9745. Moves -.0198: FLAG.
      - In world (ii) the oracle is HARMED. It dies (mean life 2,512 and 5,505 steps at 8e7 and 1e8 vs 24,000 with no deaths). Its demonstrated bouts mostly fail (all-bouts reach .50 / .69), and its non-demonstrated bout count collapses (1,352-4,892).
      - The oracle never saw a demonstrator in training. This is an out-of-distribution effect, not a reference. (Hypothesis, not checked: the parent mark shares an observation channel with something the oracle uses.)
    - DEFAULT CHANGED to (i): it is the clean reach ceiling and the stricter bar (.8938 vs .877). The file /k2/ref_k2_mean.json on the volume holds (i), with a note. Cam's call.
    - Scores, mine: reference (i) >= .985 (.85) HIT; |(ii) - .9943| <= .01 (.75) MISS.
  - `dem` <=> hearing index <= K at K = 2: also PASS in mode 3 (2,536 bouts) and mode 0 (3,328).
  - D4 (seed 10 at 1e8, K = 1, d12, 24k; diag worktree 76c11ca = 50260b3 + the demonstrator distance). "Hearth" = the young's birth position.
    - Births: food within 12 cells, median 1.88 (life 0, n 128) vs 5.99 (reborn, n 900); mean 3.44 vs 6.47. Energy at birth .600 for both (E0, by construction).
    - First-hearing (demonstrated) bouts: fail .098 (life 0, n 915) vs .195 (reborn, n 5,751).
      - Food within 12 cells at the bout open: median 6.3 / 6.0 for FAILED bouts vs 0.0 / 0.0 for successful ones.
      - Energy at the open: .668 vs .666 (not higher for reborn). Failed bouts open slightly LOWER (.652 / .632 vs .670 / .675).
      - Age at first hearings: median 205 vs 682. The demonstrator stays within 2 cells in both (mean 1.92-1.94 on failed vs 1.60 on successful bouts), so this is not a lost parent.
    - Failure by food at the open (bins of food within 12 cells, life 0 / reborn):
      - 0-0.5: .003 / .007. 0.5-2: .16 / .10. 2-4: .10 / .15. 4-6: .165 / .45. 6-8: .34 / .45. 10+: .50 / .79.
      - Reborn agents open more first bouts in food (share above 4 cells of food: .29 vs .36). At life 0's food mix, reborn failure would be .157 (vs .195 actual, .098 for life 0).
    - Read: food near the young at the demonstration's open drives the failure (no food -> ~0% fail). Reborn agents are born in richer places (where the predecessor grazed), which explains about 40% of the doubling. The rest is within food bins: reborn fail more at the same food (4-6: .45 vs .165). Open; candidate causes are age at the hearing and the world state; not chased.
    - Scores, mine: food at birth higher for reborn (.65) HIT; energy at the first-hearing open higher for reborn (.60) MISS.
- **RESULT (entry stamped Nov 24 20:03:35 EST): both K2 smokes PASS; the chain is ready; TWIN-K2 and the seeds wait for Cam.** Files `docs/data/modal_b1/k2_smokes/`.
  - TWIN-K2 smoke (`modal_twin.py::smoke`, 52d53b6): 2 x 20-iteration legs; hard kill 30 s into leg 2; the retry skipped leg 1 and resumed at 163,840 from the checkpoint; the ledger carried.
    - The first run's life eval FAILED: zsh did not split `$WORLD`, and the script printed DONE anyway. Both were fixed (`${=WORLD}`; DONE only if the eval file exists) and the rerun wrote `tw_k2_eval_d12.json` in the K = 2 world (rec, demonstrator, K 2, parent-waits, D4, proj, 3000 steps, 32 worlds).
    - Total 318 s ($0.09). A cosmetic artifact: one rerun call printed a "hard kill" label on a clean exit 0, because its kill trigger matched leg-1 text left in the reused run.out.
  - f3k2 learner smoke (`modal_seeds.py::smoke`, SEED_VARIANT=f3k2). The first launch failed locally before any container (duplicate TWIN_FILE in my env merge; fixed).
    - The rerun: cap line right (XT_EXTRA "--offset-proj --demo-hearings 2", VERDICT v3, REF /k2/ref_k2_mean.json, the old twin file for plumbing only). Kill + resume worked (leg 1 skipped, ledger 393 s carried). The real v3 block ran on 3000-step evals: bar3v3 per checkpoint (need .8938) and verdict3v3 (PASS False on an untrained policy, as expected); exit 0.
    - Used 1,023 of 1,025 s: right at the cap. The real seeds' margin is about 12% (seed 10 used $4.82 of $5.5 with the same evals).
  - Metered b1 $13.79; guard CAP $41.
  - WAITING FOR CAM: (1) go on TWIN-K2 as built ($1.5); (2) the reference world, (i) .9931 (my default) or (ii) .9745. The seeds launch only after the twin file exists.
- **RULING + RE-REGISTRATION (entry stamped Nov 25 00:47:58 EST): Cam's GO on F3-K2 (~05:55Z Nov 25), recorded before any chain data.**
  - Cam ACCEPTED the premise corrections: the F3 reference and twin had no demonstrator; the reference eval was 6k; TWIN-K2 needed code.
  - ON THE RECORD (Cam): every past learner-vs-twin life ratio (seed 9 5.89, seed 10 6.09, earlier ones) compared a demonstrated learner with an undemonstrated twin. Those life premiums are CONFOUNDED by the parent's led meals. They stand as recorded numbers, not as listening premiums.
  - DECISION A: GO on TWIN-K2 as built (cap $1.5, run ID TWIN-K2 above; the HOLD is released). Launched on this entry.
  - DECISION B: the reference is (i), as trained: mean .9931, bar .8938 (`/k2/ref_k2_mean.json`, already on the volume). Reason (Cam): the reference is the ceiling of a perfect-input agent on non-demonstrated bouts; (ii) measures the oracle failing in a world it never trained in; (i) is the stricter bar.
  - v3 READING CONFIRMED as written in the registration above. Added as INFORMATION (not a criterion): the d3 per-sector right-head table. Each leg already writes it (`s<S>_<K>e7_bysec.txt`, the d3 / d12 / d21 later_right reach by sector); I report the d3 row at 8e7 / 9e7 / 1e8.
  - FREE once the twin file exists: seed 10's 1e8 life eval vs TWIN-K2 in the K = 2 world (information only; seed 10's verdict unchanged).
  - CAPS RAISED (Cam): the learner smoke ended at 1,023 / 1,025 s, so each learner seed's cap is $6.0 (server-side timeout = 6.0 / 1.053 h = 20,512 s).
    - The guard needs exactly one line per run ID, so the seeds get NEW run IDs. The two $5.5 lines above (F3K2-LEARNER-S11 / S12) are WITHDRAWN, never launched; a launch at SEED_CAP=6.0 refuses them (cap mismatch).
    - If a seed hits its cap inside the verdict step only (all legs done), I may rerun that eval-only step once with <= $0.8 and report it (Cam). The evals are idempotent (existing eval JSONs are skipped).
  - RUN-ID: F3K2-S11-C6 | seed 11 | recipe f3k2-learner@52d53b6 | cap $6.0
  - RUN-ID: F3K2-S12-C6 | seed 12 | recipe f3k2-learner@52d53b6 | cap $6.0
  - RUN-ID: F3K2-S13-C6 | seed 13 | recipe f3k2-learner@52d53b6 | cap $6.0
    - Seed 13 launches ONLY on a split (one PASS, one FAIL). Both PASS -> CONFIRMED (stage 1 done), no seed 13. Both FAIL -> report with the decomposition on the v3 population; launch nothing.
  - BUDGET: $13.79 + 1.5 + 12 (+ 6 for seed 13) <= $33.3. Guard CAP $41.
  - D4 RECORDED by Cam: food at the open drives demonstration failure; birth placement explains ~40%; the rest stays open. Stage-2 notes: birth placement; "repeat until eaten". Nothing more now.
  - PREDICTIONS. Cam: each seed .60; CONFIRMED .55; life PASS vs TWIN-K2 .85 (lower because the twin now gets led meals); TWIN-K2 life > 493 .80. Mine, unchanged from the registration, except life PASS .90 -> .85, revised now (before any TWIN-K2 data) for Cam's reason: each seed PASS .70; CONFIRMED .55; later P(right) >= .97 at 1e8 .75; TWIN-K2 life > 493 .65.
- **PREDICTION (entry stamped Nov 25 00:50:34 EST), before its output is read: seed 10's 1e8 life eval in the K = 2 world (information only, Cam ~05:55Z Nov 25 item 1).** Running on the laptop (`~/throng-backup/scratch/s10k2/`, code v3-k2 52d53b6; the f3k2 v3 block's 3000-step life command on `s10_10e7.params`).
  - Known before (old data): seed 10 at K = 1 lived the whole 3000-step eval (life 3000); the old undemonstrated twin lived 492.94.
  - My p: seed 10 at K = 2 lives the whole eval (life >= 2990): .85. Against TWIN-K2 (when it exists), ratio >= 1.3 with bootstrap LB > 1: .85; ratio >= 3: .55.
  - TWIN-K2 launched at the ruling entry above (app ap-8TwP3JN4nkWe68rISrxTjG); its cap line is checked in the container log on the volume.
- **OBSERVATION (entry stamped Dec 09 20:08:08 EST): TWIN-K2 was killed about 6 minutes in by a laptop restart (Nov 25); the seeds never launched; nothing has run since.**
  - Evidence (volume throng-runs-b1, `/twin/k2/`): the ledger shows used 371 s of 5128 s; `tw.log` ends at training iteration 325 (the CURVE at iteration 320 is frontier 10.0, 2,621,440 steps); `run.out` has the start line but no "container exit" and no leg done. The checkpoint `tw.ckpt` is written every 20 iterations, so it holds iteration 320.
  - Cause: the laptop restarted (`guard_restarts.log`: the supervisor restarted all guards shortly afterwards). The local `modal run --detach` client and the item watch died with it, and the app is gone from `modal app list`. Detached mode did not keep the function alive through the client's death, so `--detach` alone does not protect a run against a laptop restart.
  - Spend: b1 was metered $13.93 after the kill (about $0.12 for the twin). The guard now reads $0.01: the billing month has reset, so its CAP of $41 no longer counts November's $13.93. Before any further launch, the guard's cap must be set against the remaining budget, not the monthly meter.
  - Timing measured before the kill: about 1.0-1.1 s per iteration (8,192 steps each). The rest of the twin is about 3,340 iterations (about 3,700 s) plus the life eval, against 4,757 s left on the ledger. It fits, with about 1,000 s of margin.
  - Seed 10's K = 2 life eval (laptop, free) finished: life 3000.0 over 32 worlds (it lived the whole eval), no errors. Prediction (life >= 2990, p .85): HIT. The ratio vs TWIN-K2 waits for the twin.
- **REGISTERED BEFORE DATA (entry stamped Dec 09 20:12:27 EST): Cam's restart steps (~01:20Z Dec 10), the root cause of the Nov 25 stop and the CLIENT-KILL test.**
  - GUARD re-based: b1 CAP 27.0 = $41 - November's $13.93; the same $42 budget. Set in `~/throng-smoke/guard_run.sh`; the guard was restarted by the supervisor. Re-base again at each month reset (next Jan 1). NEW STANDING RULE (Cam): after ANY laptop restart, the first action is `modal app list` + the guard state, then report what is alive.
  - PUSH: not blocking. The runs clone v3-k2 52d53b6, and `git ls-remote` shows refs/heads/v3-k2 = 52d53b6a66e273eefd7acff73b12bb2a2b603d25 on the remote. Local throng commits wait for M to unlock the keychain.
  - ROOT CAUSE (3a), from the records that still exist: Modal's record of app ap-8TwP3JN4nkWe68rISrxTjG is GONE (`modal app list --limit 0` is empty; `modal app logs` says "No App ... found"), so Modal's own stop reason cannot be read. Our side:
    - The laptop rebooted (`last reboot`: Nov 25 00:57 EST). The item watch's last poll and the guard's last heartbeat came a few minutes before that.
    - The container's ledger (written every 10 s) stopped at 371 s after its start, i.e. it died during the reboot window, before the cron / supervisor brought the guards back.
    - The guard and the item watch logged NO stop. The server timeout (5128 s) and the ledger cap were not reached. `run.out` has no "container exit" line, so the container was killed from outside, not by our wrapper.
    - Inference, by elimination and NOT from Modal's record: the app was stopped because its client disappeared, a minute or two after the laptop went down. The kill test below tests this directly.
  - CLIENT-KILL TEST (3b), cap $0.10 (server timeout 341 s): `modal_twin.py::killtest`, launched exactly like main (`nohup modal run --detach`, one `.remote` call; the legs, the retry and the eval all run in the container). 3 legs of 60 iterations + the life eval under `/twin/killtest_<tag>`. I kill -9 the local modal process 60 s after the container starts.
    - PASS = the container crosses both leg boundaries after the kill, writes `tw_k2_eval_d12.json` and TWIN_K2_DONE.
    - This must outlast the Nov 25 lag: there the container died within about 2.5 min of the laptop going down, and this test runs about 3.5 min after the kill.
    - FAIL -> move the chain server-side (`modal deploy` + spawn one orchestrator function) and repeat the test.
    - My p: PASS .45 (Modal documents --detach as surviving the client, but the Nov 25 container did not).
  - IMAGE (3c): the launch log shows whether the base image (git clone + pinned pip) rebuilt. A rebuild -> the 3-iteration bitwise twin control in-container before resuming; the same image -> skip.
- **RESULT + REGISTERED BEFORE DATA (entry stamped Dec 09 20:37:38 EST): client-kill test 1 FAILS (`modal run --detach` dies with its client); the server-side route and kill test 2.** Files `docs/data/modal_b1/killtest/` (times there are copied from those logs).
  - Test 1 (app ap-MJ9PvDe6h0SWYA1cDmruNj): launched like the real runs.
    - The client was kill -9'd 60 s after the container's start line; the ledger read 76 s at the kill.
    - The container finished leg 1 ("TWIN 1e7 done"), then died with its ledger at 177 s, about 100 s after the kill. `run.out` has NO "container exit" line, so it was killed from outside.
    - Modal's record: state stopped, stopped_at 2 min 48 s after the kill. Our guard and the item watch did not act (est $0.07 < the $0.125 stop).
    - Prediction PASS .45: MISS (it failed).
  - So Nov 25's root cause is the client's death, now shown directly and not only by elimination: the same lag, the same missing exit line. Modal's warning printed at every launch says detached mode keeps only "the last triggered Modal function" alive, and that did not hold here.
  - IMAGE (3c): the kill-test launch rebuilt only the env and copy layers; the base (git clone 52d53b6 + pinned pip) came from cache, as on Nov 25. Same image, so no bitwise rerun.
  - ROUTE 2, Cam's fallback (`scripts/modal_spawn_twin.py`): it imports `modal_twin.py` (the same image and function; legs, retry, ledger, server timeout and life eval all run in the container), DEPLOYS the app and SPAWNS one call. The run-id guard is unchanged (it refuses before deploying).
  - Kill test 2, cap $0.07 (server timeout 239 s; step 3's $0.15 total minus test 1's ~$0.07 metered). Deploy + spawn as above, with the client blocking on the call; kill -9 it 20 s after the container's start line. 2 legs of 20 iterations + the life eval: about 215 s, i.e. about 195 s after the kill, well past test 1's death at about 100 s.
    - PASS = TWIN_K2_DONE + `tw_k2_eval_d12.json` + a container exit 0 line.
    - My p PASS: .85.
- **RESULT (entry stamped Dec 09 20:41:48 EST): client-kill test 2 PASSES on route 2 (deploy + spawn); TWIN-K2 resumes on that route.** Files `docs/data/modal_b1/killtest/kt2_*`.
  - The spawning client was kill -9'd 20 s after the container's start line (ledger 33 s). The container then finished leg 1 and leg 2, ran the life eval (life 289 on the tiny legs), wrote `tw_k2_eval_d12.json` + TWIN_K2_DONE, and logged "container exit 0", 138 s after the kill. Test 1's container had died about 100 s after its kill.
  - Margin: 138 s survived vs a death about 100 s after the kill on the failing route. The deployed app stayed "deployed" with a live task the whole time; the driver stopped it afterwards. Prediction PASS .85: HIT.
  - Step 3 spend: b1 metered $0.12 this month (both kill tests), within Cam's $0.15.
  - From now on every Modal launch in this chain goes through deploy + spawn: `scripts/modal_spawn_twin.py` (twin) and `scripts/modal_spawn_seed.py` (seeds; the same run-id guard, `modal_seeds.py`'s image and function). `modal run --detach` is retired for real runs. Stop each deployed app after its run (`modal app stop -y <name>`).
  - TWIN-K2 resumes now: same run ID, same ledger (/twin/k2, 4,757 s left), from the iteration-320 checkpoint. Item watch cap $1.39 (= $1.5 minus the ~$0.11 already on the ledger); the ledger enforces the total.
- **RULING (entry stamped Dec 09 21:13:33 EST): Cam ~02:05Z Dec 10 accepts the restart work; two launch rules, no new spend.**
  - ACCEPTED: the root cause reproduced (kill test 1); deploy + spawn passes (kill test 2); the old route retired; guard $27; the image unchanged; 52d53b6 on the remote; TWIN-K2 resumed from iteration 320. Test spend $0.12 of $0.15.
  - RULE 1: the spawner EXITS right after placing the call. Watch only through the volume and `modal app logs`, never through a held client connection.
    - Already true for the TWIN-K2 resume: `modal_spawn_twin.py` ran without `--wait` and returned. `pgrep` shows no local spawner or modal client process while TWIN-K2 runs, so its whole remaining run is clientless.
    - Its DONE is the long-duration proof of the route; test 2's 138 s margin alone is thin.
  - RULE 2: at each seed launch (free), report "launched" only after all three hold:
    - the cap line within 2 min;
    - the local spawner process has exited;
    - the container crosses its first leg boundary (1e7) on its own.
    Same retries (1) and ledger as the twin (`modal_seeds.py`'s run_seed: Retries(max_retries=1), ledger /seeds/s<S>/ledger.json).
  - Unchanged: stop the twin's deployed app once its life file exists; spawn seeds 11 / 12 ($6 each); seed 10 vs TWIN-K2 as information; branches, the v3 reading and the predictions as registered.
  - TWIN-K2 progress: leg 1 (1e7) done, frontier 23.0. That is about 900 iterations in about 1,040 s since the resume. Projection: about 4,100 s of 5,128 s on the ledger at DONE.
- **RESULT (entry stamped Dec 11 04:03:09 EST): F3-K2 chain step c: TWIN-K2 life 1837; seed 11 PASS, seed 12 FAIL (reach only) -> SPLIT -> seed 13 decides, as registered.** Files `docs/data/modal_b1/twk2/`, `docs/data/modal_b1/f3k2/` (+ full copies `~/throng-backup/modal_b1/{twk2,f3k2}/`).
  - TWIN-K2 (resumed on deploy + spawn, no client attached for its whole last hour): 3 legs done, life eval, exit 0.
    - Life 1837.3 (3000-step eval, K = 2 world). Its hungry 2nd-half reach (all bouts) .404, of which the non-demonstrated reach is .000: the deaf twin reaches only through the parent's led meals.
    - Ledger about 4,100 s of 5,128. The route's long-duration proof (Cam's rule 1): PASS.
  - Seeds 11 / 12 (deploy + spawn; spawners exited; cap lines $6.0 = 20512 s; both crossed 1e7 on their own; chain driver log `chain_driver.out`). Ledgers 17,435 s / 18,651 s of 20,512.
  - SEED 11: PASS.
    - Non-demonstrated d12 reach at 8e7 / 9e7 / 1e8: .905 / .966 / .924, mean .932 vs need .894.
    - Shuffled mean .125, wiped .073. Life ratio vs TWIN-K2 1.63 (LBs 1.52 / 1.52 / 1.52).
    - 1e8 sectors (d12, non-demonstrated) .874-.962, none < .30. Head later .969 / .963 / .985.
  - SEED 12: FAIL on reach only.
    - Reach .971 / .839 / .761, mean .857 < .894. Shuffled .094, wiped .042; 2x and +.30 pass. Life ratio 1.59 (LBs 1.52 / 1.44 / 1.46), pass.
    - 1e8 sectors .532-.931 (diagonal sectors 1 / 3 / 5 / 7 lowest: .708 / .711 / .626 / .532), none < .30.
    - Head later .981 / .985 / .973: it still HEARS the word. The loss is motor, late in training. At 1e8 the d3 right-head reach is .57-.71 in every sector (at 8e7 it was .89-.98), and the demonstrated d3 reach stays .88-.96.
  - d3 per-sector right-head table (information, Cam): S11 8e7 .54-.90, 9e7 .84-.94, 1e8 .70-.87 (odd = diagonal sectors lower); S12 8e7 .89-.98, 9e7 .71-.97, 1e8 .57-.71.
  - Seed 10 (1e8, K = 2 world) vs TWIN-K2, information only: life 3000 vs 1837.3, ratio 1.633, bootstrap LB 1.523. Prediction ratio >= 1.3 with LB > 1 (p .85): HIT; ratio >= 3 (p .55): MISS.
  - SCORES (mine / Cam):
    - TWIN-K2 life > 493: HIT (.65 / .80).
    - Each seed PASS: 1 of 2 (.70 / .60).
    - CONFIRMED (both): MISS (.55 / .55).
    - Life PASS: HIT, both (.85 / .85).
    - Later P(right) >= .97 at 1e8: HIT, both (.985 / .973) (.75 / .70).
  - Past life premiums (5.89, 6.09) were measured against an undemonstrated twin. Against the K = 2 twin, the life premium is about 1.6.
  - BRANCH: split -> seed 13 decides (run ID F3K2-S13-C6, cap $6.0), launched on this entry by deploy + spawn with Cam's three checks.
    - My p seed 13 PASS, revised now before its data: .60 (was .70 per seed), because seed 12 shows a late motor decline the protocol does not guard against.
    - FREE diagnosis of seed 12's decline (laptop, eval only) in parallel; it does not change the branch.
  - Spend: b1 December metered $11.26 (+ November $13.93 = $25.19 of $41). Seed 13 brings it to at most about $31.2.
  - Guard note: the b1 / r3 guards were restarted many times by the supervisor (stale heartbeats of 120-600 s while both seeds ran; the laptop probably slept). The guards themselves never failed to start, and no stop was due.
- **REGISTERED BEFORE DATA (entry stamped Dec 11 04:04:00 EST): free diagnosis of seed 12's late reach decline (laptop, eval only; it does not change the branch).**
  - Population (Cam's standing rule): the verdict's own population, i.e. hungry bouts closing in the 2nd half of life, d12, a 24k-step mode-0 eval, K = 2 world (`--demo-hearings 2`), non-demonstrated later hearings.
  - Tool: `bar_pop.py` (D1/D2's bar-population split). Later hearings are split by memory state (a solved record for the word / failed records only) x head right / wrong x orbit (cardinal / diagonal).
  - Code: the diag worktree (diag-d1 76c11ca: `--mem-audit`), as for D1 / D4.
  - Runs: S12 at 8e7 (good: .971) and at 1e8 (bad: .761), and S11 at 1e8 (passing control).
  - Prediction: the lost reach from S12 8e7 to 1e8 sits mainly (>= 60% of the loss) in later_solved_right bouts (a solved record is present and the head is right, but the young fails to reach): p .70. The failed-only share rising instead: p .25.
  - Also predicted: at S12 1e8 the diagonal reach in later_solved_right is lower than the cardinal reach (p .70).
- **RESULT (entry stamped Dec 11 08:51:50 EST): seed 12's late reach decline is MOTOR, mostly diagonal. Both registered predictions HIT.** Files `docs/data/port_w2/v3/dx12/` (`bar_pop.py` on mem-audit trajs; K = 2 world, d12, 24k, mode 0; diag worktree 76c11ca).
  - CONTROLS:
    - The traj rebuild equals the eval JSON's hungry 2nd-half reach and bout count exactly on all three runs (.9803 / .8745 / .9590).
    - The laptop's non-demonstrated reach tracks Modal's bar: S12 8e7 .9711 vs .9707; S12 1e8 .7775 vs .7607; S11 1e8 .9261 vs .9235. The gap is CPU vs GPU numerics on a different number of bouts; the picture is the same.
  - On the verdict's population (hungry, 2nd half, d12, 24k, non-demonstrated later hearings), S12's reach drops .9711 -> .7775 (.1935). The lost reach by class (share of the drop):
    - solved record + right head, DIAGONAL: lost .0199 -> .1561 (70%); reach .959 -> .678;
    - solved record + right head, CARDINAL: lost .0051 -> .0536 (25%); reach .990 -> .893;
    - failed-only records: lost .0034 -> .0083 (3%; share of bouts .4% -> .9%: K = 2 keeps the D1 state small);
    - solved record + wrong head: 2%.
  - The passing control S11 at 1e8 has the same shape, much milder: solved-right diagonal .910, cardinal .956.
  - SCORES: the loss sits in solved-record + right-head bouts (>= 60%): 95%, HIT (p .70). At S12 1e8 the diagonal reach is lower than the cardinal reach: .678 vs .893, HIT (p .70).
  - READING: S12 at 1e8 hears the word and holds the solved record, but its 4-way motor policy loses diagonal (and partly cardinal) approaches late in training. This is not a listening failure.
  - LINK (no action): the parked 8-way gate (Nov 23) found that diagonals gain +.01 to +.03 with 8-way moves while cardinals lose .07 to .10. It stays parked; Cam's call.
  - Nothing bought; the branch is unchanged (seed 13 decides).
- **RULING + REGISTERED BEFORE DATA (entry stamped Dec 11 08:59:31 EST): Cam ~14:05Z Dec 11, free checks a-d, housekeeping.**
  - Cam ACCEPTED the S12 anatomy (motor, ~70% diagonal, read intact; K = 2 keeps failed-only records at .4-.9%) and the S13 spawn checks.
  - 8-WAY STAYS PARKED: the decline hits both orbits (cardinal 25%), and 8-way costs cardinals.
  - SEED 13: branches as registered, unchanged. Cam's p .60 per seed stands. Whatever the verdict, CONFIRMED is not revisited for drift. Late stability becomes a stage-2 prerequisite.
  - FREE CHECKS (eval or logs only, laptop; reported with S13's verdict; nothing blocks on them). My p, before the data:
    - a. Trend of nd reach on the bar population at 8e7 / 9e7 / 1e8 for S11 / S12 / S13, with solved-right diagonal and cardinal at each.
      - Seeds that end at 1e8 below their own 8e7-9e7 peak by >= .03: at least 2 of 3, p .55 (S11 already shows .966 -> .924; S13 is not yet seen).
    - b. S12 vs S11 PPO log, 6e7 -> 1e8: in-bout entropy, median KL, target-KL cut fraction, clipfrac.
      - Cam p .55: a late hardening (entropy down or cut fraction up) precedes S12's decline. Mine: .45.
    - c. S12 1e8 failed solved-right diagonal bouts, bar population (hungry at close, age >= 1500, sated excluded), via diag_motor.py's measures (a wrapper restricted to that population; the npz has no head-prob field, so p-saturation is skipped).
      - Stall (seed-10 type: high stay / away share, ends far along-track) vs drift / overshoot (seed-9 type: cross-track error, axis imbalance). My p stall .55.
    - d. Status: `--lr-anneal` EXISTS in v3-k2 52d53b6 (rl2 and port_w2, w2/lr_anneal.py; commit 78e50bf: lr -> 3e-5 linear over 5e7 from max(5e7, t24 at frontier 24), applied through the target-KL update). The Nov 17 checks found that the x1.0 scale broke bitwise identity; it was fixed by keeping the original update for the flag-off path. I re-run the flag-off identity check on 52d53b6 now (no runs on Modal).
  - HOUSEKEEPING:
    - The local S13 driver died at the Claude desktop app's update relaunch (main.log: quit cleanup at 06:34:49 EST, "stealth-relaunch"). The quit kills processes started from the app's shells, as on Nov 21; the driver's last log was 06:25.
      - The guard supervisor (started by cron) survived.
      - The S13 finish-watch is now in the cron keep-alive's active_run slot, so a quit cannot strand it.
    - Load: the laptop's load average is about 48 from processes outside THRONG: three Autodesk / FlexNet licensing services under Wine (about 325% CPU for 28-31 h), another project's evals, Roblox.
      - Under that load one guard tick took more than 120 s, so the supervisor killed every guard mid-tick (dozens of stale-heartbeat restarts; the b1 guard logged no heartbeat after 08:51).
      - Fix: the supervisor's stale limit is 120 -> 420 s (`~/throng-smoke/guard_supervise.sh`, backup .bak_dec11). This makes the guard able to finish ticks; a hung guard is now caught within 7 min instead of 2.
      - S13's own spend stays bounded by its server-side timeout and ledger ($6.0).
- **RESULT (entry stamped Dec 11 09:17:58 EST): SEED 13 PASS -> 2 of 3 -> F3-K2 CONFIRMED = STAGE 1 DONE (as registered; not revisited for drift, Cam). Free checks a-d.** Files `docs/data/modal_b1/f3k2/s13_*`, `v3_s13_*`; `docs/data/port_w2/v3/dx12/`.
  - SEED 13 (F3K2-S13-C6; deploy + spawn; Cam's 3 launch checks passed; ledger 18,795 s of 20,512):
    - nd d12 24k reach .981 / .984 / .985, mean .984 vs need .894. Shuffled .122, wiped .044.
    - Life 1.63 vs TWIN-K2 (LBs 1.52 / 1.52 / 1.51). 1e8 sectors .979-.993. Head later .979 / .984 / .976.
    - PASS. Prediction PASS .60 (mine, revised) / .60 (Cam): HIT.
  - CHAIN: seeds 11 PASS, 12 FAIL (reach only), 13 PASS -> CONFIRMED. CONFIRMED predictions (.55 / .55) were for "both 11 and 12 pass": MISS. The registered branch (split -> seed 13 decides) gives CONFIRMED.
  - a. TREND (Modal's own 24k evals, nd by orbit, bout-weighted; `trend_orbit.json`). nd at 8e7 / 9e7 / 1e8 (cardinal | diagonal):
    - S11 .905 / .966 / .924 (card .987 / .987 / .950 | diag .822 / .946 / .896);
    - S12 .971 / .839 / .761 (card .990 / .986 / .872 | diag .951 / .682 / .644);
    - S13 .981 / .984 / .985 (card .985 / .992 / .990 | diag .978 / .976 / .981).
    - Answer: NOT all three drift. S12 is a strong late collapse (diagonal first at 9e7, cardinal at 1e8). S11 shows a smaller diagonal swing (up then down). S13 is flat and stable.
    - Prediction ">= 2 of 3 end >= .03 below their own 8e7-9e7 peak" (S11 -.043, S12 -.21, S13 none): HIT (p .55).
  - b. PPO LOGS (`ppo_legs.txt`; rl2 logs record the target-KL cut, KL at the cut and dparam ONLY; entropy, median KL over minibatches and clipfrac are not logged).
    - The cut fraction FALLS late in all three seeds (6e7 -> 1e8: S11 .389 -> .263; S12 .322 -> .245; S13 .320 -> .292). KL at the cut is flat at .0167-.0171; dparam rises similarly in all three.
    - Nothing in the logged statistics separates S12 (collapsed) from S13 (stable).
    - Cam's p .55 "a late hardening (entropy down or cut fraction up) precedes S12's decline": the cut-fraction arm is a MISS; the entropy arm is UNTESTED (not logged). Mine .45: same.
  - c. MOTOR (S12 1e8, bar population, solved-right; `dx_motor.py`, `*_motor.json`):
    - All failed diagonal bouts are timeouts (n 564). They are the seed-9 type, DRIFT / OVERSHOOT, not stall:
      - 79% end PAST the item (along-track -13.1); they end 17.4 cells away;
      - cross-track error 7.4 (3.4 at 8e7); axis imbalance .30 (toward-y .456 vs toward-x .327);
      - stay .069, away .049.
    - Cardinal failures also overshoot (58% past). The young walks past without coming within sight (Chebyshev 1).
    - My p stall .55: MISS.
  - d. `--lr-anneal`: EXISTS in v3-k2 52d53b6 (78e50bf + the flag-off fix 393558d, both ancestors).
    - The G2 run checks passed 14/14 on Nov 17 (`e1/g2_checks/RESULT_run2.txt`), incl. "rl2 flag-off == pre-merge". At 52d53b6 the flag-off path calls the original `upd_kl`; `upd_kl_sc` is used only with --lr-anneal (rl2 line 434).
    - CORRECTION to my registration above: I did NOT re-run a flag-off identity run on 52d53b6. A meaningful rerun has no pre-anneal baseline for the D4 ep learner; the Nov 17 checks + the code read are the evidence. No code was built (none needed).
  - Spend: b1 Dec about $17.2 + Nov $13.93, about $31 of $41. Guard CAP 27 (re-base Jan 1). Nothing else is running after S13's app stop.
- **RESULT (Nov 16 ~01:40): THE LABEL COUNT** (`docs/data/learner_w2/label_count/`; each row is 100 rollout
  iterations, 819k steps, with that checkpoint's weights, world state and frontier, no updates).
  - Definitions: MEMORY-ONLY bout = a later hearing (not the token's first in this life) at d >= 3. By construction
    the item is never in view at such a hearing (checked: 0 in view). Own-meal label = the exact training mask (the
    bout ends with the agent eating the item within the 64-step sequence). Privileged = every hearing (the pilot's
    recipe). All counts are per 100k hearings.

    | run | steps | frontier | share of hearings at d >= 3 | memory-only OWN-MEAL | memory-only PRIVILEGED | own-meal share of memory-only bouts |
    |---|---|---|---|---|---|---|
    | seed 1 | 24.4M | 2 | 0 | 0 | 0 | - |
    | seed 1 | 30.8M | 2 | 0 | 0 | 0 | - |
    | seed 1 | 40.3M | 3 | 0.34 | 1,667 | 27,972 | 0.06 |
    | seed 1 | 50.0M | 3 | 0.33 | 2,705 | 26,158 | 0.10 |
    | pilot | 12.6M | 3 | 0.34 | 1,689 | 30,387 | 0.06 |
    | pilot | 16.4M | 5 | 0.60 | 18,406 | 50,860 | 0.36 |
    | pilot | 19.7M | 6 | 0.66 | 20,475 | 54,318 | 0.38 |
    | pilot | 24.9M | 6 | 0.68 | 25,318 | 52,926 | 0.48 |
    | pilot | 30.3M | 7 | 0.72 | 27,691 | 54,619 | 0.51 |
    | pilot | 43.3M | 8 | 0.75 | 31,642 | 59,910 | 0.53 |
    | pilot | 50.0M | 8 | 0.75 | 29,822 | 56,980 | 0.52 |

  - **Two causes, both MEASURED:**
    1. FRONTIER. For its first 31.6M steps seed 1 was at frontier <= 2, where memory-only bouts do not exist: 0 of
       them. The pilot had reached frontier 3 by 12.6M and 5 by 16.4M.
    2. MASKING. At the same frontier 3 the two runs have the same privileged supply (~28k vs ~30k per 100k
       hearings). The own-meal mask keeps only the bouts the young solved, 6-10% of them, so 1.7-2.7k remain. At
       frontier 3, before its read formed, the pilot's own-meal share was the same 0.06. It rose to 0.53 only
       after the read formed, and that was trained by privileged labels.
  - What the head actually trained on: seed 1 got <= 2.7k memory-only labels per 100k hearings, and only after
    31.6M steps. The pilot got 51-60k from 16M on (its privileged labels). The rate ratio is ~20x; the cumulative
    ratio is larger still (an ESTIMATE from the rates x hearings: seed 1 ~6k (18.4M steps x ~14k hearings per 1e6 x
    ~2.2%); pilot ~200k (34M x ~11k per 1e6 x ~55%), so ~35x by 5e7).
  - Predictions: seed 1 own-meal < 2,000 per 100k: HIT at 3 of 4 checkpoints, MISS at 5e7 (2,705). Pilot
    privileged > 20,000: HIT (51-60k at frontier >= 5). Ratio >= 10x: HIT (~20x). **The hypothesis survives:** the
    head got almost no memory-only signal.
  - **Implication for the lookahead screen (CONJECTURED):** lookahead adds memory-only bouts (25% of draws at
    d >= frontier+1), but own-meal labels come only from bouts the young solves. Without a read, that is 6-10% at
    d = 3 and probably less at d 4-12. The label count at the 3e7 pause (in `run_la.sh`) measures it directly.
    This is Cam's item-5 scenario (label sparsity), and the predictions above already price it in.
  - Method caveats: these are counts with a fixed policy at each checkpoint, not training-time logs. The pilot's
    checkpoints lack the later `sat` / `gu` fields; they were filled with False, which the counts do not use.

## Part 3 — Fossils

**A fossil is state carried forward through grafts and resumes that was trained under
conditions that no longer exist.** It is not random, not obviously broken, and it is
consulted every step as though it were current. Three confirmed instances:

- `head_confidence_1/2` — trained once in the Phase 9.1 era, frozen through every resume, and
  read by the epistemic gate to make real behavioural choices against an architecture that had
  since changed underneath it.
- **Blue's crafting-avoidance policy** — ~1.4M steps spent in a world where 3 of 5 crafting
  materials never spawned (flint/clay/vine grids declared but never written), so ~95.5% of
  recipes were unsatisfiable from the instant they were drawn. Blue correctly learned crafting
  was futile, because under those conditions it was. Confirmed as a fossil, not a ceiling, by
  the small-scale verification of the spawn fix (2026-09-13): the very first post-resume
  update — before dispersal, while the population was still randomly scattered rather than
  arranged by the trained policy — produced 27 real craft successes. Every update after, as
  agents re-converged on trained (avoidant) behavior, produced zero.
- **Red's hunting-avoidance policy** — trained under a reward signal where `reward_red_catch`
  was read from config and never wired into the advantage computation (Rule 13 #11); the only
  live reward was two dense, blue-position-independent per-step terms. Red correctly learned
  hunting was pointless, because it was never rewarded for it. The same first post-resume
  update produced 308 catches from the scattered starting population; every update since,
  under the (now-connected but not-yet-effective) reward, produced 0-6.

When an ecological defect is repaired, **the policy trained under the defect is a fossil of
it.** Expect it to behave as though the old world still holds, and expect no gradient to
correct it if the new opportunity is too rare to be discovered by exploration. This is the
sparse-reward coordination trap, and the project has already solved it once: the Phase 16 CtD
gate made Big Green solo-catchable so agents learned the value of the noun before facing the
cooperative friction that required the verb.

**Overwritten versus bypassed.** A competence ramp that temporarily eases a mechanism will
produce successes during the easy period — that is expected and is not evidence the fossil is
fixed, since it was engineered to be possible. The test is what happens *after* the ratchet
back to full difficulty: track **attempt rate**, not just success rate, in the window right
after. A genuinely repaired policy keeps attempting the mechanism at roughly the same rate it
did during the ramp, because it has learned the mechanism has positive expected value, even
though success gets harder again. A policy that only exploited the temporary window —
bypassed, not overwritten — shows attempt rate collapse back toward the pre-ramp fossil
baseline within a few updates of the ratchet, with nothing else in the environment having
changed. That collapse, or its absence, is the tell.

## Part 4 — Change discipline

- **One experimental variable at a time.** Corrections to confirmed defects may be bundled;
  treatments may not. State which is which in the log before the run.
- **Rule 12 stands:** ecological parameters need Cam's sign-off. Restoring a mechanism the
  design already specifies is implementation, not tuning — but say so explicitly when you do
  it.
- **Never adjust an ecological parameter to make a gate open.** That destroys the only clean
  test available.
- **No threshold is ever registered against a single-update baseline.** First-5 mean, minimum,
  and the SE of the difference between two 5-update means (or better) sets the noise bar. A high
  first draw followed by an ordinary mean is regression to the mean and reproduces a "decline"
  with nothing learned. Confirmed instance (2026-09-29): the shaping-run check was registered
  against ppo 2671's 21.600, the highest value in the whole record (third time this session:
  twice with C0, once here).
- **Kill the class, not the instance.** Four hand-written mask sites produced two bugs; one
  shared constant and one shared function produced none.

## Part 5 — Reporting

Lead with what changes the reader's mind, then the supporting detail. The most consequential
finding of the audit arrived as an aside in the middle of a task narration.

Separate **confirmed defects** from **suspicions** and label which is which. Report what you
checked and found clean, so coverage is visible rather than assumed. When you find one
instance of a defect class, ask how many siblings it has — they cluster, because they come
from the same habits.

**Confirmed instance (2026-09-14, Cam's correction):** the dead-code-reset suppression fix was
reported as having resolved the *original* codebook collapse. What was actually measured: 42
of 64 codes in one slot sat past the dead-streak threshold during this resume's pre-stability
window, fired in one shot at arming, and `codes_active` recovered immediately and held. That is
real, and it's MEASURED. What was reported alongside it — that this same mechanism *caused* the
original collapse — is CONJECTURED: the natural comparison is the previous (uncontrolled,
collapsed) run, but that run resumed from a different checkpoint (2763, not 2541) with a
materially different starting vocabulary. A suggestive pair, not a controlled one, and it was
written up without that confound named. Compounding it: the calibration ladder itself (logged
earlier the same day) shows `codes_active` declining gradually across ~220 ordinary training
updates between those two checkpoints — far too slow to be the resume-cascade mechanism — which
the causal claim, if accepted uncritically, would have implied was somehow explained by a
fast-onset resume artifact. Two distinct mechanisms are more likely than one: a fast resume
cascade (now defused) and a slow decay under absent communication pressure (still unaddressed,
the actual subject of the receiver-necessity thesis this whole audit sits inside). **Tag every
causal claim MEASURED or CONJECTURED explicitly, in the same sentence that makes it** — a strong
result on one question is not evidence on an adjacent one just because it arrived in the same
report.
