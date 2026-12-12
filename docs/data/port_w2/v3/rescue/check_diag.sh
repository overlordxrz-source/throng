#!/bin/zsh
# Cam Dec 12 item 1a check: rl2 --ppo-diag leaves the params BITWISE unchanged. f3k2 recipe (seed 12), 3 iterations.
#  A = v3-k2 52d53b6 (v3wt), B = v3-k2-diag without the flag, C = v3-k2-diag with --ppo-diag, D = C + --lr 3.1e-4 (negative control).
#  PASS: A == B == C bytewise (params files), D differs, C prints 3 finite PPODIAG lines.
PY=/Users/overlord/CascadeProjects/throng/.venv/bin/python; O=/Users/overlord/throng-backup/scratch/diagchk; mkdir -p $O
X=(--learner ep --slots 96 --shared-tok --hindsight 0.5 --head-own-meal --demonstrator --parent-waits --gate honest --hunger-gate --item-size 0.1 --W 32 --lookahead 0.25 --la-max 12 --head-relabel-token --d4-side --offset-proj --demo-hearings 2 --no-nav --target-kl 0.015)
TR=(--steps 24576 --early-stop-frontier 6 --seed 12)
echo "start $(date +%T)"
(cd /Users/overlord/throng-backup/scratch/v3wt && echo "A $(git rev-parse --short HEAD) dirty: $(git status --short | tr '\n' ' ')" && $PY w2/learner_w2_rl2.py $X $TR --out $O/A.json --save-params $O/A.params > $O/A.log 2>&1; echo "A exit $?")
cd /Users/overlord/throng-backup/scratch/diagwt; echo "B/C/D $(git rev-parse --short HEAD) dirty: $(git status --short | tr '\n' ' ')"
$PY w2/learner_w2_rl2.py $X $TR --out $O/B.json --save-params $O/B.params > $O/B.log 2>&1; echo "B exit $?"
$PY w2/learner_w2_rl2.py $X $TR --ppo-diag --out $O/C.json --save-params $O/C.params > $O/C.log 2>&1; echo "C exit $?"
$PY w2/learner_w2_rl2.py $X --lr 3.1e-4 $TR --ppo-diag --out $O/D.json --save-params $O/D.params > $O/D.log 2>&1; DX=$?; echo "D exit $DX"
cmp -s $O/A.params $O/B.params && echo "PASS A == B (flag-off unchanged)" || echo "FAIL A != B"
cmp -s $O/A.params $O/C.params && echo "PASS A == C (flag-on params unchanged)" || echo "FAIL A != C"
[ $DX = 0 ] && [ -f $O/D.params ] && ! cmp -s $O/A.params $O/D.params && echo "PASS D != A (negative control ran and differs)" || echo "FAIL negative control (exit $DX or equal)"
cmp -s <(grep '^TKL' $O/A.log) <(grep '^TKL' $O/C.log) && echo "PASS TKL lines A == C" || echo "FAIL TKL lines differ"
$PY -c "
import json,math;L=[json.loads(l[8:]) for l in open('$O/C.log') if l.startswith('PPODIAG ')]
ok=len(L)==3 and all(all(math.isfinite(v) for v in d.values()) for d in L) and all(0<d['ent_inbout']<math.log(6)+1e-6 and 0<=d['clipfrac']<=1 for d in L)
print(('PASS' if ok else 'FAIL'), 'PPODIAG lines', len(L), L[-1] if L else None)"
echo "errors: $(grep -ci 'traceback\|error' $O/*.log | tr '\n' ' ')"
echo "CHK DONE $(date +%T)"
