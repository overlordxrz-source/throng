"""SPK-1b trainer = the frozen SPK-1 trainer plus ONE switch, --permute-adv 1 (default 0): the training null. Within each direction, the
credit (advantage) is dealt at random over that direction's non-led bouts, so it no longer says which word earned it. World, listener,
credit sizes, optimiser, entropy and keys stay the same. The deal is keyed by (speaker seed, update), so a resume repeats it."""
import hashlib, os
H = os.path.dirname(os.path.abspath(__file__)); src = open(f"{H}/../spk1.py").read(); assert hashlib.sha256(src.encode()).hexdigest().startswith("088ecb9ef5666ac8")
def sub(a, b):
    global src; assert src.count(a) == 1, (src.count(a), a[:80]); src = src.replace(a, b)
sub('ap.add_argument("--train-mode", type=int, default=0);', 'ap.add_argument("--train-mode", type=int, default=0); ap.add_argument("--permute-adv", type=int, default=0);')
sub("adv, sd = advantage(b, q, a.k_kin)\n", """adv, sd = advantage(b, q, a.k_kin)
        if a.permute_adv:
            gp = np.random.default_rng([77, a.spk_seed, u]); adv = adv.copy()
            for s_ in range(8):
                i_ = np.flatnonzero(sec == s_); adv[i_] = adv[gp.permutation(i_)]
""")
open(f"{H}/spk1b.py", "w").write(src); compile(src, "spk1b.py", "exec"); print("built", hashlib.sha256(src.encode()).hexdigest())
