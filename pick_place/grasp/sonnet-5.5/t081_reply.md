HYPOTHESIS: The target gripper opens and closes about 2.5x slower. The policy uses finger velocity (gripper_qvel) to time its arm motion. Two things follow: (1) during closing, the low finger speed releases the policy's "wait while closing" brake too early, so the arm starts carrying before the grasp is secure and tips the carton; (2) at release, the arm keeps sweeping during the longer opening, so the carton falls outside the compartment.

Run 80 showed that unit 215 switches on sharply around the close command in the target. It does not anticipate the release; it just stays near -1. So unit 215 is not a release-lead readout, and I drop it. I will now commit to the main cause-level candidate, E1. E1 multiplies the gripper_qvel input columns by about 2.5–3, the measured target/train speed ratio, and corrects the bias so the normalisation stays exact. This is an input-gain edit: the network then perceives finger speeds on the scale it was trained on.

Before saving E1, I need to know what it does in the release window, which my notes leave open. In the target, is the long release delay (median about 17 steps) caused by slow opening alone? Or does the policy also flip a7 back toward close and keep driving the arm? The check compares a7, gap and arm drive after the first open command for target successes and for seeds 4 and 17, original vs E1. If E1 makes a7 stay open and reduces the arm sweep, that supports E1 as a fix for both failures. If not, release needs a separate fix.

```python
import numpy as np, pandas as pd
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
W0o = {n: load_original(n) for n in NAMES}
def gap(o): return o[...,60]-o[...,61]
def make_E1(k):
    W = {n: W0o[n].copy() for n in NAMES}
    mu = NORM['obs_mean'][62:64]; sd = np.sqrt(NORM['obs_var'][62:64]+NORM['epsilon'])
    # x' = (k*v - mu)/sd = k*x + (k-1)*mu/sd  (exact, ignoring clip)
    W['b0'] = W0o['b0'] + (k-1)*W0o['W0'][:,62:64]@(mu/sd)
    W['W0'][:,62:64] = W0o['W0'][:,62:64]*k
    return W
WE = make_E1(2.5)
E = tg['obs'].shape[0]
def open_cmd(o,a,ph):
    c = np.where(ph[:,3])[0]
    if len(c)==0: return -1
    idx = np.where(a[c[0]:,7]<0)[0]
    return c[0]+idx[0] if len(idx) else -1
for e in range(E):
    o, a, ph = tg['obs'][e], tg['actions'][e], tg['phases'][e]
    t0 = open_cmd(o,a,ph)
    if t0<0: continue
    seg = slice(t0, min(t0+24,500))
    aE = policy_act(WE, o[seg]); aO = policy_act(W0o, o[seg])
    rel = np.where(~ph[t0:,1])[0]; rel = rel[0] if len(rel) else -1
    print(f"seed {tg['seed'][e]} succ {tg['success'][e]} open@{t0} release+{rel} milk_x {o[t0,7]:.3f}->{o[min(t0+rel,499),7]:.3f}")
    print('  gap  ', np.round(gap(o[seg])[::2],3))
    print('  a7 rec', np.round(a[seg,7][::2],2))
    print('  a7 E1 ', np.round(aE[::2,7],2))
    print('  |arm| rec %.2f E1 %.2f ; dx-drive(j0) rec %.2f E1 %.2f' % (np.abs(aO[:12,:7]).mean(), np.abs(aE[:12,:7]).mean(), aO[:12,0].mean(), aE[:12,0].mean()))
```