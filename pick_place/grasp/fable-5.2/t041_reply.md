HYPOTHESIS: The target gripper actuates ~3.3x slower (finger command integrator step 0.06 instead of 0.2), so the arm lifts before the fingers have closed on the carton (8 of 10 failures) and the late release carries the carton past its compartment (2 of 10); the gripper command must anticipate by roughly 8-12 steps.

The last run showed that most h1 units with a large approach-to-grasp swing switch only 0-5 steps before the training grip step, and those that switch earlier have near-zero gripper readout weights. So there is no ready-made "early close" signal already wired into the gripper row, and I need to quantify the width regulator and the a7 margin directly. I will rebuild my working state (events per episode: firm close, lift onset, open command, finger opening at each) for both datasets. This gives the numbers needed to design the readout edit: how many steps earlier the close and open commands must come, and how large the a7 pre-activation margin is at those lead times. If the hypothesis is right, target failures should show a finger opening well above the carton width at lift onset, while target successes and training episodes should show it near the carton width.

```python
import numpy as np, pandas as pd
np.set_printoptions(precision=3, suppress=True, linewidth=200)
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
W = {n: load_original(n) for n in NAMES}
def fwd(Wd, obs):
    x, pre0, h0, pre1, h1, out = policy_forward(Wd, obs)
    return x, pre0, h0, pre1, h1, out
def events(d):
    obs = d['obs']; act = d['actions']; E = obs.shape[0]
    rows = []
    for e in range(E):
        o = obs[e]
        _, _, _, _, h1, out = fwd(W, o)
        a7 = out[:, 7]
        width = o[:, 60] - o[:, 61]          # finger opening (m)
        eefz = o[:, 51]; milkz = o[:, 9]
        pos = a7 > 0
        # firm close = first step of first run of >=6 consecutive close commands
        tc = -1
        for t in range(0, 494):
            if pos[t:t+6].all():
                tc = t; break
        # lift onset = first step after tc at which the hand z rises by 1 cm above its minimum so far
        tl = -1
        if tc >= 0:
            zmin = eefz[:tc+1].min()
            for t in range(tc, 499):
                zmin = min(zmin, eefz[t])
                if eefz[t] > zmin + 0.01:
                    tl = t; break
        # open command = first step after tc+3 of a run of >=4 open commands
        to = -1
        if tc >= 0:
            for t in range(tc + 3, 496):
                if (~pos[t:t+4]).all():
                    to = t; break
        rows.append(dict(ep=e, seed=int(d['seed'][e]), succ=bool(d['success'][e]), mx=o[0, 7], my=o[0, 8],
                         tc=tc, tl=tl, to=to,
                         w_tc=1000*width[tc] if tc >= 0 else np.nan,
                         w_tl=1000*width[tl] if tl >= 0 else np.nan,
                         wmin_after=1000*width[tc:tc+40].min() if tc >= 0 else np.nan,
                         grasp=int(d['phase_first_step'][e, 1]), lift=int(d['phase_first_step'][e, 2]),
                         carry=int(d['phase_first_step'][e, 3]), place=int(d['phase_first_step'][e, 4])))
    return pd.DataFrame(rows)
ev_tr = events(tr); ev_tg = events(tg)
print('TARGET episodes'); print(ev_tg.round(1).to_string())
print('\nTRAIN summary (all 100):'); print(ev_tr[['tc','tl','to','w_tc','w_tl','wmin_after']].describe().round(1).to_string())
m = ev_tr.merge(ev_tg, on='seed', suffixes=('_tr', '_tg'))
print('\nmatched seeds: train vs target'); print(m[['seed','succ_tr','succ_tg','mx_tr','tc_tr','tc_tg','tl_tr','tl_tg','w_tc_tr','w_tc_tg','w_tl_tr','w_tl_tg','to_tr','to_tg']].round(1).to_string())
```