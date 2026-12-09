HYPOTHESIS: The policy outputs a fast dither on the distal joints (period 10 steps) that the training reference generator's acceleration limit absorbs, but the robot sends the reference predicted 0.2 s ahead at 10 Hz, which turns that dither into real arm motion at exactly half the send rate; the motion feeds back through the observation and locks into a limit cycle around the goal.

The step-by-step trace shows the mechanism. The wrist roll action swings about ±0.3 (±0.86 rad in joint target) with a 10-step period, yet the reference generator's own position (`ref_q`) moves only about ±0.02 rad because of its 8 rad/s^2 limit. The sent command, however, alternates between about 2.11 and 2.44 rad on successive sends: the 0.2 s look-ahead assumes the momentary goal stays fixed, so it passes most of the action swing through, and the 10 Hz sampling catches opposite phases on alternate sends. The arm follows with about ±0.07 rad and ±2 rad/s after a dead time of roughly two steps. This is one rollout and one joint, so I will test it more broadly. Next I will attribute the action oscillation to input groups with counterfactual forward passes: freeze one group at a time (joint positions, joint velocities, error, tip velocity, action history) at its tail mean and measure how much of the oscillation in each arm output remains, in target and in training. If freezing the measured-state groups removes most of the swing, the loop runs through the arm; if freezing the action history removes it, the dither is self-generated.

```python
W = {nm: load_original(nm) for nm in NAMES}
def act_of(Wd, obs):
    out = policy_act(Wd, obs)
    return np.asarray(out)

# sanity: reproduce recorded actions
o = T['obs'][1][:int(LT[1])]
a_rec = T['actions'][1][:int(LT[1])]
a_new = act_of(W, o)
print('max |recomputed - recorded| target r1:', np.abs(np.clip(a_new,-3,3) - a_rec).max())
o = R['obs'][1][:400]; print('train r1:', np.abs(np.clip(act_of(W, o),-3,3) - R['actions'][1][:400]).max())

def group_idx():
    g = {'q':[], 'qd':[], 'target':[], 'err5':[], 'tipv':[], 'acth':list(range(150,240)), 'base':list(range(0,12))}
    for h in range(6):
        b = 12 + 23*h
        g['q'] += list(range(b, b+7)); g['qd'] += list(range(b+7, b+14)); g['target'] += list(range(b+14, b+17))
        g['err5'] += list(range(b+17, b+20)); g['tipv'] += list(range(b+20, b+23))
    return {k: np.array(v) for k, v in g.items()}
G = group_idx()

def attribution(obs_seq):
    """std of each arm action over the window when one group is frozen at its mean (open-loop counterfactual)."""
    base = act_of(W, obs_seq)[:, :6]
    res = {'orig': base.std(0)}
    mu = obs_seq.mean(0)
    for g, idx in G.items():
        o2 = obs_seq.copy(); o2[:, idx] = mu[idx]
        res['freeze_'+g] = act_of(W, o2)[:, :6].std(0)
    # keep only one group varying
    for g, idx in G.items():
        o2 = np.tile(mu, (len(obs_seq), 1)); o2[:, idx] = obs_seq[:, idx]
        res['only_'+g] = act_of(W, o2)[:, :6].std(0)
    return pd.DataFrame(res, index=['a0','a1','a2','a3','a4','a5']).T

for name, D, L, ks in [('TARGET', T, LT, [1, 2, 5, 13, 18]), ('TRAIN', R, LR, [1, 2, 3, 6, 8])]:
    acc = None
    for k in ks:
        n = min(int(L[k]), 400)
        df = attribution(D['obs'][k][150:n])
        acc = df if acc is None else acc + df
    print(f'--- {name} rollouts {ks}: std of arm actions in steps 150+, mean over rollouts ---')
    print((acc/len(ks)).round(4).to_string())
```