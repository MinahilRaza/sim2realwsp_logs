HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper, so at the arm reversal the fingers are still well above carton width and the lifting hand tips the carton, and the release takes about 20 steps instead of 7, so the hand carries the carton 3-7 cm further toward the far edge of the compartment before it drops.

Lowering a7 by a constant during the carry advances the open command consistently: by 2.5 the advance is a median 12.5 steps (10th-90th percentile 7-16), by 3.0 it is 14 steps (9-18), close to the 13 steps needed; in the two late-command target episodes (seeds 4, 17) the advance is larger (24-25 steps), which is what those need. So both halves of the fix are offsets of the gripper output that depend on the task phase: about +0.6 to +0.8 during the approach and about -2.5 to -3 during the carry. To deliver them with the network's own signals I need h1 units that tell approach from carry reliably. I will tabulate, for every h1 unit, its mean activation and sign consistency in five state sets (start of episode, approach, hold/lift, late carry, after release) and list the cleanest phase indicators, also checking them on the target rollouts. If a handful of units are saturated with opposite signs in approach and late carry, the edit can be a small, transparent change of their gripper weights plus a bias.

```python
def state_sets(dd, ls, Rsub):
    sets = {k: [] for k in ['init', 'app', 'hold', 'carry', 'post']}
    ropen = {int(r.seed): int(r.t_open) for _, r in Rsub.iterrows()}
    for _, r in ls.iterrows():
        e = int(r.ep); trv = int(r.t_rev)
        if trv < 50: continue
        H = dd['H1'][e]
        sets['init'].append(H[5:max(trv-40, 6)]); sets['app'].append(H[trv-40:trv-2])
        if int(r.seed) in ropen:
            to = ropen[int(r.seed)]
            if to - 30 > trv + 3: sets['hold'].append(H[trv+3:to-30])
            sets['carry'].append(H[max(to-30, trv+3):to+1]); sets['post'].append(H[to+15:])
    return {k: np.concatenate(v) for k, v in sets.items()}
S_tr = state_sets(D['tr'], ls_tr, Rt); S_tg = state_sets(D['tg'], ls_tg, Rg)
print({k: v.shape[0] for k, v in S_tr.items()}, {k: v.shape[0] for k, v in S_tg.items()})
M = pd.DataFrame({k: v.mean(0) for k, v in S_tr.items()})
SD = pd.DataFrame({k + '_sd': v.std(0) for k, v in S_tr.items()})
Mt = pd.DataFrame({k + '_tg': v.mean(0) for k, v in S_tg.items()})
U = pd.concat([M, SD[['app_sd', 'carry_sd']], Mt[['app_tg', 'carry_tg']]], axis=1)
U['w7'] = w7; U['sep'] = (U.carry - U.app)
U['clean'] = (U.app.abs() > 0.85) & (U.carry.abs() > 0.85) & (np.sign(U.app) != np.sign(U.carry)) & (U.app_sd < 0.3) & (U.carry_sd < 0.3)
cand = U[U.clean].sort_values('sep')
print('clean approach-vs-late-carry phase units: %d' % len(cand)); print(cand.round(2).to_string())
# how are a7 contributions of these units already arranged?
print('\ncurrent gripper-weight contribution of these units: approach %.2f, late carry %.2f' % ((cand.app*cand.w7).sum(), (cand.carry*cand.w7).sum()))
```