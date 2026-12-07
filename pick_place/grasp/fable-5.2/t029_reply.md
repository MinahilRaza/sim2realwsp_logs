HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); the gripper read-out must close about 16 steps before the grip instead of about 5, and must open about 14 steps before its current open command, and the policy's hidden phase units can provide both leads.

The gripper model gives the required leads directly: closing from fully open onto the carton needs a median of 16 steps, and unwinding a saturated close command needs a median of 19 steps, so the desired open-start is a median of 14 steps before the original open command. The equal-weight votes over rule-selected phase units separate the windows well per step: the 57-unit close vote separates the pre-close window from the earlier approach with AUC 0.965 (the old three-unit feature 0.886, the original gripper output 0.752), and the 23-unit release vote separates the pre-release window from the hold with AUC 0.951. Interestingly the policy's own gripper output separates pre-release from hold just as well (0.966), confirming that its own ramp is a release-anticipation signal that only needs context to be usable. The release vote also sits lower in the approach than in the hold, so subtracting it adds a small closing drive in the approach for free. Now I need the faithful grasp-side test: replaying the fingers on the 20 real target approach trajectories under candidate read-outs. I will build that evaluation and compare the original weights, a plain bias, the close vote and the release vote on predicted opening at lift onset and on the margin to the carton width before the hand is down.

```python
def target_grasp_eval(Wd, verbose=False):
    rows = []
    for j in range(20):
        i = idx_tr[j]
        if tl_tg[j] < 0: continue
        wg = REF[i]['wg'] if i in REF else np.nan
        T = min(tl_tg[j] + 12, 499)
        # free-finger replay on the real target arm trajectory (no blocking; we only read openings up to shortly after lift onset)
        w, a7 = finger_replay(Wd, O_tg, j, T, GM_T)
        tl = tl_tg[j]
        relz = O_tg[j, :T + 1, 2]
        high = np.where(relz[20:tl] > 0.075)[0] + 20          # steps where the grip site is still above/at the carton top region
        reach = np.where(w[:T + 1] <= wg + 0.001)[0] if not np.isnan(wg) else []
        rows.append(dict(seed=int(seeds_t[j]), x=O_tr[i, 0, 7], wg=wg * 1000, tl=tl, w_rec_lift=finger_width(O_tg[j, tl]) * 1000, w_sim_lift=w[tl] * 1000,
                         w_sim_m6=w[tl - 6] * 1000, min_high=w[high].min() * 1000 if len(high) else np.nan,
                         reach_rel_lift=(reach[0] - tl) if len(reach) else np.nan, tg_grasp=tg['phase_first_step'][j, 1] > 0, tg_succ=bool(tg['success'][j])))
    return pd.DataFrame(rows)

def summ_tg(d, name):
    dd = d.dropna(subset=['wg'])
    deficit = dd.w_sim_lift - dd.wg
    print(f'{name:28s}| opening at lift onset: mean {d.w_sim_lift.mean():5.1f} (recorded {d.w_rec_lift.mean():5.1f}) | deficit vs carton width: median {deficit.median():5.1f}, max {deficit.max():5.1f}, n>13mm: {int((deficit > 13).sum())}/{len(dd)}'
          f' | fingers reach carton width at lift{dd.reach_rel_lift.median():+.0f} (max {dd.reach_rel_lift.max():+.0f}) | min opening while hand high (relz>7.5cm): {d.min_high.min():5.1f}, margin to carton min {(dd.min_high - dd.wg).min():5.1f}')

base_tg = target_grasp_eval(W); summ_tg(base_tg, 'orig')
print(base_tg.round(1).to_string())
print()
def bias_edit(delta):
    Wd = {n: load_original(n).copy() for n in NAMES}; Wd['b2'][7] += delta; return Wd
def vote_edit(alpha=0.0, cC=0.73, beta=0.0, cR=0.45, delta=0.0):
    Wd = {n: load_original(n).copy() for n in NAMES}
    Wd['W2'][7, U_C] += alpha * S_C / len(U_C)
    Wd['W2'][7, U_R] -= beta * S_R / len(U_R)
    Wd['b2'][7] += alpha * cC - beta * cR + delta
    return Wd
for dl in [0.4, 0.8, 1.2]:
    summ_tg(target_grasp_eval(bias_edit(dl)), f'bias +{dl}')
for al in [0.5, 1.0, 1.5]:
    summ_tg(target_grasp_eval(vote_edit(alpha=al)), f'close vote alpha={al}')
for be in [2.0, 3.0]:
    summ_tg(target_grasp_eval(vote_edit(beta=be)), f'release vote beta={be}')
```