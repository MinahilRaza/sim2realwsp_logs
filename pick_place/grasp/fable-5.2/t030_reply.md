HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); the gripper read-out must start closing about 16 steps before the grip and opening about 14 steps before its current open command, and a vote of the policy's own phase units added to the gripper read-out can supply both leads.

On the 20 real target approach trajectories the replay reproduces the recorded opening at lift onset (57.8 mm simulated versus 59.4 mm recorded) and shows 8 of 17 episodes with the fingers more than 13 mm wider than the carton at lift onset. A plain bias helps but is not well behaved: +0.8 leaves 2 of 17 above 13 mm while the opening falls to 47.6 mm when the hand is still above the carton top (zero margin to the carton width), and +1.2 closes the fingers almost completely too early. The close vote is better targeted: with α = 0.5 only 3 of 17 remain above 13 mm and the opening never drops below 58.4 mm while the hand is high (margin to carton at least 9.4 mm); with α = 1.0 the median deficit is already negative, meaning the fingers would reach the carton before the lift. The release vote alone has an unwanted approach side effect (early over-closing), so its offset must be zeroed in the approach. My reach-step metric wrongly counted the initial opening phase, so I will fix that, then look per episode at intermediate close-vote strengths combined with a release vote whose constant is set to be neutral in the approach, to choose a strength that puts the fingers on the carton at about lift onset without early contact.

```python
def target_grasp_eval(Wd):
    rows = []
    for j in range(20):
        i = idx_tr[j]
        if tl_tg[j] < 0: continue
        wg = REF[i]['wg'] if i in REF else np.nan
        T = min(tl_tg[j] + 14, 499)
        w, a7 = finger_replay(Wd, O_tg, j, T, GM_T)
        tl = tl_tg[j]
        relz = O_tg[j, :T + 1, 2]
        high = np.where(relz[20:tl] > 0.075)[0] + 20
        reach = (np.where(w[20:T + 1] <= wg + 0.001)[0] + 20) if not np.isnan(wg) else []
        rows.append(dict(seed=int(seeds_t[j]), x=O_tr[i, 0, 7], wg=wg * 1000, tl=tl, w_rec_lift=finger_width(O_tg[j, tl]) * 1000, w_sim_lift=w[tl] * 1000,
                         min_high=w[high].min() * 1000 if len(high) else np.nan,
                         reach_rel_lift=(reach[0] - tl) if len(reach) else 15.0,
                         relz_at_reach=relz[reach[0]] * 100 if len(reach) else np.nan))
    return pd.DataFrame(rows)

def summ_tg(d, name):
    dd = d.dropna(subset=['wg'])
    deficit = dd.w_sim_lift - dd.wg
    print(f'{name:34s}| deficit at lift onset: median {deficit.median():5.1f}, max {deficit.max():5.1f}, n>13mm {int((deficit > 13).sum())}/{len(dd)}'
          f' | fingers reach carton width at lift onset {dd.reach_rel_lift.median():+.0f} [min {dd.reach_rel_lift.min():+.0f}, max {dd.reach_rel_lift.max():+.0f}], n later than +5: {int((dd.reach_rel_lift > 5).sum())}, n earlier than -6: {int((dd.reach_rel_lift < -6).sum())}'
          f' | min margin to carton while hand high {(dd.min_high - dd.wg).min():5.1f} mm')

def vote_edit(alpha=0.0, cC=0.73, beta=0.0, cR=0.60, delta=0.0):
    Wd = {n: load_original(n).copy() for n in NAMES}
    Wd['W2'][7, U_C] += alpha * S_C / len(U_C)
    Wd['W2'][7, U_R] -= beta * S_R / len(U_R)
    Wd['b2'][7] += alpha * cC - beta * cR + delta
    return Wd
def win_offsets(Wd):
    return {k: round(float(MK[k] @ (Wd['W2'][7] - W['W2'][7]) + Wd['b2'][7] - W['b2'][7]), 2) for k in K}

# training reference for the same metric: at which step relative to lift onset do training fingers reach the carton width?
tr_reach = np.array([REF[e]['t_ct'] - tl_tr[e] for e in REF])
print('TRAINING reference: fingers reach carton width at lift onset %+.0f (median), 10-90 pct [%+.0f, %+.0f]' % (np.median(tr_reach), np.percentile(tr_reach, 10), np.percentile(tr_reach, 90)))
summ_tg(target_grasp_eval(W), 'orig')
TG = {}
for al in [0.5, 0.75, 1.0]:
    for be in [0.0, 2.8]:
        Wd = vote_edit(alpha=al, beta=be); TG[(al, be)] = target_grasp_eval(Wd)
        summ_tg(TG[(al, be)], f'close vote a={al}, release vote b={be}')
print('\nwindow offsets for a=0.75, b=2.8:', win_offsets(vote_edit(alpha=0.75, beta=2.8)))
print('\nper-episode, a=0.75 b=2.8 vs orig:')
o = target_grasp_eval(W); n = TG[(0.75, 2.8)]
print(pd.DataFrame({'seed': o.seed, 'x': o.x.round(3), 'wg': o.wg.round(1), 'lift': o.tl, 'orig_w_lift': o.w_sim_lift.round(1), 'new_w_lift': n.w_sim_lift.round(1),
                    'orig_reach': o.reach_rel_lift, 'new_reach': n.reach_rel_lift, 'new_relz_at_reach': n.relz_at_reach.round(1), 'new_min_high': n.min_high.round(1)}).to_string())
```