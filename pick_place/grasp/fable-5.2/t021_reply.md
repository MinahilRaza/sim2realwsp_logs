HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); to compensate, the gripper read-out has to bring the fingers to roughly the training opening at lift onset (about 50 mm) and has to issue the open command about 12 steps earlier in the carry.

Aligned on lift onset, training shows an average opening of about 50 mm at the lift for near, middle and far cartons alike (51, 51, 49 mm), reached from 60 mm four steps earlier; in target the original policy arrives with about 60 mm on average. The unit profiles give a usable "hand is arriving at the carton" signal: units 20, 179 and 51 ramp from −0.9 in the far approach to positive values in the last 12–16 steps before the lift, earlier and stronger for far cartons (where pre-closing is missing) and weaker for near ones (which already pre-close), and they switch off again late in the carry; unit 51 also responds to finger opening. Before trying gains I need an honest offline metric. I will build a timing replay on the 100 training trajectories with the target gripper model: the step at which the simulated fingers reach the carton width (compared with the training grip step) and the step at which the unwinding command releases the carton (compared with the training release step). First I validate it with the original weights: it should predict late grips and late releases, and the predicted lateness should line up with the actual target outcomes for the 20 matched seeds.

```python
GM_T = models['target']; GM_R = models['train']

def grip_refs(O, P_first, e):
    """reference grasp width (m) and training contact step for episode e (training rollouts)"""
    g = P_first[e, 1]
    if g < 0: return None
    wg = finger_width(O[e, min(g + 5, 499)])
    w = finger_width(O[e])
    start = max(tc_tr[e] - 5, 0)
    k = np.where(w[start:] <= wg + 0.001)[0]
    return wg, start + k[0]

def replay_episode(Wd, O, e, wg, t_end, gm, t_start_hold=None):
    """Finger replay on recorded arm trajectory with gripper model gm.  Fingers blocked at carton half-width wg/2
    once they reach it (grip).  Returns dict with contact step, release step, opening trace, a7 trace."""
    p = O[e, 0, 60]; p_prev = p; ca = 0.0
    width = np.zeros(t_end + 1); a7 = np.zeros(t_end + 1)
    contact = -1; release = -1
    for t in range(t_end + 1):
        o = O[e, t].copy()
        v = gm['kv'] * (p - p_prev)
        if contact < 0 or release >= 0:
            o[60] = p; o[61] = -p; o[62] = v; o[63] = -v      # free fingers: feed back simulated state
        # while holding (contact made, not released) the recorded observation already shows fingers on the carton
        width[t] = 2 * p
        z = policy_forward(Wd, o[None])[5][0, 7]; a7[t] = z
        ca = np.clip(ca + gm['s'] * np.sign(z), -1, 1)
        pstar = 0.02 * (1 - ca)
        if contact >= 0 and release < 0:
            if pstar > wg / 2:            # command has unwound past the held width -> fingers leave the carton
                release = t
                p_prev = p; p = p + gm['a'] * (pstar - p)
            else:
                p_prev = p
        else:
            p_new = np.clip(p + gm['a'] * (pstar - p) + gm['b'] * (p - p_prev), 0.0, 0.0402)
            if contact < 0 and t >= (t_start_hold if t_start_hold is not None else 0) and p_new <= wg / 2:
                p_new = wg / 2; contact = t + 1
            p_prev, p = p, p_new
    return dict(contact=contact, release=release, width=width, a7=a7)

def eval_train_replay(Wd, gm, eps=None, verbose=False):
    rows = []
    for e in (eps if eps is not None else range(100)):
        if not tr['success'][e] or to_tr[e] < 0: continue
        ref = grip_refs(O_tr, tr['phase_first_step'], e)
        if ref is None: continue
        wg, t_ct = ref
        # only allow the simulated grip once the hand is around the carton: from 12 steps before training contact
        r = replay_episode(Wd, O_tr, e, wg, min(trel_tr[e] + 30, 499) if trel_tr[e] > 0 else min(to_tr[e] + 40, 499), gm, t_start_hold=t_ct - 12)
        rows.append(dict(ep=e, x=O_tr[e, 0, 7], wg=wg * 1000, t_ct=t_ct, tl=tl_tr[e], contact=r['contact'], release=r['release'], to=to_tr[e],
                         w_lift=r['width'][tl_tr[e]] * 1000, wmin_pre=r['width'][:max(t_ct - 12, 1)].min() * 1000))
    return pd.DataFrame(rows)

# reference: training gripper + original weights (should reproduce training timing), and target gripper + original weights
ref_tr = eval_train_replay(W, GM_R)
ref_tg = eval_train_replay(W, GM_T)
ref_tr['rel_ref'] = ref_tr.release
base = ref_tr.set_index('ep')
def summarize(dfx, name):
    d = dfx.set_index('ep')
    dc = (d.contact - d.t_ct).where(d.contact > 0); dr = (d.release - base.loc[d.index, 'release']).where(d.release > 0)
    print(f'{name:38s} n={len(d)} | grip step minus training grip step: median {dc.median():+.0f}, 10-90 pct [{dc.quantile(.1):+.0f},{dc.quantile(.9):+.0f}], no grip {int((d.contact < 0).sum())}'
          f' | opening at lift onset minus carton width: median {np.median(d.w_lift - d.wg):.1f} mm, 90th pct {np.percentile(d.w_lift - d.wg, 90):.1f}'
          f' | release step minus training-model release: median {dr.median():+.0f}, 10-90 pct [{dr.quantile(.1):+.0f},{dr.quantile(.9):+.0f}], none {int((d.release < 0).sum())}')
    return dc, dr
_ = summarize(ref_tr, 'orig weights, TRAIN gripper model')
dc0, dr0 = summarize(ref_tg, 'orig weights, TARGET gripper model')
print('training-model release vs observed fingers +3mm:', np.median(base.release - trel_tr[base.index.values]))

# validation against actual target outcomes on matched seeds
d = ref_tg.set_index('ep')
print('\nseed | predicted (training trajectory + target gripper): grip delay, opening deficit at lift | actual target: grasp, lift, place, success')
for j in range(20):
    i = idx_tr[j]
    if i in d.index:
        print(f' {seeds_t[j]:2d} | grip delay {d.loc[i, "contact"] - d.loc[i, "t_ct"]:+3.0f} steps, deficit at lift {d.loc[i, "w_lift"] - d.loc[i, "wg"]:5.1f} mm, release delay {d.loc[i, "release"] - base.loc[i, "release"]:+3.0f}'
              f' | grasp {"Y" if tg["phase_first_step"][j,1] > 0 else "n"} lift {"Y" if tg["phase_first_step"][j,2] > 0 else "n"} place {"Y" if tg["phase_first_step"][j,4] > 0 else "n"} {"S" if tg["success"][j] else "F"}')
```