HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); with the original weights this makes the grip about 7 steps late (3–12) and the release about 12–16 steps late relative to the arm's schedule, which is what breaks the grasp and the placement.

The timing replay behaves sensibly on the grasp side: with the training gripper model and original weights it reproduces the training grip step (median 0, range −2 to +1), and with the target gripper model it predicts the grip arriving a median of 7 steps late (3 to 12) with an opening 15 mm above the carton width at lift onset (90th percentile 24 mm), compared with 0 mm in training. The per-seed predictions only loosely match individual target outcomes, as expected for a replay that ignores the arm's reaction, so I will use it as a population-level timing metric, not a per-episode success predictor. The release part of the replay was wrong: after the training release step the recorded observations show an empty hand, so the replay is not valid there (61 episodes never "released"). I will fix that by scoring the release at the training release step: if the simulated command has already unwound, report how many steps early; otherwise report how many more unwinding steps are needed. Then I will build the edit constructor (approach feature on units 20, 179, 51; carry-progress feature on the eight units) and print the context offsets it produces, before evaluating any strengths.

```python
def replay_episode(Wd, O, e, wg, t_ref_release, gm, t_start_hold):
    """Finger replay on a recorded (training) arm trajectory with gripper model gm, up to the reference release step.
    Returns contact step, release info (steps relative to reference: negative = early, positive = unwinding steps still needed),
    the opening trace and a7 trace, and the minimum of the command level while holding."""
    p = O[e, 0, 60]; p_prev = p; ca = 0.0
    T = t_ref_release
    width = np.zeros(T + 1); a7 = np.zeros(T + 1)
    contact = -1; release = None; ca_hold = 1 - (wg / 2) / 0.02
    for t in range(T + 1):
        o = O[e, t].copy()
        if contact < 0:
            v = gm['kv'] * (p - p_prev); o[60] = p; o[61] = -p; o[62] = v; o[63] = -v
        width[t] = 2 * p
        z = policy_forward(Wd, o[None])[5][0, 7]; a7[t] = z
        ca = np.clip(ca + gm['s'] * np.sign(z), -1, 1)
        pstar = 0.02 * (1 - ca)
        if contact >= 0:
            if release is None and ca < ca_hold:
                release = t - T                      # released early by this many steps (<= 0)
        else:
            p_new = np.clip(p + gm['a'] * (pstar - p) + gm['b'] * (p - p_prev), 0.0, 0.0402)
            if t >= t_start_hold and p_new <= wg / 2:
                p_new = wg / 2; contact = t + 1
            p_prev, p = p, p_new
    if contact >= 0 and release is None:
        release = (ca - ca_hold) / gm['s']           # unwinding steps still needed after the reference release step
    return dict(contact=contact, release=release, width=width, a7=a7)

# reference release step per training episode: integrator model with the training gripper speed and original weights
REF = {}
for e in range(100):
    if not tr['success'][e] or to_tr[e] < 0 or tl_tr[e] < 0: continue
    ref = grip_refs(O_tr, tr['phase_first_step'], e)
    if ref is None: continue
    wg, t_ct = ref
    pst = sim_integrator(A_tr[e, :, 7], 0.2)
    k = np.where(pst[to_tr[e]:] > wg / 2)[0]
    if len(k) == 0: continue
    REF[e] = dict(wg=wg, t_ct=t_ct, t_rel=to_tr[e] + k[0])
print('episodes with references:', len(REF))

def eval_train_replay(Wd, gm):
    rows = []
    for e, r0 in REF.items():
        r = replay_episode(Wd, O_tr, e, r0['wg'], r0['t_rel'], gm, r0['t_ct'] - 12)
        w = r['width']; tl = tl_tr[e]
        rows.append(dict(ep=e, x=O_tr[e, 0, 7], wg=r0['wg'] * 1000, grip_delay=(r['contact'] - r0['t_ct']) if r['contact'] > 0 else np.nan,
                         deficit_lift=(w[tl] - r0['wg']) * 1000, rel_delay=r['release'] if r['release'] is not None else np.nan,
                         early_narrow=(w[:max(r0['t_ct'] - 12, 1)].min() - r0['wg']) * 1000,       # margin to carton width before the hand is in place
                         a7_hold_min=r['a7'][r['contact'] + 2: r0['t_rel'] - 25].min() if r['contact'] > 0 and r0['t_rel'] - 25 > r['contact'] + 2 else np.nan))
    return pd.DataFrame(rows)

def summarize(d, name):
    q = lambda s, p: np.nanpercentile(s, p)
    print(f'{name:34s}| grip delay med {np.nanmedian(d.grip_delay):+5.1f} [10-90: {q(d.grip_delay,10):+.0f},{q(d.grip_delay,90):+.0f}] nogrip {int(d.grip_delay.isna().sum())}'
          f' | deficit@lift med {np.median(d.deficit_lift):5.1f} p90 {q(d.deficit_lift,90):5.1f} min {d.deficit_lift.min():6.1f}'
          f' | early margin min {d.early_narrow.min():5.1f} p10 {q(d.early_narrow,10):5.1f}'
          f' | release delay med {np.nanmedian(d.rel_delay):+5.1f} [10-90: {q(d.rel_delay,10):+.0f},{q(d.rel_delay,90):+.0f}] min {np.nanmin(d.rel_delay):+.0f} max {np.nanmax(d.rel_delay):+.0f}'
          f' | hold a7 min {np.nanmin(d.a7_hold_min):+.2f}')

r_tr0 = eval_train_replay(W, GM_R); r_tg0 = eval_train_replay(W, GM_T)
summarize(r_tr0, 'orig weights / TRAIN gripper')
summarize(r_tg0, 'orig weights / TARGET gripper')

# edit constructor
U_APP = np.array([20, 179, 51]); U_REL = E_rel.copy(); SIG_REL = sig_rel.copy()
def make_edit(alpha=0.0, c_app=0.5, beta=0.0, c_rel=0.75, delta=0.0, base=None):
    Wd = {n: (base[n] if base is not None else load_original(n)).copy() for n in NAMES}
    Wd['W2'][7, U_APP] += alpha / len(U_APP)
    Wd['W2'][7, U_REL] -= beta * SIG_REL / len(U_REL)
    Wd['b2'][7] += alpha * c_app - beta * c_rel + delta
    return Wd
def ctx_offsets(Wd):
    return {k.split()[0]: round(float(M[k] @ (Wd['W2'][7] - W['W2'][7]) + Wd['b2'][7] - W['b2'][7]), 2) for k in keys}
print('\ncontext offsets of the gripper pre-activation (training means):')
print(' approach feature alone (alpha=1, c=0.5):', ctx_offsets(make_edit(alpha=1.0)))
print(' release feature alone  (beta=1, c=0.75):', ctx_offsets(make_edit(beta=1.0)))
print(' original mean a7 per context           :', {k.split()[0]: round(float(M[k] @ w7 + b7), 2) for k in keys})
```