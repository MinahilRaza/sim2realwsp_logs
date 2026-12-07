HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); the grip arrives late and the release needs about 16 steps of unwinding, and in addition the target carry is sometimes slower and higher than in training, where the policy's own open trigger comes late, so the release must be tied to carry position, not to a fixed number of steps.

The carry timelines show two things. First, the hidden units flicker between −1 and +1 from step to step during the hold, so the features are noisy per step and only their time-integrated effect on the sign-integrating gripper matters; I must evaluate edits with the integrator replay, not with context means. Second, the carry-progress feature switches on at a fairly consistent carton location (y about −0.02 to +0.05, z about 0.97–0.99) in both environments: in training that is 5–9 steps before the open command, but in the two target failures the carry was half as fast and the feature was fully on for 24–36 steps while the gripper output lingered at +0.5 to +2.5 until the carton was past the compartment centre. So a strong negative gripper weight on this feature would make the open command position-based: issued when the carton crosses into the target-bin side, with the release about 16 steps later near the training release point. I will now evaluate a small set of strengths with the replay on training trajectories (target and training gripper models), after fixing the early-margin metric to ignore the initial opening phase, to see how grip delay, opening deficit at lift, and release delay respond.

```python
def eval_train_replay(Wd, gm):
    rows = []
    for e, r0 in REF.items():
        r = replay_episode(Wd, O_tr, e, r0['wg'], r0['t_rel'], gm, r0['t_ct'] - 12)
        w = r['width']; tl = min(tl_tr[e], len(w) - 1)
        hold_lo = r['contact'] + 2; hold_hi = r0['t_rel'] - 25
        pre_hi = max(r0['t_ct'] - 12, 21)
        rows.append(dict(ep=e, x=O_tr[e, 0, 7], wg=r0['wg'] * 1000, grip_delay=(r['contact'] - r0['t_ct']) if r['contact'] > 0 else np.nan,
                         deficit_lift=(w[tl] - r0['wg']) * 1000, rel_delay=r['release'] if r['release'] is not None else np.nan,
                         early_narrow=(w[20:pre_hi].min() - r0['wg']) * 1000,     # margin to carton width up to 12 steps before the training grip
                         w_m8=w[max(tl - 8, 0)] * 1000,
                         a7_hold_min=r['a7'][hold_lo:hold_hi].min() if r['contact'] > 0 and hold_hi > hold_lo else np.nan))
    return pd.DataFrame(rows)

def summarize(d, name):
    q = lambda s, p: np.nanpercentile(s, p)
    print(f'{name:30s}| grip delay med {np.nanmedian(d.grip_delay):+5.1f} [{q(d.grip_delay,10):+.0f},{q(d.grip_delay,90):+.0f}] nogrip {int(d.grip_delay.isna().sum())}'
          f' | deficit@lift med {np.median(d.deficit_lift):5.1f} p90 {q(d.deficit_lift,90):5.1f}'
          f' | early margin min {d.early_narrow.min():5.1f} p10 {q(d.early_narrow,10):5.1f}'
          f' | release delay med {np.nanmedian(d.rel_delay):+5.1f} [{q(d.rel_delay,10):+.0f},{q(d.rel_delay,90):+.0f}] min {np.nanmin(d.rel_delay):+.0f} max {np.nanmax(d.rel_delay):+.0f}'
          f' | n(rel<-8) {int((d.rel_delay < -8).sum())}')

RES = {}
RES['orig_T'] = eval_train_replay(W, GM_T); summarize(RES['orig_T'], 'orig / TARGET gripper')
RES['orig_R'] = eval_train_replay(W, GM_R); summarize(RES['orig_R'], 'orig / TRAIN gripper')
print('--- release feature only (beta), target gripper')
for beta in [1.5, 2.5, 4.0, 6.0]:
    d = eval_train_replay(make_edit(beta=beta), GM_T); RES[f'b{beta}_T'] = d; summarize(d, f'beta={beta} / TARGET')
print('--- approach feature only (alpha), target gripper')
for alpha in [0.6, 1.0, 1.5, 2.0]:
    d = eval_train_replay(make_edit(alpha=alpha), GM_T); RES[f'a{alpha}_T'] = d; summarize(d, f'alpha={alpha} / TARGET')
```