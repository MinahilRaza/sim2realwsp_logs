HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); the read-out must lead by about 16 steps at the grasp and 14 at the release, and two hidden units (2 and 76) provide a clean, position-independent "carry has progressed" signal for the release lead.

The strict rule leaves exactly two release units, 2 and 76, and they are remarkably clean: saturated at −1.00 through the whole approach and pre-close for near, middle and far cartons in both environments (spread 0.02–0.06), around −0.6 in the hold, and about +0.8 to +0.9 in the pre-release window. In the real target carries their vote switches on 16–22 steps before the recorded open command in the successes, and 25–35+ steps before it in the two release failures, where the carry lingered. Because the vote is exactly −1 in the approach, an offset of the form −β·(vote + 1) has no approach side effect at all, which removes the over-closing problem. Unit 2 already has a negative gripper weight (−0.079), so this amplifies a release signal the policy already uses weakly. Now I will measure the release timing with this vote for several strengths, combined with the close vote at α = 0.75: on training trajectories with the target gripper model (release step relative to the training release, premature releases, grip level during the hold), and on the ten real target carries (predicted release step and carton position at release compared with the training release region).

```python
def vote_edit2(alpha=0.0, cC=0.73, beta=0.0):
    Wd = {n: load_original(n).copy() for n in NAMES}
    Wd['W2'][7, U_C] += alpha * S_C / len(U_C)
    Wd['W2'][7, U_R2] -= beta * S_R2 / len(U_R2)
    Wd['b2'][7] += alpha * cC - beta * 1.0
    return Wd
print('window offsets alpha=0.75, beta=2.0:', win_offsets(vote_edit2(alpha=0.75, beta=2.0)))

def summarize_rel(d, name):
    q = lambda s, p: np.nanpercentile(s, p)
    print(f'{name:26s}| grip delay med {np.nanmedian(d.grip_delay):+5.1f} [{q(d.grip_delay,10):+.0f},{q(d.grip_delay,90):+.0f}]'
          f' | release vs training release: med {np.nanmedian(d.rel_delay):+5.1f} [10-90: {q(d.rel_delay,10):+.0f},{q(d.rel_delay,90):+.0f}] min {np.nanmin(d.rel_delay):+.0f} max {np.nanmax(d.rel_delay):+.0f}'
          f' | n within [-6,+6]: {int(((d.rel_delay >= -6) & (d.rel_delay <= 6)).sum())}/{len(d)}, n < -8: {int((d.rel_delay < -8).sum())}, n > +8: {int((d.rel_delay > 8).sum())}')

summarize_rel(RES['orig_T'], 'orig / TARGET gripper')
RR = {}
for be in [1.0, 1.5, 2.0, 2.5, 3.0]:
    d = eval_train_replay(vote_edit2(alpha=0.75, beta=be), GM_T); RR[be] = d
    summarize_rel(d, f'a=0.75 b={be} / TARGET')

# real target carries: predicted release under the edit
def target_release_eval(Wd, verbose=True):
    rows = []
    for j in np.where(gl)[0]:
        g = tg['phase_first_step'][j, 1]
        held = finger_width(O_tg[j, to_tg[j]]) / 2
        ca_hold = 1 - held / 0.02
        # integrator state: start from the recorded command history up to the grasp, then edited commands on recorded observations
        ca = 0.0
        for t in range(0, g + 3):
            ca = np.clip(ca + S_T * np.sign(A_tg[j, t, 7]), -1, 1)
        rel = -1; neg_steps = 0
        pst_rec = sim_integrator(A_tg[j, :, 7], S_T); k = np.where(pst_rec[to_tg[j]:] > held)[0]; rel_rec = to_tg[j] + k[0]
        for t in range(g + 3, rel_rec + 1):
            z = policy_forward(Wd, O_tg[j, t][None])[5][0, 7]
            ca = np.clip(ca + S_T * np.sign(z), -1, 1)
            if ca < ca_hold: rel = t; break
        if rel < 0: rel = rel_rec
        c = O_tg[j, rel, 7:10]; v = (O_tg[j, rel, 7:10] - O_tg[j, rel - 3, 7:10]) / 3
        rows.append(dict(seed=int(seeds_t[j]), grasp=g, rel_rec=rel_rec, rel_new=rel, lead=rel_rec - rel, x=c[0], y=c[1], z=c[2], vx=v[0] * 1000, vy=v[1] * 1000,
                         x_land=c[0] - 0.043, y_land=c[1] + 0.071, succ_rec=bool(tg['success'][j])))
    return pd.DataFrame(rows)
print('\nTraining release region for reference: carton at release x 0.038+-0.038, y 0.098+-0.096, z 0.967; landing = release + (-0.043, +0.071) on average')
for be in [0.0, 1.5, 2.0, 2.5, 3.0]:
    d = target_release_eval(vote_edit2(alpha=0.75, beta=be))
    inside = ((d.x_land > cx[0] + 0.02) & (d.x_land < cx[1] - 0.02) & (d.y_land > cy[0] + 0.02) & (d.y_land < cy[1] - 0.02))
    print(f'\nbeta={be}: predicted landing inside compartment with 2 cm margin: {int(inside.sum())}/10')
    print(d.round(3).to_string())
```