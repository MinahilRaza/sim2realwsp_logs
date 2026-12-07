HYPOTHESIS: The target cube is larger and about 4.8 times heavier; the hover drops about 1 cm because (1) the heavier load pulls the policy's finite-gain height feedback down by about 6 mm and (2) the policy reads the wider finger opening on the larger cube and lowers its lift command by a further 3-4 mm, which leaves the cube at the edge of the 0.84 m success height; a finger collision with the larger cube during descent is a secondary failure.

The traces show what the candidate units track. Unit 125 (and its mirror, unit 64) switches on when the gripper starts closing and stays on through the carry, but it is also on in target episode 2 while the fingers close on nothing, so it is a "grasp mode" signal and not strictly "cube in hand". Unit 218 switches on only once the cube is actually lifted and stays off in the failed grasp, but it is less clean during the reach. Unit 125 is driven by many inputs (end-effector orientation, gripper-to-cube vector, joint velocities), so it reflects the policy's own state estimate and not one raw reading. For a load feedforward, unit 125 is usable: lift help during closing and in a failed grasp is harmless, since the policy lifts or retries there anyway. Before designing the edit I want to size the secondary problem, because it decides how much of the remaining failure rate the hover fix can remove. I will classify every training and target episode by outcome type (never lifted, lifted then lost, hovering at threshold, early finger contact before closing) and look at what the nine training failures are.

```python
def classify(o, a, s, ph):
    rows = []
    E = o.shape[0]
    for e in range(E):
        rest = np.median(o[e, 20:40, 2])
        idx = np.where(a[e, 30:, 7] > 0)[0]; t_close = idx[0] + 30 if len(idx) else -1
        t_move = ph[4][e]
        first_lift = int(np.argmax(s[e])) if s[e].any() else -1
        dist = np.linalg.norm(o[e, :, 7:10], axis=1)
        in_hand_end = (dist[450:] < 0.035).mean() > 0.9 and (o[e, 450:, 2] > rest + 0.005).mean() > 0.9
        # early contact: cube moved while gripper still essentially open and eef well above normal grasp height
        early = (t_move <= t_close) if t_close > 0 else False
        end_z = o[e, 450:, 2].mean()
        n_close_attempts = int(((a[e, 1:, 7] > 0) & (a[e, :-1, 7] <= 0) & ((o[e, 1:, 56] - o[e, 1:, 57]) > 0.07)).sum())
        if s[e, -1]: kind = 'success'
        elif first_lift < 0: kind = 'never_lifted'
        elif in_hand_end: kind = 'held_but_low'
        else: kind = 'lost_after_lift'
        rows.append(dict(ep=e, kind=kind, t_close=t_close, t_move=t_move, early_contact=int(early), first_lift=first_lift, lifted_steps=int(s[e].sum()),
                         end_cube_z=end_z, end_eef_z=o[e, 450:, 47].mean(), end_open=(o[e, 450:, 56] - o[e, 450:, 57]).mean(), end_dist=dist[450:].mean(), frac_lift_last100=s[e, 400:].mean(), attempts=n_close_attempts))
    return pd.DataFrame(rows)

cl_tr = classify(tr['obs'], tr['actions'], tr['is_success'], ph_tr)
cl_tg = classify(tg['obs'], tg['actions'], tg['is_success'], ph_tg)
print('TRAIN outcome kinds:'); print(cl_tr.kind.value_counts().to_string())
print('TARGET outcome kinds:'); print(cl_tg.kind.value_counts().to_string())
print('\nTRAIN failures:'); print(cl_tr[cl_tr.kind != 'success'].round(4).to_string(index=False))
print('\nTARGET failures and marginal (frac_lift_last100<1):'); print(cl_tg[(cl_tg.kind != 'success') | (cl_tg.frac_lift_last100 < 1)].round(4).to_string(index=False))
print('\nearly finger contact (cube moved at or before first close): train %d/100 (first 20: %d/20), target %d/20' % (cl_tr.early_contact.sum(), cl_tr.early_contact[:20].sum(), cl_tg.early_contact.sum()))
print('first lift step: train median %.0f, >130: %d/100 ; target median %.0f, >130: %d/20' % (cl_tr.first_lift[cl_tr.first_lift > 0].median(), (cl_tr.first_lift > 130).sum(), cl_tg.first_lift[cl_tg.first_lift > 0].median(), (cl_tg.first_lift > 130).sum()))
print('train successes with frac_lift_last100 < 1: %d ; train success end_cube_z min %.4f, 5th pct %.4f' % (((cl_tr.kind == 'success') & (cl_tr.frac_lift_last100 < 1)).sum(), cl_tr.end_cube_z[cl_tr.kind == 'success'].min(), np.percentile(cl_tr.end_cube_z[cl_tr.kind == 'success'], 5)))
print('target end_cube_z sorted:', np.sort(cl_tg.end_cube_z.values).round(4))
```