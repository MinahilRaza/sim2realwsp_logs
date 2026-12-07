HYPOTHESIS: The target cube is larger and about 4.8 times heavier; the hover drops about 1 cm because (1) the heavier load pulls the policy's finite-gain height feedback down by about 6 mm and (2) the policy reads the wider finger opening on the larger cube and lowers its lift command by a further 3-4 mm, which leaves the cube at the edge of the 0.84 m success height; a finger collision with the larger cube during descent is a secondary failure.

The outcome classification separates the failure types. All nine training failures are "lifted, then lost": the cube ends on the table with the fingers closed on nothing, which is the policy's baseline failure and is unrelated to height. The target has a different profile: two failures and two lucky successes (episodes 10, 15, 1, 3) are "held but low" with the cube at 0.838-0.844 m in the last 50 steps, one failure is "never lifted" after an early finger contact, and no episode loses the cube. So hover height accounts for four of the five problem episodes in the target, and early finger contact is more frequent there (5 of 20 against 8 of 100) but usually recovers. Before designing the edit I want to understand the training drop mechanism, because a heavier cube could make it more likely once the hover is raised and it tells me whether the gripper channel needs attention. I will trace two training drops around the moment the cube is lost: gripper command, finger opening, cube position in the hand and arm motion.

```python
def drop_trace(o, a, s, e, label):
    sl = s[e].astype(int)
    ch = np.where(np.diff(sl) == -1)[0]
    t_drop = ch[-1] + 1 if len(ch) else 499
    # find when cube leaves the hand: dist > 0.035 first time after first lift
    dist = np.linalg.norm(o[e, :, 7:10], axis=1)
    fl = int(np.argmax(s[e]))
    out = np.where(dist[fl:] > 0.035)[0]
    t_out = out[0] + fl if len(out) else 499
    print('%s ep %d: first lift %d, last lifted->not transition %d, cube leaves hand (dist>3.5cm) at %d' % (label, e, fl, t_drop, t_out))
    print('   t  cube_z  eef_z  g2c_x   g2c_y   g2c_z   open   fv0     fv1     a7     a1    a3    a5')
    for t in list(range(max(t_out - 60, 0), t_out - 20, 8)) + list(range(max(t_out - 20, 0), min(t_out + 8, 500), 2)):
        print('  %3d  %.4f %.4f %+.4f %+.4f %+.4f %.4f %+.4f %+.4f %+.2f  %+.2f %+.2f %+.2f' % (t, o[e, t, 2], o[e, t, 47], o[e, t, 7], o[e, t, 8], o[e, t, 9], o[e, t, 56] - o[e, t, 57], o[e, t, 58], o[e, t, 59], a[e, t, 7], a[e, t, 1], a[e, t, 3], a[e, t, 5]))
    return t_out

for e in [22, 65, 89]:
    t_out = drop_trace(tr['obs'], tr['actions'], tr['is_success'], e, 'TRAIN')

# gripper command statistics in hold: fraction of steps with a7<0 and longest run of a7<0, train vs target
def runs_neg(x):
    best = cur = 0
    for v in x:
        cur = cur + 1 if v < 0 else 0
        best = max(best, cur)
    return best
for nm, o, a, ph in [('train', tr['obs'], tr['actions'], ph_tr), ('target', tg['obs'], tg['actions'], ph_tg)]:
    fr, lr = [], []
    for e in range(o.shape[0]):
        m = ph[3][e]
        if m.sum() < 100: continue
        fr.append((a[e, m, 7] < 0).mean()); lr.append(runs_neg(a[e, m, 7]))
    print('%s carry: frac steps a7<0 mean %.3f ; longest run of a7<0 per episode: median %.0f max %d' % (nm, np.mean(fr), np.median(lr), np.max(lr)))
```