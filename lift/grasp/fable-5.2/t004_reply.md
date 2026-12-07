HYPOTHESIS: the target environment differs in the contact/lift phase (candidates: heavier cube, changed finger friction, or weaker gripper), because free-space reaching is identical and the three failures all go wrong only after the fingers touch the cube.

The last run showed three different-looking failures: in episode 6 the cube is grasped (grasp bonus present, distance to cube constant) but only rises to about 0.825-0.833 m and never crosses 0.84; in episode 15 the fingers close fully to 0.001 m with the cube lost; in episode 16 the fingers stall at 0.057 m with no grasp bonus. Episode 6 is the most informative: the cube moves with the gripper, so it is held, but the arm does not raise it far enough, which is what a heavier payload would do under a kp 50 impedance controller with delta-position targets (a constant action only yields 2.5 N·m per joint). To test this I will compare matched pairs during the steady hold: the arm actions needed to hold the cube, final cube and gripper heights, and the gripper opening. If the target hold needs systematically larger "up" actions and settles lower, the cube is heavier; if the finger opening while holding differs or the cube sinks relative to the gripper, the grip or friction changed.

```python
def hold_stats(O, A, e, lo=350, hi=500):
    o = O[e, lo:hi]; a = A[e, lo:hi]
    return dict(cz=o[:, 2].mean(), ez=o[:, 47].mean(), grip=(o[:, 56]-o[:, 57]).mean(),
                rel=o[:, 7:10].mean(axis=0), a=a.mean(axis=0), astd=a.std(axis=0), q=o[:, 10:17].mean(axis=0))

rows = []
for e in range(20):
    st, sg = hold_stats(To, Ta, e), hold_stats(Go, Ga, e)
    rows.append((e, int(tr['success'][e]), int(tg['success'][e]), st['cz'], sg['cz'], st['ez'], sg['ez'], st['grip'], sg['grip']))
df = pd.DataFrame(rows, columns=['ep', 'succ_tr', 'succ_tg', 'cubez_tr', 'cubez_tg', 'eefz_tr', 'eefz_tg', 'grip_tr', 'grip_tg'])
print(df.round(4).to_string(index=False))

both = [e for e in range(20) if tr['success'][e] and tg['success'][e]]
print('\nepisodes successful in both:', both)
at = np.array([hold_stats(To, Ta, e)['a'] for e in both])
ag = np.array([hold_stats(Go, Ga, e)['a'] for e in both])
print('mean hold action train :', at.mean(axis=0))
print('mean hold action target:', ag.mean(axis=0))
print('diff (tg - tr)         :', (ag - at).mean(axis=0))
print('std of diff            :', (ag - at).std(axis=0))

# time the cube first crosses 0.84 and the height it reaches
print('\n ep | first step z>0.84 tr / tg | max z tr / tg | frac of steps lifted tr / tg')
for e in range(20):
    ft = np.argmax(To[e, :, 2] > 0.84) if (To[e, :, 2] > 0.84).any() else -1
    fg = np.argmax(Go[e, :, 2] > 0.84) if (Go[e, :, 2] > 0.84).any() else -1
    print(f' {e:2d} | {ft:4d} / {fg:4d} | {To[e,:,2].max():.4f} / {Go[e,:,2].max():.4f} | {tr["is_success"][e].mean():.2f} / {tg["is_success"][e].mean():.2f}')
```