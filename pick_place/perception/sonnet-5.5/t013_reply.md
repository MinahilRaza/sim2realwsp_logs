HYPOTHESIS: The target corrupts only the carton-position observation (constant world bias b ≈ (+1.49, +1.50, 0) cm plus about 3 mm noise, in both milk_pos and milk_to_eef_pos). The policy positions the gripper relative to a phantom carton 2.1 cm away, so it closes off-target, retries, and often fails to grasp or lift.

The first gripper-close command happens at about step 6 in both environments: a brief twitch far from the carton (15-25 cm), not the grasp attempt. So that measure was the wrong moment. Grasp onsets are more fragmented in the target (several episodes with 2-7 onsets vs mostly 1 in training), consistent with poorer grasps. I'll redefine the grasp attempt as the first sustained close (gripper command > 0 for at least 10 consecutive steps, after step 20). At that moment I'll compare the gripper's world-frame position relative to the real carton. My hypothesis predicts that in the target, true carton − gripper is shifted by about −b = (−1.5, −1.5) cm relative to training. A shift near zero would refute it.

```python
def sustained_close(A, start=20, L=10):
    c = A[:,7]>0
    for t in range(start, 500-L):
        if c[t:t+L].all(): return t
    return -1
rows=[]
for e in range(20):
    true = o_tr[e,30,F['milk_pos']]
    r={'seed':tg['seed'][e]}
    for name,O,A in [('tr',o_tr[e],a_tr[e]),('tg',o_tg[e],a_tg[e])]:
        t = sustained_close(A)
        rel = true - O[t,F['eef_pos']]
        # was carton already moved? approx via observed milk pos change (debias tg)
        mv = np.linalg.norm(O[t,F['milk_pos']] - (bias if name=='tg' else 0) - true)
        r.update({f't_{name}':t, f'dx_{name}':rel[0], f'dy_{name}':rel[1], f'dz_{name}':rel[2], f'mv_{name}':mv})
    rows.append(r)
df = pd.DataFrame(rows).round(3); print(df)
ok = (df.mv_tr<0.01)&(df.mv_tg<0.01)
print('n unmoved', ok.sum(), 'mean shift dx', (df.dx_tg-df.dx_tr)[ok].mean().round(4), 'dy', (df.dy_tg-df.dy_tr)[ok].mean().round(4), 'dz', (df.dz_tg-df.dz_tr)[ok].mean().round(4))
```