HYPOTHESIS: the target changes a contact or gripping property (cube mass or friction, or finger grip force or friction). It acts like a small perturbation at first contact and shows up as a weaker or slipping hold. The policy's closing time is shifted by contact-transient inputs, and its grip command during the hold (a7 ≈ 0.1–0.5) leaves too little squeeze margin.

Evidence so far:
- The first divergences coincide with first contact: finger closing in 17 of 20 episodes, and cube contact while descending in eps 6, 16 and 18.
- Several episodes end with an identical return, which suggests the change is invisible whenever there is no marginal grip.

To test this, I'll compare the hold phase between train and target in the unaffected episodes. If friction or mass were different, I'd expect differences in finger position, g2c z and cube z during the hold, and I'll look at when drops happen.

```python
same = [e for e in range(20) if abs(tr['episode_return'][e]-tg['episode_return'][e])<2.5]
print('near-identical eps', same)
for e in same[:6]:
    d = np.abs(O_tr[e,150:]-O_tg[e,150:]).max(0)
    print(e, {k: round(float(d[v].max()),5) for k,v in OBS_FIELDS.items() if k in ('cube_pos','gripper_to_cube_pos','gripper_qpos','joint_pos','eef_pos')},
          'a7 maxdiff', np.abs(A_tr[e,150:,7]-A_tg[e,150:,7]).max().round(4), 'hold finger', O_tr[e,300,56:58].round(4), O_tg[e,300,56:58].round(4))
# hold-phase stats: finger positions, a7 during hold, in train over all eps with success and cube held (z>.84 for steps 200-300)
held = [e for e in range(100) if (tr['obs'][e,200:300,2]>0.84).all()]
print('train held eps', len(held))
fp = tr['obs'][held][:,200:300,56]; fm = tr['obs'][held][:,200:300,57]
print('finger sum (mm) mean', (1000*(fp-fm)).mean().round(2), 'a7 mean', tr['actions'][held][:,200:300,7].mean().round(3), 'a7 std', tr['actions'][held][:,200:300,7].std().round(3), 'a7 min per-ep mean', tr['actions'][held][:,200:300,7].mean(1).min().round(3))
# target: compute drop events (cube z falls from >0.84 to <0.83 after being lifted)
def drops(z):
    lifted = z>0.84; n=0; s=False
    for t in range(len(z)):
        if lifted[t]: s=True
        elif s and z[t]<0.83: n+=1; s=False
    return n
print('drops per ep train(0..19):', [drops(tr['obs'][e,:,2]) for e in range(20)])
print('drops per ep target     :', [drops(tg['obs'][e,:,2]) for e in range(20)])
print('train all 100 eps drop total', sum(drops(tr['obs'][e,:,2]) for e in range(100)), ' eps with drop', sum(drops(tr['obs'][e,:,2])>0 for e in range(100)))
```