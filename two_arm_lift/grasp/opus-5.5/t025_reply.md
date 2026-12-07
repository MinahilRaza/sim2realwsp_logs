HYPOTHESIS: robot0's gripper is about 2x slower in the target. The network's arm motion after the close command runs on schedule and is only weakly gated by robot0's finger velocity, so robot0's arm lifts and pulls inward before its fingers have closed.

With the multi-lag gain map (R² 0.63-0.80), the predicted robot0 grip-site velocity during the critical target closing windows is about 1-2.5 mm/step inward (y) and 1.4-2.8 mm/step up (z), similar to the training twins that were already holding. Rescaling the velocity inputs (k = 1.8 / 2.5) cuts the z velocity only by about 20-40% and increases the x motion, so it is too weak a lever to make the arm wait. I need to find which inputs actually gate the start of robot0's lift motion. On the mid-close target states, I will set robot0's finger observation to "fully open, static" (as during approach), to "closed, static" (as when holding), and also set robot1's finger observation to "open". The predicted robot0 grip-site velocity for each version shows how strongly each gripper reading gates robot0's arm. If "robot0 fully open" stops the motion, the gap reading is the strong gate, and an edit that reads robot0's gap as "more open while closing" would be the lever.

```python
def cf_set(S, r0=None, r1=None):
    S2=S.copy()
    if r0 is not None: S2[:,65]=r0[0]; S2[:,66]=-r0[0]; S2[:,67]=-r0[1]; S2[:,68]=r0[1]
    if r1 is not None: S2[:,115]=r1[0]; S2[:,116]=-r1[0]; S2[:,117]=-r1[1]; S2[:,118]=r1[1]
    return S2
wins = [(72,(32,42)),(65,(46,58)),(73,(36,52)),(79,(42,54)),(53,(26,34)),(56,(30,44))]
Sw = np.concatenate([tg['obs'][list(seeds_tg).index(s),t0:t1] for s,(t0,t1) in wins])
def vel0(Wd,S): a=np.asarray(policy_act(Wd,S)); return (a[:,0:7]@G0.T).mean(0)*1e3, (a[:,8:15]@G1.T).mean(0)*1e3, a[:,7].mean(), a[:,15].mean()
for nm,S2 in [('orig',Sw),('r0 open static',cf_set(Sw,r0=(0.039,0))),('r0 half 0.025 static',cf_set(Sw,r0=(0.025,0))),('r0 closed 0.012 static',cf_set(Sw,r0=(0.012,0))),
              ('r0 0.03 closing 0.06',cf_set(Sw,r0=(0.03,0.06))),('r1 open static',cf_set(Sw,r1=(0.039,0))),('r0&r1 open',cf_set(Sw,r0=(0.039,0),r1=(0.039,0)))]:
    v0,v1,a7,a15 = vel0(W,S2)
    print('%-24s robot0 v %s  robot1 v %s  a7 %.2f a15 %.2f'%(nm, v0.round(2), v1.round(2), a7, a15))
```