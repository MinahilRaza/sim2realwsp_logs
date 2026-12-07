HYPOTHESIS: the stiff target contact makes wedged/asymmetric grasps persistent and the OOD quaternion after a loss freezes the policy; the policy has no learned abort/release behaviour (1 event in 100 episodes), so wedge recovery would require an added mechanism, while unfreezing can be achieved by removing the quaternion x/y pathway.

Only one abort-like event exists in all training data, so the policy never learned to release a bad grasp; finger asymmetry separates wedges (0.020–0.023) from target holds (99th percentile 0.0165) only by a thin margin, so it is not a safe cue, whereas the cube tilt (wedges 21–34°, target holds 1–3°) is a cleaner signature — I will keep that as a possible fallback gate. First I will finish evaluating the quaternion-column edit as the primary fix: for the frozen states I translate the edited actions into eef motion with the fitted B map and check that the closed-finger deadlocks get an upward command with the gripper opening/loosening, and that the open-finger hover states get a downward, toward-cube command; I will also check the whole target and training datasets for the fraction of steps whose arm action changes by more than 0.2 to make sure the edit is confined to the abnormal states.

```python
Wq = scale_cols([3,4], 0.0)
def eef_cmd(a): return (np.c_[a[:,:7],np.ones(len(a))]@B)*1000  # mm per 4 steps
print('frozen/hover states: eef command (mm/4steps) x,y,z and grip, original vs edited; cube offset direction given')
for k,o in states.items():
    if 'approach' in k or 'hold t=200' in k: continue
    a0=act(o); a1=act_w(Wq,o); off=o[7:10]*1000
    print(f'{k:16s} offset(cube-eef) {off.round(0)} | orig cmd {eef_cmd(a0)[0].round(1)} grip {a0[0,7]:+.2f} | edit cmd {eef_cmd(a1)[0].round(1)} grip {a1[0,7]:+.2f}')
# where do actions change? fraction of steps with max|da_arm|>0.2 by phase
def frac_changed(Wd, O, Aref, mask, label):
    idx=np.where(mask)[0]; a=act_w(Wd,O[idx]); da=np.abs(a[:,:7]-Aref[idx,:7]).max(1)
    qxy = np.abs(O[idx,3:5]).max(1)
    print(f'{label:34s} n={len(idx):6d} frac(max|da|>0.2)={(da>0.2).mean():.3f}; among those, median |quat xy|={np.median(qxy[da>0.2]) if (da>0.2).any() else np.nan:.3f}; frac with |quat xy|<0.1 and changed={((da>0.2)&(qxy<0.1)).mean():.3f}')
for k,m in ph.items(): frac_changed(Wq, Otr, Atr, m, 'TRAIN '+k)
frac_changed(Wq, Otr, Atr, np.ones(len(Otr),bool), 'TRAIN all')
frac_changed(Wq, Otg, Atg, np.ones(len(Otg),bool), 'TARGET all')
frac_changed(Wq, Otg, Atg, Stg, 'TARGET hold')
frac_changed(Wq, Otg, Atg, ~Stg & (Otg[:,2]<0.825), 'TARGET cube on table')
```