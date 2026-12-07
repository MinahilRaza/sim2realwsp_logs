HYPOTHESIS: The target gripper's command slews about 3x more slowly, so closing takes about 14+ steps instead of about 6. During that longer window the hand keeps doing what it learned to do in a short closing window: it either starts the carry early (+y/+z, seeds 0 and 18) or keeps settling down/−y (seed 3 tipping; seeds 4 and 17 gripping too low). E1's brake fixes the first pattern but may worsen the second.

The open-loop drift check is a warning. With E1, the predicted hand drift over 14 steps of target closing turns from +y/+z (carry onset) into −x/−y/−z of 3–6 cm. The brake state the policy learned is a slow downward/−y settling motion, which in training lasts only ~7 steps (actual training drift 1.6 cm). This open-loop estimate ignores feedback from the carton-relative observations, so I need the real data. I will measure the actual hand displacement over the first 8 and 14 steps of closing in every target episode, alongside success, grasp height and carton tilt. I will also check in training whether gripping near the carton centre (small grip-site distance at grasp) delays the open command. That would link a deeper descent during slow closing to the late releases in seeds 4 and 17. If target failures split into "+y early carry" and "descend/−y push", and centred grasps correlate with late open commands, E1 alone is insufficient and the fix must keep the hand still during closing.

```python
print('TARGET actual hand displacement during closing (cm) and outcome')
for i in range(20):
    t0=first_close(tg,i)
    if t0 is None: print(' s',tg['seed'][i],'no close'); continue
    o=tg['obs'][i]; g=o[:,60]-o[:,61]; eef=o[:,49:52]; mp=o[:,7:10]
    x,y,z,w=o[:,10:14].T; tilt=np.degrees(np.arccos(np.clip(1-2*(x*x+y*y),-1,1)))
    d8=(eef[t0+8]-eef[t0])*100; d14=(eef[t0+14]-eef[t0])*100
    gs=tg['phase_first_step'][i,1]; dgr=np.linalg.norm(eef[gs]-mp[gs]) if gs>=0 else np.nan
    print(f" s{tg['seed'][i]:2d} succ{int(tg['success'][i])} gap@t0 {g[t0]:.3f} d8 {np.round(d8,1)} d14 {np.round(d14,1)} maxtilt(t0..+20) {tilt[t0:t0+21].max():.0f} grasp@{gs} eef-milk at grasp {dgr:.3f} eefz-milkz@grasp {(eef[gs,2]-mp[gs,2]) if gs>=0 else np.nan:+.3f}")
# train: grasp offset vs open-command x
rows=[]
for e in range(100):
    gs=tr['phase_first_step'][e,1]; t=first_open_after_carry(tr,e)
    if gs<0 or t is None: continue
    o=tr['obs'][e]; rows.append([o[gs,51]-o[gs,9], np.linalg.norm(o[gs,49:52]-o[gs,7:10]), o[t,7], o[t,8], tr['success'][e]])
R=np.array(rows)
print('train: corr(eef z - milk z at grasp, open-cmd milk x) = %.2f ; corr(dist, open x) = %.2f ; n %d'%(np.corrcoef(R[:,0],R[:,2])[0,1],np.corrcoef(R[:,1],R[:,2])[0,1],len(R)))
for lo,hi in [(-1,0.03),(0.03,0.045),(0.045,0.06),(0.06,1)]:
    m=(R[:,0]>=lo)&(R[:,0]<hi)
    if m.sum(): print(f"  eef-milk z in [{lo},{hi}): n{m.sum()} open-cmd x median {np.median(R[m,2]):+.3f} success {R[m,4].mean():.2f}")
```