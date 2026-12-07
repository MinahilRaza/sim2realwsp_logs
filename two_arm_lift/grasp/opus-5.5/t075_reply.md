HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 73 quantifies the amplitude trade-off.
- **Hover episodes:** the original a7 is not a flat plateau (median -0.35, p90 +0.15). The share of hover episodes predicted to make contact more than 1.2 cm above the handle rises with amplitude: about 10% at 0.2, 14% from 0.3 to 0.4, 33% at 0.45 and 52% at 0.55.
- **Late contacts:** they fall from 84% (original) to 46% at 0.2, 26% at 0.3, 12% at 0.4, 6% at 0.45 and 3% at 0.55.

A crude risk weighting (late contact about 0.4 failure probability, from the target's late- vs on-time grasp success; a high contact about 0.6, given retries rarely work; hover episodes about 21%) gives about 0.12 at 0.3, 0.064 at 0.4, 0.067 at 0.45 and 0.079 at 0.55, against about 0.34 for the original. So the optimum is flat around 0.4-0.45.

Before choosing, I will look at the recorded target episodes themselves. For amplitudes of 0.35-0.55 I print, per seed, the modelled contact step relative to the recorded lift start and the handle-relative height at contact. Seeds 1, 5 and 6 are hover successes that must stay intact; seeds 65, 72, 73, 79 and 56 are steep-ramp failures that need lead. The amplitude that keeps 1, 5 and 6 above dz -0.012 while making most failures close before lift start is the one to keep.

```python
print('seed succ lift | ' + ' | '.join(f'amp {a}: t_c-lift  dz_c' for a in [0.0,0.35,0.4,0.45,0.55]))
res_amp={}
for a in [0.0,0.35,0.4,0.45,0.55]:
    W=W_orig if a==0 else gated_edit2([202,31],[1,1],amp=a)[0]
    gs=sim_gripper(W,obs_tg,0.111,0.263)[0]; res_amp[a]=(first_below(gs,0.03,5), first_below(gs,0.025,5))
for i,s in enumerate(seeds_tg):
    parts=[]
    for a in [0.0,0.35,0.4,0.45,0.55]:
        t30,t25=res_amp[a][i][0] if False else (res_amp[a][0][i],res_amp[a][1][i])
        parts.append(f'{t30-ls_tg[i]:+4d}  {obs_tg[i,t25,15]:+.3f}' if t25>=0 else '  na')
    print(f'{s:3d}  {tg["success"][i]:d}  {ls_tg[i]:4d} | '+' | '.join(parts))
```