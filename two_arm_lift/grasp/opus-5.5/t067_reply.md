HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 65 confirms that the open-gated anticipation F1g is the best family. Mixing in the approach unit 17 never beats it, because it brings late contacts back (7-15%).

Among the F1g amplitudes:
- **0.35-0.4** leave 12-20% late contacts.
- **0.5** has the best overall share of on-time contacts (81%; 4% late, 15% early).
- **0.6** halves late contacts again (2%), closes all 20 target trajectories by lift start, and exactly matches the training twin's closing time (median lag 0 instead of 2). It costs 5% more early contacts.

So the proxies favour 0.5-0.6. The physics gave a required extra lead of 6-7 steps, which maps to 0.49-0.59 through the policy's median a7 ramp, so I will use the midpoint, 0.55 (about a 6.5-step lead), rather than pick by proxy.

I will save F1g at amplitude 0.55, verify that it changes only a7, and re-run the full check table and per-seed synchrony. I expect results between the 0.5 and 0.6 rows: late at most 4%, early about 17%, target lag about 1 step.

```python
Wbest,pb=gated_edit2([202,31],[1,1],amp=0.55)
print('gate levels/gain:', np.round(pb,3), '| W2[7,202],W2[7,31] delta:', (Wbest['W2'][7,[202,31]]-W_orig['W2'][7,[202,31]]).round(4), '| b2[7] delta', round(float(Wbest['b2'][7]-W_orig['b2'][7]),4))
r=evaluate(Wbest,'F1g amp 0.55'); r['early_dz_p10']=early_dz(Wbest)[0]; print(pd.DataFrame([r]).round(3).to_string())
save_edit('W2', Wbest['W2']); save_edit('b2', Wbest['b2'])
chk={k:load(k) for k in NAMES}; print('saved ok:', max(np.abs(chk[k]-Wbest[k]).max() for k in NAMES)==0, edited())
pa_b_tr=pre_out(Wbest,obs_tr); pa_b_tg=pre_out(Wbest,obs_tg)
print('max |change| of any non-a7 action (train, target):', np.abs(np.delete(np.clip(pa_b_tr,-1,1)-np.clip(base_tr['pa'],-1,1),7,axis=-1)).max(), np.abs(np.delete(np.clip(pa_b_tg,-1,1)-np.clip(base_tg['pa'],-1,1),7,axis=-1)).max())
tcb=t_closed_sim(Wbest,obs_tg,0.111,0.263)
print('seed: t_closed0 twin(train) / target orig / target edit, lift start')
print([(int(s),int(tcr[i]),int(tco[i]),int(tcb[i]),int(ls_tg[i])) for i,s in enumerate(seeds_tg)])
os.makedirs('/work/best_2',exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f), '/work/best_2/'+f)
with open('/work/notes.md','a') as f: f.write("""
## Runs 57-65
- F2 (vel x1.9) perturbs both arms in all phases (closing window |da| 0.15-0.17, hold 0.01); brakes robot0 only -> rejected. Lift gate per arm = own finger velocity (run 58 swaps): robot0 r0z +0.87->+0.13 when robot0 qvel set to train mean; robot1 +0.78->+0.33 with robot1 qvel. => arms coordinate via synchronous closing; fix should restore synchrony (F1g).
- Synchrony (run 59): t_closed0 - grasp1: train gripper -4, target orig +4, F1g -3 (train traj) / -1 (target traj).
- Constant pre-activation offset gives variable time lead: 'hover' episodes (21%; grip site 2.2 cm above handle, slow descent 0.7 mm/step) get lead 20+ steps -> early contact (dz -0.009 median); steep ramps (65,73,79,56) get only 2-4.
- Unit 17 ('actively approaching' unit) gate removes hover leads but kills lead in 25% of normal eps (late 32-37%) -> rejected. Mixes F1g+G17 not better.
- F1g amp: 0.35 late .20 | 0.4 late .12 early .11 | 0.5 late .04 early .15 good .81 | 0.6 late .02 early .20, target lag vs twin 0.
- CURRENT BEST (saved, /work/best_2): F1g amp 0.55 (lead ~6.5 steps = midpoint of physically required 6-7). 
""")
```