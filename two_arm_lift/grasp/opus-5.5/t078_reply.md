HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 76 confirms that the two-term anticipation behaves as designed in both environments. It edits only W2[7,17] (+0.102), W2[7,31] and W2[7,202] (-0.094 each) and b2[7] (+0.284), and no action other than a7 changes on any recorded state. The offset it adds to a7 is:
- **near the handle before onset:** median +0.50 (training), +0.36 (target);
- **hover windows:** +0.34 (p90 0.37);
- **active approach windows:** +0.49;
- **holding:** 0.00;
- **closed on nothing:** about 0.

It also lowers robot0's open commands while grasped before the lift, from 10% to 4% in training and from 18% to 11% in the target, which keeps the fresh grasp closed.

I will save this as the current best (backed up to /work/best_3) and update the notes. Then I check whether anything else differs in the target after the grasp. For seeds 56, 73 and 79, which lift and then fail, I look at how the pot is lost: whether the policy commands an open, or the fingers slip while closed.

If the drops happen while a7 stays positive (slip), they come from the poor initial grasp that the anticipation addresses. If they come from open commands, the hold phase needs a separate look.

```python
save_edit('W2', Wc['W2']); save_edit('b2', Wc['b2'])
chk={k:load(k) for k in NAMES}; print('saved ok:', max(np.abs(chk[k]-Wc[k]).max() for k in NAMES)==0, edited())
os.makedirs('/work/best_3',exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f), '/work/best_3/'+f)
with open('/work/notes.md','a') as f: f.write("""
## Runs 66-76
- Hover risk confirmed: retries rarely succeed (target 1/5, train 1/3 episodes with full close on nothing). Early close in hover makes policy descend SLOWER (run 72: vertical -1.0 -> -0.6 mm/step), so F1g 0.55 would close ~2 cm above handle in hover successes seeds 1,5,6.
- No dead units; network gap perception smooth/context dependent (run 71) -> pre-shape aperture idea dropped. F2 does not reduce away-from-handle drive (run 69) -> rejected.
- Amplitude trade-off (run 73/74): hover-high contacts 14% up to amp 0.4, 33% at 0.45, 52% at 0.55; late 12% at 0.4, 3% at 0.55.
- CURRENT BEST (run 75/76, saved, /work/best_3): two-term anticipation = F1g amp 0.35 (units 202,31, open gate) + unit 17 ('actively approaching') amp 0.2,
  each calibrated to 0 at hold-state median. W2[7,17]+=0.1024, W2[7,31]+=-0.0936, W2[7,202]+=-0.0936, b2[7]+=0.2836.
  Offsets: active approach +0.49-0.5 (= physics lead 6 steps), hover +0.34, hold 0, closed-on-nothing ~0. Proxies (target gripper model on 100 train traj): late 11.6%, early 8.4%, good 80%,
  hover-high 14%, normal-high 7.8%; target seeds 1/6 dz -0.004/-0.005 (safe), 65 closes 3 steps before lift, 79 1 before, 56 1 after. Only a7 changes.
""")
for s in [56,73,79,68,11]:
    i=int(np.where(seeds_tg==s)[0][0]); pb=pot_bottom(obs_tg[i]); 
    up=np.where(pb>0.02)[0]
    if not len(up): print(s,'never lifted'); continue
    t_up=up[0]; peak=t_up+int(np.argmax(pb[t_up:])); drop=[t for t in range(peak,499) if pb[t]<0.02]
    td=drop[0] if drop else None
    print(f'seed {s}: first lift>2cm {t_up}, peak {pb[peak]:.3f} at {peak}, drop below 2cm at {td}, final pot height {pb[-1]:+.3f}')
    if td:
        w=range(max(td-12,0),td+3,2)
        print('   t  :',list(w)); print('   a7 :',[round(float(act_tg[i,t,7]),2) for t in w]); print('   gap:',[round(float(gap(obs_tg[i,t])),3) for t in w])
        print('   g0 :',[int(ph_tg[i,t,2]) for t in w],' g1:',[int(ph_tg[i,t,3]) for t in w]); print('   a15:',[round(float(act_tg[i,t,15]),2) for t in w])
        tilt=[np.degrees(np.arccos(np.clip(1-2*(obs_tg[i,t,3]**2+obs_tg[i,t,4]**2),-1,1))) for t in w]; print('   tilt:',np.round(tilt,1))
```