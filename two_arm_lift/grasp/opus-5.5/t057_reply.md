HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 55 confirms that the recalibrated gated anticipation (F1g v2) behaves as intended. It adds +0.50 to a7 near the handle with open fingers in both environments, and exactly 0 while holding. The predicted share of episodes with robot0 closed by lift start rises from 30% to 92%, and late contacts drop from 84% to 4%. Early contacts are 15%, fewer than with the constant bias (20%). Retry open commands stay at 23% versus 27.5% originally, against 7.7% with the constant bias. Partial closing during the far approach does not increase (0.47 vs 0.45; this measure is high even for the original policy because of its own approach-phase commands).

I will now save F1g v2 (W2 row 7 at units 202 and 31, plus b2[7]) as the current best. I will back it up and record the findings in the notes. Next I will compare the alternatives F2 and F1g+F2 phase by phase.

```python
drop_edit('b2')
save_edit('W2', Wg2['W2']); save_edit('b2', Wg2['b2'])
print('edited:', edited())
chk={k:load(k) for k in NAMES}
print('max |loaded - Wg2|:', max(np.abs(chk[k]-Wg2[k]).max() for k in NAMES), '| changed W2 entries:', np.argwhere(np.abs(chk['W2']-W_orig['W2'])>0).tolist(), '| b2 delta:', (chk['b2']-W_orig['b2']).round(4))
os.makedirs('/work/best_1',exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f), '/work/best_1/'+f)
notes_add = """
## Runs 41-55 (anticipation fix)
- Run 45: during closing window with gap<0.05 & fingers moving, TRAIN arms drive DOWN (r0z -0.75, r1z -0.92 mm/step, regression model of eef disp on actions)
  but TARGET arms drive UP (+0.87, +0.78): arm/lift schedule has moved on while robot0's slow fingers lag. F2 (W0 cols 67,68 x1.9) brakes robot0 only (r0z -0.01) but robot1 keeps lifting (+0.66) -> asymmetric, tilt risk.
- Run 50: gripper ramp model: target needs +5 (gap .04) to +7 (gap .025-.03) extra steps to close. Median a7 pre-activation profile before onset: lead 6 steps <-> bias 0.49, 7 <-> 0.59. => anticipation offset 0.5.
- Run 46/48 (target gripper model run on 100 TRAIN trajectories): fingers closed (gap<.03) at robot0 lift start: orig 30% (train gripper 93%); +0.4 -> 90%, +0.5 -> 93%.
  Contact timing: orig late 84%; +0.5 late 4%, early 20%, median contact-lowest -1 step (= train reference).
- F1 const b2[7]+=0.5 kills weak re-open commands: retry opens when closed on nothing (target) 27.5% -> 7.7%.
- F1g (gated anticipation, CURRENT BEST, saved in /work/edited and /work/best_1): offset = 0.5*(z - m_c)/(m_o - m_c), z = mean(h1[202], h1[31]) (policy's own
  'not-yet-grasped' phase units, corr -0.68/-0.66 with gap), m_o = median z near handle pre-onset (-0.894), m_c = median z while holding (0.976).
  Implemented: W2[7,202] += -0.134, W2[7,31] += -0.134 (gain -0.267/2 each), b2[7] += 0.267*0.976.
  Effect: offset +0.50 near handle open, 0.00 hold, ~0 closed-on-nothing; closed@lift 92%, late 4%, early 15%, retry opens 23% (orig 27.5%), hold opens ~0.
"""
with open('/work/notes.md','a') as f: f.write(notes_add)
print(open('/work/notes.md').read()[-600:])
```