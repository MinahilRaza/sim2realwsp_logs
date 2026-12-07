HYPOTHESIS: Robot0's gripper is force-limited in the target environment (fingers about 1.8x slower). The policy gates robot0's lift on robot0's finger velocity, so the slower closing reads as "almost done": robot0 rises, its own momentum keeps it rising, and it leaves the handle before clamping. Grasps made this way are missed or off-centre and later slip under the weaker grip.

Candidate A does not change how often the gripper aborts during closing: robot0's command turns negative in 17-18% of target closing states, against 35% in training, under both the original and A. So abort behaviour is not where A acts. Seed 53 is mostly a misalignment case (robot0's grip site about 4.5 cm off in x/y, and also never within 5 cm in training). Even there, A lowers the premature lift at steps 28-30 (+0.77 → -0.17 and +1.55 → +0.98). So A acts on the lift trigger, as intended. To compare it with a fundamentally different fix, I will build a fallback: a hand-designed gate in repurposed units that pushes robot0's arm down along the lift direction whenever robot0's fingers are closing. For that I need units whose activation hardly varies across all recorded data (dead or saturated), so repurposing them costs nothing. I will update the notes and rank first- and second-layer units by how much they can influence the outputs.

```python
notes += """
- Free-space finger speed (m/step, p75): train r0 close .00343 open .00366; target r0 close .00197 open .00200 (flat cap) -> ratio 1.74/1.83; robot1 ratio 1.01 (control).
  => robot0 finger actuator force-limited (lower forcerange) in target: ~1.8x slower, weaker grip.
- Mechanism: policy's robot0 lift intent (regression of eef z-step on arm actions) is inhibited by robot0 finger VELOCITY input
  (sweep on train pre-lift states: L0 ~0 at v=-0.07 (train closing speed), +0.5..1 at v=-0.04 (target cap), +1.6..2 at v=0).
  Finger POSITION barely matters (2.0->2.46 mm/step open->closed). So slow target closing looks 'nearly done' -> robot0 rises before clamping
  -> handle missed (seeds 11,65,72: 40-62 mm rise during closure, gap ends 0.003) or off-centre grasp that later slips (56,73,79).
- Drops from >0.2m: train 1/100 (robot1 release); target 4/20, 3 are robot0 slips under a7>0.
- Candidate A: scale W0 cols 67,68 (robot0 finger qvel) by k=1.8 (+b0 correction). Exact equivalence to feeding 1.8x velocity (err 1e-7).
  Closing-window lift intent sums (target worst eps 11,65,72): orig +27..35 -> A +13..19 (open loop incl. momentum);
  with momentum frozen at window start A keeps L0<0 during closing for 56,65,72,79. Held-phase actions nearly unchanged (mean max dA 0.02).
  Side effect: approach-phase robot0 actions change (mean max 0.19-0.21) in both envs.
"""
open('/work/notes.md','w').write(notes)
# unit importance: layer0 activation std over all data, and downstream norm
allobs = np.concatenate([tr['obs'].reshape(-1,119)[::5], tg['obs'].reshape(-1,119)[::2]])
x,p0,h0,p1,h1,out = policy_forward(Worig, allobs)
std0=h0.std(0); std1=h1.std(0)
down0=np.linalg.norm(Worig['W1'],axis=0); down1=np.linalg.norm(Worig['W2'],axis=0)
imp0=std0*down0; imp1=std1*down1
o0=np.argsort(imp0); o1=np.argsort(imp1)
print('least important layer0 units', [(j, round(std0[j],4), round(np.abs(h0[:,j]).mean(),3)) for j in o0[:8]])
print('least important layer1 units', [(j, round(std1[j],4), round(np.abs(h1[:,j]).mean(),3)) for j in o1[:8]])
print('imp0 percentiles', np.percentile(imp0,[0,5,50]).round(4), ' imp1', np.percentile(imp1,[0,5,50]).round(4))
```