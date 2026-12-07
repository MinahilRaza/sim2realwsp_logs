HYPOTHESIS: The target handle is harder to turn (stiction plus a return spring), so first contact plays out differently. The policy then closes its fingers further and sits farther from the handle, and the narrow finger reading plus the larger handle offset make it output weak turning actions. The turn stalls and the handle springs back.

The counterfactual swaps show where the weak actions come from:
- Putting training-like gripper readings into target turning states roughly doubles the turning-action strength (0.40 → 0.87).
- Putting in training-like handle and door offsets raises it to 0.74.
- Velocities, joint angles, handle angle and eef pose barely matter (0.42-0.51).
- In reverse, putting target relative positions and gripper readings into training states drops strength from 1.46 to 0.90.

So the policy's drive to turn depends strongly on seeing its fingers open, which is what it saw in training (width about 0.065 m vs 0.02-0.04 m in the target). Next I need to know whether the narrower fingers come from the policy's own gripper commands (which would make it a policy feedback loop) or from contact physically pushing the fingers. I will rebuild the expected finger width from the gripper command history with a sign-integrating model, check that against the free-space data, and compare it with actual widths during turning in both environments. I will also save the findings to notes now.

```python
notes = """# Notes (door task, target env diagnosis)
## Findings (runs 41-48)
- success: train 94/100, target 2/20 (eps 1,19). Target eps fail: handle max ~0.75-1.08 rad (train 1.57), hinge ~0.02-0.04.
- Matched eps identical (obs+actions) until first contact with handle/door (steps 17-61, eef 0.03-0.12 m from handle). Free-space arm + gripper dynamics identical.
- At first contact: train handle moves (ep0 -> -0.06 rad) and hinge jiggles; target handle stays still (stiction), ep2 jumps after 8 steps.
- Target handle springs back when released: dhq -0.04/step (hq 0.05-0.3), -0.09 (0.3-0.7). Train ep11 handle stays at 0.78 (no spring back).
- Latch releases at handle 0.99 rad in both envs.
- Turning phase (hq .05-.95, hinge<.05): target dhq/step ~0.001 vs train 0.011-0.015; target dist 0.046 vs 0.018; width 0.02-0.05 vs 0.063; a0/a1 0.1-0.4 vs 0.7-0.99. Target successes look like train.
- Counterfactual swaps (target turning states, NN train ref): turn strength 0.40 -> gripper swap 0.87, rel pos swap 0.74, others <=0.51. Reverse: train 1.46 -> 0.90 with target rel+gripper.
=> policy turning drive depends on seeing open fingers / close handle.
## Edits
(none yet)
"""
open('/work/notes.md','w').write(notes)
# gripper model: is width driven by sign of command? Fit nothing - simulate integration with candidate speeds and compare in free space
def width(o): return o[:,:,gq][...,0]-o[:,:,gq][...,1]
wtr, wtg = width(otr), width(otg)
dw = np.diff(wtr,axis=1); c = atr[:,:-1,7]
for lo,hi in [(-1,-0.6),(-0.6,-0.2),(-0.2,-0.02),(0.02,0.2),(0.2,0.6),(0.6,1)]:
    s=(c>=lo)&(c<hi)&(wtr[:,:-1]>0.01)&(wtr[:,:-1]<0.07)
    print(f'train cmd[{lo},{hi}) dw/step median {np.median(dw[s]):+.5f} n {s.sum()}')
# relation width vs cumulative sign
for name,o,a in [('train',otr,atr),('target',otg,atg)]:
    cs = np.cumsum(np.sign(a[:,:,7]),axis=1)
    w = width(o)[:,1:]; m_ = turning_mask(o)[:,1:]
    print(name,'turning: corr(width, cumsign window20)', np.corrcoef(w[m_], (np.cumsum(np.sign(a[:,:,7]),axis=1)[:,:-1] - np.concatenate([np.zeros((o.shape[0],20)), cs[:,:-21]],1))[m_])[0,1].round(3),
          ' mean grip sign', np.sign(a[:,:-1,7])[m_].mean().round(3), ' asym>2mm', (np.abs(o[:,1:,gq].sum(-1))>0.002)[m_].mean().round(3))
```