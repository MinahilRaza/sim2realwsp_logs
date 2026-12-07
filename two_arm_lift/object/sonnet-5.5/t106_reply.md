HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle, so the outer finger lands on top of the bar (or the inner finger on the rim) about 5 cm inward. The policy then pushes down harder than outward and stays stuck. A secondary effect: it holds the pot about 2.8 cm lower than in training.

E4 keeps E3's function with fewer and less disruptive units:
- **Gate:** 0.000 in all training states, 0.96/0.89 in target stalls, 0.002 while lifted or held.
- **Stall forces** (down / out, mm/step): -4.0/+14.6 for robot0 and +0.5/+10.0 for robot1, against about -23/+16 and -19/+9 originally.
- **Hold:** raised +2.0/+2.2 cm.
- **Training action change:** grasp-phase change falls from 0.054 to 0.039 (approach 0.025, lifted 0.026).
- **Model:** target Pst 0.26/0.25 (original 0.29/0.36), no hovering.

This is my best candidate so far, so I'll save it now (all six tensors), copy it to /work/best_1 and record the state in the notes. Afterwards I'll compare it against the perception-based alternative and test how sensitive it is to amplitude and threshold.

```python
import os, shutil
for k_ in NAMES:
    save_edit(k_, WE4[k_].astype(load_original(k_).dtype))
cw_ = current_weights()
print('saved; max abs diff vs WE4:', max(np.abs(cw_[k_]-WE4[k_]).max() for k_ in NAMES), '| edited:', edited())
if os.path.exists('/work/best_1'): shutil.rmtree('/work/best_1')
shutil.copytree('/work/edited', '/work/best_1')
notes_add = """
## Runs 81-105 (approach failure mechanism & stall-recovery edit)
- Target failure split (run 91): 9/10 failures never lift (approach/stall), 1/10 lifts but holds at 9.7cm (seed 11); successes hold 10.4-15cm.
- Approach in bar frame: train path z~|inward| (45deg line, from (-7.2,+8.1)cm); target starts (-8.1,+4.9), same speeds -> stalls at t~20-25 (in -4.5,z+1.4).
- Joint1 preclip ~+3 during approach (saturated): additive drives <1 cannot change approach (earlier oracle added drive post-clip = invalid).
- Stalled states (rest, open, dxy>3, 0-3cm above handle_xpos): policy commands down -22/-18 mm/step vs out +15/+7 -> friction lock (outer finger on bar top).
- Policy gripper cmd depends on height only (close below ~+1cm above handle_xpos), not on radial alignment.
- r0 in TRAIN often holds the pot with open fingers 1.6cm above handle (lifted) -> gate must exclude lifted pot.
- Pot-bottom e = 2 pot_z - mean(handle z) - 0.81 (exact to 0.04cm both envs, size independent).
## Edit E4 (SAVED run 106, copy /work/best_1): B (cue-gated hold drive h0#7,h1#150 amps .42/.60 Jz) +
  band stall-recovery: h0 124/223 = tanh(400(h-0.01) - 400 e) [h=height above handle, e=pot bottom], h0 20/41 = tanh(400(0.035-h)),
  h1 71/224 = tanh(3(lo+hi+cue/0.78-2)) -> W2 adds UPS dir (stall-config pinv z-up, joint1 back + elbow) amps 1.5/1.2.
  Gate: train 0.000 everywhere; target stalled .96/.89; lifted/held .002. Stall cmd z/out: r0 -4.0/+14.6, r1 +0.5/+10.0 (orig -23/+16, -19/+9).
  Hold dh +2.0/+2.2cm. Train mean|da| .028 (grasp phase .039). Model TG Pst .26/.25 (orig .29/.36), no hover.
"""
with open('/work/notes.md','a') as f_: f_.write(notes_add)
print('notes updated')
```