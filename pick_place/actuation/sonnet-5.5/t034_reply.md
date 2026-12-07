HYPOTHESIS: the target differs from training by a 2-step action delay (arm and gripper) and a softer arm controller (kp about 20 against 50). That leaves the policy's velocity-gated gripper decisions misread and its arm and gripper feedback loops marginal, producing slow period-12 oscillations.

The broad check confirms the picture. With the original weights the local arm-loop radius over the target plant exceeds 1 at 76% of target states (mean 1.08), and at 51% of training-environment states. Reading velocity at 1.4x alone makes it worse (1.15, 89% above 1). Pairing it with an arm output scale of g=0.5 gives a mean of 0.93 (20% above 1 on target states, 7% on training states), and g=0.4 gives 0.88 (10% and 3%). Both keep the a7 gate fix (matched a7 sign disagreement 0.138 against 0.233; premature-close fractions 0.16, 0.07, 0.09 against 0.28, 0.14, 0.28). I will save the c=1.4, g=0.5 variant as a first checkpoint, since it keeps 82% of the arm drive. I will also write the notes file and keep a copy in /work/best_1. Then I will inspect the remaining differences (release, lift) before deciding between g=0.5 and g=0.4.

```python
import numpy as np, os, shutil
Wc = gain_arm(remap_inputs(*lead_map(1.4,0.0,None)), 0.5)
# check which tensors differ from the original
for k in NAMES:
    d=np.abs(Wc[k]-load_original(k)).max()
    print(k, 'max abs change', float(d))
for k in ['W0','b0','W2','b2']:
    save_edit(k, Wc[k])
print('edited tensors:', edited())
os.makedirs('/work/best_1',exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f),'/work/best_1/'+f)
notes = """# NOTES (running)
## Diagnosis
- Target env = same task but (1) ACTION DELAY of 2 control steps for arm AND gripper (joints first move at step 3 vs 1; finger width starts moving 2 steps later; state-space fit residual minimal at lag 2: 0.0094 vs ~0.024 other lags)
  and (2) softer arm joint controller: fitted v_next=0.625 v+0.767*u vs 0.479 v+1.489*u in train -> kp ~19-20 instead of 50 (critically damped), steady speed 0.71x, first-step response 0.5x.
- joint_acc obs == (v_t - v_{t-1})/dt exactly (corr ~1).
- Policy a7 = large +bias minus velocity gate (~-5 while arm moves, ~+5 when stopped): closes the gripper when the arm has slowed. In target v is ~0.56-0.71x -> gate weak -> premature close (|m2e| at first close 0.175 vs 0.121 train), knocks carton (ep2, ep16).
- Policy actions chatter with period 2 in train (benign); in target the delayed loop gives slow period~12 limit cycle in arm and a7. Smoothing vel/acc/finger-vel channels (not positional) removes >half the oscillation. Local loop radius with target plant (delay 2): >1 at 76% of target states (mean 1.08); train plant d=0 even more unstable (chatter at Nyquist, harmless).
- a7-width loop: Kw~100/m, finger plant delay 2 -> rho 0.97 period 13.9 (matches observed 12).
- Swap test on matched states (target obs vs matched train obs): swapping dynamic channels removes nearly all action discrepancy (arm .326->.055, a7 .467->.038).
## Edit candidate A (saved, /work/best_1): W0 columns of joint_vel & joint_acc x1.4 (+b0 mean correction) ; arm rows of W2,b2 x0.5.
 offline: matched a7 sign disagreement 0.233->0.138; premature close frac (dist .10-.13/.13-.17/.17-.25) .28/.14/.28 -> .16/.07/.09 (train ref .17/.10/.18); loop radius target states 1.08->0.93 (frac>1 0.76->0.20); arm drive 0.82x.
 Variants: c=1.4,g=0.4 radius 0.88 (10% >1) drive 0.73; c=1.4,g=1.0 radius 1.15 (worse!). Lead (anticipation tau>0) on velocity hurts matched metrics. Uniform down-scaling of v/acc changes slow a7 behaviour too much.
"""
open('/work/notes.md','w').write(notes)
print('saved')
```