HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's ballistic approach closes at a height timed for the tall carton, so on the short carton the first touch comes at the top edge and tips or pinches it; far cartons, where the hand arrives steeply tilted, are hit hardest.

The final gate (C3: release about 1.7 cm below the estimated top, strength 10) behaves as designed on the recordings. On open-fingered target dive states the close fraction is 0 at 4.5 cm and above, 0.03 at 4.3 cm, 0.78 at 4.0 cm and 1.0 from 3.5 cm down. For the training carton it is 0.03 at 6.0 cm and 0.92 at 5.5 cm. In all ten failed target episodes it removes every close command before contact, and those commands had been issued at 7.5-14.3 cm above the origin. In the successful ones it lets a close through only from 3.6-4.1 cm down, which is where their working grasps started. Holds of a lifted carton are unchanged (0.880 to 0.885), holds near the floor change by about 1-2 points, and arm actions move by 0.005-0.02 on average. I will now save C3 as the submitted edit, keep a copy, verify the saved tensors reproduce the intended gate arithmetic exactly through the normalisation (including that no input is clipped), and update the notes.

```python
import shutil
for n in ('W0','b0','W1','b1','W2','b2'):
    save_edit(n, C3[n].astype(load_original(n).dtype))
Wsv = current_weights()
print('edited:', edited(), '| dtypes', {n: str(Wsv[n].dtype) for n in ('W0','b0','W1','b1','W2','b2')})
print('changed entries:', {n: int((Wsv[n]!=load_original(n)).sum()) for n in ('W0','b0','W1','b1','W2','b2')})
# gate arithmetic check on all recorded observations
x_, pre0_, h0_, pre1_, h1_, out_ = policy_forward(Wsv, S_all)
s_true = gate_s(S_all, 0.011)
print('layer-1 gate unit: max |pre0[229] - 250*s| = %.4f (s range %.3f..%.3f)'%(np.abs(pre0_[:,229]-250*s_true).max(), s_true.min(), s_true.max()))
print('layer-2 gate unit: max |h1[190] - tanh(1.5*(1+tanh(250 s)))| = %.5f'%np.abs(h1_[:,190]-np.tanh(1.5*(1+np.tanh(250*s_true)))).max())
print('normalised eef_z range %.2f..%.2f, milk_z range %.2f..%.2f, clip_obs'%(x_[:,51].min(), x_[:,51].max(), x_[:,9].min(), x_[:,9].max()), NORM.get('clip_obs') if isinstance(NORM, dict) else None)
print('W2[:,190] =', np.round(Wsv['W2'][:,190],3), '| W1[190] nonzero cols', np.nonzero(Wsv['W1'][190])[0], '| W1[:,229] nonzero rows', np.nonzero(Wsv['W1'][:,229])[0], '| W0[229] nonzero cols', np.nonzero(Wsv['W0'][229])[0])
out_c3 = raw_out(C3, S_all[:20000]); print('saved vs built outputs max diff %.2e'%np.abs(out_c3 - out_[:20000]).max())
os.makedirs('/work/best_2', exist_ok=True)
for f_ in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited', f_), os.path.join('/work/best_2', f_))
notes_add = """
## Runs 41-66 (after restart)
- Mechanism refined: approach is a ballistic forward+down glide in WORLD coordinates (matched seeds: same eef path, same dive/close step); close keyed on horizontal alignment+timing, not height. Displacing hand +-3 cm changes cmd dz by <1 mm/step -> no height reference to re-reference (cand A dynamic effect ~0.5 mm/step, useless).
- Train first touch at eef z 0.937 (1.9 cm below tall top 0.956); target top is 0.920 -> first close meets the top edge: pinch (gap 0.8 cm), fingers land on top and tip carton, or grasp too high and carton pivots out.
- Target separation: first touch site height above origin: successes <=0.040, failures >=0.044 (site below top: succ 1.7-3.0 cm, fail 0.1-1.4 cm). Main grasp height succ 0.027-0.043. Train grasp median 0.054 (2.1 cm below top), ok 0.045-0.065.
- Hand tilt at contact = f(carton position) (train R2 0.96, matched corr 1.00); train success falls with tilt (97% <30deg, 68% 40-50, 0/3 >50); target: 7/9 above 36deg fail. Far cartons hit hardest.
- Finger closing velocity drives the dive (cmd dz -6 static -> -19..-23 closing) and a sideways sweep. Open-finger dive on dive states: cmd dz -11..-19 at all heights 0.075..0.03, fwd cmd falls from +9 (1.5 cm short) to +2.6 (1.5 cm past); slower velocity readings -> more down, less forward. Open-finger lateral equilibrium is horizontally centred (gripper-frame +1.3..1.5 cm is roll projection).
- Hover after place with forced-open fingers: equilibrium shift 2.2-2.8 cm, stable (eigs <0), hand 14-27 cm from carton -> harmless. No start-bin condition added.
- Raw gripper output reaches +7.1 (+7.5 with open-finger readings) -> gate strength 6 too weak in stalled states -> c=10.
- Units 229 (h0) and 190 (h1) are rank 2 and 1 least important by mean-ablation (rms 0.017, 0.0135).
- FINAL (saved run 66, copy /work/best_2): C3 = cand_C(d0=0.011, c=10): release target h 0.040-0.043 (close frac 0 at >=0.045, 0.78 at 0.040, 1.0 <=0.035); train release 0.055-0.060. All 10 target failures: 0 pre-contact close steps allowed. Holds lifted unchanged; hold near floor -1..2 pts; arm |da| mean 0.005-0.02.
- Variants: C1 (d0 .0114,c 6, /work/best_1) release 0.042 but beaten by raw>6; C2 (d0 .008,c 10) release 0.044 (first touch would sit at the edge of success range) -> not used.
"""
open('/work/notes.md','a').write(notes_add)
print('notes updated; best_2 files', sorted(os.listdir('/work/best_2')))
```