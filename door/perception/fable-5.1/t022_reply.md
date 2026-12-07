HYPOTHESIS: the target's handle-position observation carries a fixed world-frame +1.0 cm x bias plus 3 mm i.i.d. Gaussian noise; the bias moves the finger-opening point 1 cm toward the lever tip so the door-side finger hits the tip and the gripper jams; a first-layer bias shift that subtracts the sensor offset (plus a small noise safety margin) restores the training behaviour.

The noise is confirmed i.i.d. Gaussian (σ = 2.9–3.0 mm per axis, lag-1 autocorrelation −0.008, no cross-axis correlation, Shapiro p > 0.3), so the ~2.8 mm opening-point scatter estimate stands. Given the asymmetric physics (too little clearance → finger–lever collision and a 400-step jam; too much → only a few steps slower, never a failure in 100 training episodes up to 3.8 cm), I choose candidate B: compensate the measured 1.00 cm bias and add a 0.3 cm margin (≈1σ of the noise-induced scatter), i.e. shift the network's reading of raw channels 3 and 10 by −0.013 m via b0 ← b0 + W0·(shift/std). I now save it, verify the exact-equivalence property (edited policy on obs shifted by +1.3 cm equals the original on clean obs), report the predicted actions at the target failure states, and store a copy in /work/best_1.

```python
import shutil
shiftB = np.zeros(64); shiftB[3] = -0.013; shiftB[10] = -0.013
b0_B = load_original('b0') + load_original('W0') @ (shiftB/std)
save_edit('b0', b0_B)
WB = current_weights()
# exact equivalence check
Ob13 = O.copy(); Ob13[:,[3,10]] += 0.013
print("edited(obs+1.3cm) vs original(clean): max diff", np.abs(policy_act(WB,Ob13)-a_clean).max())
# behaviour at the recorded target opening windows of failing/delayed episodes
for e in [5,7,9,11,19,0,8,16]:
    to=int(st_tg.set_index('ep').loc[e,'t_fingers_open']); w=slice(max(0,to-12),to+1)
    a=policy_act(WB,o_tg[e,w]).mean(0); ao=tg['actions'][e,w].mean(0)
    print(f"ep{e}: a7 {ao[7]:+.2f}->{a[7]:+.2f}  a0 {ao[0]:+.2f}->{a[0]:+.2f}  a3 {ao[3]:+.2f}->{a[3]:+.2f}  a6 {ao[6]:+.2f}->{a[6]:+.2f}")
# only b0 edited; shapes ok
print("edited:", edited(), " b0 shape", load('b0').shape, " max|Δb0|", np.abs(load('b0')-load_original('b0')).max().round(3))
os.makedirs('/work/best_1', exist_ok=True)
for fn in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',fn), '/work/best_1/')
print(os.listdir('/work/best_1'))
with open('/work/notes.md','a') as fh: fh.write("\n## FINAL: candidate B saved (b0 shift, -0.013 m on raw channels 3 and 10). Copy in /work/best_1. Predicted target success ~90-95%.\n")
```