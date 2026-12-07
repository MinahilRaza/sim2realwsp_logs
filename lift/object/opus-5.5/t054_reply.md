HYPOTHESIS: The target cube is larger and much heavier. In carry, the extra payload torque makes the arm sag (~3.5 mm), and the network's reaction to the larger cube's finger and grasp readings lowers it a further ~5.5 mm (median). This leaves weak target episodes at the 0.84 m threshold. ep2 fails separately from an approach collision.

R_clo is rejected. In closed-on-nothing (regrasp) states it changes arm actions by a median 0.23–0.25 and lowers the gripper command (target a7 sign agreement 0.89). That alters failure-recovery behaviour I cannot verify. Its gain over E2 is nil: target 5th-percentile predicted final z 0.8439 vs 0.8440. So the choice is the gated feedforward strength:
- E1 (load only): predicted target min 0.8413.
- E2 (×1.45): min 0.8433.
- A larger scale that restores the training carry height: about ×2.6 for the ~9 mm median gap.

A stronger feedforward adds margin, but its risk is at grasp and lift-off: the gate turns on at first contact, and an extra upward push before the fingers squeeze could pull the grasp off. I will measure the policy's own joint-1/3/5 actions in a window around gate-on and lift-off, how often they are already near the ±1 clip, and how large the E1/E2/×2.6 increments are relative to them. I will also check what the gate-on-without-grasp states would receive. If the policy's own lift-phase actions are much larger than the increments and rarely saturated, a stronger scale is low-risk at lift-off. If the increments are comparable to the policy's own actions, I should stay with E1 or E2.

```python
for env, O, h, D_ in [('train', O_tr, h1tr, tr), ('target', O_tg, h1tg, tg)]:
    A_ = D_['actions']; rest = O[:,20,2]
    win = []
    for e in range(O.shape[0]):
        gate = np.where(h[e,20:,125] > 0)[0]
        if not len(gate): continue
        tg_ = gate[0]+20
        win.append(A_[e, tg_-3:tg_+12, :7])
    win = np.array(win)   # eps x 15 x 7
    pol = np.abs(win[:,:,[1,3,5]])
    print(f'{env}: around gate-on (t-3..t+11) |a| joints 1,3,5: median {np.median(pol,(0,1)).round(3)} p90 {np.percentile(pol,90,(0,1)).round(3)} | frac |a|>0.95: {np.mean(pol>0.95,(0,1)).round(3)}')
    print(f'   mean signed action j1,j3,j5 by step after gate:', np.round(win[:,:,[1,3,5]].mean(0)[::2],3).tolist())
    cr_ = (h[:,:,125] > 0.9) & (O[:,:,2] > 0.83)
    print(f'   carry |a| j1,j3,j5 median {np.median(np.abs(A_[cr_][:,[1,3,5]]),0).round(3)} p90 {np.percentile(np.abs(A_[cr_][:,[1,3,5]]),90,0).round(3)}')
for s_ in [1.0, s_fac, 2.6]:
    print(f'feedforward at h125=+1 with scale {s_:.2f}: j1 {s_*dA[1]:+.3f} j3 {s_*dA[3]:+.3f} j5 {s_*dA[5]:+.3f}')
```