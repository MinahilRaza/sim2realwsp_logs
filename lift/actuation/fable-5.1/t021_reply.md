HYPOTHESIS: the policy contains saturated (relay-like) velocity-feedback loops on the redundant joints 0/2/4/5/6; with the half-gain target plant these loops produce slow (period ≈8–15 steps), large (±0.09 rad/s) limit cycles instead of the training period-2 dither, and because a[7] is contaminated by those joint velocities the sign-integrating gripper gets runs of close votes too early in the descent and runs of open votes during the hold.

The hold-phase course confirms it: training shows a period-2 dither with a[7] always ≥0.1, whereas the target shows a 15-step cycle with joint-2/4/6 velocities swinging ±0.09 rad/s and a[7] dropping to −0.5 for 3–4 steps per cycle (the fingers never tighten: qpos stays at 0.029 vs 0.018 in training). Candidate fixes are (A) remove the policy's dependence on the velocities of the dithering joints (W0 columns 31+{0,2,4,5,6}), which kills the relay loops and the a[7] contamination at once, and (B) reduce the output gain of those joints (W2 rows) to shrink the cycle amplitude. I will now check (A) offline: how the arm actions for those joints look without velocity feedback (are they moderate functions of position error, or still saturated → position relay?), how a[7] behaves by height bin in both environments, and how the time course of target ep 0 would read under the edit; confirmation would be non-saturated a0/2/4/5/6, a[7] negative above the training close height, and a[7] positive throughout the hold.

```python
def zero_v(O, js=(0,2,4,5,6), s=0.0):
    Oc=O.copy(); Oc[:,[31+j for j in js]]*=s; return Oc
for lab,O in [('TRAIN descent',S_tr_d),('TARGET descent',S_tg_d),('TRAIN hold',S_tr_h),('TARGET hold',S_tg_h)]:
    a0=policy_act(W,O); a1=policy_act(W,zero_v(O))
    print(lab)
    print('  orig  frac |a_j|>0.9 per joint', (np.abs(a0[:,:7])>0.9).mean(0).round(2), 'mean|a|', np.abs(a0[:,:7]).mean(0).round(2))
    print('  zeroV frac |a_j|>0.9 per joint', (np.abs(a1[:,:7])>0.9).mean(0).round(2), 'mean|a|', np.abs(a1[:,:7]).mean(0).round(2))
    print('  a7: orig mean %.2f pos %.2f | zeroV mean %.2f pos %.2f'%(a0[:,7].mean(), (a0[:,7]>0).mean(), a1[:,7].mean(), (a1[:,7]>0).mean()))
# time course under zeroV for target ep0 descent and hold
for (t0,t1) in [(96,132),(220,244)]:
    O=tg['obs'][0,t0:t1]; a=policy_act(W,zero_v(O)); ao=tg['actions'][0,t0:t1]
    print('target ep0 steps %d-%d: a7 orig  '%(t0,t1), ao[:,7].round(2))
    print('                         a7 zeroV ', a[:,7].round(2))
    print('                         a2 orig  ', ao[:,2].round(2))
    print('                         a2 zeroV ', a[:,2].round(2))
    print('                         g2cz     ', O[:,9].round(3))
```