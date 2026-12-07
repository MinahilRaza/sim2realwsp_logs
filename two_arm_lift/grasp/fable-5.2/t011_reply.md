HYPOTHESIS: The policy uses robot0's finger velocity (robot0_gripper_qvel) as its "fingers still closing, do not lift yet" signal; in the target environment robot0's gripper slews at half rate, so that velocity is half as large, the wait signal is too weak, and robot0's arm starts lifting before handle0 is clamped.

Group patching on 96 training episodes: putting the waiting-state value of robot0_gripper_qvel into a lifting observation cuts robot0's commanded lift by 18.3 mm/step (from +27.6 towards the waiting level of -17.4), as much as robot0_joint_vel (-17.5, the arm's own motion feedback), while finger position contributes only -3.9 and everything else is below 1 except robot1_joint_vel (-7.4). So the lift gate reads the finger velocity, not the finger position. In target the closing velocity is 0.034 instead of 0.064 m/s, which explains the early lift. The natural test is a dose-response counterfactual on the recorded target observations: multiply the robot0 finger-velocity inputs by 1, 1.5, 2, 3 and see whether the premature lift command in the 10 steps before the close command saturates returns to the training waiting level at about ×2 (the physical speed ratio). I will also check what the same scaling does to robot1's lift command and to the gripper action itself.

```python
def scale_obs_qvel0(O, s):
    O2=O.copy(); O2[...,67:69]*=s; return O2
def aligned_idx(t0s, lo=-14, hi=8):
    return [(e, t0) for e,t0 in enumerate(t0s) if t0+lo>=0 and t0+hi<500 and t0>0 and t0<150]
idx=aligned_idx(full0_tg)
offs=np.arange(-14,8)
print('offset from full0 (target):', offs)
for s in (1.0,1.5,2.0,2.5,3.0):
    O2=scale_obs_qvel0(obs_tg,s)
    L=[]; G=[]; L1=[]
    for e,t0 in idx:
        out=raw_out(W,O2[e,t0-14:t0+8]); l0,l1=lift_from_out(out); L.append(l0); G.append(out[:,7]); L1.append(l1)
    print(f's={s}: lift0', np.mean(L,0).round(1)); print('        a7  ', np.mean(G,0).round(2)); print('        lift1', np.mean(L1,0).round(1))
# training reference aligned to full0 with same offsets, plus training finger velocity there
idx_tr=aligned_idx(full0_tr)
L=[];V=[]
for e,t0 in idx_tr:
    l0,_=lift_from_out(raw_out(W,obs_tr[e,t0-14:t0+8])); L.append(l0); V.append(obs_tr[e,t0-14:t0+8,67])
print('train lift0', np.mean(L,0).round(1)); print('train qvel0 finger1 (mm/s)', (np.mean(V,0)*1000).round(1))
V=[obs_tg[e,t0-14:t0+8,67] for e,t0 in idx]; print('target qvel0 finger1 (mm/s)', (np.mean(V,0)*1000).round(1))
```