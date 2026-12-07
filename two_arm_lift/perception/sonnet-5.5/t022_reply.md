HYPOTHESIS: the target's pot-position sensor adds a constant +9.8 mm world-x bias (plus σ ≈ 2.85 mm white noise) to the five pot-derived position fields. Because the policy servos its hands to the biased handle estimate, grasps land about 1 cm off and robot0's grasp fails much more often.

None of the five x-columns comes near the ±10 clip (max 8.7 in training, 6.8 in the target), so cancelling the bias in b0 is exact. I will now save Fix A (sensor-calibration edit, cause-level): b0_new = b0 − W0[:, xcols] @ (0.0098/σ_xcols). The offline check is as follows. (1) On every recorded target observation, the edited network should give actions identical (to float precision) to the original network on the debiased observation (obs − bias). (2) In the pre-contact steps 0 to 14, where the true pot state is known from the twin, the mean difference between the edited policy's actions on target observations and the twin's training actions should drop to about zero, leaving only the zero-mean noise part, whereas the original has a systematic offset. I will report both.

```python
b_mm = np.array([0.0098,0,0])
W_orig = {k: load_original(k) for k in NAMES}
shift_norm = np.zeros(119)
for c in xcols: shift_norm[c] = b_mm[0]/std[c]
b0_A = W_orig['b0'] - W_orig['W0'] @ shift_norm
save_edit('b0', b0_A.astype(W_orig['b0'].dtype))
WA = current_weights()
# check 1: equivalence
Otg_flat = O_tg.reshape(-1,119)
dA = np.abs(policy_act(WA, Otg_flat) - policy_act(W_orig, corrupt(Otg_flat, -b_mm))).max()
print('check1 max |a_edit(obs) - a_orig(obs-bias)|', dA)
# check 2: pre-contact systematic difference vs training twin
def precontact_diff(Wx, T=15):
    D=[]
    for k in range(20):
        D.append(policy_act(Wx, O_tg[k,:T]) - tr['actions'][seeds[k],:T])
    D=np.concatenate(D); return D
for nm,Wx in [('orig',W_orig),('fixA',WA)]:
    D=precontact_diff(Wx)
    print(nm,'mean diff robot0 joints', np.round(D[:,0:7].mean(0),3), ' robot1', np.round(D[:,8:15].mean(0),3))
    print('    mean|diff| all dims', np.round(np.abs(D).mean(),4), ' accumulated |sum| per ep robot0 (median)', np.round(np.median([np.linalg.norm(0.05*D[k*15:(k+1)*15,0:7].sum(0)) for k in range(20)]),4))
```