HYPOTHESIS: In the target the policy's dithering gripper command (a[7] toggles ±1 each step based on 2-step-stale finger state) opens the fingers more, so the handle slips in the grasp; the arm then has to move ~45% more per radian of handle rotation, which drives the posture out of distribution, where the policy reads the posture as "door opening" and withdraws joint-1 effort before latch release.

The onset window shows that for the same handle rotation (0→0.36 rad) the target arm moves joint 0 by 0.23 rad vs 0.16 rad in training and joint 2 by −0.157 vs −0.10, while the target's finger 2 position hovers at −0.025…−0.035 (partially open) instead of −0.037 (closed), and the gripper command flips between −1 and +1 every few steps. That points to a looser, slipping grip as the mechanism that converts the actuation change into a posture drift. I will now quantify the gripper loop: the amplitude and lag-1 autocorrelation of a[7] and gripper_qpos during the turn phase in both environments, and check what a[7] depends on (counterfactual on gripper_qpos/qvel), to decide whether a fix on the gripper pathway (e.g., biasing it to stay closed or damping the dithering) is justified.

```python
def turn_mask(O): return (O[:, :, 13] > 0.05) & (O[:, :, 13] < 1.0) & (O[:, :, 6] < 0.08)
mt_tr, mt_tg = turn_mask(O_tr), turn_mask(O_tg)
for nm, O, A, m in [('train', O_tr, A_tr, mt_tr), ('target', O_tg, A_tg, mt_tg)]:
    a7 = A[:, :, 7]; g1 = O[:, :, 61]; g0 = O[:, :, 60]
    # lag-1 autocorr within turn phase
    ac = []; amp = []; gm = []; gs = []
    for e in range(O.shape[0]):
        idx = np.where(m[e])[0]
        if len(idx) < 20: continue
        s = a7[e, idx]; ac.append(np.corrcoef(s[:-1], s[1:])[0, 1]); amp.append(np.abs(s).mean()); gm.append(g1[e, idx].mean()); gs.append(g0[e, idx].mean())
    print(f'{nm}: a7 lag1 autocorr {np.mean(ac):+.2f}, mean|a7| {np.mean(amp):.2f}, finger1 mean {np.mean(gs):.4f}, finger2 mean {np.mean(gm):.4f}, frac a7 saturated {(np.abs(a7[m])>0.99).mean():.2f}')
print('ep2 a7 train turn:', A_tr[2, 50:80, 7].round(1))
print('ep2 a7 target turn:', A_tg[2, 80:110, 7].round(1))
print('ep2 finger2 train:', O_tr[2, 50:80, 61].round(3))
print('ep2 finger2 target:', O_tg[2, 80:110, 61].round(3))
# what does a7 depend on? counterfactual: set gripper qpos/qvel to closed values
Ot = O_tg[mt_tg]; base = policy_act(W, Ot)[:, 7]
Oc = Ot.copy(); Oc[:, 60] = 0.04; Oc[:, 61] = -0.04; Oc[:, 62:64] = 0
print('target turn a7 mean base', base.mean().round(3), ' with fingers closed & still:', policy_act(W, Oc)[:, 7].mean().round(3))
Oc2 = Ot.copy(); Oc2[:, 62:64] = 0
print(' with qvel zeroed only:', policy_act(W, Oc2)[:, 7].mean().round(3))
```