HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy closes the gripper on its plunge trigger regardless of the hand's gripper-frame height above the carton, so on the shorter carton the fingers close at its top edge; the saved veto (no closing while rel z > 4.0 cm with open fingers) makes contact land at ~2.5-3.7 cm in both environments, provided the hand keeps sinking with open fingers down to the threshold.

The fix is saved and backed up. Its main residual risk is whether the hand keeps descending with the fingers open from the plunge-onset height (rel z ≈ 0.05-0.085) down to 0.04; earlier synthetic tests showed a halved but persistent descent (median −2.4 mm/step). I will characterise this more carefully with the edited weights: build synthetic states from recorded plunge-onset observations (velocities plunge-like), lower the hand so that rel z spans 0.04-0.08 with fingers open, and tabulate the commanded descent and the j2/j4/j6 pattern per rel z bin — the key quantity is the fraction of states that still command descent (< −1 mm/step) at each height. I will also check the fallback: in approach-mode states (aligned, slow descent, fingers open) the edited policy should still descend slowly.

```python
Wc = current_weights()
def cmd_dz_batch(Wx, Oin):
    c = policy_act(Wx, Oin)
    return np.array([jac(Oin[k,14:21]) @ (0.0088*c[k,:7]) for k in range(len(Oin))]), c
# plunge-onset states (tc+1..tc+3) from training, fingers open, lowered by d to sweep rel z
P1 = grab(TR, tc_of, 1, 4)
print('synthetic plunge states (fingers open), by rel z bin after lowering: n, mean dz (mm/step), frac dz<-1mm, frac dz>+1mm, mean clipped j2/j4/j6, frac a7>0 (edited)')
allS = []
for d in [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03]:
    S = lower_hand(P1, d); allS.append(S)
allS = np.concatenate(allS)
dzS, cS = cmd_dz_batch(Wc, allS)
dz0S, c0S = cmd_dz_batch(W, allS)
rz = allS[:,2]
for lo, hi in [(0.03,0.04),(0.04,0.045),(0.045,0.05),(0.05,0.055),(0.055,0.06),(0.06,0.07),(0.07,0.09)]:
    m = (rz>=lo)&(rz<hi)
    if m.sum()==0: continue
    print(f'  relz [{lo:.3f},{hi:.3f}) n={m.sum():4d}: dz {1000*dzS[m,2].mean():+.2f} frac<-1 {(dzS[m,2]<-0.001).mean():.2f} frac>+1 {(dzS[m,2]>0.001).mean():.2f} | j2 {cS[m,1].mean():+.2f} j4 {cS[m,3].mean():+.2f} j6 {cS[m,5].mean():+.2f} | a7>0 {(cS[m,7]>0).mean():.2f} | orig-policy dz {1000*dz0S[m,2].mean():+.2f}')
# approach-mode fallback: recorded approach states tc-8..tc-1 (aligned, fingers open), edited vs original dz
Aap = grab(TR, tc_of, -8, 0)
dzA, cA = cmd_dz_batch(Wc, Aap); dzA0, _ = cmd_dz_batch(W, Aap)
print('approach (aligned, pre-plunge) states: dz edited %.2f mm/step vs orig %.2f; frac desc edited %.2f orig %.2f' % (1000*dzA[:,2].mean(), 1000*dzA0[:,2].mean(), (dzA[:,2]<0).mean(), (dzA0[:,2]<0).mean()))
```