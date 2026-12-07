HYPOTHESIS: The target cubes are larger and therefore heavier (≈1.5-1.7× the mass at the same density). Under the weak joint-impedance controller (each action unit ≈ 2.5 N·m), the arm holds the cube about 1 cm lower, so the cube hovers at the 0.84 m success threshold. Separately, the bigger cube makes the policy start closing the gripper too early or high during the approach.

Ep 10 (a failure) and ep 1 show grasps that are stable and hold the cube, but the eef settles ~1 cm lower than in training (ep 10: eef 0.850 vs 0.861, cube 0.839 → fail; ep 1: cube ~0.84 hovering at the threshold → "drops"). In ep 18 and ep 2 the policy commanded closing ~10 steps earlier, while the eef was still ~3.2 cm above the cube centre (training closes at ~2 cm), which caused a missed grasp. Because target_i = q_i + 0.05·a_i with kp = 50, the steady-state action directly measures the load torque (τ ≈ 2.5·a when q̇ ≈ 0). If the cube is heavier, steady-hold actions on the pitch joints (1, 3, 5) should be larger in the target than in training at similar poses. Next I will compute steady-hold actions and heights for both environments and the per-step cube height distribution during the hold. Larger hold actions in the target would confirm the weight effect. Equal actions with lower heights would point instead to a changed set point (an input-reading effect, e.g. finger-separation or cube_z inputs).

```python
def hold_stats(D, nE):
    rows=[]
    for e in range(nE):
        o=D['obs'][e]; a=D['actions'][e]
        qv=np.abs(o[:,31:38]).max(1)
        mask=(np.arange(500)>=200)&(o[:,2]>0.83)&(np.linalg.norm(o[:,7:10],axis=1)<0.03)&(qv<0.05)
        if mask.sum()<20: continue
        rows.append(dict(ep=e,n=mask.sum(),eefz=o[mask,47].mean(),cubez=o[mask,2].mean(),sep=(o[mask,56]-o[mask,57]).mean(),
                         **{f'a{j}':a[mask,j].mean() for j in range(8)}, **{f'q{j}':o[mask,10+j].mean() for j in [1,3,5]}))
    return pd.DataFrame(rows)
ht=hold_stats(tr,100); hg=hold_stats(tg,20)
print('TRAIN hold mean over eps'); print(ht.mean().round(4).to_string())
print('TARGET hold mean'); print(hg.mean().round(4).to_string())
print(hg.round(4).to_string())
print(ht[ht.ep<20].round(4).to_string())
```