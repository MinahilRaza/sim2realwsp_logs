HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor). The policy's grasp is an open-loop motor programme (slow approach, plunge, close triggered by its own joint-velocity pattern, hand stopped by finger contact) whose depth does not depend on carton or hand height, so on the shorter carton it closes ~1 cm below the tapered top and gets only a weak gable pinch. Target successes come from a retry reflex that reopens when the fingers find nothing and the hand keeps falling.

Consistent counterfactual height shifts (eef_pos only, joint configuration via 6-D IK, or everything including relative carton position) change the intended vertical motion by less than 1 mm/step and the gripper pre-activation by ≤0.1 even for 4 cm. So the policy has almost no state-based height control near the grasp: grip depth is set by the timing of the plunge and close, and physically by where the fingers make contact. That rules out a simple "perceived height offset" fix on the input side, because it would have nearly no effect. Before choosing between strengthening the retry reflex, delaying the close, or adding a height-aware pathway, I need to know exactly what the retry reflex reads. I'll print per-step details for target seed 0 (steps 70-92, retry then success) and seed 1 (95-115, pinch then failure): finger width and speed, hand vertical velocity, joint-speed norm, gripper pre-activation. Then I'll run single-field substitution on the reflex step in seed 0 (step 79 vs 76) to find its trigger input.

```python
def detail(ob, e, t0, t1):
    X = ob[e,t0:t1]; po = preout(X)
    fw = X[:,O['gripper_qpos']][:,0]-X[:,O['gripper_qpos']][:,1]
    fv = X[:,O['gripper_qvel']][:,0]-X[:,O['gripper_qvel']][:,1]
    vz = np.concatenate([[np.nan],np.diff(X[:,O['eef_pos']][:,2])])*1000
    rows=[[t0+k, round(X[k,O['eef_pos']][2],3), round(vz[k],1), round(np.linalg.norm(X[k,O['joint_vel']]),3), round(np.linalg.norm(X[k,O['joint_acc']]),2), round(fw[k],4), round(fv[k],3), round(po[k,7],2), round(X[k,O['milk_pos']][2],3)] for k in range(t1-t0)]
    return pd.DataFrame(rows, columns=['t','ez','vz','|qd|','|qdd|','fw','fv','g_pre','mz'])
i0 = list(seeds).index(0); i1=list(seeds).index(1)
print('target seed 0'); print(detail(otg,i0,70,92).to_string(index=False))
print('target seed 1'); print(detail(otg,i1,94,114).to_string(index=False))
X1 = otg[i0,79:80]; X0_ = otg[i0,76:77]
b = preout(X1)[0,7]
print('seed0 step79 g_pre', round(b,2), {g: round(float(preout(np.where(np.isin(np.arange(64), np.arange(64)[O[g]]), X0_, X1))[0,7]-b),2) for g in groups})
```