HYPOTHESIS: The target carton is about 3.7 cm shorter, with its top near 0.925 m. The policy grasps with a learned "dip and close" whose trigger and depth are set by the arm's absolute height, mainly from the joint inputs, so in the target its dip bottom (≈0.936 m) is at or above the carton top and the fingers close on air or on the thin gable.

At grasp configurations, a +1 cm hand rise with fixed orientation corresponds to a fairly consistent joint change: Δq ≈ (-0.002, -0.028, +0.002, -0.014, -0.001, -0.014, -0.001) rad, with spreads of 0.001-0.004 rad, which supports a near-constant input shift during the grasp phase. The run then crashed because I overwrote the global DH parameter list D with a result array. I'll restore it, use another variable name, and finish the comparison for carry and place configurations and the R^T ẑ statistics.

```python
D=[0.333,0,0.316,0,0.384,0,0]
for name,Q in [('grasp',Qg),('carry',Qc),('place',Qp)]:
    DQ=np.array([dq_up(q) for q in Q])
    print(name, len(Q), 'dq per +1cm mean', np.round(DQ.mean(0),4), 'sd', np.round(DQ.std(0),4))
R=Rot.from_quat(tr['obs'][:,:,52:56].reshape(-1,4)).as_matrix()
rz=np.einsum('nji,j->ni',R,np.array([0,0,1.]))
print('R^T z mean',rz.mean(0).round(3),'sd',rz.std(0).round(3), 'max z comp', rz[:,2].max())
```