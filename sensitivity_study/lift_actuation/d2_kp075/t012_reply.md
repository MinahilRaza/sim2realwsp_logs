HYPOTHESIS: The target's 2-step action delay plus softer arm (kp ≈ 37.5 vs 50) makes the policy's arm loop gain too high. The resulting ~9-step limit cycle wobbles the approach, triggers the gripper at random heights and opens it during hold.

Run 11 failed because of my own bug. I named the candidate dictionary C and overwrote the kinematic regression coefficients. Nothing was concluded from it. I recompute the coefficients under the name CK with the same seed and data, redefine Jac to use them, and check the fit reproduces run 7 (rms ≤ 1e-4). Then I evaluate the candidate set as planned, kept small because it is a comparison of a few hand-chosen forms and not a search. The outcome that supports the path-preserving version is cos ≈ 1 with rho ≤ 1 in the target. Failure of every vel×1/s variant would say that the velocity scaling should be left alone.

```python
cand=dict(C)
rs=np.random.RandomState(0); idx=rs.choice(len(allO),15000,replace=False); S=allO[idx]; T=np.concatenate([S[:,45:48],S[:,48:52],S[:,52:56]],1)
CK=np.linalg.lstsq(feats(S[:,10:17]-q0),T,rcond=None)[0]
print('kin fit rms max',np.sqrt(((feats(S[:,10:17]-q0)@CK-T)**2).mean(0)).max())
def Jac(q):
    dq=q-q0; J=CK[1:8].copy().T; k=8
    for i,j in cwr(range(7),2):
        J[:,i]+=CK[k]*dq[j]; J[:,j]+=CK[k]*dq[i]; k+=1
    return J
print('J0 check',np.abs(Jac(q0)-J0).max())
for c,Wc in cand.items():
    print('%-20s'%c,scan2(Wc))
    print('     path s=.5: approach cos med %.3f p10 %.3f |v| %.2f vz %.2f vy %.2f'%cmp_path(Wc,.5,ap),'| grasp cos med %.3f p10 %.3f |v| %.2f vz %.2f vy %.2f'%cmp_path(Wc,.5,gr))
```