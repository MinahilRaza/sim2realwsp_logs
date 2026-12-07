HYPOTHESIS: The target gripper ramps about 3x slower, and the policy starts lifting/carrying before the fingers have closed, knocking the carton over. The arm output reads gripper width and velocity, but its implicit timing assumes the training finger speed.

The FK model reproduces eef_pos to 0.05 mm median (base (-0.5, -0.1, 0.912), grip site 0.2035 m along the flange z), so I can trust it. Next I'll convert every recorded action into the intended Cartesian eef displacement per step (J(q)·0.05·a[0:7]). Then I'll compare, for training and target, how intended vertical (dz) and toward-target-bin (dy) motion evolve against finger width around the grasp. The question is whether the policy waits for any width threshold in training: if lift-intent onset sits at a consistent width (e.g. ~0.06) in training, the target fingers reach that width long before contact, which would explain the premature lift.

```python
def jac_batch(q, eps=1e-5):
    p0,_=fk_batch(q,TOOL,BASE); J=np.zeros((q.shape[0],3,7))
    for i in range(7):
        qq=q.copy(); qq[:,i]+=eps; p,_=fk_batch(qq,TOOL,BASE); J[:,:,i]=(p-p0)/eps
    return J
def intended(O,A):
    E,T,_=O.shape; q=O[:,:,14:21].reshape(-1,7); J=jac_batch(q)
    dx=np.einsum('nij,nj->ni',J,0.05*A[:,:,:7].reshape(-1,7))
    return dx.reshape(E,T,3)
IX_tr=intended(O_tr,A_tr); IX_tg=intended(O_tg,A_tg)
W_tr=O_tr[:,:,60]-O_tr[:,:,61]; W_tg=O_tg[:,:,60]-O_tg[:,:,61]
# around first grasp in training
gf=tr['phase_first_step'][:,1]
rows=[]
for e in range(100):
    g=gf[e]
    if g<10: continue
    for k in range(-12,12):
        t=g+k; rows.append((k,W_tr[e,t],IX_tr[e,t,2]*1000,IX_tr[e,t,1]*1000,A_tr[e,t,7]))
df=pd.DataFrame(rows,columns=['k','w','dz_mm','dy_mm','a7'])
print(df.groupby('k').median().round(3).to_string())
```