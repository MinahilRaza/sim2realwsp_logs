HYPOTHESIS: the stiff target contact punishes lateral imprecision at the descent (the policy dives at saturated vertical speed and arrives at z = 0.85 with a median 1.4 cm lateral offset; offsets > 1.5 cm on diagonally yawed cubes put a finger on the cube corner → wedge), and after a loss the OOD cube quaternion freezes the policy.

In training, wedges (cube tilted > 10° before the close) occurred in 9/100 first attempts, never for offsets ≤ 1 cm at z = 0.85 and in 28% of attempts with 1.5–2 cm offsets; with soft contact 5 of 9 still lifted, but in the target both wedges deadlocked. So a tighter lateral centring before the descent would remove a target-specific failure mode. To test whether amplifying the lateral-offset inputs (gripper_to_cube x,y, W0 columns 7–8) makes the policy correct more strongly in the right direction and close later (smaller actual offset), I first need an action→eef-displacement map; I will fit a linear data model Δeef ≈ B·a on training approach states (a model of the data, not of the weights), then compute the lateral eef command implied by the policy's action on approach states with offsets > 1 cm for input gains k = 1, 1.5, 2, and check the projection onto the offset direction and the change of the gripper sign.

```python
# linear data model: eef displacement over 4 steps vs action at t (approach phase, cube on table, open fingers)
X=[];Y=[]
for i in range(100):
    O=otr[i]; A=A_tr[i]
    for t in range(10,95):
        if O[t,2]<0.825 and (O[t,56]-O[t,57])>0.075:
            X.append(A[t,:7]); Y.append(O[t+4,45:48]-O[t,45:48])
X=np.array(X); Y=np.array(Y)
B,res,rk,sv = np.linalg.lstsq(np.c_[X,np.ones(len(X))], Y, rcond=None)
pred = np.c_[X,np.ones(len(X))]@B; r2 = 1-((Y-pred)**2).sum(0)/((Y-Y.mean(0))**2).sum(0)
print('R2 of linear action->deef model (x,y,z):', r2.round(2)); print('B (rows j1..j7,bias; cols x,y,z):'); print(B.round(4))
def lateral_cmd(Wd, O):
    a = policy_act(Wd, O); return (np.c_[a[:,:7],np.ones(len(a))]@B)[:,:2], a
def scale_cols(cols, k):
    Wd = {n: load_original(n).copy() for n in ['W0','b0','W1','b1','W2','b2']}
    for c in cols: Wd['W0'][:,c]*=k
    return Wd
# approach states with lateral offset>1cm and eef z in [0.84,0.90]
m = ontable & openf & (np.linalg.norm(Otr[:,7:9],axis=1)>0.01) & (Otr[:,47]>0.84) & (Otr[:,47]<0.90)
idx = np.where(m)[0]; Os = Otr[idx]; off = Os[:,7:9]; u = off/np.linalg.norm(off,axis=1,keepdims=True)
for k in [1.0,1.5,2.0,3.0]:
    Wd = scale_cols([7,8],k); lc,a = lateral_cmd(Wd, Os)
    proj = (lc*u).sum(1)  # positive = moving toward the cube
    print(f'k={k}: n={len(idx)} lateral cmd toward cube: mean {proj.mean()*1000:.2f} mm/4steps, frac positive {(proj>0).mean():.2f}; vertical cmd mean {((np.c_[a[:,:7],np.ones(len(a))]@B)[:,2]).mean()*1000:.1f} mm; P(a_grip>0) {(a[:,7]>0).mean():.3f}; mean|a| arm {np.abs(a[:,:7]).mean():.2f}')
```