HYPOTHESIS: The y-correction is weak because it has to be realised through the heavy base-side joints 0 and 2. They realise only 4–7% of a commanded step, against 17% for the light joints, and their y contributions largely cancel (+1.58 mm and −1.46 mm commanded, +0.22 and −0.19 mm realised). Joints 1 and 3 are saturated at a=+1 during the approach.

That explains why a_y of 0.2 mm/step per mm of g2c y turns into a realised closure of only about 1.8% per step. It also explains why the y error drifts upward early in the episode (episode 2: 10 → 19 mm) before it is corrected. The target's smaller lateral clearance then turns this slow loop into stalls. A fix has to raise the realised lateral gain without disturbing the x/z approach or the gripper. First I measure the policy's own sensitivity: finite-difference ∂a/∂gy, ±1 mm, on approach states. I convert it to realised y-velocity using the per-joint realised/commanded ratios, so I can see which joint outputs carry the lateral correction and which hidden units drive them.

```python
rho = np.array([0.072,0.08,0.044,0.175,0.122,0.139,0.137])   # realised/commanded per joint (train regression, approach)
def sens_gy(W, O, dg=1e-3):
    Op=O.copy(); Om=O.copy(); Op[...,8]+=dg; Om[...,8]-=dg
    return (policy_act(W,Op.reshape(-1,60))-policy_act(W,Om.reshape(-1,60)))/(2*dg)
# approach states (gripper open phase) in both envs
def mask_ap(A0, lo=3, hi=90):
    m=np.zeros(A0.shape[:2],bool); m[:,lo:hi]=True; return m&(A0[...,7]<0)
Sall=[]; 
for nm,O,A0,Jm in (('train',Otr,A0_tr,Jtr),('target',Otg,A0_tg,Jtg)):
    m = mask_ap(A0); Ob=O[m]; Jb=Jm[m]
    S = sens_gy(Wc, Ob)           # (n,8) d a_i / d gy   (per metre)
    # realised y velocity per metre of gy (m/step per m) from each joint
    Ry = 0.05*Jb[:,1,:]*rho       # (n,7) realised y per unit action
    contrib = Ry*S[:,:7]
    print(nm,'n',m.sum())
    print('  mean dA_i/dgy (per m):', np.round(S.mean(0),2))
    print('  mean realised-y contrib per joint (1/step):', np.round(contrib.mean(0),4), ' total', round(contrib.sum(1).mean(),4))
    print('  mean commanded-y contrib (J*0.05, no lag) total (1/step):', round((0.05*Jb[:,1,:]*S[:,:7]).sum(1).mean(),4))
    Sall.append(S)
```