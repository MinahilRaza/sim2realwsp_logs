HYPOTHESIS: The target cube is larger and much heavier. Its unanticipated weight is a stable extra load of δa ≈ [0, −0.093, −0.006, +0.048, 0, +0.046, −0.002] action units (lift-equivalent 0.069 ± 0.003 across episodes). The policy's proportional height feedback absorbs it by sagging ~0.9 cm, leaving the cube near or below the 0.84 m threshold.

The load estimate is very stable. Three model variants give the same vector, per-episode lift equivalents range 0.063-0.075, and the bootstrap 95% interval on joint 1 is [−0.094, −0.092]. The training carry residual is 0 under all variants, so δa is precisely the load beyond what the policy was trained to carry. Next I will build candidate edit E1, an anticipatory weight term gated by grasp-mode unit 125: W2[0:7,125] += δa/2 and b2[0:7] += δa/2. The joints then receive +δa·(h125+1)/2, which is ≈0 when the gripper is in approach mode (h ≈ −1) and ≈δa when carrying (h ≈ +1). I will evaluate it in memory before saving. The offline check: approach-phase arm and gripper actions must be essentially unchanged in both environments (mean |Δa| < 0.005). On-table close should get a partial term, carry ≈ δa. The policy's lift drive in target carry states should rise by ≈0.069, so the predicted equilibrium returns to training height.

```python
dA=np.array([0.,-0.093,-0.006,0.048,0.,0.046,-0.002])
W0o={k:load_original(k) for k in NAMES}
def make_E1(dA, unit=125):
    Wn={k:v.copy() for k,v in W0o.items()}
    Wn['W2'][0:7,unit]+=dA/2; Wn['b2'][0:7]+=dA/2
    return Wn
WE1=make_E1(dA)
print('W2[:,125] orig',W0o['W2'][:,125].round(3)); print('b2 orig',W0o['b2'].round(3))
def phase_eval(Wn, label):
    rows=[]
    for lab,D,nE,P in [('train',tr,100,Pft),('target',tg,20,Pfg)]:
        O=D['obs'][:nE].reshape(-1,60); a0=D['actions'][:nE].reshape(-1,8); a1=policy_act(Wn,O); p=P.reshape(-1)
        for k,nm in names.items():
            mm=p==k; da_=a1[mm]-a0[mm]
            rows.append(dict(edit=label,env=lab,phase=nm,n=mm.sum(),mean_abs_arm=np.abs(da_[:,:7]).mean(),max_abs_arm=np.abs(da_[:,:7]).max(),
                             dlift=(da_[:,:7]@Jz).mean(),grip_change=np.abs(da_[:,7]).mean()))
    return pd.DataFrame(rows)
print(phase_eval(WE1,'E1').round(4).to_string())
```