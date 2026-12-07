HYPOTHESIS: The target cube is larger and much heavier. While carrying, its extra weight (≈0.069 lift units) and the input-reading effects of the bigger cube (net ≈0.031 lift deficit, mostly the wider finger reading) make the policy's height feedback (gain ≈0.15/cm) sag ~0.9 cm, so the cube ends at 0.837-0.85 instead of ~0.86.

E1s (anticipation scaled by 1.452 = (weight 0.0689 + net reading deficit 0.0312)/weight) adds +0.095 lift during the carry in both environments. The approach is untouched (mean |Δa| ≤ 0.0007), the gripper command is unchanged, extra clipping on joints 1/3/5 is ≤1%, and the predicted carry rise is 0.64 cm versus 0.44 cm for the weight-only E1. Because a constant feedforward does not change the loop gain, neither variant should introduce oscillation, unlike gain-based alternatives. Before committing, I want to make sure the gate will hold under conditions the 20 recorded episodes don't fully cover: other cube sizes, grasp offsets and orientations. Next, on target and training carry states, I will perturb gripper_to_cube (±1 cm in x, y, z, keeping cube_pos consistent), rotate the cube's yaw reading, and scale joint velocities ×2, and record the gate value (unit 125). I will do the same on approach states to check that it stays off. If the carry gate stays ≳0.9 and the approach gate ≲0.05 under all perturbations, the anticipation term is robust to situations beyond the recorded ones.

```python
def gate(O,Wn=W0o): return ((np.asarray(policy_forward(Wn,O)[4])[:,125])+1)/2
def yaw_rot(O,ang):
    X=O.copy(); qz=np.array([0,0,np.sin(ang/2),np.cos(ang/2)])
    x,y,z,w=X[:,3],X[:,4],X[:,5],X[:,6]; a,b,c,d=qz
    # q' = qz * q  (x,y,z,w convention)
    X[:,3]=d*x+a*w+b*z-c*y; X[:,4]=d*y-a*z+b*w+c*x; X[:,5]=d*z+a*y-b*x+c*w; X[:,6]=d*w-a*x-b*y-c*z
    return X
At_=tr['obs'].reshape(-1,60)[Pft.reshape(-1)==0]
tests=[('base',lambda O:O)]
for ax in range(3):
    for dv in [-0.01,0.01]:
        def f(O,ax=ax,dv=dv): X=O.copy(); X[:,7+ax]+=dv; X[:,ax]+=dv; return X
        tests.append((f'g2c[{ax}]{dv:+.2f}',f))
tests+= [('yaw+30deg',lambda O:yaw_rot(O,np.pi/6)),('yaw+45deg',lambda O:yaw_rot(O,np.pi/4)),('jointvel x2',lambda O:np.c_[O[:,:31],2*O[:,31:38],O[:,38:]]),
         ('fingers wider 5mm',lambda O:shift_fingers(O,-0.005)),('cube_z+5mm',lambda O:np.c_[O[:,:2],O[:,2:3]+0.005,O[:,3:]])]
rows=[]
for nm,f in tests:
    rows.append(dict(test=nm,carry_tg_mean=gate(f(Og_c)).mean(),carry_tg_p5=np.percentile(gate(f(Og_c)),5),carry_tr_mean=gate(f(Ot2)).mean(),
                     appr_tr_mean=gate(f(At_)).mean(),appr_tr_p99=np.percentile(gate(f(At_)),99)))
print(pd.DataFrame(rows).round(3).to_string(index=False))
```