HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy always descends at a fixed (saturated) rate while servoing horizontally toward the handle with a finite gain (~3–4.5 mm/step per cm), so when the handle is far it descends faster than it moves outward and in the target the fingertips land on the loop before the gripper is outside the bar.

The training policy field confirms there is no "wait until aligned" behaviour: intended vertical motion is −15 to −20 mm/step in every rel-out bin, and lift commands only appear when aligned (rel-out −1…5 cm, rel-up > −2 cm). The servo matrix shows horizontal proportional control on the relative vector (2.9 and 4.5 mm/step per cm in training), so the eef path slope (descent per cm outward) is set by the ratio of the fixed descent to this horizontal gain; the target needs roughly half the slope to clear the higher loop. A candidate cause-level edit is therefore to strengthen the horizontal servo (scale the horizontal components of the gripper-to-handle inputs in W0 by k≈2), which makes the arm travel outward faster relative to its descent while leaving the vertical and grasp logic intact. I now check feasibility: saturation of the arm joint actions in the approach, the intended out/up ratio in both environments, and how the ratio changes under k=1.5/2/3 on the pre-stall target states and training approach states.

```python
def sat_frac(a): return (np.abs(a)>0.99).mean()
print('saturation frac arm joints: target approach', sat_frac(base_a[:,0:7]), sat_frac(base_a[:,8:15]), ' train approach', sat_frac(a_tr[:,5:31,0:7]), sat_frac(a_tr[:,5:31,8:15]))
def frame_motion(Oset, mot, which):
    return np.array([ (lambda pot,h,v: (lambda ov: np.array([v@ov, v@np.array([-ov[1],ov[0],0]), v[2]]))((lambda d: d/np.linalg.norm(d))(np.array([h[0]-pot[0],h[1]-pot[1],0]))))(Oset[n,0:3], Oset[n,7:10] if which==0 else Oset[n,10:13], mot[n]) for n in range(len(Oset))])
# pre-stall target states: t=5..14
Opre=o_tg[:,5:15].reshape(-1,119)
def scaled_rel_W(k, cols):
    Wk={n:v.copy() for n,v in W.items()}; Wk['W0'][:,cols]*=k; return Wk
for name,Oset in [('target t5-14',Opre),('train t5-25',o_tr[:,5:26].reshape(-1,119))]:
    for k in [1.0,1.5,2.0,3.0]:
        Wk=scaled_rel_W(k,[13,14,16,17])
        ak=policy_act(Wk,Oset)
        for which in [0,1]:
            m=frame_motion(Oset,intended_batch(Oset,ak,which),which).mean(0)*1000
            print(f'{name} k={k}: arm{which} mean intended (out,side,up) mm/step {m.round(1)}  ratio up/out {m[2]/m[0]:.2f}  sat {sat_frac(ak[:,0:7] if which==0 else ak[:,8:15]):.2f}')
```