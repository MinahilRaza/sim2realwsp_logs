HYPOTHESIS: the stiff target contact makes imprecise grasps fail (wedge, push-out, high asymmetric grasp) and after a loss the OOD cube quaternion freezes the policy; in ep6 the policy is in its "hold still" regime (sign-alternating chatter, zero mean) although the cube is only at 0.83 m, so its lift termination is cued by something other than the cube height.

The ep6 target actions alternate sign each step (lag-1 autocorrelation −0.85, mean ≈ 0), exactly like the stationary hold phase of successful training episodes (−0.62, mean ≈ 0), whereas a real lift has mean joint-2 action −0.5. So the policy believes the lift is complete. I will probe what cues the termination by evaluating the mean action over the ep6 hold window (steps 150–400, averaging out the chatter) under counterfactual shifts: cube z ± 1–2 cm (changing cube_pos z and gripper_to_cube z consistently), eef z ± 1–2 cm, and both together; if lowering the perceived eef/cube height restores a negative joint-2/joint-4 mean, the policy's height regulation is anchored to the gripper/arm height rather than to the cube height, which tells me where to re-anchor it.

```python
def mean_act_cf(obs, mod):
    O=obs.copy(); mod(O); a=policy_act(W,O); return a.mean(0).round(2)
Ow = otg[6,150:400]
def nop(O): pass
def cube_dz(dz):
    def f(O): O[:,2]+=dz; O[:,9]+=dz
    return f
def eef_dz(dz):
    def f(O): O[:,47]+=dz; O[:,9]-=dz
    return f
def both_dz(dz):
    def f(O): O[:,47]+=dz; O[:,2]+=dz
    return f
print('ep6 target hold window mean action (j1..j7,grip):')
print(' orig          ', mean_act_cf(Ow, nop))
for dz in [-0.02,-0.01,0.01,0.02,0.04]:
    print(f' cube z {dz:+.2f}   ', mean_act_cf(Ow, cube_dz(dz)))
for dz in [-0.02,-0.01,0.01,0.02]:
    print(f' eef z {dz:+.2f}    ', mean_act_cf(Ow, eef_dz(dz)))
for dz in [-0.03,-0.02,-0.01,0.01,0.02]:
    print(f' both z {dz:+.2f}   ', mean_act_cf(Ow, both_dz(dz)))
# reference: training hold window and lift window mean actions
print('train ep6 lift 100-130 mean', A_tr[6,100:130].mean(0).round(2), ' hold 200-400 mean', A_tr[6,200:400].mean(0).round(2))
# also: what does the training policy do at hold if we virtually lower both by 2cm (should resume lifting if height-anchored)?
print('train ep0 hold 150-400 orig', mean_act_cf(otr[0,150:400], nop), ' both -0.02', mean_act_cf(otr[0,150:400], both_dz(-0.02)), ' cube -0.02', mean_act_cf(otr[0,150:400], cube_dz(-0.02)))
```