HYPOTHESIS: The target cube is roughly 3× heavier and slides down in the fingers. The policy's holding loop regulates the gripper's height (strong eef_z feedback, about +2.2 mm/step upward command per cm of sag) but is blind to slip: a cube that drops relative to the fingers produces a net ~0 change in lift command. So the cube's margin above 0.84 m shrinks, and marginal grasps end below it.

The counterfactuals on 27,835 training hold states are clear. Lowering the gripper reading by 1 cm raises the vertical command by +2.16 mm/step. Lowering the cube by 1 cm (cube z and the consistent gripper-to-cube offset together) changes it by only −0.03 mm/step, because the cube_z pathway (+0.67) and the g2c_z pathway (−0.69) cancel. The policy therefore holds gripper height, not cube height. That was fine for a light cube that stayed put in the fingers, but not in the target, where the cube sits ~4.5 mm lower. Ep 6 does not fit pure gripper-height regulation: the policy held the gripper at 0.835 m, well below its usual 0.863 m, while pushing down. I will probe that state with counterfactual input swaps to find which inputs make the policy push down there. If it is the gripper-to-cube offset (re-centring on a cube held low), the same blind-to-slip pathway is responsible.

```python
S6 = Otg[6,150:240]; base6 = policy_act(W0,S6)
print('ep6 target base uz %.5f ux %.5f a1 %.2f a3 %.2f a5 %.2f'%(uz(base6).mean(), ux(base6).mean(), *base6[:,[1,3,5]].mean(0)))
# reference: training hold states of same episode
R6 = Otr[6,150:240]
groups = {k:OBS_FIELDS[k] for k in fields}
for k,sl in groups.items():
    Sc=S6.copy(); Sc[:,sl]=R6[:,sl]
    a=policy_act(W0,Sc)
    print(f"swap {k:20s} from train-hold -> uz {uz(a).mean():+.5f} ux {ux(a).mean():+.5f}")
# test: what if eef higher by 2.5cm (consistent obs not possible, just eef+g2c)
for dz in [0.01,0.02,0.03]:
    Sc=S6.copy(); Sc[:,47]+=dz; Sc[:,9]-=dz; a=policy_act(W0,Sc); print('eef obs +',dz,'uz',uz(a).mean().round(5))
print('ep6 target g2c mean', S6[:,7:10].mean(0).round(4), 'train-hold g2c', R6[:,7:10].mean(0).round(4))
```