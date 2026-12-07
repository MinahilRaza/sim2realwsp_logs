HYPOTHESIS: The target cube is roughly 3× heavier. Holding it needs ~3× the sustained upward command (commanded vertical offset 2.77 mm vs 0.91 mm in training), it slides lower in the fingers, and marginal grasps rotate or slip out. The policy holds a gripper height tuned for the light cube, so the cube's final margin above 0.84 m shrinks and some episodes fail.

The fitted local Jacobian (R² ≈ 0.98 in both environments) shows the held-phase action shift is a commanded Cartesian push up and forward (+1.8 mm z, +1.7 mm x per step). The policy's total sustained command during holds is 3.0× larger vertically (0.91→2.77 mm) and 3.5× larger forward in the target. This is the pattern of a larger payload weight acting through the arm's dynamics, as with a cube ~3× heavier than in training, though the absolute mass is uncertain. Before designing an edit I need to know what the policy reads to set its holding height. Is it the gripper height (eef_pos/joint angles), the cube height, or the gripper-to-cube offset? I will run counterfactual forward passes on recorded training hold states: shift cube z (and the consistent gripper_to_cube z) down by a few mm, or shift eef z alone. Then I will measure the change in the vertical command u_z = J_z·0.05·a. If lowering the cube relative to the gripper produces little extra lift (or even a downward "re-centre" drive), that explains why slip is not compensated and points to the input pathway to edit.

```python
Jz = J[2]; Jx=J[0]
def uz(Aact): return (Aact[...,:7]*0.05)@Jz
def ux(Aact): return (Aact[...,:7]*0.05)@Jx
# training hold states
H=[]
for i in range(100):
    m=np.where(Otr[i,200:,2]>0.845)[0]+200
    H.append(Otr[i,m])
H=np.concatenate(H); print('n hold states', len(H))
base = policy_act(W0,H); print('base uz mean %.5f ux %.5f a7 %.3f'%(uz(base).mean(), ux(base).mean(), base[:,7].mean()))
for dz in [-0.02,-0.01,-0.005,0.005,0.01]:
    Hc=H.copy(); Hc[:,2]+=dz; Hc[:,9]+=dz   # cube moves (g2c = cube - eef)
    a=policy_act(W0,Hc)
    He=H.copy(); He[:,47]+=dz; He[:,9]-=dz  # eef obs moves only
    b=policy_act(W0,He)
    Hj=H.copy(); Hj[:,9]+=dz   # only g2c z
    c=policy_act(W0,Hj)
    Hk=H.copy(); Hk[:,2]+=dz  # only cube z
    d_=policy_act(W0,Hk)
    print(f"dz {dz:+.3f}: cube+g2c -> duz {uz(a).mean()-uz(base).mean():+.5f} a7 {a[:,7].mean():.2f} | eef+g2c -> duz {uz(b).mean()-uz(base).mean():+.5f} | g2c only -> duz {uz(c).mean()-uz(base).mean():+.5f} | cube z only -> duz {uz(d_).mean()-uz(base).mean():+.5f}")
```