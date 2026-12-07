HYPOTHESIS: unknown. The recorded actions equal the policy output in both environments, so the change is in the physics/dynamics, not the action channel; it only matters strongly in some episodes.

The recorded actions match the policy's forward pass to ~3e-8 in both datasets. The t=1 action differences are therefore float-level jitter, not a transformation. Next I will find where trajectories diverge meaningfully (e.g. obs difference > 1e-3), along with the phase at that moment: distance to cube, gripper opening, cube height, contact. I will also summarise the per-episode course in both environments: time of first grasp, time of first lift, final cube z, and whether the cube was lifted then dropped. A divergence that starts consistently at grasp/lift would point to object or gripper physics (mass, friction, gripper force). One that starts during reach would point to arm dynamics.

```python
def summ(O, R, S):
    out=[]
    for i in range(O.shape[0]):
        cz = O[i,:,2]; d = np.linalg.norm(O[i,:,7:10],axis=1); g = O[i,:,56]-O[i,:,57]
        lift = np.where(cz>0.84)[0]; tl = lift[0] if len(lift) else -1
        grasp = np.where(R[i]>(1-np.tanh(10*d))/2.25+0.05)[0]  # reward includes grasp bonus
        tgp = grasp[0] if len(grasp) else -1
        out.append((i, tgp, tl, S[i].sum(), cz.max(), cz[-1], d[-1], g[-1]))
    return out
Rtr, Rtg = tr['rewards'], tg['rewards']
s1 = summ(Otr, Rtr, tr['is_success']); s2 = summ(Otg, Rtg, tg['is_success'])
print(' i | train: grasp_t lift_t n_lift maxz finz fin_d gripw || target: grasp_t lift_t n_lift maxz finz fin_d gripw | diverge_t(1e-3)')
for i in range(20):
    d = np.abs(Otr[i]-Otg[i]).max(axis=1); idx=np.where(d>1e-3)[0]; tdv = idx[0] if len(idx) else -1
    a=s1[i]; b=s2[i]
    print(f"{i:2d} | {a[1]:4d} {a[2]:4d} {a[3]:4d} {a[4]:.3f} {a[5]:.3f} {a[6]:.3f} {a[7]:.4f} || {b[1]:4d} {b[2]:4d} {b[3]:4d} {b[4]:.3f} {b[5]:.3f} {b[6]:.3f} {b[7]:.4f} | {tdv}")
```