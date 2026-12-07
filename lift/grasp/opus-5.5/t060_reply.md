HYPOTHESIS: The target cube is about 3x heavier. It slides 2-3x faster in the grip and the arm sags. The policy's hold loop regulates the arm or gripper height and ignores the cube's position in the grip, so held cubes end near the 0.84 m threshold. Diagonal grasps slip out, which no weight edit can prevent.

`uz` is the commanded vertical displacement per step (0.05·a·Jz), and J is a fitted 3x7 Cartesian Jacobian. I can therefore build two counterfactuals on recorded held states. A "whole drop" lowers arm and cube together by δ: joints move by the minimum-norm dq from J, and eef z and cube z both fall by δ. A "slip" lowers the cube within the grip: cube z and g2c_z fall by δ, the arm is unchanged. I will also take each input separately (cube z only, g2c_z only, eef z only, joints only). I will report the slopes (mm/step of vertical command per mm of displacement) on held states of both environments. The hypothesis predicts a clearly positive restoring response to a whole drop and a near-zero response to a slip. The ratio between them gives the gain a slip-compensating edit must add.

```python
Jp=np.linalg.pinv(J)  # 7x3
def held_states(O,E,step=3):
    S=[]
    for i in E:
        X=O[i]; w=X[:,56]-X[:,57]; m=(X[:,2]>0.845)&(w>0.03)&(np.arange(500)>150)
        S.append(X[m][::step])
    return np.concatenate(S)
def perturb(S,kind,dlt):
    Sc=S.copy()
    if kind in ('drop','joints'):
        dq=Jp@np.array([0,0,-dlt]); Sc[:,10:17]+=dq; Sc[:,17:24]=np.cos(Sc[:,10:17]); Sc[:,24:31]=np.sin(Sc[:,10:17])
    if kind in ('drop','ez'): Sc[:,47]-=dlt
    if kind in ('drop','cz','slip'): Sc[:,2]-=dlt
    if kind in ('slip','g2c'): Sc[:,9]-=dlt
    return Sc
def slope(W,S,kind,dlt=0.003):
    up=uz(policy_act(W,perturb(S,kind,dlt))); dn=uz(policy_act(W,perturb(S,kind,-dlt)))
    return (up-dn)/(2*dlt)   # (m/step)/m of lowering
for nm,O,E in [('train',Otr,range(100)),('target',Otg,range(20))]:
    S=held_states(O,E); s=f"{nm} (n={len(S)}):"
    for kind in ['drop','slip','cz','g2c','ez','joints']:
        v=slope(Wor,S,kind); s+=f" {kind} {np.median(v):+.3f} [{np.percentile(v,25):+.2f},{np.percentile(v,75):+.2f}]"
    print(s)
print("dq for 1mm drop (rad):", np.round(Jp@np.array([0,0,-0.001]),5))
```