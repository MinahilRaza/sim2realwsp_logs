HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error in the cube's world-y (finger-axis) position (off_f = −0.53 cm − 0.36·(cube_y − mean), residual sd only 0.13 cm), which left fingers landing on top of the wider cube whenever the cube sat far in +y.

This is a decisive finding: the lateral offset is not noise but a deterministic steady-state error — the policy moves only ~64 % of the way to the cube in y (and similarly in x, corr 0.88 with cube x), landing with |off_f| up to 1.6 cm for cubes at y ≈ +3 cm; all four target collisions and the colliding train episodes (1, 16, 42, 57, 65, 90) are the far-+y cubes. The principled fix is therefore in what the network reads: make it perceive the cube's lateral displacement from the workspace centre amplified (perceived = centre + k·(true − centre), consistently in cube_pos and gripper_to_cube) so that its own 64 % response lands on the cube. Before building it I must determine how the network's lateral command actually depends on its inputs (g2c y, cube y, eef y, joint angles) via counterfactual perturbations on descent states, and verify that the steady-state model (zero lateral command at the recorded settle offsets) holds.

```python
print('J shape', J.shape, 'Jp shape', Jp.shape)
def vlat(a):  # eef xyz velocity proxy from joint action (same Jacobian convention as vz)
    return (0.05*a[:,:7]) @ J.T if J.shape[0]==3 else (0.05*a[:,:7]) @ J
# descent states: 25 steps before onset, original policy
Od=[]; eps=[]
for i,t in zip(tr.ep, tr.t):
    Od.append(otr[i, int(t)-25:int(t)-5]); eps += [i]*20
Od=np.concatenate(Od); eps=np.array(eps)
a0 = act(Od); v0 = vlat(a0)
print('descent lateral vel proxy mean (x,y,z):', v0.mean(0).round(5), ' |vy| mean', np.abs(v0[:,1]).mean().round(5))
# counterfactual sensitivities: shift one input by +1 cm
def sens(idx_list, dv=0.01):
    O2=Od.copy()
    for idx in idx_list: O2[:,idx] += dv
    return (vlat(act(O2)) - v0)[:,:2].mean(0)
print('d(vx,vy) per +1cm on g2c_y (8):      ', sens([8]).round(5))
print('d(vx,vy) per +1cm on cube_y (1):     ', sens([1]).round(5))
print('d(vx,vy) per +1cm on cube_y+g2c_y:   ', sens([1,8]).round(5), '  (cube moved +y)')
print('d(vx,vy) per +1cm on eef_y (46):     ', sens([46]).round(5))
print('d(vx,vy) per +1cm eef_y, -1cm g2c_y: ', (lambda: (lambda O2: (vlat(act(O2))-v0)[:,:2].mean(0))(np.where(np.ones_like(Od,bool), Od + np.eye(60)[46]*0.01 - np.eye(60)[8]*0.01, Od)))().round(5), ' (gripper moved +y, joints fixed)')
print('d(vx,vy) per +1cm on g2c_x (7):      ', sens([7]).round(5))
print('d(vx,vy) per +1cm on cube_x (0):     ', sens([0]).round(5))
print('d(vx,vy) per +1cm on cube_x+g2c_x:   ', sens([0,7]).round(5))
# arm moved +1cm in y through joints (Jp[:,1]) with eef_y and g2c_y consistent
O2 = Od.copy(); dq = Jp[:,1]*0.01
O2[:,46]+=0.01; O2[:,8]-=0.01
for j in range(7):
    O2[:,10+j]+=dq[j]; O2[:,17+j]=np.cos(O2[:,10+j]); O2[:,24+j]=np.sin(O2[:,10+j])
print('d(vx,vy) arm moved +1cm y (joints+eef+g2c):', (vlat(act(O2))-v0)[:,:2].mean(0).round(5))
```