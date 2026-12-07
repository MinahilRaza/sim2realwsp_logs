HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error in the cube's world-y (finger-axis) position because its lateral command weights the arm's own absolute displacement (−0.042/cm) more than the cube's displacement (+0.027/cm), so the arm settles at 64 % of the way from an effective home (y ≈ −1.5 cm) to the cube and fingers land on top of the wider cube for far-+y cubes.

Compressing the perceived eef_y alone only reduces the settle slope from 0.39 to 0.245 (it carries −0.0096 of the −0.042/cm arm pull); the joints carry another −0.0085 and the remaining −0.024 is the relative g2c pathway that must stay. The constant +0.5 cm bias is not a home/cube blend (home eef y ≈ 0, zero-offset cube y ≈ −1.4 cm) so it is a separate learned bias. The principled version of the fix is to make the lateral-y control purely relative: remove the first-layer sensitivity to the absolute lateral-y position of the arm (eef_y column, and the joint-space direction that produces lateral-y eef motion, projected with the Jacobian row J[1,:] so that x/z and null-space joint responses are untouched) and optionally of the cube (cube_y). A pure relative controller settles at a cube-independent g2c_y, so the predictor should show slope ≈ 0 for V2 (and ≈ −0.17 overshoot for V1 which keeps cube_y). I now build these variants and score them with the settle predictor, then check hover (vz, a7, lateral restoring) and phase-wise action changes.

```python
print('J@Jp =\n', np.round(J@Jp,3))
# typical joint configuration at late descent (train) for linearising cos/sin lateral sensitivity
q_ref = Ol[:,10:17].mean(0)
def remove_abs_lateral(Wd_in, axis=1, use_eef=True, use_joints=True, use_cube=False, q_ref=q_ref, O_ref=None):
    """Make the network's lateral (axis: 0=x,1=y) control relative: remove first-layer response to absolute
    eef position along axis, to the joint-space direction Jp[:,axis] (via raw q columns, cos/sin linearised at q_ref),
    and optionally to the absolute cube position. Removed terms are replaced by their value at the reference state."""
    W0n = Wd_in['W0'].copy(); b0n = Wd_in['b0'].copy()
    ref = O_ref if O_ref is not None else Ol.mean(0)
    ie, ic = 45+axis, 0+axis
    if use_eef:
        b0n += W0n[:,ie]*(ref[ie]-mu[ie])/sd[ie]; W0n[:,ie] = 0.0
    if use_cube:
        b0n += W0n[:,ic]*(ref[ic]-mu[ic])/sd[ic]; W0n[:,ic] = 0.0
    if use_joints:
        # effective linearised weight on dq_j (per unit): Weff_ij
        Weff = np.stack([W0n[:,10+j]/sd[10+j] - W0n[:,17+j]*np.sin(q_ref[j])/sd[17+j] + W0n[:,24+j]*np.cos(q_ref[j])/sd[24+j] for j in range(7)],1)  # (256,7)
        c = Weff @ Jp[:,axis]                     # response to unit lateral displacement (256,)
        dW = np.outer(c, J[axis,:])               # (256,7): subtract c_i * J[axis,j] from Weff -> acts on raw q columns
        for j in range(7):
            W0n[:,10+j] -= dW[:,j]*sd[10+j]
            b0n += dW[:,j]*(ref[10+j]-mu[10+j])    # keep pre-activation unchanged at reference joint config
    return with_edit(W0n, b0n)
V1 = remove_abs_lateral(Wbase, 1, True, True, False)
V2 = remove_abs_lateral(Wbase, 1, True, True, True)
V3 = remove_abs_lateral(Wbase, 1, True, False, True)   # eef_y + cube_y only, joints kept
for Wd,lab in [(V1,'V1 rm eef_y+joint_y'),(V2,'V2 rm eef_y+joint_y+cube_y'),(V3,'V3 rm eef_y+cube_y')]:
    score_settle(Wd, lab)
# check residual sensitivities on descent states
for Wd,lab in [(Wbase,'base'),(V1,'V1'),(V2,'V2')]:
    f=lambda O: act_w(Wd,O); b_=vlat(f(Od))
    r_arm = (vlat(f(move_arm(Od,(0,0.01))))-b_)[:,1].mean(); 
    O2=Od.copy(); O2[:,1]+=0.01; O2[:,8]+=0.01; r_cube=(vlat(f(O2))-b_)[:,1].mean()
    O3=Od.copy(); O3[:,8]+=0.01; r_g2c=(vlat(f(O3))-b_)[:,1].mean()
    print('%-5s descent dvy per cm: arm %.4f cube %.4f g2c-only %.4f  ratio cube/arm %.2f' % (lab, r_arm, r_cube, r_g2c, -r_cube/r_arm))
```