HYPOTHESIS: The target pot is ~20% larger, so the handle, rim and wall are 2.8 cm higher and 1.4 cm further out. The policy's approach is largely feedforward: it descends on a schedule that does not read handle height, and its outward motion is coupled to descent. In the target it therefore reaches rim level ~10 steps earlier (step 13 vs 24), while still ~5 cm inward of the bar, and the inner finger lands on the rim.

Run 54 refutes "perceived translation" as a fix. Even an ideal, exact IK-based translation of each robot's perceived state by −Δ leaves the target crossing at out ≈ −5.3 cm / step 13-14, and the jam-risk share at 0.65-0.76 (none: 0.67-0.79). The policy's position feedback is weak relative to its feedforward drive, and realized motion is only ~16% of the commanded offset per step, so a 1.4-2.8 cm perceptual shift changes the path by only millimetres before contact. Run 40 also suggests that merely slowing the descent does not help, because outward motion stalls too.

I need to know what actually drives the approach motion. Candidates are momentum-like feedback through joint velocities, a clock-like signal such as the opening gripper (qpos goes 0.02→0.04 over ~15 steps), or the relative g2h vector. So I will measure the commanded-motion sensitivity to Cartesian-consistent joint-velocity perturbations, gripper qpos/qvel and joint_acc, in approach states. A strong positive velocity gain would mean the descent is a self-sustaining "ballistic" pattern; a strong gripper-qpos gain would mean a timer.

```python
def pert3(O, r, kind, d):
    O = O.copy()
    if kind == 'jvel':   # Cartesian velocity perturbation d (m/s) -> joint vel
        q = O[:, cs[r][0]]; J = jac6(q, r)
        dqd = np.einsum('nij,nj->ni', np.linalg.pinv(J), np.concatenate([d, np.zeros_like(d)],1))
        O[:, sl('robot%d_joint_vel'%r)] += dqd
    elif kind == 'jacc':
        q = O[:, cs[r][0]]; J = jac6(q, r)
        dqd = np.einsum('nij,nj->ni', np.linalg.pinv(J), np.concatenate([d, np.zeros_like(d)],1))
        O[:, sl('robot%d_joint_acc'%r)] += dqd
    return O
for name, O in [('TARGET fail 5-40', Ofail), ('TRAIN 5-30', Otrap)]:
    for r in (0,1):
        res = gains2(Wo, O, r, ['jvel','jacc'], eps=0.01, fn=pert3)
        print(f"== {name} robot{r} (per m/s): ", {k: (np.round(v[0],3).tolist(), np.round(v[1],1).tolist()) for k,v in res.items()})
        # gripper qpos (both fingers symmetric) and qvel
        for fld, eps in [('gripper_qpos', 0.002), ('gripper_qvel', 0.01)]:
            sgn = np.array([1,-1])
            Op = O.copy(); Op[:, sl('robot%d_%s'%(r,fld))] += eps*sgn; Om = O.copy(); Om[:, sl('robot%d_%s'%(r,fld))] -= eps*sgn
            vp, gp = cmdv(Wo, Op, r); vm, gm = cmdv(Wo, Om, r); ax = potaxes(O, r)
            dv = np.median(np.einsum('naj,nj->na', ax, (vp-vm)/(2*eps)), 0); dg = np.median((gp-gm)/(2*eps))
            print(f"     {fld}: dv(out,lat,up)/d = {np.round(dv,3)} (per m or m/s), dgrip {dg:.1f};  typical change 0->0.02: dv {np.round(dv*0.02*1000,2)} mm/step")
# how big is commanded velocity during approach and the realized eef speed
v_tr = cmdv(Wo, Otrap, 0)[0]; print("typical commanded |v| train r0 (mm/step)", np.round(np.median(np.abs(np.einsum('naj,nj->na', potaxes(Otrap,0), v_tr)),0)*1000,2))
```