HYPOTHESIS: The target handle lever is shorter (about 105 mm instead of 150 mm, ending about 20 mm before the handle site) and lower on top, while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, the fingers no longer straddle and hook the lever, and the hand slides off before the latch releases.

Run 30 has two results. The clamped finger separation in target success episode 1 is 34.7 mm, like training (29-35 mm), so the lever's thickness along the door normal is probably unchanged; the shortening and the lower top are the changes (I had assumed a uniform 0.7 scale, which this corrects). More important for the fix, the composite virtual-hand edit keeps the command residual low in all yaw terciles (6-8 mm/step), but its along-lever attractor shift in the near-approach phase still varies with door yaw: -37, -44 and -56 mm for low, mid and high yaw. The turn phase is steady (-40 to -42 mm). An 11 mm over-shift at high yaw could stop the finger from passing the lever tip, so I need to know the source. I will decompose it in the near-approach phase by yaw tercile: exact joint restoration with the linearised shift isolates the yaw linearisation, and the exact shift with the composite Jacobian isolates the joint-angle approximation. I will also compare the exact joint displacement for an along-lever move with what the composite predicts, per tercile and per joint in units of each joint's input sigma.

```python
def sstar_generic(make_virtual, O, l, SGRID=np.array([-0.075, -0.06, -0.045, -0.03, -0.015, 0.0])):
    # make_virtual(Oc, O_orig, s) -> network input for the displaced true state Oc
    tw0, a0 = twist_net(W, O); vl = []; res = None
    for s in SGRID:
        Oc = cf_obs(O, s * l); J, _, _ = jac6(Oc[:, 14:21])
        a = policy_act(W, make_virtual(Oc, O, s)); tw = np.einsum('nij,nj->ni', J, 0.05 * a[:, :7])
        vl.append((((tw[:, :3] - tw0[:, :3]) * l).sum(1)).mean() * 1000)
        if abs(s + 0.045) < 1e-9: res = np.sqrt(((tw[:, :3] - tw0[:, :3]) ** 2).sum(1).mean()) * 1000
    vl = np.array(vl)
    return (np.interp(0.0, vl[::-1], SGRID[::-1]) * 1000 if (vl.max() > 0 and vl.min() < 0) else np.nan), res
GC = G_matrix_T6c()
def mv_exactJ_linshift(Oc, O, s):
    # joints restored exactly for a displacement of s along the lever *scaled to the 45mm shift* is not available for s != -45mm, so restore by exact IK of the linear shift
    dl = lin_shift(Oc, 1.0, 'secant'); Ov = Oc.copy()
    qv = ik_displace(Oc[:, 14:21], -dl)                                   # exact joint angles of the virtual hand (moved by -shift)
    Ov[:, 14:21] = qv; Ov[:, 21:28] = np.cos(qv); Ov[:, 28:35] = np.sin(qv)
    Ov[:, 10:13] += dl; Ov[:, 7:10] += dl; Ov[:, 49:52] -= dl
    return Ov
def mv_compJ_exactshift(lsel):
    def f(Oc, O, s):
        dl = -0.045 * lsel; return Oc + dl @ GC.T
    return f
def mv_exactJ_exactshift(lsel):
    def f(Oc, O, s):
        dl = -0.045 * lsel; Ov = Oc.copy(); qv = ik_displace(Oc[:, 14:21], -dl)
        Ov[:, 14:21] = qv; Ov[:, 21:28] = np.cos(qv); Ov[:, 28:35] = np.sin(qv)
        Ov[:, 10:13] += dl; Ov[:, 7:10] += dl; Ov[:, 49:52] -= dl
        return Ov
    return f
mask = phases2['near approach (0.02<d<0.10,|q|<0.05)'] & succ_mask
print('near approach, by yaw tercile: s* (mm) and residual (mm/step)')
for lo, hi in ((-0.13, -0.045), (-0.045, 0.045), (0.045, 0.13)):
    sel = sample_phase(mask & (ydev >= lo) & (ydev < hi), n=500); O = obs_tr[sel[:, 0], sel[:, 1]]
    l = lev_tr[sel[:, 0], sel[:, 1]]; uu = u_tr[sel[:, 0], sel[:, 1]]
    r1 = sstar_generic(mv_exactJ_exactshift(l), O, l); r2 = sstar_generic(mv_exactJ_linshift, O, l); r3 = sstar_generic(mv_compJ_exactshift(l), O, l)
    print(f'  yaw [{lo:+.3f},{hi:+.3f}): exact joints+exact shift s* {r1[0]:6.1f} res {r1[1]:4.1f} | exact joints+linear shift s* {r2[0]:6.1f} res {r2[1]:4.1f} | composite joints+exact shift s* {r3[0]:6.1f} res {r3[1]:4.1f}')
    # joint displacement for a 45 mm along-lever move: exact vs composite, in units of input sigma
    Jp_ = np.linalg.pinv(jac6(O[:, 14:21])[0])[:, :, :3]
    dq_exact = np.einsum('nij,nj->ni', Jp_, 0.045 * l); dq_comp = (0.045 * l) @ JCOMP.T
    print('       exact dq mean (sigma units):', np.round(dq_exact.mean(0) / sig[14:21], 2), '\n       composite dq mean         :', np.round(dq_comp.mean(0) / sig[14:21], 2),
          '\n       mean joint config          :', np.round(O[:, 14:21].mean(0), 2))
```