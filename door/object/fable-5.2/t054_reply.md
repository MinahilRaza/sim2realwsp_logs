HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

All input-side variants beat the three alternatives clearly: at truly displaced states the handle-only relabel (T1), the second-layer steering vector (S1) and the output bias (B2) leave 10-20 mm/step command mismatch with gripper errors of 0.4-1.5 and attractor shifts that swing from -24 to -75 mm between phases, while V1/V3/V4 give 5-7 mm/step, gripper errors near 0.1 and attractor shifts of -43 to -47 mm in the approach. Among the input-side variants the two tests disagree in the turn and release phases: at exactly displaced, orientation-preserved states V4 shows 10-12 mm/step mismatch and a gripper bias of +0.46 where V3 shows 5-7 and +0.28, although V4 looked equal or better in the self-consistency test. The likely reason is hand orientation: a constant joint map also rotates the true hand slightly, so the self-consistent trajectory differs from the ideal one in orientation, and the network reads that through the joint angles. I will measure, for V1, V3 and V4, the rotation of the true hand relative to the habitual one along the self-consistent trajectory (angle and components about the lever, door normal and vertical), per phase. The variant with the smaller rotation in the approach and turn phases is the safer choice, because finger alignment with the lever is what makes the grasp work.

```python
def orient_dev(Aq, O, l, nn, Lm=L4, cm=c4):
    Ot, delta = true_state_from(O, Aq, Lm, cm)
    p1_, R1_ = fk_full(Ot[:, 14:21]); p0_, R0_ = fk_full(O[:, 14:21])
    dR = np.einsum('nij,nkj->nik', R1_, R0_)
    w = 0.5 * np.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], -1)   # rotation vector (small angle), world
    up = np.cross(l, nn)
    ang = np.degrees(np.arcsin(np.clip(np.linalg.norm(w, axis=1), 0, 1)))
    # finger-pad lateral displacement implied by the rotation: fingers ~ +-40 mm along the slide axis (eef y) and pads ~ at grip site
    return ang.mean(), ang.max(), np.degrees((w * l).sum(1).mean()), np.degrees((w * nn).sum(1).mean()), np.degrees((w * up).sum(1).mean()), np.degrees(np.abs(Ot[:, 14:21] - O[:, 14:21]).mean(0))
print(f"{'phase':34s} var | rot angle mean (max) deg | about lever / normal / up (deg) | mean |dq| per joint (deg)")
for tag, (O_, l_, n_) in SAMP.items():
    for cn_, Aq_ in [('V1', A_v1), ('V3', A_v3), ('V4', A_v4)]:
        a_m, a_x, wl, wn, wu, dqm = orient_dev(Aq_, O_, l_, n_)
        print(f"{tag:34s} {cn_:3s} | {a_m:5.2f} ({a_x:5.2f}) | {wl:+5.2f} {wn:+5.2f} {wu:+5.2f} | {np.round(dqm,1)}")
# reference: exact orientation-preserving IK joint change
for tag in ['near approach yaw tercile 1', 'turn (0.3<q<1.1,h<0.05)', 'hold (h>0.3)']:
    O_, l_, n_ = SAMP[tag]; qx = ik_displace(O_[:, 14:21], -0.045 * l_)
    print(f"exact IK {tag:30s} mean dq (deg): {np.round(np.degrees((qx - O_[:, 14:21]).mean(0)), 1)}  | V3: {np.round(np.degrees((true_state_from(O_, A_v3, L4, c4)[0][:, 14:21] - O_[:, 14:21]).mean(0)),1)} | V4: {np.round(np.degrees((true_state_from(O_, A_v4, L4, c4)[0][:, 14:21] - O_[:, 14:21]).mean(0)),1)}")
```