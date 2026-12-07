HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 98 resolves the pull-phase worry. The original policy's commands there are large (35-58 mm per step in hand space, because it is pushing against contacts), and the edited policy's command at the exactly displaced state differs by only 5-8 mm per step. In the early pull, V10's mismatch along the door normal, which is the pulling direction, is 0.25 mm per step against a command of -30, so the pull is preserved. The "-62 mm attractor" from run 97 was an artefact of the weak along-lever slope in that phase.

The same table again favours V10 in the phase that matters: the turn mismatch falls from 11.5 to 4.0 mm per step at mid-turn and from 10.1 to 3.8 in the late turn, and the early pull from 8.0 to 4.9. Approach, late pull and hold are the same for both.

One check remains before saving. The network servoes mainly on joint angles, so its actual resting point is the state where the virtual joint angles equal the habitual ones. I will construct that state for V10 and V4 (joints shifted by each variant's own mapping, with hand position, handle-relative vectors and hand orientation recomputed by forward kinematics) and compare the edited policy's action there with the original's at the habitual state. Both should give a small mismatch. If V10's is not larger than V4's, V10 is at least as self-consistent while resting nearer the intended pose, and I will save it.

```python
print(inspect.getsource(R_to_quat_batch)[:700]); print(inspect.getsource(quat_to_R_batch)[:500])

def joint_mapped_state(O, Aq, gv):
    dl_ = O @ L4.T + c4
    bb = dl_ @ w_b - 1.0
    q2 = O[:, 14:21] + dl_ @ Aq.T + bb[:, None] * gv[None, :]
    p0, R0 = fk_full(O[:, 14:21]); p1, R1 = fk_full(q2)
    dR = np.einsum('nij,nkj->nik', R1, R0)
    O2 = O.copy()
    O2[:, 14:21] = q2; O2[:, 21:28] = np.cos(q2); O2[:, 28:35] = np.sin(q2)
    E2 = O[:, 49:52] + (p1 - p0)
    O2[:, 49:52] = E2; O2[:, 10:13] = O[:, 3:6] - E2; O2[:, 7:10] = O[:, 0:3] - E2
    for sl_ in (slice(52, 56), slice(56, 60)):
        Rq = quat_to_R_batch(O[:, sl_]); O2[:, sl_] = R_to_quat_batch(np.einsum('nij,njk->nik', dR, Rq), O[:, sl_])
    return O2, p1 - p0

# sanity: quaternion round trip on unchanged rotation reproduces the recorded quaternions
chk = R_to_quat_batch(quat_to_R_batch(Oh[:200, 52:56]), Oh[:200, 52:56])
print('quat round-trip error:', float(np.abs(chk - Oh[:200, 52:56]).max()), '| fk(eef) vs obs eef error (mm):', float(np.abs(fk_full(Oh[:200, 14:21])[0] - Oh[:200, 49:52]).max() * 1e3))
rows = []
for nm, Wd, gv in (('V4', W_V4, np.zeros(7)), ('V10', W_V10, g_vec)):
    Ojm, dpj = joint_mapped_state(Oh, A_v4, gv)
    a_e = raw_out(Wd, Ojm)
    for tn, mk in tests.items():
        rows.append(dict(edit=nm, phase=tn, joint_rms=np.sqrt(((a_e - a_ref)[mk, :7] ** 2).mean()), grip_abs=np.abs((a_e - a_ref)[mk, 7]).mean(), along_mm=((dpj[mk] * lh_[mk]).sum(1)).mean() * 1e3))
df = pd.DataFrame(rows).pivot(index='phase', columns='edit', values=['joint_rms', 'grip_abs', 'along_mm']).loc[list(tests.keys())]
print(df.round(3).to_string())
```