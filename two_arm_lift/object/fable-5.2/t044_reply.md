HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's timed, saturated shoulder descent then lands the open gripper on the rim or bar top before it is horizontally aligned and stalls there, and its absolute hold height leaves a thinner lift margin.

Run 43 gave me the signatures: `aligned_twin(obsA, ep_idx, r, frac, dz_extra)` builds a counterfactual state with robot r moved toward its touchdown posture at the same height, and `free_rollout` and `touchdown` are the contact-free predictor and yardstick. To build an alignment-reading direction I need to know which synthetic state sets from run 40 still exist (probably OA, OB, OBB, OH, OMH, MIS, O_up, O_dn) and what each contains. This run prints their shapes and, per robot, the handle-frame gripper-to-handle offset and joint speed, so I can identify the misaligned-hovering and aligned-hovering sets without guessing. I will then form per-robot class-mean differences (misaligned minus aligned twin of that robot only) and measure their contrast and overlap. If no set has clearly separated horizontal offsets, I will rebuild the classes from the recorded early states with `aligned_twin`.

```python
def desc(name):
    X = globals()[name]
    if not isinstance(X, np.ndarray):
        print(name, type(X), (X.keys() if isinstance(X, dict) else (len(X) if hasattr(X,'__len__') else X))); return
    print(name, X.shape, X.dtype, end=' ')
    if X.ndim >= 2 and X.shape[-1] == 119:
        Xf = X.reshape(-1, 119)
        for r in (0, 1):
            gl_ = g2h_local(Xf, r)
            v_ = np.linalg.norm(Xf[:, F[f'robot{r}_joint_vel']], axis=1)
            print(f'| r{r} g2h_local med {np.round(np.median(gl_,0)*1000,0)} mm, horiz |.| med {np.median(np.linalg.norm(gl_[:,:2],axis=1))*1000:.0f}, eef z med {np.median(Xf[:,56+50*r]):.3f}, |qvel| med {np.median(v_):.2f}', end=' ')
    print()
for n in ['OA','OB','OBB','OH','OMH','MIS','O_up','O_dn','oAup','O','o_test','teacher_obs','EPI','ts_early','early','rec_a','rec_b','rec','m_early','m_close','m_app','m_grasp','m_lift','m_hold','m_mid','m_td','m_post','mref','mref_c2','gam','gam0','gam_t','DB','DQ_REF','QREF','TIP','KAPPA']:
    if n in globals(): desc(n)
print(inspect.getsource(g2h_local))
```