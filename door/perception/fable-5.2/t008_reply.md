HYPOTHESIS: The target environment's handle_pos sensor reads +1.0 cm too far along world x (constant in every episode and at every step) and adds white Gaussian noise of 3 mm std per axis; both errors pass unchanged into handle_to_eef_pos, so the policy aims 1 cm away from the real handle and fails to engage it in about a third of episodes.

Run 7 shows the arm responds to actions the same way in both environments during the early free-space steps (residuals match joint by joint), so I see no dynamics change; the larger later residuals follow from the trajectories and contacts diverging. The recorded actions are reproduced exactly by the policy on the recorded observations, so my forward pass is correct. The counterfactual passes show the bias is the dominant disturbance: removing only the noise still leaves an rms action error of 0.18 on joint 4 and 0.15 on the gripper, while removing only the bias leaves 0.06 and 0.05. The bias also shifts the gripper command by -0.14 on average, toward open. Now I want to see the failure mechanism itself, so I will tabulate per episode when the handle turns and the door opens, where the gripper ends up relative to the true handle, and compare failed target episodes with their matched training episodes.

```python
def summarize(O, handle_true, succ, ret, idx, tag):
    ee = fld(O, 'eef_pos').astype(np.float64)
    hq = fld(O, 'handle_qpos')[..., 0]; hg = fld(O, 'hinge_qpos')[..., 0]
    v = handle_true - ee; d = np.linalg.norm(v, axis=-1)
    rows = []
    for e in idx:
        t_turn = int(np.argmax(np.abs(hq[e]) > 0.5)) if (np.abs(hq[e]) > 0.5).any() else -1
        t_open = int(np.argmax(hg[e] > 0.3)) if (hg[e] > 0.3).any() else -1
        rows.append(dict(ep=e, succ=int(succ[e]), ret=round(float(ret[e]), 1), t_hq05=t_turn, t_open=t_open, hq_max=round(float(np.abs(hq[e]).max()), 2),
                         hq_end=round(float(hq[e, -1]), 2), hinge_end=round(float(hg[e, -1]), 3), d_min=round(float(d[e].min()), 3), d_end=round(float(d[e, -1]), 3),
                         vx_end=round(float(v[e, -1, 0]), 3), vy_end=round(float(v[e, -1, 1]), 3), vz_end=round(float(v[e, -1, 2]), 3), grip_end=round(float(O[e, -1, 60]), 3)))
    print(tag); print(pd.DataFrame(rows).to_string(index=False))
summarize(O_tg, pred_tg, tg['success'], tg['episode_return'], range(20), 'TARGET (v = true handle - eef)')
summarize(O_tr, pred_tr, tr['success'], tr['episode_return'], range(20), '\nTRAIN matched')
```