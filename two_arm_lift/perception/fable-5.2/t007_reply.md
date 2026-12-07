HYPOTHESIS: The target environment corrupts only the pot-position measurement (constant +0.0098 m world-x bias and iid ≈3 mm per-axis noise, shared by pot_pos, handle0/1_xpos, gripper0/1_to_handle); the policy servos its grippers to the biased handle position, so robot0 closes about 1 cm off its handle and fails to get both pads on it, and the noise adds jitter on top.

Run 6 confirmed the noise persists for the whole episode (implied iid std 0.0031/0.0029/0.0031 m at t ≥ 300, versus 0.0002-0.0003 in training). The grasp-geometry test for bias persistence was inconclusive, because the offset while "grasped" is loosely constrained (std 1-2 cm in every local axis), so the evidence for the bias remains the pre-contact window (very tight: 0.0098 ± 0.0002, identical across 20 episodes). Now I want the failure mechanism at the level of behaviour: in failed target episodes that succeeded in training (seeds 7, 37, 43, 5), what does robot0 do — does it close its gripper at a displaced position, never close, or keep opening and re-closing? I will print matched time series (debiased gripper-to-handle offset, gripper command, finger opening, grasp flags, pot height) for these seeds in both environments. If robot0 closes at an x-offset of about 1 cm from where it closes in training, the bias mechanism is confirmed; if instead its gripper command chatters, the noise is the main culprit.

```python
def summarize(ep_tg, steps=(20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 400, 499)):
    s = tg_seed[ep_tg]; j = jm[ep_tg]
    print(f'=== seed {s}: train succ {int(tr["success"][j])}, target succ {int(tg["success"][ep_tg])} ===')
    for name, obs, act, ph, e, b in (('train', obs_tr, act_tr, tr['phases'], j, np.zeros(3)), ('target', obs_tg, act_tg, tg['phases'], ep_tg, bias)):
        o = obs[e].astype(np.float64)
        g0 = o[:, sl('gripper0_to_handle0')] - b
        g1 = o[:, sl('gripper1_to_handle1')] - b
        rows = []
        for t in steps:
            w = slice(max(0, t-2), min(500, t+3))   # 5-step average to suppress noise
            rows.append(dict(t=t, g0x=g0[w, 0].mean(), g0y=g0[w, 1].mean(), g0z=g0[w, 2].mean(), d0=np.linalg.norm(g0[w].mean(0)),
                             grip0=act[e, w, 7].mean(), f0=o[t, sl('robot0_gripper_qpos')][0] - o[t, sl('robot0_gripper_qpos')][1],
                             G0=int(ph[e, t, 2]),
                             g1x=g1[w, 0].mean(), g1y=g1[w, 1].mean(), g1z=g1[w, 2].mean(), d1=np.linalg.norm(g1[w].mean(0)),
                             grip1=act[e, w, 15].mean(), f1=o[t, sl('robot1_gripper_qpos')][0] - o[t, sl('robot1_gripper_qpos')][1],
                             G1=int(ph[e, t, 3]), potz=o[w, 2].mean(), yaw=np.degrees(2*np.arctan2(o[t, 5], o[t, 6]))))
        print(name); print(pd.DataFrame(rows).round(3).to_string(index=False))

for ep in (7, 18, 19):   # seeds 7, 37, 43
    summarize(ep)
```