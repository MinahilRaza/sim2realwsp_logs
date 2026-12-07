HYPOTHESIS: The target carton is ~3.7 cm shorter (same width: resting centre z 0.8624 vs 0.8809, fallen-over z 0.8379 in both), so the policy must descend ~2-4 cm further before closing; it only partially compensates, and in failures it closes the gripper too high (at/above the carton top edge) or knocks the carton over while descending.

The resting carton centre is 1.85 cm lower in the target while the width (finger opening when grasped ≈ 0.02/-0.025 in both) and the fallen-over height (0.8379 in both) are unchanged, so the carton is shorter, not displaced or scaled uniformly. Successful target grasps happen with the grip site 2.7-3.8 cm above the centre (vs 4.5-6.6 cm in training), i.e. the policy does descend lower than in training but needs to be reliable at it; failing episodes show no grasp or very late grasps, and four end with the carton knocked over (z 0.838). I will now plot/inspect the time series of eef z, milk z, gripper command and the relative-position inputs for matched failing episodes (seeds 1, 4, 15, 35) against their training counterparts, to see exactly where the descent/closing diverges and whether the gripper closes before the hand is low enough.

```python
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axes = plt.subplots(5, 4, figsize=(22, 18))
for col, s in enumerate([1, 4, 15, 35]):
    i = list(seeds).index(s)
    o_tr = tr['obs'][s]; o_tg = tg['obs'][i]; a_tr = tr['actions'][s]; a_tg = tg['actions'][i]
    T = np.arange(500)
    ax = axes[0, col]; ax.plot(T, o_tr[:,51], 'b', label='eef z train'); ax.plot(T, o_tg[:,51], 'r', label='eef z target')
    ax.plot(T, o_tr[:,9], 'b--', label='milk z train'); ax.plot(T, o_tg[:,9], 'r--', label='milk z target'); ax.set_xlim(0,250); ax.set_title(f'seed {s}'); ax.legend(fontsize=7)
    ax = axes[1, col]; ax.plot(T, a_tr[:,7], 'b', label='grip act train'); ax.plot(T, a_tg[:,7], 'r', label='grip act target'); ax.plot(T, o_tr[:,60]*30, 'b:', label='qpos0 train x30'); ax.plot(T, o_tg[:,60]*30, 'r:'); ax.set_xlim(0,250); ax.legend(fontsize=7)
    ax = axes[2, col]; 
    for k,c in zip(range(3), ['g','m','k']):
        ax.plot(T, o_tr[:,k], c+'-', alpha=0.6); ax.plot(T, o_tg[:,k], c+'--')
    ax.set_xlim(0,250); ax.set_title('milk_to_eef_pos (solid train, dashed target) g=x m=y k=z')
    ax = axes[3, col]
    d_tr = np.linalg.norm(o_tr[:,49:51]-o_tr[:,7:9], axis=1); d_tg = np.linalg.norm(o_tg[:,49:51]-o_tg[:,7:9], axis=1)
    ax.plot(T, d_tr, 'b', label='xy dist eef-milk train'); ax.plot(T, d_tg, 'r', label='target'); ax.set_xlim(0,250); ax.legend(fontsize=7)
    ax = axes[4, col]
    ax.plot(T, tr['phases'][s].astype(int) @ (2**np.arange(6)), 'b'); ax.plot(T, tg['phases'][i].astype(int) @ (2**np.arange(6)), 'r'); ax.set_xlim(0,250); ax.set_title('phase bits')
plt.tight_layout(); plt.savefig('/work/fail_compare.png', dpi=80)
# numeric: eef z min in descent and step of gripper close command (a7 > 0) for all matched episodes
for i, s in enumerate(seeds):
    o_tr = tr['obs'][s]; o_tg = tg['obs'][i]; a_tr = tr['actions'][s]; a_tg = tg['actions'][i]
    c_tr = np.where(a_tr[:,7] > 0)[0]; c_tg = np.where(a_tg[:,7] > 0)[0]
    c_tr = c_tr[0] if len(c_tr) else -1; c_tg = c_tg[0] if len(c_tg) else -1
    print(f'seed {s:2d} | train close@{c_tr} eefz@close={o_tr[c_tr,51]:.4f} rel={o_tr[c_tr,51]-o_tr[c_tr,9]:.4f} xyd={np.linalg.norm(o_tr[c_tr,49:51]-o_tr[c_tr,7:9]):.4f} succ={tr["success"][s]} | target close@{c_tg} eefz@close={o_tg[c_tg,51]:.4f} rel={o_tg[c_tg,51]-o_tg[c_tg,9]:.4f} xyd={np.linalg.norm(o_tg[c_tg,49:51]-o_tg[c_tg,7:9]):.4f} succ={tg["success"][i]}')
```