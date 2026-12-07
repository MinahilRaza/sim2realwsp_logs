HYPOTHESIS: unknown

The target success rate is 55% (11/20) vs 94% in training, and even successful target episodes have lower returns (~300 vs ~370), suggesting the door opens later/slower in the target; failures have returns ~150, i.e. roughly the reach reward (≤125) plus some turn reward, so the gripper reaches the handle but the door never opens past 0.3 rad. I will now compare matched episodes step by step: initial observations (door_pos, handle_pos, joint_pos), and time series of hinge_qpos, handle_qpos, handle_to_eef distance, and the timing of events in training vs target. This should reveal whether the environment difference is in door placement, handle dynamics (e.g., needs more turning, a stiffer handle spring), hinge stiffness/friction, or the arm's actuation.

```python
np.set_printoptions(precision=4, suppress=True, linewidth=160)
O_tr, O_tg = tr['obs'], tg['obs']
A_tr, A_tg = tr['actions'], tg['actions']
# initial observation differences for matched episodes
d0 = O_tg[:, 0, :] - O_tr[:20, 0, :]
print('max abs init obs diff per field:')
for k, s in OBS_FIELDS.items():
    print(k, np.abs(d0[:, s]).max().round(5))
# event timing: first step hinge>0.3, first step handle_qpos>some thresholds, min dist
def events(O):
    hinge = O[:, :, 6]; handle = O[:, :, 13]; dist = np.linalg.norm(O[:, :, 10:13], axis=-1)
    out = []
    for e in range(O.shape[0]):
        t_open = np.argmax(hinge[e] > 0.3) if (hinge[e] > 0.3).any() else -1
        t_reach = np.argmax(dist[e] < 0.05) if (dist[e] < 0.05).any() else -1
        out.append((t_reach, t_open, hinge[e].max().round(3), handle[e].max().round(3), handle[e].min().round(3), hinge[e, -1].round(3), handle[e,-1].round(3)))
    return out
ev_tr = events(O_tr[:20]); ev_tg = events(O_tg)
print('ep | train: t_reach t_open maxhinge maxhandle minhandle finalhinge finalhandle | target same')
for e in range(20):
    print(e, ev_tr[e], ev_tg[e])
```