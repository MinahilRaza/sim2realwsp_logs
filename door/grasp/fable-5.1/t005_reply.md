HYPOTHESIS: unknown (target doors open later and to smaller angles, and in some episodes the handle is not fully turned; suspect stiffer/heavier door or handle, or a grip that slips)

In the target, door opening is systematically delayed (t_open later in 15/18 comparable episodes) and final hinge angles are smaller (e.g. 0.271 vs 0.377 in ep 1, where the hinge peaked at 0.303 and then fell back), and in episodes 5 and 14 the handle is only turned to 0.20/0.91 rad instead of 1.57. This points to changed door/handle dynamics (a return force or more resistance) rather than a changed observation mapping. I will plot hinge, handle angle, gripper–handle distance, gripper opening and selected joint velocities over time for matched episodes to see where the trajectories deviate and whether the door drifts back when not pulled.

```python
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, axes = plt.subplots(5, 4, figsize=(22, 18))
for e in range(20):
    ax = axes[e//4, e%4]
    o1, o2 = tr['obs'][e], tg['obs'][e]
    ax.plot(o1[:,6], 'b-', label='hinge tr'); ax.plot(o2[:,6], 'r-', label='hinge tg')
    ax.plot(o1[:,13]/4, 'b--', label='handle/4 tr'); ax.plot(o2[:,13]/4, 'r--', label='handle/4 tg')
    ax.plot(np.linalg.norm(o1[:,10:13],axis=1), 'b:', label='dist tr'); ax.plot(np.linalg.norm(o2[:,10:13],axis=1), 'r:', label='dist tg')
    ax.plot(o1[:,60]*5, 'c-', lw=0.8, label='grip tr*5'); ax.plot(o2[:,60]*5, 'm-', lw=0.8, label='grip tg*5')
    ax.set_title(f'ep {e} tr={int(tr["success"][e])} tg={int(tg["success"][e])}')
    ax.set_ylim(-0.1, 0.6)
    if e==0: ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig('/work/phases.png', dpi=70)
# hinge behaviour after door opens: does it drift back?
for e in [0,1,3,8,10,16,18]:
    o2 = tg['obs'][e]; o1 = tr['obs'][e]
    print(e, 'tg hinge at 250,300,350,400,450,499:', np.round(o2[[250,300,350,400,450,499],6],3), ' tr:', np.round(o1[[250,300,350,400,450,499],6],3))
```