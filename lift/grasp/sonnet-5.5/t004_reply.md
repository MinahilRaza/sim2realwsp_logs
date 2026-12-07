HYPOTHESIS: the target environment differs only once the gripper touches or lifts the cube (around step 80-100), for example in cube mass, friction or gripper force, so the policy's grasp or lift sometimes fails to hold.

Trajectories agree to numerical precision until about step 80-100, which is when the gripper closes and the cube is lifted. The early difference is a tiny joint_acc deviation, which is what contact dynamics would produce. This suggests a changed cube or gripper property rather than an observation change. Next I'll look at cube height, gripper opening and gripper action over time in the failed target episodes against their training twins, to see what physically goes wrong.

```python
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
fail = [0,6,8,15,16,18]
fig, axs = plt.subplots(len(fail),4, figsize=(18,3*len(fail)))
for r,e in enumerate(fail):
    for env,(O,A,c) in {'tr':(O_tr,A_tr,'b'),'tg':(O_tg,A_tg,'r')}.items():
        axs[r,0].plot(O[e,:,2], c, label=env); axs[r,0].set_title(f'ep{e} cube z')
        axs[r,1].plot(O[e,:,56]-O[e,:,57], c); axs[r,1].set_title('finger gap (qpos56-57)')
        axs[r,2].plot(A[e,:,7], c); axs[r,2].set_title('grip action')
        axs[r,3].plot(np.linalg.norm(O[e,:,7:10],axis=1), c); axs[r,3].set_title('|g2c|')
    axs[r,0].set_xlim(0,300);axs[r,1].set_xlim(0,300);axs[r,2].set_xlim(0,300);axs[r,3].set_xlim(0,300)
plt.tight_layout(); plt.savefig('/work/fail_eps.png', dpi=60)
# numeric summary around 80-140 for ep 6
np.set_printoptions(linewidth=200, suppress=True)
for e in [6,15]:
    print('ep',e)
    for t in range(70,140,6):
        print(t, 'z tr/tg', O_tr[e,t,2].round(3), O_tg[e,t,2].round(3), 'gap', (O_tr[e,t,56]-O_tr[e,t,57]).round(4), (O_tg[e,t,56]-O_tg[e,t,57]).round(4),
              'ga', A_tr[e,t,7].round(2), A_tg[e,t,7].round(2), '|g2c|', np.linalg.norm(O_tr[e,t,7:10]).round(3), np.linalg.norm(O_tg[e,t,7:10]).round(3))
```