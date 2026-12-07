HYPOTHESIS: In the target environment the handle does not turn fully (max 0.75–1.1 rad instead of 1.57 rad), so the latch is never released and the door cannot open; the first observable divergence is in joint accelerations, which points to changed handle dynamics (stiffer return spring / higher friction or damping on the handle joint) rather than a geometric change.

The result shows the initial states are identical, the policy reaches the handle (min distance 0.015–0.024 m, slightly worse than training's ~0.01 m), but handle_qpos saturates around 0.8–1.1 rad in 17/20 target episodes while training reaches π/2 in every successful episode. The hinge stays at ~0, consistent with a latch that needs the handle near 90° to release. The first obs difference is in joint_acc (idx 42–48) at the moment of handle contact, so the handle resists differently. Next I look at the time course of handle_qpos, gripper state and the arm/gripper actions during the turning phase in matched episodes, to see whether the handle stalls (policy pushes but handle doesn't move → stiffer handle), the gripper slips off (contact lost), or the policy gives up (changes action). If the arm keeps pushing yet handle_qpos plateaus, the "stiffer handle" explanation is confirmed; if the eef slides off the handle, it is a grip/contact problem.

```python
def phase_info(O, A, i, steps):
    print(f'--- ep{i} ---')
    for t in steps:
        o=O[i,t]; a=A[i,t]
        print(f't={t:3d} handle={o[13]:5.2f} hinge={o[6]:5.2f} dist={np.linalg.norm(o[10:13]):.3f} h2e={o[10:13].round(3)} grip={o[60]:.3f},{o[61]:.3f} a7={a[7]:+.2f} a06={a[:7].round(2)} jvel={np.abs(o[35:42]).max():.2f}')
steps=[0,20,40,60,80,100,120,150,200,250,300,400,499]
phase_info(Otr,Atr,2,steps); phase_info(Otg,Atg,2,steps)
# handle_qpos trajectory curve: when does it reach 0.5, 0.8, 1.0, 1.5 in train vs target
def tcross(x,th):
    idx=np.where(x>th)[0]; return idx[0] if len(idx) else -1
for i in range(20):
    print(i, 'TR cross .5/.8/1.0/1.5:', [tcross(Otr[i,:,13],th) for th in (.5,.8,1.0,1.5)], ' TG:', [tcross(Otg[i,:,13],th) for th in (.5,.8,1.0,1.5)], ' TG hinge>0.01 at', tcross(Otg[i,:,6],0.01), 'TR', tcross(Otr[i,:,6],0.01))
```