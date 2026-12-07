HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing that ends only near/at the bar, so with the raised rim the fingertips reach rim level ~12 steps earlier than in training while a finger is over the pot wall/handle loop, hooks on it, and the arm wedges.

With the sign conventions fixed the surrogate tracks the recorded arcs to ~1 cm over the first ~25 steps (free motion), which is enough to compare how candidate edits reshape the approach. Before using it I want a validated contact rule: using the hand orientation (eef_quat) I will compute the two finger positions at the recorded target stall points and express them in the handle frame (inward/along/up), to see what they rest on (the wall top at inward 85-95 mm, the loop side bars at along ±45 mm, or the bar itself). A consistent picture (e.g. one fingertip over the wall/rim or a side bar at rim height) gives me a geometric stall criterion to score surrogate arcs in both environments.

```python
def finger_positions(o, robot):
    qk = F[f'robot{robot}_eef_quat']; es = F[f'robot{robot}_eef_pos']; gs=F[f'robot{robot}_gripper_qpos']
    Rm = Rot.from_quat(o[qk]).as_matrix(); eef=o[es]
    # candidate finger axis: hand y axis; also report hand x axis
    yh = Rm[:,1]; xh = Rm[:,0]; zh = Rm[:,2]
    f1 = eef + o[gs][0]*yh; f2 = eef + o[gs][1]*yh
    return f1, f2, yh, xh, zh
def to_hf(o, robot, p):
    hs = F['handle0_xpos'] if robot==0 else F['handle1_xpos']; R=handle_frame(o,robot); return R@(p-o[hs])
# check at a training grasp: fingers should straddle the bar (one finger inward, one outward) when grasped
e=3; t=45; o=O_tr[e,t]; f1,f2,yh,xh,zh=finger_positions(o,0)
print('train ep3 t45 grasp: eef rel', np.round(rel_in_handle_frame(o,0)*1000,0), 'f1', np.round(to_hf(o,0,f1)*1000,0), 'f2', np.round(to_hf(o,0,f2)*1000,0), 'hand z axis (world)', np.round(zh,2), 'hand y in handle frame', np.round(handle_frame(o,0)@yh,2))
print('TARGET stall points: finger positions in handle frame (inward, along, up) mm')
stalls=[(0,0,21),(0,1,15),(3,1,26),(4,1,20),(7,1,13),(8,0,7),(9,0,45),(9,1,19),(10,1,26),(11,1,17),(2,0,18),(21,0,12),(22,0,7),(30,0,56)]
for k,r,t in stalls:
    o=O_tg[k,t]; f1,f2,yh,xh,zh=finger_positions(o,r)
    print(f'seed {seeds_tg[k]:2d} r{r} t={t:3d} eef {np.round(rel_in_handle_frame(o,r)*1000,0)} f1 {np.round(to_hf(o,r,f1)*1000,0)} f2 {np.round(to_hf(o,r,f2)*1000,0)} fq {np.round(o[F[f"robot{r}_gripper_qpos"]],3)} hand-y·inward {handle_frame(o,r)[0]@yh:+.2f}')
```