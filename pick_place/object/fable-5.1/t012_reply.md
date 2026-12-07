HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy's grasp depth is not set by any explicit height reading (neither eef z, joint-based height, nor the carton-height cues move the descent command coherently) but by a learned reactive sequence (align → plunge → close → lift when fingers close) whose plunge depth is tuned to the training carton top, so on the shorter carton the fingers close around its top edge.

Perceiving the hand as higher through a Jacobian-consistent joint shift produced no coherent change in the descent command (median ≈ 0, symmetric ±6 mm spread), so the network does not implement "descend until a height is reached". I need to find what does control the plunge and the close: I will compute an input-group importance map on the final-descent samples (perturb each observation group by ±0.5 std and measure the change in commanded dz and a7), and in particular test joint velocities and finger state, which could act as the timing signal of a memoryless policy. The group(s) with the largest, sign-consistent effect on dz and a7 are the pathway I should edit.

```python
groups = {'rel_pos_xy':[0,1],'rel_pos_z':[2],'rel_quat':[3,4,5,6],'milk_xy':[7,8],'milk_z':[9],'milk_quat':[10,11,12,13],
          'joint_pos(all enc)':list(range(14,35)),'joint_vel':list(range(35,42)),'joint_acc':list(range(42,49)),'eef_pos_xy':[49,50],'eef_z':[51],'eef_quat':[52,53,54,55],'eef_quat_site':[56,57,58,59],'grip_qpos':[60,61],'grip_qvel':[62,63]}
std = np.sqrt(NORM['obs_var']+NORM['epsilon'])
def importance(Oin, d0in, a0in, scale=0.5):
    print(f'{"group":20s} {"dz +0.5std (mean, |mean|)":>28s} {"dz -0.5std":>12s} {"a7 +":>8s} {"a7 -":>8s}')
    for g, idx in groups.items():
        res = []
        for sgn in [+1,-1]:
            Op = Oin.copy(); Op[:,idx] += sgn*scale*std[idx]
            d, a = disp_for(Op)
            res.append((1000*(d[:,2]-d0in[:,2]).mean(), 1000*np.abs(d[:,2]-d0in[:,2]).mean(), (a[:,7]-a0in[:,7]).mean()))
        print(f'{g:20s} {res[0][0]:+8.2f} ({res[0][1]:6.2f})          {res[1][0]:+8.2f} ({res[1][1]:6.2f})  {res[0][2]:+7.3f} {res[1][2]:+7.3f}')
print('TRAIN final descent'); importance(Of, d0f, a0f)
```