HYPOTHESIS: The carton is about 3.6 cm shorter. The policy's approach is tuned to the training carton's top (descent profile and close timing come from proprioception and dynamics), so in about half of the target initial states the fingers first close above the shorter carton's top.

In closed-loop surrogate rollouts, two fundamentally different fixes both work. F2 perceives the hand higher in joint space: at the physical value 3.6 cm it raises target first closes at least 1.5 cm below the top from 34% to 64%; at 7 cm it reaches 87% (training geometry 94–98%). F1 shifts the gripper output negative: −1.0 gives 80% (training 95%), −1.5 gives 89% but 3% never close. F3 (perceiving the carton top-aligned) helps only weakly (43%). Both F1 and F2 act during the whole episode, so before choosing I must check side effects after the grasp. For F1, does the shift flip the gripper to "open" while holding (slip) or advance the release? For F2, how much does it change arm actions during lift, carry and place? I will measure on recorded frames by phase: the fraction of holding frames where the gripper sign flips, the change in release step, and the joint-action change. Small holding-flip rates (under about 2%) and release changes of a few steps would make the candidate safe; large rates would rule it out. I am also writing the notes now.

```python
def phase_masks(D):
    P=D['phases']; O=D['obs']
    grasp=P[:,:,1]; lifted=P[:,:,2]; carry=P[:,:,3]; place=P[:,:,4]
    # holding frames: grasped and lifted (obs at t+1 is state after step t)
    hold=np.zeros(P.shape[:2],bool); hold[:,1:]=(grasp&lifted)[:,:-1]
    return hold
def release_step(Wc,O,tf=None,shift=0.0):
    # first step after carry phase start where grip command <0 ; per episode with carry
    return None
for name,D in [('TRAIN',tr),('TARGET',tg)]:
    O=D['obs']; hold=phase_masks(D); Fh=O[hold]
    base=pre_grip(Fh)
    print(name,'holding frames',len(Fh),'pre-activation pct 1/5/50:',np.percentile(base,[1,5,50]).round(2))
    for sh in [-0.3,-0.6,-1.0,-1.5]:
        print(f'   F1 shift {sh:+.1f}: frac holding frames flipping to open {(np.sign(base+sh)<0).mean()-(base<0).mean():.4f} (orig open frac {(base<0).mean():.4f})')
    for dzh in [0.036,0.05,0.07]:
        oo=remap_h(Fh,dzh); pg=pre_grip(oo); a0=policy_act(W,Fh); a1=policy_act(W,oo)
        print(f'   F2 dzh {dzh}: holding open frac {(pg<0).mean():.4f}; mean |d a_joint| {np.abs(a1[:,:7]-a0[:,:7]).mean():.3f}; d vz mean mm/step {(((0.05*(a1-a0)[:,:7])@Jm[:7,2])*1000).mean():+.2f}')
notes_add='''
## Tools built (runs 48-61)
- FK of Panda (modified DH, base (-0.5,-0.1,0.912), tool 0.0965 along flange z; rms 0.08mm). eef rot = flange rot @ Rz(-45deg). eef_quat_site = eef_quat rotated 90deg about z.
- Joint dynamics linear per joint: dq = ~0.035 qd + ~1.0*(0.05a) (R2>0.995). Fingers: actuator target integrates -0.005*sign(a7) per step (sign integrator), finger follows (rmse 0.49mm).
- Closed-loop SURROGATE of approach (no contact), metric = depth of grip site below carton top when fingers first reach 24.5mm. Validated: reproduces target first-close events for 13/20 seeds within 7mm; transplant of train init states into target geometry (milk z -1.85cm) matches target-obs surrogate.
## Key mechanism findings
- Gripper close decision driven by joint_vel (j6), gripper_qvel/qpos feedback; carton-height inputs weak (~0.1 pre-act per cm rz). Perceived-height counterfactuals frame-level ~no effect on grip.
- Close onset in both envs at same absolute height (eef_z ~0.94-0.96), i.e. ~top of the 16cm carton; target top 0.925 -> fingers close at/above top.
## Surrogate results (100 train init states; frac first-close depth>=1.5cm below top / frac above top)
- BASE target geom 0.34/0.48 ; train geom 0.83/0.01
- F1 grip-output shift -0.3:0.58/0.25, -0.6:0.67/0.22, -1.0:0.80/0.13 (train .95), -1.5:0.89/0.07 (3% never close)
- F2 perceived hand height (joint-space remap + eef z + milk z half): dzh .036: 0.64/0.11 (train .94); .07: 0.87/0.04 (train .98)
- F3 milk perceived 1.9cm lower: 0.43/0.33 (weak)
'''
open('/work/notes.md','a').write(notes_add)
```