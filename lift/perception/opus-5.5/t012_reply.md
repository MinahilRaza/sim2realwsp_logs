HYPOTHESIS: The target corrupts the cube-position observation with a constant bias (+0.0098, 0, 0) m plus white noise (σ ≈ 3 mm). The bias produces a systematic action shift that offsets the grasp by ~1 cm in x (edge grasps → drops). The noise adds zero-mean arm jitter and extra gripper-command sign flips, which may weaken the grip.

The synthetic-corruption test on the 100 clean training rollouts separates the two effects. With bias only, the arm actions shift systematically (mean +0.095 on joint 4 and +0.06 on joint 7 during the grasp phase). A shift like that integrates into a steady positional offset in closed loop. Noise only causes zero-mean jitter (mean |Δa| ≈ 0.05–0.07 per joint) and flips the sign of the gripper command on 2–3% of steps. The sign matters: as I remember robosuite's Panda gripper (an assumption I need to check), it integrates sign(a7) × 0.01 into the finger target each step. If so, sign flips during the hold slowly open the grip. To check this model against data, I'll reconstruct the integrated gripper command from the recorded a7 signs. I'll then test whether it explains the finger motion and whether, in the target drop episodes, the integrator fell or many a7 < 0 steps occurred before the drop, compared with successful training holds. If finger velocity correlates much better with the integrator state than with raw a7, and the drops follow negative runs, gripper-sign noise is a second failure cause I must address.

```python
def integ(a7):
    s=np.zeros_like(a7); cur=-1.0  # start open (assume initial -1 = open? check)
    for t in range(a7.shape[0]):
        cur=np.clip(cur+0.01*np.sign(a7[t]),-1,1); s[t]=cur
    return s
# test model: finger qpos vs integrator state
for name,D in [('train',tr),('target',tg)]:
    o=D['obs']; a=D['actions']
    S=np.stack([integ(a[e,:,7]) for e in range(a.shape[0])])
    # finger position next step vs integrator; and vs raw a7 (when not blocked: before grasp)
    pre = (np.arange(500)[None,:]<70)
    gq_next=o[:,1:,56]
    print(name,'corr(gq_next, S) pre-grasp %.3f'%np.corrcoef(gq_next[pre[:,:-1].repeat(a.shape[0],0)], S[:,:-1][pre[:,:-1].repeat(a.shape[0],0)])[0,1],
          ' corr(gq_next, a7) pre %.3f'%np.corrcoef(gq_next[pre[:,:-1].repeat(a.shape[0],0)], a[:,:-1,7][pre[:,:-1].repeat(a.shape[0],0)])[0,1])
    iss=D['is_success'].astype(bool)
    print(name,'held: frac a7<0 %.3f'%(a[:,:,7][iss]<0).mean(), ' integrator S held pct', np.percentile(S[iss],[5,25,50]).round(3))
S_tg=np.stack([integ(A_tg[e,:,7]) for e in range(20)])
for e in [0,10,11,18]:
    iss=tg['is_success'][e]; dr=np.where((iss[:-1]==1)&(iss[1:]==0))[0][0]
    print('target ep',e,'drop',dr,'S around drop',S_tg[e,dr-20:dr+2:3].round(2),' a7<0 count in 30 steps before',(A_tg[e,dr-30:dr,7]<0).sum())
```