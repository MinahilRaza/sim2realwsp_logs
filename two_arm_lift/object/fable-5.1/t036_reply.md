HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing whose end is encoded in the joint state of *both* arms (task-phase representation), not in the handle height, so with the raised rim the fingertips reach rim level ~12 steps earlier than in training, before the speed-limited lateral servo has moved the gripper over the bar, and the arm wedges.

The swap test shows the swing's end is distributed over the whole state (own joints, own eef, g2h, fingers and especially the other arm's state), so no single channel retimes it in the linear regime. Before falling back to output-side changes, I will test larger, physically meaningful perception shifts in the surrogate on both environments: perceiving both shoulders further forward (q2+Δ, Δ=0.1-0.3 rad, i.e. "the arm is already lower"), perceiving the own eef lower (eef_z − Δz) and the elbow more extended (q4+Δ). The metric is again the inward offset at the bar+20 mm crossing (target: 47 mm now; training-like ≤ ~15-20 mm) and the crossing time; a shift that delays the crossing without wrecking the training-env approach would be a candidate.

```python
def shift_weights_affine(spec, base=None):
    """spec: list of (col, delta_raw) raw-unit additive shifts for q/eef channels (q shifts handled with cos/sin via hook instead)"""
    pass
def q_shift_hook(dq, joint, robots=(0,1)):
    def hook(o):
        o=o.copy()
        for r in robots:
            qs=F[f'robot{r}_joint_pos']; cs=F[f'robot{r}_joint_pos_cos']; ss=F[f'robot{r}_joint_pos_sin']
            q=o[qs.start+joint]+dq; o[qs.start+joint]=q; o[cs.start+joint]=np.cos(q); o[ss.start+joint]=np.sin(q)
        return o
    return hook
def eefz_hook(dz):
    def hook(o):
        o=o.copy(); o[F['robot0_eef_pos'].start+2]+=dz; o[F['robot1_eef_pos'].start+2]+=dz; return o
    return hook
def evaluate_hook(hook, label, T=50):
    def score(o0):
        Os,As=surrogate_rollout(Wd,o0,T=T,obs_hook=hook); out=[]
        for r in (0,1):
            R=np.array([rel_in_handle_frame(Os[t],r) for t in range(T)]); tt=np.where(R[:,2]<0.020)[0]
            out.append((tt[0], R[tt[0],0]*1000, abs(R[tt[0],1])*1000) if len(tt) else (T,np.nan,np.nan))
        return out
    rt=np.array(sum([score(O_tg[k,0].astype(np.float64)) for k in range(20)],[])); rr=np.array(sum([score(O_tr[e,0].astype(np.float64)) for e in range(0,100,4)],[]))
    f=lambda res: f'cross t med {np.nanmedian(res[:,0]):4.1f}, inward med {np.nanmedian(res[:,1]):5.1f} (90% {np.nanpercentile(res[:,1],90):5.1f}), frac>30 {np.nanmean(res[:,1]>30):.2f}, no-cross {np.isnan(res[:,1]).mean():.2f}'
    print(f'{label:26s} TARGET: {f(rt)} | TRAIN: {f(rr)}')
for dq in [0.1,0.2,0.3]: evaluate_hook(q_shift_hook(dq,1), f'q2 +{dq}')
for dq in [-0.1,-0.2]: evaluate_hook(q_shift_hook(dq,1), f'q2 {dq}')
for dq in [0.1,0.2]: evaluate_hook(q_shift_hook(dq,3), f'q4 +{dq}')
for dz in [-0.03,-0.06]: evaluate_hook(eefz_hook(dz), f'eef_z {dz}')
```