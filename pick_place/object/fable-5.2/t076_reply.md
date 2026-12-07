HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's ballistic approach closes at a height timed for the tall carton, so on the short carton the first touch comes at the top edge and tips or pinches it; far cartons, where the trigger comes late and low, are hit hardest.

The recordings confirm a physical lower stop. While the carton is still upright on the floor, the grip site never gets deeper than 3.09 cm below the top in the target, and eight episodes cluster between 2.6 and 3.1 cm. The saved gate releases 1.5-1.8 cm below the top, and in a stall the clamp command (+4.5 to +6) pushes through the gate a few millimetres higher still. So a deadlock would need the stop to rise by more than 1.5 cm, which in my geometry needs an overshoot of about 2.7 cm or more, against a predicted 1.1-1.4 cm. That margin is acceptable but not generous for near cartons. For them the upright hand has both pads almost level, so they do not need as deep a release as the rolled hand of a far carton, where one pad rides 1.2-1.5 cm higher. A release keyed on the higher pad would give near cartons more room above the stop and far cartons the same depth as now. It needs the vertical component of the closing axis as a linear function of the orientation reading, so I will first check whether that is feasible. The checks are whether the quaternion readings keep a consistent sign across all recordings, and how accurate an analytic first-order expansion of that component is on the states that matter, with the hand near an upright carton in the start bin.

```python
allq = S_all[:,52:56]
print('eef_quat component ranges over all recordings (x,y,z,w): min', np.round(allq.min(0),3), 'max', np.round(allq.max(0),3))
print('eef_quat_site ranges: min', np.round(S_all[:,56:60].min(0),3), 'max', np.round(S_all[:,56:60].max(0),3))
def yaxz_exact(o):
    q = o[:,52:56]; return 2*(q[:,1]*q[:,2] + q[:,0]*q[:,3])
# reference orientation: mean quaternion over pre-contact states with the hand within 12 cm above an upright carton (both envs)
ref=[]
for d in (tr,tg):
    for e in range(d['obs'].shape[0]):
        fm = first_move(d,e); o = d['obs'][e].astype(np.float64); h = o[:,51]-o[:,9]
        m = (np.arange(500)<fm)&(np.arange(500)>20)&(h<0.12); ref.append(o[m])
ref = np.concatenate(ref); q0 = ref[:,52:56].mean(0); q0 /= np.linalg.norm(q0)
c0 = 2*(q0[1]*q0[2] + q0[0]*q0[3]); grad = 2*np.array([q0[3], q0[2], q0[1], q0[0]])
def yaxz_lin(o): return c0 + (o[:,52:56]-q0) @ grad
err = yaxz_lin(ref) - yaxz_exact(ref)
print('reference quaternion', np.round(q0,4), '| yax_z at reference %.3f | gradient'%c0, np.round(grad,3))
print('pre-contact states near the carton (n=%d): exact yax_z range %.2f..%.2f ; linearisation error mean %+.4f, rms %.4f, max abs %.4f'%(len(ref), yaxz_exact(ref).min(), yaxz_exact(ref).max(), err.mean(), np.sqrt((err**2).mean()), np.abs(err).max()))
for lo,hi in ((-0.6,-0.35),(-0.35,-0.25),(-0.25,-0.15),(-0.15,0.1)):
    m = (yaxz_exact(ref)>=lo)&(yaxz_exact(ref)<hi)
    if m.sum(): print('   exact yax_z in [%.2f,%.2f): n %5d, linear estimate mean %+.3f (exact mean %+.3f), max abs err %.3f'%(lo,hi,m.sum(), yaxz_lin(ref[m]).mean(), yaxz_exact(ref[m]).mean(), np.abs(err[m]).max()))
errall = yaxz_lin(S_all) - yaxz_exact(S_all)
print('all recorded states: exact yax_z range %.2f..%.2f ; linearisation error quantiles 1,50,99: '%(yaxz_exact(S_all).min(), yaxz_exact(S_all).max()), np.round(np.quantile(errall,[.01,.5,.99]),3), '| max abs %.3f'%np.abs(errall).max())
```