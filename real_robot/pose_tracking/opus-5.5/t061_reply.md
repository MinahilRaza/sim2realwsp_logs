HYPOTHESIS: Two mechanisms. (1) The robot's near-goal 4–5 Hz oscillation comes from the policy's velocity-feedback read-outs (joint velocities, fingertip velocity and the rattling gripper velocity) having too much high-frequency gain for the robot's command path. (2) About 20% of the policy's error correction was delegated to body motion that never happens with the body held fixed. To be robust under both plant models, the velocity read-outs should be scaled to about 0.3 rather than 0.5.

Applying the criterion (both plant models below ~0.9 in every band over all nine gain/delay variants):
- κ = 0.4 fails: code-based mid and high bands 1.10–1.11 at the extreme corner (gain ×1.4, +2 steps).
- κ = 0.35 is borderline (0.98–0.99).
- κ = 0.3 satisfies it: code-based worst 0.86, ARX worst 0.64, with the low band unchanged at ~0.6.

The nominal margins for κ = 0.3 are comfortable: code-based 0.52–0.56, ARX ≈0.5. Before switching, I will check κ = 0.3 (with gripper velocity 0 and err ×1.35, candidate D) for side effects as I did for C:
- far-phase joint and commanded-tip changes, and commands near joint limits;
- the time-averaged hold point and the near-calm per-step changes;
- the reactivity at robot hold states;
- the static equilibria (which should match C exactly, since velocities are zero at rest).

If these are no worse than C's, D replaces C as the submitted edit.

```python
WD=build(0.3)
m,p90,tm,tp,lim=far_joint_breakdown(WD,tr,range(100)); print(f'D far: |dtheta| mean {np.round(m,3)} p90 {np.round(p90,3)} | cmd-tip change mean {tm*100:.1f} cm p90 {tp*100:.1f} | near-limit frac {lim:.3f}')
far_check(WD,tr,range(100),'D TRAIN')
shifts=[]
for e in range(100):
    if tr['end_reason'][e]!='time_out': continue
    o=tr['obs'][e,300:400]; shifts.append(np.linalg.norm(commanded_tip(WD,o).mean(0)-commanded_tip(WC,o).mean(0)))
print('D vs C time-averaged hold commanded-tip difference (cm): mean %.3f max %.3f'%(np.mean(shifts)*100,np.max(shifts)*100))
r0,r1=reactivity(tg,range(20)); 
def reactivity_W(Wd,D,es):
    r=[]
    for e in es:
        L=int(D['length'][e]); d,v=dist_speed(D,e)
        if not (d<0.05).any(): continue
        n0=int(np.argmax(d<0.05))+10; o=D['obs'][e,n0:L]; oz=o.copy(); oz[:,VEL_ALL]=0
        az=np.clip(policy_forward(Wd,oz)[-1][:,:6],-1,1); a1=np.clip(policy_forward(Wd,o)[-1][:,:6],-1,1)
        r.append(np.abs((a1-az)*half).mean(0))
    return np.mean(r,0)
print('robot hold reactivity |theta - own static intent| (rad): orig', np.round(r0,3), ' C', np.round(reactivity_W(WC,tg,range(20)),3), ' D', np.round(reactivity_W(WD,tg,range(20)),3))
eqD=np.array([static_equilibrium(WD,tr['obs'][e,380])[0] for e in succ[::3]]); eqC3=np.array([static_equilibrium(WC,tr['obs'][e,380])[0] for e in succ[::3]])
print('static equilibria D vs C max diff (cm) %.3f'%(np.abs(eqD-eqC3).max()*100))
print('D vs orig, TRAIN'); 
Wc_backup=Wc; Wc=WD; phase_changes(tr, range(100)); Wc=Wc_backup
```