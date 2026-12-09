HYPOTHESIS: Two mechanisms. (1) The robot's near-goal 4–5 Hz oscillation comes from the policy's velocity-feedback read-outs (joint velocities, fingertip velocity and the rattling gripper velocity) having too much high-frequency gain for the robot's slower, laggier command path. (2) About 20% of the policy's error correction was delegated to body motion that never happens with the body held fixed. The saved edit C (velocity read-outs ×0.5, gripper velocity ×0, error read-out ×1.35) addresses both.

The unit-level look shows the velocity pathway is spread across the first layer, not concentrated. Half of the 512 units take more than 60% of their hold-phase fluctuation from velocity inputs. Even stripping velocity from the 128 most velocity-dominated units lowers wr1's 5 Hz gain only from 12.2 to 9.5. So the input-column scaling is the appropriate place for the edit, and a unit-level edit would be either ineffective or very broad. Next I will run the final robustness checks on the saved C:
- the phase map of action changes over all 100 training and 20 target rollouts (far, near and moving, near and calm), including the body outputs;
- the robot loop margins and recorded tip speeds at the goal-0 states, which were excluded from the earlier hold-state sets because the arm never got within 0.05 m.

C passes if calm-state changes are small and the goal-0 loop stays stable. Goal 0 itself is expected to keep failing.

```python
Wc = current_weights()
print('C vs orig, TRAIN'); phase_changes(tr, range(100))
print('C vs orig, TARGET'); phase_changes(tg, range(20))
# goal-0 states
g0=[e for e in range(20) if tg['goal_id'][e]==0]
for e in g0[:3]:
    d,v=dist_speed(tg,e); L=len(d); print(f'TG{e} goal0: last-100 d mean {d[-100:].mean():.3f} tip speed mean {v[-100:].mean():.3f} max {v[-100:].max():.3f}')
S_g0=np.concatenate([tg['obs'][e,int(tg['length'][e])-200:int(tg['length'][e]):10] for e in g0])
for name,Wd in [('orig',W_orig),('C',Wc)]:
    Jg=jac_W(Wd,S_g0); E=loop_eigs(H_from_J(S_g0,Jg,fq,0.0218),G_tg,0.0218)
    print(f'{name} goal-0 states robot loop max|lam| at phase0 [low|mid|high]: {cross_mag(E,0.3,2):.2f}|{cross_mag(E,2,4):.2f}|{cross_mag(E,4,10):.2f}')
```