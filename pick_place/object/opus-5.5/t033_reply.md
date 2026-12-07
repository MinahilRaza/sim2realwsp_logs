HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.84 cm lower, top 3.7 cm lower). The policy's grasp descent has essentially no feedback on hand height near the carton, so it commits at its training height, which is on or above the short carton's top. Grasps then fail, or succeed only through slow missed-grasp retries.

The sensitivity scan shows what the pre-commit vertical command responds to: mainly the carton offset along the tilted gripper's x axis (+4.8 mm/step per 0.25 sd) and joint-2 velocity. Height enters only weakly. The close commit reads joint-2 velocity, the relative carton offset (z with the sensible sign: carton farther below means stay open) and the finger state. This also explains why the virtual-height re-mapping cannot work. With no height feedback, a hand perceived 3.7 cm higher still follows the same velocity profile and commits at the same real height, so I am dropping it. To choose a cause-level fix I need to know how the training grasp height (0.93-0.95 ± 1.5 cm) arises. One possibility is an early descent to a height set-point, with feedback in another phase, followed by hovering. The other is a pure time integral, in which case later commits would come out systematically lower. I'll print hand height over time for several training episodes and check the correlation between commit step and commit height.

```python
ks=np.array([commit_idx(tr['actions'][e,:,7]) for e in range(100)])
zc=np.array([tr['obs'][e,k,51] for e,k in enumerate(ks)])
print('commit step vs commit z corr %.2f'%np.corrcoef(ks,zc)[0,1], 'slope mm/step %.3f'%(1000*np.polyfit(ks,zc,1)[0]))
print('commit z mean %.4f sd %.4f'%(zc.mean(),zc.std()))
for e in [0,3,8,15,22,30,41,57]:
    print(e,'commit',ks[e],' z@t:',' '.join(f'{tr["obs"][e,t,51]:.3f}' for t in range(0,130,10)))
# home-phase: early descent with height feedback? sweep hand height at t=10,20,40
for t in [5,15,30,45]:
    Os=tr['obs'][:40,t]
    out=[]
    for dz in [-0.04,0,0.04]:
        O2=shift_hand(Os,dz); a2=policy_act(W_orig,O2); out.append(1000*cmd_disp(O2,a2)[:,2].mean())
    print('t',t,'vz_cmd at hand -4/0/+4 cm:', np.round(out,1))
```