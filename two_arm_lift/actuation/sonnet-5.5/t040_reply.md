HYPOTHESIS: Robot0's joint impedance controller is underdamped in the target (kp = 50, ζ ≈ 0.5). Robot0 reaches too fast, overshoots and jitters, and disturbs the pot. My current fix may however over-weaken robot0's lift, because joint 1 is its main lifting joint.

The FK decomposition shows joint 1 supplies 43 of robot0's 54 mm/s vertical grip-site velocity during the first 40 lift steps, with joint 3 supplying 13. G1's halved joint-1 gain would therefore slow robot0's lift to roughly 60% of the trained rate under target dynamics, which risks a lopsided lift and a tilted or dropped pot. The overdrive I need to suppress occurs in the reach, where joint 1's command is strongly positive (z ≈ +3, v ≈ +0.15 rad/s). If the lift drives joint 1 in the opposite (negative) direction, the speed cap can be made one-sided and the joint-1 gain kept at the physically matched 0.85, leaving the lift untouched. I'll check the sign and size of joint 1's command and velocity in the training reach, grasp, lift and hold, and the fraction of steps with positive joint-1 velocity above 0.1 rad/s in each phase. A clean sign separation (positive in the reach, negative in the lift) would support an asymmetric governor.

```python
lift_steps=[]
for e in range(100):
    l=tr['phase_first_step'][e,4]
    if l>=0: lift_steps+= [(e,t) for t in range(l,min(l+40,500))]
le=np.array(lift_steps)
z_l=Zall[le[:,0],le[:,1],1]; v_l=tr['obs'][le[:,0],le[:,1],41]
print('lift (40 steps after onset): mean z1 %.2f, frac z1>0 %.2f, mean v1 %.3f, frac v1>0.1 %.3f, frac v1<-0.1 %.3f'%(z_l.mean(),(z_l>0).mean(),v_l.mean(),(v_l>0.1).mean(),(v_l<-0.1).mean()))
for ph,(a_,b_) in phases.items():
    z=Zall[:,a_:b_,1]; v=tr['obs'][:,a_:b_,41]
    print('%-11s mean z1 %+.2f frac z1>1 %.2f frac z1<-1 %.2f | mean v1 %+.3f frac v1>0.1 %.3f frac v1<-0.1 %.3f | 99pct v1 %.3f'%(ph,z.mean(),(z>1).mean(),(z<-1).mean(),v.mean(),(v>0.1).mean(),(v<-0.1).mean(),np.percentile(v,99)))
vg=tg['obs'][:,:,41]
print('target recorded: frac v1>0.1 by phase', [((vg[:,a_:b_]>0.1).mean()).round(3) for a_,b_ in phases.values()], ' max v1', vg.max().round(3), ' min', vg.min().round(3))
```