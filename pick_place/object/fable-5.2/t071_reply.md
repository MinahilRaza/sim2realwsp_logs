HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's ballistic approach closes at a height timed for the tall carton, so on the short carton the first touch comes at the top edge and tips or pinches it; far cartons, where the trigger comes late and low, are hit hardest.

The forward field settles the question for the hold-open gate. For near cartons with static open fingers the forward push vanishes only when the hand is about 1.5 cm past the carton, and the commanded restoring slope of 0.4-0.5 per step corresponds to a time constant of roughly 14 steps. So a 30-40 step open-handed descent would end with the grip site about 1.5 cm beyond the carton axis. For far cartons the push is small (+2 to +3 mm per step) and nearly flat, so their shorter gated descent would drift well under 1 cm. The saved gate is therefore right for the far cartons that fail now and risky for the near cartons that succeed now. A gate that keeps the fingers moving could keep the policy's own brake. If closing is blocked only once the gap has shrunk to a floor, the fingers would flutter around that floor and the arm would keep seeing alternating closing and opening velocities, as in the recorded cycle. Whether that restores the vertical dive depends on how the arm responds to small finger velocities. I will measure the forward, vertical and sideways commands across finger velocities from -0.04 to +0.04 m/s at a gap of 7 cm, for near and far states, to see whether the response is already strong at the small velocities a flutter would produce.

```python
for lab_,XB in (('NEAR',Xnear),('FAR',Xfar)):
    print(lab_, 'hand over carton (fwd 0, h 0.07), gap 0.070; finger velocity reading (m/s, negative = closing) -> cmd fwd / cmd dz / cmd side ; original gripper raw')
    line=''
    res=[]
    for v in (-0.06,-0.04,-0.02,-0.01,-0.005,0.0,0.005,0.01,0.02,0.04,0.06):
        ff, zz, ss, gr = cmd_at(XB, Worig, 0.07, 0.0, 0.070, v); res.append((v,ff,zz,ss,gr))
        print('   v %+.3f: %+6.1f / %+6.1f / %+6.1f ; %+5.2f'%(v, ff, zz, ss, gr))
    res = np.array(res)
    for amp in (0.005,0.01,0.02,0.04):
        a = res[np.isclose(res[:,0],-amp)][0]; b = res[np.isclose(res[:,0],amp)][0]
        print('   symmetric flutter of amplitude %.3f: mean cmd fwd %+5.1f, dz %+6.1f, side %+6.1f  (static: %+5.1f, %+6.1f, %+6.1f)'%(amp, (a[1]+b[1])/2, (a[2]+b[2])/2, (a[3]+b[3])/2, *res[np.isclose(res[:,0],0)][0][1:4]))
# recorded finger velocity readings during the natural pre-contact cycle
vv=[]
for e in range(20):
    fm = first_move(tg,e); o = tg['obs'][e]; gap = o[:,60]-o[:,61]
    m = (np.arange(500)<fm)&(np.arange(500)>21)&(gap<0.079); vv.append(o[m][:,62])
vv = np.concatenate(vv); print('recorded finger-1 velocity during pre-contact cycling (target): quantiles 5,25,50,75,95:', np.round(np.quantile(vv,[.05,.25,.5,.75,.95]),3), '| frac closing %.2f'%(vv<-0.005).mean(), 'opening %.2f'%(vv>0.005).mean())
```