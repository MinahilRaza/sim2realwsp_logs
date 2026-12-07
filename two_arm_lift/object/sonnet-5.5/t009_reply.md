HYPOTHESIS: the target pot is larger (rim and handles 2.8 cm higher, handles 1.4 cm farther out). On the way to the handle the open gripper lands on top of the raised handle loop, about 2 cm above the bar, and is physically blocked there. The policy commands roughly 2-3 cm down and outward per step, but the gripper does not move at all.

The FK check shows that in every failing episode the policy keeps commanding large downward and outward Cartesian targets during the stall: robot0 about (0.01, -0.03, -0.025) m per step, robot1 mirrored. The actual eef displacement is about 0. So this is a physical blockage, not a policy that has stopped. The gentle joint impedance controller (kp 50, ≤0.05 rad offsets) cannot push or slide the gripper off the handle bar it rests on.

The likely root cause is that the policy's approach path does not adapt to the 2.8 cm higher handle. Training never varied the handle height, so it descends early, at an absolute height that now intersects the handle loop. To test this, I'll compare the commanded displacement in steps 0-25 of matched target and training episodes, which have the same arm state and different handle positions. That shows how much the policy adapts to the raised, farther-out handles. I'll also check the timing and height of first finger contact (finger asymmetry) in the target.

```python
def contact_onset(O,r,thr=0.004):
    gq=O[:,65:67] if r==0 else O[:,115:117]
    asym=np.abs(gq.sum(1)); t=np.where(asym>thr)[0]; return int(t[0]) if len(t) else -1
print('seed succ | r0: onset, eefz@onset, g2h@onset | r1 ...')
for e,s in enumerate(seeds_tg):
    i=idx[int(s)]; out=[int(s),int(tg['success'][e])]
    for r in (0,1):
        t=contact_onset(O_tg[e],r); eef=O_tg[e,:,54:57] if r==0 else O_tg[e,:,104:107]
        out.append(f'r{r} on {t} z {eef[t,2]:.3f} g2h {g2h(O_tg[e,t],r).round(3)}' if t>=0 else f'r{r} none')
    print(*out)
# early commanded displacement differences, steps 0-20
dz=[];dl=[]
for e,s in enumerate(seeds_tg):
    i=idx[int(s)]
    for r in (0,1):
        cg=cmd_disp(O_tg[e,:15],A_tg[e,:15],r); ct=cmd_disp(O_tr[i,:15],A_tr[i,:15],r)
        dz.append((cg-ct)[:,2].mean()); dl.append((cg-ct).mean(0))
print('mean cmd diff (target - train) steps 0-14, per robot:', np.array(dl).reshape(20,2,3).mean(0).round(4))
```