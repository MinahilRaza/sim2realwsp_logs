HYPOTHESIS: The target cube is larger and much heavier. With the grasp mode on, the extra payload torque makes the arm sag, because the policy only has proportional height feedback. Slower cube slip in the fingers adds to this. Together they push several target episodes down to the 0.84 m threshold.

The rebuild confirms the saved edit (E2 = best_2) is E1's gated feedforward scaled by s_fac 1.452. In target carry, original/E1/E2 give lift drive 0.102 / 0.170 / 0.201, versus 0.030 in train. Approach actions change by at most 0.005–0.007. More striking is the per-episode final heights. Target ep10 and ep15 end 2.4–2.9 cm below their matched training episodes (0.837 vs 0.861/0.866), much more than the 0.9 cm mean deficit. Several others are marginal (ep1 0.843, ep3/8/9 about 0.846). So a uniform 0.4–0.9 cm rise may not cover the worst cases. I need to know whether those large deficits come from arm sag (eef lower) or from the cube slipping in the gripper. If slip dominates and keeps growing, raising the set point helps only partly, and the grip pathway may matter. I will print time courses for target eps 1, 10, 15 and a typical episode, against their training twins: cube z, eef z, cube−eef offset, finger width, and gripper command sign.

```python
def ts_(D_, e, idx=range(100,500,50)):
    O = D_['obs'][e]; A_ = D_['actions'][e]
    rows_=[]
    for t_ in idx:
        w_ = slice(max(t_-25,0), t_+25)
        rows_.append((t_, O[t_,2], O[t_,47], O[t_,2]-O[t_,47], O[t_,56]-O[t_,57], (A_[w_,7]>0).mean()))
    return rows_
for e in [1,10,15,4]:
    print(f'--- ep {e}  (t, cube_z, eef_z, cube-eef, finger gap, frac a7>0 in window)')
    for env, D_ in [('train',tr),('target',tg)]:
        print(env.ljust(6), ' '.join(f'[{t_} {cz_:.4f} {ez:.4f} {d_*1000:+.1f}mm {g_*1000:.1f} {f_:.2f}]' for t_,cz_,ez,d_,g_,f_ in ts_(D_, e)))
# lift-off step & slip summary over all episodes: cube-eef offset change from 50 steps after liftoff to the end
def slip_stats(D_):
    O = D_['obs']; out_=[]
    for e in range(O.shape[0]):
        cz_ = O[e,:,2]; up = np.where(cz_ > 0.83)[0]
        if len(up)==0: out_.append((np.nan,)*4); continue
        t0 = up[0]; t1 = min(t0+50, 499)
        off = O[e,:,2]-O[e,:,47]
        out_.append((t0, off[t1]*1000, (off[-1]-off[t1])*1000, (O[e,-1,47]-O[e,t1,47])*1000))
    return np.array(out_, float)
S_tr = slip_stats(tr); S_tg = slip_stats(tg)
print('target per ep: liftoff t, offset@t0+50 (mm), offset change to end (mm), eef z change to end (mm)')
print(np.round(S_tg,1))
print('train eps0-19 same'); print(np.round(S_tr[:20],1))
print('means train(all) offset change %.2f eef change %.2f | target %.2f %.2f' % (np.nanmean(S_tr[:,2]), np.nanmean(S_tr[:,3]), np.nanmean(S_tg[:,2]), np.nanmean(S_tg[:,3])))
```