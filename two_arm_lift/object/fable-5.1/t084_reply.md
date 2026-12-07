HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's descent is feed-forward (ignores height inputs) so the fingertips land on top of the handle loop/wall while still 4–9 cm inboard of the bar, friction stalls the arm, and the gripper never reaches the bar.

Helpers confirmed (rel_traj gives (out, side, up) in m; zdot = joint_vel @ Jz in m/s, so 0.012 m/s = 0.6 mm/step). Now the training-recovery check: for each training episode and arm, find the first state satisfying the float gate predicate (rel_up in the band, |zdot| < 0.6 mm/step, pot on table) before that arm's first grasp, and record what followed over the next 30 steps — the change in (out, side, up), whether the arm grasped later, and the time to grasp. If training arms in such states typically rose a little and slid outward before grasping, the float imitates the natural recovery; if they mostly grasped without any rise (e.g. by just continuing down) the mechanism differs and I should look closer at what blocks them in the target.

```python
tr = np.load('/data/train_rollouts.npz'); tg = np.load('/data/target_rollouts.npz')
PH_tr = tr['phases']; PH_tg = tg['phases']; succ_tr_ = tr['success']; succ_tg_ = tg['success']
def gate_states(O, e, r, band=(-0.038,-0.010), vthr=0.012):
    R = rel_traj(O, e, r); up = R[:,2]
    cols = slice(40,47) if r==0 else slice(90,97); Jz = Jz0m if r==0 else Jz1m
    zd = O[e][:,cols]@Jz
    return (up>band[0])&(up<band[1])&(np.abs(zd)<vthr)&(O[e][:,2]<0.92), R, zd
rows=[]
for e in range(100):
    for r in (0,1):
        gon_, R, zd = gate_states(O_tr, e, r)
        gfirst = PH_tr[e,:,2+r].argmax() if PH_tr[e,:,2+r].any() else 500
        pre = gon_.copy(); pre[gfirst:] = False
        if pre.any():
            t0 = np.where(pre)[0][0]; n_on = pre.sum()
            t1 = min(t0+30, 499)
            d = (R[t1]-R[t0])*1000
            # max rise within next 30 steps
            rise = (R[t0:t1+1,2]-R[t0,2]).max()*1000
            rows.append((e, r, t0, n_on, gfirst if gfirst<500 else -1, *np.round(R[t0]*1000,0), *np.round(d,0), round(rise,1), int(succ_tr_[e])))
import pandas as pd
df_rec = pd.DataFrame(rows, columns=['ep','arm','t0','n_on','grasp_t','out0','side0','up0','dout','dside','dup','maxrise','succ'])
print(len(df_rec), 'episodes-arms with pre-grasp gate states in TRAIN')
print(df_rec.to_string())
```