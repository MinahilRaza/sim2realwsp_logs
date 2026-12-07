HYPOTHESIS: Under the 2-step action delay, the policy's self-feedback through the derivative inputs (joint_acc, joint_vel, gripper_qvel) turns its period-2 dither into a period-6 limit cycle, which swings the joint targets by up to 0.15 rad instead of 0.05. In particular, the gripper command cycles the fingers half-closed during the approach, so the fingers hit and topple the 5 cm carton.

The autocorrelations confirm the self-oscillation. Late in training episodes every joint dithers at period 2 (lag-1 acf about -0.94, lag-2 about +0.98). In the target the same states give lag-3 acf about -0.43 and lag-6 about +0.6-0.74, a period-6 cycle, which is exactly a[t] ≈ -a[t-3], i.e. self-feedback through a signal that is 2 steps staler. The high-frequency eef wobble, however, was only about 1.5-2 mm in both environments, so arm sway alone may not explain the toppling. Episode 2 hints at another cause: in the target the finger opening falls to 42-60 mm during the descent (versus 77 mm fully open in training), and the carton must fit between the fingers. Now I'll check that directly: for every episode, the minimum finger opening in the 15 steps before the carton topples (target) and during the last part of the approach before the first grasp (both environments). If the target's topples coincide with a half-closed gripper (opening below about 55-60 mm) while training approaches stay fully open, the gripper oscillation is the main cause and the gripper pathway has to be the priority of the fix.

```python
g_tr = obs_tr[:,:,60]-obs_tr[:,:,61]; g_tg = obs_tg[:,:,60]-obs_tg[:,:,61]
dist_tr = np.linalg.norm(obs_tr[:,:,7:10]-obs_tr[:,:,49:52],axis=-1); dist_tg = np.linalg.norm(obs_tg[:,:,7:10]-obs_tg[:,:,49:52],axis=-1)
print('target topples (before or without grasp):')
for e,t_tip,gr,s in rg:
    if t_tip>=0 and (gr<0 or t_tip<gr):
        w = slice(max(t_tip-15,0), t_tip+1)
        print(f' ep{e} tip {t_tip}: min opening {g_tg[e,w].min()*1000:.0f}mm, opening at tip {g_tg[e,t_tip]*1000:.0f}, dist {dist_tg[e,t_tip]*100:.1f}cm, eef z {obs_tg[e,t_tip,51]:.3f}, a7 mean {act_tg[e,w,7].mean():.2f}')
def approach_open(g, dist, pf, E):
    out=[]
    for e in range(E):
        gr = pf[e,1] if pf[e,1]>=0 else 200
        w = np.where((dist[e,:gr] < 0.12))[0]   # near the carton before first grasp
        out.append(g[e,w].min() if len(w) else np.nan)
    return np.array(out)
ao_tr = approach_open(g_tr, dist_tr, tr['phase_first_step'], 100); ao_tg = approach_open(g_tg, dist_tg, tg['phase_first_step'], 20)
print('min opening within 12cm before first grasp (mm) train quantiles', np.nanpercentile(ao_tr*1000,[10,25,50,75]).round(0))
print('target per ep', (ao_tg*1000).round(0))
print('train first20', (ao_tr[:20]*1000).round(0))
# number of open->close->open cycles of the finger before first grasp
def ncycles(g, pf, E):
    out=[]
    for e in range(E):
        gr = pf[e,1] if pf[e,1]>=0 else 500
        x = g[e,:gr]; dx = np.sign(np.diff(x)); dx = dx[dx!=0]
        out.append(int((dx[1:]*dx[:-1]<0).sum()))
    return out
print('finger direction reversals before grasp train20', ncycles(g_tr, tr['phase_first_step'], 20))
print('target', ncycles(g_tg, tg['phase_first_step'], 20))
```