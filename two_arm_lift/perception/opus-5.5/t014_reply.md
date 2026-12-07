HYPOTHESIS: The decisive corruption is the constant +1 cm world-x bias on the pot-position inputs. The policy servos its grippers to the biased handle position, so both hands grasp their handles about 1 cm off in x from their trained grasp point, which gives less secure grips (slip-outs, robot0 missing its grasp). The 2.9 mm noise adds only small zero-mean jitter.

In seed 12 the release is not a gripper-command problem. The command shows the same learned 3-step oscillation as in training (e.g. 0.6, -0.2, 0.6), and the cleaned observations give nearly identical commands. Instead the pot slips out of robot0's still-closed hand (fingers at 1.48 cm, pad contact lost from t=98, d0 grows from 2 to 18 cm). So the problem is where the hand holds the handle, which was set during the approach. A rough budget also favours the bias as the main cause: its systematic action shift (mean 0.04-0.08 per joint) accumulates about linearly over the ~20-step approach, while the noise's zero-mean shift (rms 0.02-0.06) accumulates only as √N, roughly 5x less. Next I will test the grasp-geometry prediction directly. At the steps where grasp holds, the true gripper-to-handle vector (obs - bias) in the target should be shifted by about -1 cm in x from training for both robots, and the observed vector should match training. I will also check the target failures against pot yaw, since the bias's perpendicular-to-bar component grows with |yaw|.

```python
def yaw_of(q):
    x,y,z,w = q[...,0],q[...,1],q[...,2],q[...,3]
    return np.degrees(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
def grasp_vec(D, e, robot, bias):
    ph=D['phases'][e]; o=D['obs'][e]
    m = np.r_[False, ph[:-1,2+robot]]   # obs after grasp held
    m[200:] = False   # early grasps (approach-defined geometry)
    c = 13 if robot==0 else 16
    if m.sum()<3: return None
    return (o[m, c:c+3]-bias).mean(0)
rows=[]
for i,s in enumerate(seeds_tg):
    for r_ in [0,1]:
        vt = grasp_vec(tg,i,r_,B); vr = grasp_vec(tr,s,r_,np.zeros(3))
        if vt is not None and vr is not None:
            rows.append(dict(seed=s, robot=r_, dtrue=(vt-vr)*100, dobs=(vt+B-vr)*100))
dt = np.array([r['dtrue'] for r in rows]); do=np.array([r['dobs'] for r in rows]); rb=np.array([r['robot'] for r in rows])
for r_ in [0,1]:
    print('robot',r_,'n',(rb==r_).sum(),' TRUE grasp vec target-train (cm) mean', dt[rb==r_].mean(0).round(2), 'sd', dt[rb==r_].std(0).round(2),
          '| OBSERVED target-train', do[rb==r_].mean(0).round(2))
yaw_t = yaw_of(tg['obs'][:,0,3:7]); 
print(pd.DataFrame({'seed':seeds_tg,'yaw':yaw_t.round(1),'tg':tg['success'].astype(int),'tr':tr['success'][seeds_tg].astype(int),'tg_ret':tg['episode_return'].round(0),'tr_ret':tr['episode_return'][seeds_tg].round(0)}).T.to_string())
```