HYPOTHESIS: The target gripper has a much lower finger force limit (finger speed capped at 0.050 m/s, about a quarter of the nominal force); the policy opens the gripper late, while the fingertips are already touching the handle, and the weak finger 0 then cannot finish opening against that contact, so the handle never enters the gripper; a second, smaller effect is a looser hold during the pull.

The gripper-frame traces show both failure modes. In target episode 14 the timing matches training until contact at about t=48, when both fingers are only 0.028 m open; training finger 0 then forces its way to 0.037-0.039 and the handle slides between the fingers (depth x goes to 0), while target finger 0 stalls at 0.030-0.034 and the gripper stays 3 cm short of the handle for the rest of the episode. In target episode 1 the grasp and turn succeed, but in the pull the handle rides against finger 0 at its open limit (y = 0.035 m instead of about 0.01-0.02), the hold is loose and the door sags from 0.303 to 0.271. To judge how general the first mode is, I will compute per-episode statistics over all 120 rollouts: the finger opening at first contact with the handle, whether finger 0 stalls below full opening while commanded open, and success. If failures in both environments are the episodes where finger 0 is not open enough at contact, then making the gripper open earlier addresses the main cause in both environments.

```python
def contact_stats(O, HL, C, succ, name):
    rows=[]
    for e in range(O.shape[0]):
        h = O[e,:,13]; d = np.linalg.norm(O[e,:,10:13],axis=1)
        # first time the handle is in front of the fingertips and laterally aligned (about to enter)
        cand = np.where((HL[e,:,0]<0.040)&(np.abs(HL[e,:,1])<0.03)&(np.arange(500)>15))[0]
        tc = cand[0] if len(cand) else -1
        # first time handle pushed forward (positive) by > 0.01
        th = np.where(h>0.01)[0]; th = th[0] if len(th) else -1
        # time when command first goes below +0.9 after being closed (start of opening)
        to = np.where((C[e]<0.9)&(np.arange(500)>10))[0]; to = to[0] if len(to) else -1
        # time finger0 first exceeds 0.036
        tf = np.where(O[e,:,60]>0.036)[0]; tf = tf[0] if len(tf) else -1
        # time x (depth) first below 0.015: handle inside
        ti = np.where((HL[e,:,0]<0.015)&(np.arange(500)>15))[0]; ti = ti[0] if len(ti) else -1
        rows.append(dict(ep=e, succ=int(succ[e]), t_open_start=to, d_open_start=d[to], t_align=tc, f0_align=O[e,tc,60], f1_align=O[e,tc,61],
                         t_handle=th, f0_handle=O[e,th,60] if th>=0 else np.nan, t_f0full=tf, t_inside=ti, min_h=h[:60].min(), hmax=h.max()))
    df = pd.DataFrame(rows)
    return df
cs_tr = contact_stats(To, HLt, c_tr, tr['success'], 'train'); cs_tg = contact_stats(Go, HLg, c_tg, tg['success'], 'target')
pd.set_option('display.width', 250)
print('TARGET'); print(cs_tg.round(4).to_string(index=False))
print('TRAIN failures'); print(cs_tr[cs_tr.succ==0].round(4).to_string(index=False))
print('TRAIN successes summary'); print(cs_tr[cs_tr.succ==1].describe().loc[['mean','min','50%','max']].round(4).to_string())
print('TARGET successes summary'); print(cs_tg[cs_tg.succ==1].describe().loc[['mean','min','50%','max']].round(4).to_string())
```