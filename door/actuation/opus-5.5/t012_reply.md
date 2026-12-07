HYPOTHESIS: The target environment delays actions by ~2 steps and halves the joint servo stiffness (kp≈25: ~0.73× free-motion speed, ~0.5× pushing force per unit action). Driven by stale feedback, the policy lets the arm drift into an over-extended posture (larger q0/q1, eef below the handle). From there it cannot rotate the handle past ≈1.1 rad to clear the latch.

At handle angle 1.0, the 9 failing target episodes are all in a distinct posture: q0 = 0.33–0.41 and q1 = 0.70–0.81, versus 0.18–0.32 and 0.53–0.68 for target successes and nearly all training episodes. The eef also sits below the handle (h2e_z +0.008 to +0.016). Timing and finger width at that point do not separate them. So the failure looks like posture drift caused by delayed, weakened feedback, followed by a stall at the latch, not a gripper decision. Next I'll trace when this drift begins. I'll print q0, q1, q3, q5, the eef–handle offset and the arm actions at handle thresholds 0.1/0.3/0.6/0.8, plus the moment of first contact, for target fails, target successes and their training twins. If the posture difference is already present early (approach or first contact), the delayed approach is the root. If it grows during the turn, the turn-phase feedback is the issue.

```python
def traj_at(D,e,thr):
    o=D['obs'][e]; t=at_hq(D,e,thr)
    if t is None: return None
    return t, o[t,[14,15,17,19]], o[t,10:13]
fails=[2,4,5,11,12,13,14,15]; succ=[0,1,3,6,7,8,10,16,17,18,19]
for thr in [0.05,0.3,0.6,0.85]:
    res={}
    for name,D,eps in [('tr_all',tr,list(range(20))),('tg_succ',tg,succ),('tg_fail',tg,fails)]:
        q=[];h=[];ts=[]
        for e in eps:
            if name=='tr_all' and e in (9,11): continue
            r=traj_at(D,e,thr)
            if r is None: continue
            ts.append(r[0]); q.append(r[1]); h.append(r[2])
        res[name]=dict(t=np.mean(ts).round(0), q0=np.mean(q,0)[0].round(3), q1=np.mean(q,0)[1].round(3), q3=np.mean(q,0)[2].round(3), q5=np.mean(q,0)[3].round(3),
                       h2e=np.mean(h,0).round(4).tolist(), q1sd=np.std(q,0)[1].round(3))
    print('hq>',thr); print(pd.DataFrame(res).T.to_string())
```