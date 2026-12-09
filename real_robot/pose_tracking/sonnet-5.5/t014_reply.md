HYPOTHESIS: The only substantial change in the target is the arm's response dynamics (lag from 10 Hz sends, dead time and trajectory following), which drives a limit cycle; observations show no meaningful new bias.

Late in the rollouts the static fields (height, gravity, gripper, mean errors and joint positions) agree between environments up to small goal-frame offsets. The large differences are all in dynamic quantities, with arm joint velocity spread up to 4-6 times larger, plus the action history that follows them. Next I will check the remaining observation-side possibilities: whether the real joint state is stale or repeated, and whether reported velocities match differentiated positions in timing and scale. I will also cross-correlate command and position to estimate the dead time on the logged data.

```python
rep=[]; res=[]
for x in tlogs:
    q=x['q']; same = np.all(np.diff(q,axis=0)==0,axis=1); rep.append(same.mean())
print('fraction of consecutive identical arm_q rows (target):', np.round(np.mean(rep),4))
def vel_check(lst, dtkey=None):
    out=[]
    for j in range(6):
        best=[]
        for shift in [-2,-1.5,-1,-0.5,0,0.5,1,1.5]:
            a=[];b=[]
            for x in lst:
                q=x['q'][:,j]; v=x['qd'][:,j]
                if len(q)<60: continue
                dtv = np.diff(x['loop_t']) if 'loop_t' in x else 0.02*np.ones(len(q)-1)
                fd = np.diff(q)/dtv   # velocity at k+0.5
                k = np.arange(5, len(fd)-5)
                tq = k+0.5+shift
                vi = np.interp(tq, np.arange(len(v)), v)
                a.append(vi); b.append(fd[k])
            a=np.concatenate(a); b=np.concatenate(b)
            g=(a@b)/(a@a); r=1-np.sum((b-g*a)**2)/np.sum(b**2)
            best.append((r,shift,g))
        r,s,g=max(best)
        out.append(f"{J[j]} shift {s} gain(fd/qd) {g:.2f} R2 {r:.2f}")
    return out
print('tg', vel_check(tlogs))
print('tr', vel_check(trl))
# command -> position correlation using sent command (ZOH) on target
for j in range(6):
    sc=[]
    for L in range(0,16):
        a=[];b=[]
        for x in tlogs:
            if len(x['q'])<60: continue
            u=x['sent'][:,j]; q=x['q'][:,j]
            # velocity of joint vs (command - position) L steps earlier
            e=u-q; dq=np.diff(q)
            a.append(e[:len(dq)-L]); b.append(dq[L:])
        a=np.concatenate(a); b=np.concatenate(b)
        g=(a@b)/(a@a); r=1-np.sum((b-g*a)**2)/np.sum(b**2); sc.append((r,L,g))
    r,L,g=max(sc)
    print(J[j], 'sent->dq best lag', L, 'gain', round(g,3), 'R2', round(r,2), ' R2 by lag', [round(s[0],2) for s in sc[:12]])
```