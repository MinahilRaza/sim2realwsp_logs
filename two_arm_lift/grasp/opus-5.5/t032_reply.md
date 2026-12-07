HYPOTHESIS: robot0's gripper command ramp in the target runs at about half speed (r = 0.111 against 0.211), so its fingers reach the handle about 6-7 steps after the policy's state-driven lift/pull begins.

The semi-closed-loop validation is not yet accurate enough: the maximum errors before contact are up to 1-1.8 cm in both environments. There are two possible sources. Recomputing a[7] on slightly different finger observations can flip signs near zero and change the command sequence. Or the ramp model drifts over longer horizons, for example when fingers brush the bar before the final contact. I will separate them. First I will replay the recorded a[7] signs through the ramp model over the whole approach and close (open loop on the commands). Then I will run the closed loop and print, for two episodes, the per-step recorded and predicted finger positions next to the recorded and recomputed a[7], to see where they diverge.

```python
def ramp_replay(asg, q0, r, alpha, T):
    c=0.0; q=q0; out=[]
    for t in range(T):
        c=np.clip(c+r*asg[t],-1,1); q=q+alpha*(0.02*(1-c)-q); out.append(q)
    return np.array(out)
for nm,d,idx,r,al in [('target',tg,range(20),0.111,0.263),('train',tr,range(20),0.211,0.318)]:
    errs=[]
    for e in idx:
        rec=d['obs'][e,1:61,65]; m=np.where(rec<0.0125)[0]; n=m[0] if len(m) else 60
        qh=ramp_replay(np.sign(d['actions'][e,:60,7]), d['obs'][e,0,65], r, al, 60)
        errs.append(np.abs(qh[:n]-rec[:n]).max())
    print(nm,'open-loop replay max err:', np.round(errs,4))
e=list(seeds_tg).index(4)
qh,ct,a7s = gripper_loop(W, tg['obs'][e], 0.111, 0.263, T=60)
rep = ramp_replay(np.sign(tg['actions'][e,:60,7]), tg['obs'][e,0,65], 0.111,0.263,60)
print(pd.DataFrame(dict(t=np.arange(1,61), rec=tg['obs'][e,1:61,65], replay=rep, loop=qh, a7rec=tg['actions'][e,:60,7], a7loop=a7s)).iloc[::3].round(4).to_string())
```