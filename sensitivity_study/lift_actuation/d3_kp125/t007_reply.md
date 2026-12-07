HYPOTHESIS: The target adds a 3-control-step (150 ms) action delay to all 8 channels, plus about 22% stronger arm actuation per unit of action (a stiffer joint controller). Both reduce the stability margin of the policy's closed loop, so it oscillates and loses the grasp or the lift.

My last reply contained an empty rollout block next to the Python block, and I have no rollout tool, so nothing was run; this is the same Python block alone. The run before it showed two things. The multi-lag fit puts the action weight on a[t-3], and the first displacement is 1.22 times training in all 7 joints. It also showed that the gripper profile is identical to training but 3 steps late. The stiffness part rests on fitted one-step coefficients (dv/dv 0.40 versus 0.44), which I treat as provisional until I compare them with the closed-form impedance response. Now I look at how a failing episode fails (seed 1: lifted for 22 steps, then lost) and at how often the actions saturate, because a row scaling of W2 only changes a saturated action if the pre-clip value is brought below 1. If delay-induced oscillation is the cause, the gripper-to-cube vector should swing around its training value with a period of several times the delay, before any grasp loss.

```python
def summ(e):
    s=idx[e]; o=tg['obs'][e]; a=tg['actions'][e]; ot=tr['obs'][s]; at=tr['actions'][s]
    print('seed',s,'success',bool(tg['success'][e]))
    for t in list(range(0,121,10))+list(range(130,500,40)):
        g=o[t,56]-o[t,57]; gt=ot[t,56]-ot[t,57]
        print(t,'| TG gtc',np.round(o[t,7:10],3),'cz',round(float(o[t,2]),3),'ez',round(float(o[t,47]),3),'open',round(float(g),3),'a7',round(float(a[t,7]),2),'|a|',round(float(np.abs(a[t,:7]).mean()),2),'|| TR gtc',np.round(ot[t,7:10],3),'cz',round(float(ot[t,2]),3),'open',round(float(gt),3),'a7',round(float(at[t,7]),2))
summ(idx.index(1))
print('sat frac per dim train',np.round((np.abs(tr['actions'])>0.99).mean((0,1)),2),'target',np.round((np.abs(tg['actions'])>0.99).mean((0,1)),2))
for nm,d in (('train',tr['obs']),('target',tg['obs'])):
    raw=policy_forward(P,d.reshape(-1,60))[5]
    print(nm,'raw |out| mean per dim',np.round(np.abs(raw).mean(0),2),'90th pct',np.round(np.percentile(np.abs(raw),90,axis=0),2))
# oscillation: dominant frequency of eef height error in the reach/hold phase, steps 100..300
from numpy.fft import rfft,rfftfreq
def domf(d,eps):
    x=d[eps][:,100:300,31:38]; x=x-x.mean(1,keepdims=True); p=(np.abs(rfft(x,axis=1))**2).mean((0,2)); f=rfftfreq(200,0.05); return f[1:][np.argsort(-p[1:])[:4]],p[1:].sum()
print('dominant joint-velocity freqs (Hz): train',domf(tr['obs'],idx),'target',domf(tg['obs'],list(range(20))))
```