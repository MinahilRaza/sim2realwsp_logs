HYPOTHESIS: The target environment has a 2-step action latency and a joint servo of about half stiffness (kp≈24 vs ≈44, critically damped). The half-strength servo is the dominant mismatch in the quasi-static turn/pull phases: each network output yields about half the training torque. The latency adds a smaller, phase-dependent error.

On training rollouts the delay-induced action error |a(t+2)−a(t)| is about 0.15–0.2 for arm joints in reach and turn, ~0.06 in pull and ~0 once the door is open. The gain-induced torque deficit equals about half of |a| (0.5–0.96), several times larger. The policy is also strongly sensitive to joint_vel and joint_acc inputs, so it uses them as feedback. With delay and a weaker servo those signals have a different meaning, and a delayed velocity loop could oscillate. Before choosing between gain compensation and delay anticipation, I'll check whether the target rollouts show delay-induced oscillation. That means comparing the high-frequency content of arm actions and joint velocities (sign-flip rates, power at periods of 2–8 steps, autocorrelation of action differences) in training vs target, matched by phase. Strong extra oscillation in the target would make anticipation, or at least caution with gain, important. Little extra oscillation would make gain compensation the primary fix.

```python
def hf_stats(D,eps):
    res={}
    O=D['obs'][eps]; A=D['actions'][eps]
    pm=phase_mask(O)
    dA=np.diff(A,axis=1); dA2=A[:,2:]-2*A[:,1:-1]+A[:,:-2]
    V=O[:,:,35:42]
    for k in ['reach','turn','pull','open']:
        m=pm[k][:,1:-1]
        res[k]=dict(n=int(m.sum()), d2a=np.sqrt((dA2[m][:,:7]**2).mean(0)).round(3), d2a_g=np.sqrt((dA2[m][:,7]**2).mean()).round(3),
                    vrms=np.sqrt((V[:,1:-1][m]**2).mean(0)).round(3))
    return res
for name,D,eps in [('train',tr,list(range(20))),('target',tg,list(range(20)))]:
    r=hf_stats(D,eps)
    for k,v in r.items(): print(name,k,v)
# spectrum of arm action (joint 3,5) in turn phase: autocorrelation of first differences
def acf_diff(D,eps,j,phase='turn',L=8):
    O=D['obs'][eps]; A=D['actions'][eps]; pm=phase_mask(O)
    vals=[]
    for i in range(len(eps)):
        idx=np.where(pm[phase][i])[0]
        if len(idx)<20: continue
        x=np.diff(A[i,idx[0]:idx[-1],j]); x=x-x.mean()
        vals.append([ (x[:-l]*x[l:]).mean()/(x*x).mean() if l>0 else 1 for l in range(L)])
    return np.mean(vals,0).round(2)
for j in [0,1,3,5,7]:
    print('j',j,'acf diff turn train',acf_diff(tr,list(range(20)),j),' target',acf_diff(tg,list(range(20)),j))
```