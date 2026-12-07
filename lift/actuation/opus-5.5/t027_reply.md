HYPOTHESIS: The target has a 2-step action delay and halved arm stiffness. The policy's joint_acc/joint_vel inputs, which in training are an almost exact readout of its previous action (acc[t] ≈ 2.7·a[t-1] - 18·v[t], R² 0.95-0.999), now report the action from 3 steps earlier at half strength (acc ≈ 1.2·a[t-3] - 12·v). This distorts the policy's fast internal feedback loops, which drive the noisy gripper flickers, the early and too-high grasp, and jitter in the hold.

The regression confirms that joint acceleration is essentially an action memory in training and becomes a delayed, weaker signal in the target. The impedance model reproduces the stiffness half of this (end-of-step acceleration per unit action 1.135 at kp = 50 vs 0.73 at kp = 25). It also shows that doubling the action scale at kp = 25 would almost exactly restore the per-step joint displacement (2×0.00132 = 0.00264 vs 0.00248 in training), which is relevant to a "how strongly it acts" fix. Before choosing between the anticipation and gain approaches, I want to know whether the target closed loop actually oscillates and at what period. I'll compute action autocorrelations and the dominant oscillation frequency during approach and hold, in both environments. A delay-induced loop would typically show a new oscillation with a period of about 4-8 steps in the target. Training should instead show the 2-step alternation (lag-1 autocorrelation negative).

```python
def acf(x, maxlag=10):
    x=x-x.mean(); v=(x*x).mean()
    return np.array([ (x[:len(x)-k]*x[k:]).mean()/v for k in range(1,maxlag+1)])
def phase_acf(d, eps, ph, j):
    accs=[]
    for e in eps:
        o=d['obs'][e]; a=d['actions'][e]; z=o[:,2]
        tl=np.argmax(z>0.84) if (z>0.84).any() else 250
        sl = slice(10,tl-20) if ph=='approach' else slice(tl+30,500)
        x=a[sl,j]
        if len(x)>40: accs.append(acf(x))
    return np.mean(accs,0)
for ph in ['approach','hold']:
    print('PHASE',ph)
    for j in [0,1,3,4,5,6,7]:
        print(f' a{j} train', phase_acf(tr,range(100),ph,j).round(2))
        print(f' a{j} targ ', phase_acf(tg,range(20),ph,j).round(2))
# dominant period of joint velocity in hold, via FFT
def dom_period(d,eps,j):
    P=[]
    for e in eps:
        o=d['obs'][e]; z=o[:,2]; tl=np.argmax(z>0.84) if (z>0.84).any() else 250
        x=o[tl+30:,31+j]; x=x-x.mean(); f=np.abs(np.fft.rfft(x))**2; fr=np.fft.rfftfreq(len(x))
        P.append(np.interp(np.linspace(0,0.5,26),fr,f)/f.sum())
    return np.mean(P,0)
for j in [1,3,5]:
    print('vel spectrum j',j,'train',dom_period(tr,range(100),j).round(3)); print('                target',dom_period(tg,range(20),j).round(3))
print('freq bins (cycles/step)', np.linspace(0,0.5,26).round(2))
```