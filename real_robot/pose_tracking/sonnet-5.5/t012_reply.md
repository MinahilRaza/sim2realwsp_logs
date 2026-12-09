HYPOTHESIS: The real command path (10 Hz commands holding a 0.2 s-ahead prediction, executed by Spot's own trajectory follower) makes the joints respond later and differently than the simulated arm, so the policy's fine corrections near the goal turn into a limit cycle.

In training the joints follow the reference almost exactly (lag 1-2 steps, gain about 1, R² 0.87-0.99). On the robot the best lag is 2-4 steps, the fit is poor (R² 0.3-0.65) and the wrist joints even over-respond (gain 1.2-1.4), which fits a lookahead command that nearly bypasses the reference smoothing. Next I will print a short late window of one oscillating rollout (action, reference, sent command and measured joint) and measure the oscillation frequency in both the actions and the joints. This should show which joints cycle, at what period, and the phase between command and motion.

```python
i=1
x = tlogs[i]
np.set_printoptions(linewidth=200)
n = len(x['q'])
print('k  loop_t  | des sh1/el0 | ref | sent | q  | qd')
for k in range(300, 345):
    print(k, f"{x['loop_t'][k]-x['loop_t'][300]:.3f} {x['sent_t'][k]-x['loop_t'][300]:.3f}", *[f"| j{j}: des {x['des'][k,j]:+.3f} filt {x['filt'][k,j]:+.3f} ref {x['ref'][k,j]:+.3f} sent {x['sent'][k,j]:+.3f} q {x['q'][k,j]:+.3f} qd {x['qd'][k,j]:+.2f}" for j in (1,2)])
def spec(env, key, late=200, nfft=512):
    P = np.zeros((nfft//2+1, 6)); cnt=0
    for x in (tlogs if env=='tg' else trl[:100]):
        v = x[key]
        if len(v) < late+100: continue
        s = v[-late:] - v[-late:].mean(0)
        P += np.abs(np.fft.rfft(s*np.hanning(late)[:,None], nfft, axis=0))**2; cnt+=1
    return P/cnt, cnt
dt = {'tg':0.0219, 'tr':0.02}
for env in ('tr','tg'):
    for key in ('q','qd','filt'):
        P,c = spec(env,key)
        f = np.fft.rfftfreq(512, dt[env])
        print(env, key, c, ' '.join(f"{J[j]}:{f[1+np.argmax(P[1:,j])]:.2f}Hz rms {np.sqrt(np.mean([ (xx[key][-200:,j]-xx[key][-200:,j].mean())**2 for xx in (tlogs if env=='tg' else trl) if len(xx[key])>=300])):.4f}" for j in range(6)))
```