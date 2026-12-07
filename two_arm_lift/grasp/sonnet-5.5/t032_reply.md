HYPOTHESIS: Robot0's gripper is force-limited in the target environment (fingers about 1.8x slower). The policy gates robot0's lift on robot0's finger velocity, so the slower closing reads as "almost done": robot0 rises, its own momentum keeps it rising, and it leaves the handle before clamping.

The onset-lag metric shows the training policy itself starts lifting about 5 steps before its fingers fully stop (median lag -5; 71% at -4 or earlier), so some anticipation is normal. On target episodes the original policy lifts earlier (median -8), with extreme cases at -13 to -19 (seeds 56, 65, 72, 11). Under A the median returns to the training value (-5) and seeds 56 and 73 improve from -13 / -12 to -5 / -3. F gives nearly the same lags (median -4). A and F leave training lags unchanged (median -5). The worst seeds stay at about -15 in these open-loop numbers. That is expected, because the recorded states already contain the upward momentum, and with momentum frozen A keeps their lift near zero. A and F perform similarly on the cause, and A does it without deleting units or flipping gripper decisions. So A is my leading candidate. The value k = 1.8 comes from the measured physical speed ratio (1.74 closing, 1.83 opening), not from scoring candidates.

Before saving A, I want to know where its training-environment side effects come from. If the approach-phase action changes are concentrated in the first ~12 steps, while the fingers open fast, and the grip site moves only a few mm differently there, the risk to training success is small. If they are spread over the approach, I need to weigh them more. So I will profile A's robot0 arm action change and lift-intent change by step index, in both environments.

```python
def change_by_step(Wnew, d, eps, steps):
    out=[]
    for t0,t1 in steps:
        O=d['obs'][list(eps),t0:t1].reshape(-1,119)
        a0=policy_act(Worig,O); a1=policy_act(Wnew,O)
        dl=lift_intent(a1)[0]-lift_intent(a0)[0]
        out.append((t0,t1, np.abs(a1[:,:7]-a0[:,:7]).max(1).mean().round(3), np.abs(dl).mean().round(2), np.abs(O[:,67]).mean().round(3)))
    return out
steps=[(0,5),(5,10),(10,15),(15,20),(20,30),(30,40),(40,60),(60,100),(100,500)]
print('train A', change_by_step(WA,tr,range(100),steps))
print('target A', change_by_step(WA,tg,range(20),steps))
print('train F', change_by_step(WF,tr,range(100),steps))
```