HYPOTHESIS: The policy reads the gripper's state almost entirely from finger 1; with the target's weak fingers, finger 0 (the one that meets and carries the handle) behaves differently from finger 1: on entry it stalls or is pinned against the handle face while finger 1 opens, so the policy thinks the gripper is open and keeps pushing forward, which holds the weak finger by friction; in the pull it is forced fully open while finger 1 closes on nothing, so the policy thinks the grasp is empty and pulls 20-30% less.

The comparison separates the candidates. Opening the gripper earlier (alternative A) moves the opening start about 6 steps forward in both environments, and by a kinematic bound finger 0 could then be at least 35 mm open at first contact in 8 of 12 target contact episodes, but it leaves the stuck-state push at +31.6 mm/step and the hold pull at 87.7, cannot help contacts that occur during the sweep (episodes 6, 7, 9, 16 stay below 33 mm), and I cannot check whether an early-open finger 0 would strike the handle edge. The re-read alone restores the pull (111.8) but barely reduces the push (+26.8). Re-read plus the lag detector gives both: push -8.8 and pull 111.9, with a mean action change of 0.037 on training rollouts. Lag events also mark most training failures (5 of the 6 failing training episodes have one, against 11 of 94 successes), so reacting to them addresses a general precursor. One training failure type remains unexplained: episodes 49 and 78 end with fully open fingers 4 cm short of the handle. I will look at what the policy commands there, under the base and the candidate weights, to see whether the candidate changes that situation.

```python
for e in [78,49,34]:
    print(f'===== train ep {e} (fail): t | loc x y z | f0 f1 lag(mm) | handle | base: adv turn a7 arm | EDIT: gate adv a7')
    ob = a_out(W,To[e]); oe = a_out(WFULL,To[e]); g = gate_val(WFULL,To[e])
    for t in [30,34,36,38,40,42,44,48,54,60,80,120,200,300,450]:
        print(f'  t={t:3d} | {HLt[e,t,0]:+.3f} {HLt[e,t,1]:+.3f} {HLt[e,t,2]:+.3f} | {To[e,t,60]:.4f} {To[e,t,61]:+.4f} {-1000*(To[e,t,60]+To[e,t,61]):+5.1f} | {To[e,t,13]:+.3f} | {1000*adv_rate(ob[t]):+6.1f} {1000*turn_rate(ob[t]):+7.1f} {ob[t,7]:+.2f} {np.clip(ob[t,:7],-1,1).round(2)} | {g[t]:.2f} {1000*adv_rate(oe[t]):+6.1f} {oe[t,7]:+.2f}')
# joint positions at the stuck pose vs. successful entries: is a joint near a limit / is the arm tracking?
print('train ep78 t=100: q', To[78,100,14:21].round(3), ' qvel', To[78,100,35:42].round(3))
print('train ep5  t=58 : q', To[5,58,14:21].round(3))
print('q range over all training data: min', To[:,:,14:21].min((0,1)).round(2), ' max', To[:,:,14:21].max((0,1)).round(2))
```