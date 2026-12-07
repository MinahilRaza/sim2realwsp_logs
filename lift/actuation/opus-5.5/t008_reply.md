HYPOTHESIS: The arm's joint commands are executed 2 control steps (100 ms) late in the target environment (an action delay; observations are fresh), so the reactive policy, which expects immediate effect, overshoots and oscillates, approaches slowly, and lifts and holds less well.

The reward-timing test is unambiguous: in the target, reward[t] matches the reach term computed from o[t+1] exactly (mean error 0.0), just as in training, and is_success[t] matches cube z in o[t+1] with zero mismatches. So the observations are current, and the 2-step lag is a delay in applying the actions. Next I need the delay of the gripper channel, and whether there is any gain change on top of the delay. For the gripper, I'll find sign switches of a[7] and measure how many steps pass before the finger velocity changes, in both environments. For the gain, I'll compare the joint response to a step input, using the impulse response at the lag where the action takes effect. I'll also fit the target joint dynamics with the training model shifted by exactly 2 steps and see how much of the variance it explains (a pure-delay check).

```python
def grip_switch(d, eps):
    lags=[]
    for e in eps:
        a=d['actions'][e][:,7]; gv=d['obs'][e][:,58]-d['obs'][e][:,59]  # opening velocity
        g=d['obs'][e][:,56]-d['obs'][e][:,57]
        sw=np.where(np.sign(a[1:])!=np.sign(a[:-1]))[0]+1
        for t in sw[:6]:
            if t+8>=500 or t<3: continue
            # finger opening change over next steps
            dg=np.diff(g[t-1:t+8])
            lags.append((e,t,np.sign(a[t]),*np.round(dg*1000,2)))
    return lags
print('TRAIN switches (e,t,sign, dg x1e3 for steps t-1..t+7)')
for l in grip_switch(tr, range(5)): print(l)
print('TARGET')
for l in grip_switch(tg, range(5)): print(l)
```