HYPOTHESIS: The ±0.15 velocity cap and the extra base-velocity delay make the robot respond smaller and later than the policy expects. Its outputs then grow far beyond the clip range (raw values of 5-8), through feedback from the unclipped last_action input, and the arm and base saturate. Near the goal it makes large repositioning moves instead of small corrective pushes.

Target rollout 15 shows two things. First, the box sits stationary 0.09 m from the goal (yaw error 0.2°, max corner error 0.090-0.091, just above the 0.08 threshold) for about 10 s while the robot walks around it. Second, the raw outputs are huge: a1 ≈ -7, a4 ≈ +7, a5 ≈ +3, a7 ≈ +6 (clip at ±1). These large raw values are fed back to the network as last_action (obs 34-41, unclipped). To check whether this is target-specific, I will compare the distributions of |raw action| and of the other observation groups between all training rollouts and all target rollouts. If training raw outputs mostly stay within a few units while target outputs are much larger, the network is driven into an unusual operating regime in the target. Then I need to find which inputs push it there: low base_lin_vel, large last_action, or something else.

```python
def flat(D, key, E, maxn=None):
    out=[]
    for k in range(E):
        n=int(D['length'][k]); out.append(D[key][k,:n])
    return np.concatenate(out)
Atr = flat(tr,'actions',100); Atg = flat(tg,'actions',16)
Otr = flat(tr,'obs',100); Otg = flat(tg,'obs',16)
print('|raw| percentiles 50/90/99 per action')
for j in range(8):
    print(j, np.percentile(np.abs(Atr[:,j]),[50,90,99]).round(2), np.percentile(np.abs(Atg[:,j]),[50,90,99]).round(2), 'frac>1', (np.abs(Atr[:,j])>1).mean().round(2),(np.abs(Atg[:,j])>1).mean().round(2))
names = list(OBS_FIELDS.keys())
for nm in names:
    s = OBS_FIELDS[nm]
    print(nm, 'train mean', Otr[:,s].mean(0).round(3), 'std', Otr[:,s].std(0).round(3))
    print(' '*len(nm), 'targ  mean', Otg[:,s].mean(0).round(3), 'std', Otg[:,s].std(0).round(3))
```