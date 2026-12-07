HYPOTHESIS: the policy's relay-like feedback on velocities/accelerations of the redundant joints 0/2/4/5/6 becomes a slow large limit cycle in the half-gain target plant, contaminating a[7] (early close votes during descent, open votes during hold) and the wrist pose; the slower joint-1/3 descent velocity (0.71×) is additionally read as the pre-grasp slowdown.

The fix is insensitive to the exact v1/v3 factor (smooth, monotone proxies from 1.0 to 1.8), both the velocity and the acceleration parts are needed (velocity for the hold open votes, acceleration for the wrist saturation), and the descent commands stay saturated while the lift commands keep their sign. One remaining thing to verify is that the hold phase has no systematic drift: the signed means of a[1]/a[3] in hold states must stay near zero under the edit (so the arm neither keeps rising nor sinks), and I want to see the edited a[7] time course on the two failed target episodes (2 and 4) through the descent and grasp. If signed hold means stay within ±0.1 and a[7] turns positive only near g2c_z ≈ −0.01 and stays positive thereafter, I will consider the edit final.

```python
Wc=current_weights()
for env,Sh in [('train',S_tr_h),('target',S_tg_h)]:
    a=policy_act(Wc,Sh); ao=policy_act(Worig,Sh)
    print(env,'hold signed means a0..a6 orig', ao[:,:7].mean(0).round(3)); print(env,'hold signed means a0..a6 edit', a[:,:7].mean(0).round(3))
for i in [2,4,15]:
    O=tg['obs'][i]; aE=policy_act(Wc,O); ts=list(range(90,150,2))
    print('target ep',i)
    print('  g2cz ', O[ts,9].round(3)); print('  a7 E ', aE[ts,7].round(2)); print('  a7 o ', tg['actions'][i][ts,7].round(2)); print('  a2 E ', aE[ts,2].round(2)); print('  a1 E ', aE[ts,1].round(2))
```