HYPOTHESIS: The 1.2x larger target pot raises the handle bar and rim by 2.8 cm and moves the bar 1.4 cm outward. The policy's trained descent reaches the higher bar or rim before the gripper is over the bar, so the fingers land on top.

Run 59 showed the descent is not produced by a dedicated set of units. The same last-layer units that push down during the approach mostly flip sign and push up during the hold (e.g. unit 141: h -0.8 in approach, +0.8 when held). So a unit-selective "slow the descent" rescaling would also weaken the lift.

The remaining output-side candidates both act in all phases:
- a constant upward output bias, which reduces descent and adds lift;
- a z-only gain on the arm outputs, which reduces both.

An action here sets a joint target relative to the current position, so it acts like a force command. That makes it crucial whether the policy has height feedback while holding the pot. Without it, a constant upward bias would make the pot keep rising.

Next I'll test hold-phase height feedback counterfactually. I'll shift held training states 2 cm up consistently (joint angles via the Jacobian shift, eef, pot and handles; gripper_to_handle unchanged) and measure the change in commanded z. I'll also compare pot heights and the policy's z commands during target holds with training holds, to see whether the bigger pot is also heavier.

```python
def shift_world_up(obs, dz):
    o = obs.copy(); k = dz/0.028
    for r in (0,1):
        b=50*r; q = o[...,19+b:26+b] + DQ[r]*k
        o[...,19+b:26+b]=q; o[...,26+b:33+b]=np.cos(q); o[...,33+b:40+b]=np.sin(q); o[...,56+b]+=dz
    o[...,2]+=dz; o[...,9]+=dz; o[...,12]+=dz
    return o
held = tr['phases'][...,2] & tr['phases'][...,3] & tr['phases'][...,4]
Oh = tr['obs'][held][::4]
c0,c1 = cmd_world(Oh, Wc)
for dz in [0.02, -0.02]:
    d0_,d1_ = cmd_world(shift_world_up(Oh,dz), Wc)
    print(f'HOLD train n={len(Oh)} world {dz:+.2f}: d cmd z r0 {np.mean(d0_[:,2]-c0[:,2]):+.4f} r1 {np.mean(d1_[:,2]-c1[:,2]):+.4f} | base z r0 {c0[:,2].mean():+.4f} r1 {c1[:,2].mean():+.4f}')
# hold stats: pot bottom height and z-cmd in train vs target (successful target eps)
for nm,D,half in [('TRAIN',tr,0.07),('TARGET',tg,0.084)]:
    hm = D['phases'][...,2] & D['phases'][...,3] & D['phases'][...,4]
    O_ = D['obs'][hm]; c0_,c1_ = cmd_world(O_, Wc)
    bot = O_[:,2]-half-0.80
    # actual eef z velocity during hold
    print(f'{nm}: held steps {hm.sum()}, pot bottom mean {bot.mean():.3f} (p10 {np.percentile(bot,10):.3f} p90 {np.percentile(bot,90):.3f}) | cmd z r0 {c0_[:,2].mean():+.4f} r1 {c1_[:,2].mean():+.4f}')
for nm,D,half in [('TRAIN',tr,0.07),('TARGET',tg,0.084)]:
    s = D['success'].astype(bool)
    bot_end = D['obs'][s,-1,2]-half-0.80
    print(nm,'successful eps final pot bottom: mean %.3f min %.3f max %.3f' % (bot_end.mean(), bot_end.min(), bot_end.max()))
```