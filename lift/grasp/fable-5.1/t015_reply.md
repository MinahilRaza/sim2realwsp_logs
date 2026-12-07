HYPOTHESIS: the target's stiff, non-penetrating cube turns transient awkward grasp states (one finger blocked/open with the cube wedged, or fingers fully closed with the cube pushed away) into static deadlocks, and the policy — which in training never had to escape such states — keeps commanding "close" there because its gripper decision is partly fed back from the finger positions instead of from where the cube is.

Target ep16 and ep18 sit for 350–450 steps with finger 1 at ≈0.015, finger 2 fully open (−0.040), no pad contact, cube raised 7 mm (wedged), a_grip ≈ +0.7 and no arm motion; target ep15 sits with both fingers fully closed, the cube 5 cm away, a_grip ≈ +0.5. In training the same configurations occur (ep16 steps 100–118, ep18 step 100) but resolve within ~30 steps because the soft cube drops out, after which the policy reopens. Before editing, I will quantify the policy's "close" rule from the training data (P(a_grip>0) as a function of gripper-to-cube distance and finger opening while the cube is on the table) to establish that positive a_grip at d ≥ 2 cm with closed fingers is an out-of-distribution feedback loop, and then probe it with counterfactual inputs (set finger positions to open in the deadlock states and see if the gripper command flips).

```python
Otr = tr['obs'].reshape(-1,60); Atr = tr['actions'].reshape(-1,8); Str = tr['is_success'].reshape(-1)
Otg = tg['obs'].reshape(-1,60); Atg = tg['actions'].reshape(-1,8); Stg = tg['is_success'].reshape(-1)
d_tr = np.linalg.norm(Otr[:,7:10],axis=1); sep_tr = Otr[:,56]-Otr[:,57]
ontable = Otr[:,2] < 0.825
bins=[0,0.01,0.015,0.02,0.025,0.03,0.04,0.06,0.1,0.5]
print('TRAIN, cube on table: P(a_grip>0) by d bin and finger sep')
for lo,hi in zip(bins[:-1],bins[1:]):
    m = ontable & (d_tr>=lo) & (d_tr<hi)
    mo = m & (sep_tr>0.075); mc = m & (sep_tr<0.06)
    print(f'd[{lo:.3f},{hi:.3f}) n={m.sum():5d} P(close)={ (Atr[m,7]>0).mean():.2f} | fingers open n={mo.sum():5d} P={(Atr[mo,7]>0).mean() if mo.sum() else np.nan:.2f} | fingers closed(<0.06) n={mc.sum():5d} P={(Atr[mc,7]>0).mean() if mc.sum() else np.nan:.2f}')
# deadlock states in target
dead = {'ep16':(16,200),'ep18':(18,200),'ep15':(15,250),'ep6':(6,250)}
for k,(i,t) in dead.items():
    o = tg['obs'][i,t]; print(k, 'd',np.linalg.norm(o[7:10]).round(3),'g',o[56:58].round(4),'cube z',o[2].round(3),'eef z',o[47].round(3),'a',policy_act(W,o[None])[0].round(2))
```