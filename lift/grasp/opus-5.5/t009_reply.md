HYPOTHESIS: The held cube imposes a larger load in the target (heavier cube), so the joint-impedance arm sags while lifting/holding and the grip slips/tilts. In marginal grasps (ep 6, 15, 16, 18) the policy's commands are not strong enough to lift the cube clear of 0.84 m.

The early (t<12) divergences are float-level noise in gripper velocity (~1e-5) that later amplifies chaotically; the cube settles identically. So nothing differs before contact, and the change concerns the held object. The controller (an assumption to verify) produces a joint torque of roughly kp·0.05·a = 2.5·a N·m above gravity compensation of the arm only. A heavier payload must therefore be balanced by a sustained positive action on the lifting joints (1, 3, 5), or the arm sags. Now I will compare per-joint actions while the cube is lifted and the arm is nearly stationary, matched between environments, along with arm sag (eef z) and action saturation. Systematically larger sustained actions on joints 1/3 in the target with similar eef height would confirm extra load and give its size. Saturated actions in the failed episodes would show the policy cannot hold up the load.

```python
def static_hold(O,A,i,t0=200):
    v = np.abs(O[i,t0:,31:38]).max(1)
    m = (O[i,t0:,2]>0.835)&(v<0.02)
    if m.sum()<20: return None
    return A[i,t0:][m].mean(0), m.sum(), O[i,t0:,47][m].mean()
print('mean action during static hold (cube up, |qvel|<0.02), t>=200')
for i in range(20):
    a=static_hold(Otr,Atr,i); b=static_hold(Otg,Atg,i)
    sa = 'none' if a is None else f"n={a[1]:3d} ez={a[2]:.3f} " + ' '.join(f"{x:+.2f}" for x in a[0])
    sb = 'none' if b is None else f"n={b[1]:3d} ez={b[2]:.3f} " + ' '.join(f"{x:+.2f}" for x in b[0])
    print(f"{i:2d} tr {sa}\n   tg {sb}")
# failed target ep 6 hold actions
print('ep6 target actions t=120..200 mean', Atg[6,120:200].mean(0).round(2), 'sat frac', (np.abs(Atg[6,120:200])>0.99).mean(0).round(2))
print('ep6 train  actions t=120..200 mean', Atr[6,120:200].mean(0).round(2))
```