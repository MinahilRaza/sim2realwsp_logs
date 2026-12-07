HYPOTHESIS: the target's pot-position sensor fault (+9.8 mm world-x bias plus about 3 mm white noise, common to all pot and handle position inputs) is the cause. Through closed-loop feedback it puts robot0 in a different, non-grasping mode near handle0, and the policy never commits to closing.

The pot-frame analysis did not give a clean geometric story. A +1 cm world-x bias is about -8 mm along the pot's x axis. Naively that moves robot0's grip toward the handle centre and robot1's toward the bar end, which would predict the opposite asymmetry. And in seed 37 the target hand ends up 2 to 3 cm away from its training position on all axes, which is far more than the 1 cm bias. So the effect is a closed-loop mode change, not a simple offset. Before going further I will confirm the structure of the corruption: (handle − pot_pos) should be noise-free (common noise), and g2h + eef − handle should be exactly 0. Then I will measure the policy's sensitivity (Jacobian, by finite differences) of each action to a common shift of the five position fields, separately for the pre-grasp approach and for holding. That shows which actions, and which robot, react most to the corruption.

```python
dh = f(O_tg,'handle0_xpos')-f(O_tg,'pot_pos'); d2 = dh[:,2:]-2*dh[:,1:-1]+dh[:,:-2]
print('target (handle0-pot) d2 std mm', np.round(d2.std((0,1))*1000,3))
cons = f(O_tg,'gripper0_to_handle0') + f(O_tg,'robot0_eef_pos') - f(O_tg,'handle0_xpos')
print('g2h0 consistency max err', np.abs(cons).max())
cons1 = f(O_tg,'gripper1_to_handle1') + f(O_tg,'robot1_eef_pos') - f(O_tg,'handle1_xpos')
print('g2h1 consistency max err', np.abs(cons1).max())
# finite-difference Jacobian wrt common shift (per mm)
eps=0.001
Ob = Otr_flat
Jm = []
for ax in range(3):
    dv = np.zeros(3); dv[ax]=eps
    Ap = policy_act(W, corrupt(Ob, dv)); Am = policy_act(W, corrupt(Ob, -dv))
    Jm.append((Ap-Am)/2)   # per mm
Jm = np.stack(Jm,-1)  # N,16,3
pre = (~ph_tr[:,2])&(~ph_tr[:,3])&(~ph_tr[:,4])
hold = ph_tr[:,5]
for nm,m in [('pre-grasp',pre),('holding',hold)]:
    print(nm, m.sum(), 'mean |da/dn| per mm (x,y,z) per action dim')
    print(np.round(np.abs(Jm[m]).mean(0).T,3))
```