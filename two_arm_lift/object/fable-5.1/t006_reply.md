HYPOTHESIS: the target pot is ~20% larger (handles 2.8 cm higher and 1.4 cm further out, pot body wider); the policy keeps commanding its learned reach motion but the arm is physically blocked (saturated joint commands with near-zero joint velocity), i.e. the gripper/arm collides with the bigger pot or handle loop, or a joint reaches its limit, so the fingers never get around the handle.

The recorded target actions in the stuck phase are large (several joints saturated at ±1, e.g. robot0 joint 4 at −1 for hundreds of steps) while robot0's joint speed is only ~0.1 rad/s and its gripper-to-handle offset is frozen — the policy is trying to move but the arm does not, which means a physical block, not a policy that thinks it is done. I will now look at the robot0 joint positions in that phase compared with Franka joint limits (remembered values, to be checked: q4 ∈ [−3.07, −0.07], q2 ∈ ±1.76, q6 ∈ [−0.02, 3.75]) and compared with the training trajectory of the same seed, and at the eef position relative to the pot centre and rim, to decide whether it is a joint-limit block or a contact block. If a joint sits at its limit while being commanded further, the fix must change how the policy maps the (shifted) handle position to joint motion; if it is contact with the pot wall/rim, the fix must make the approach come from higher/further out.

```python
lim_lo = np.array([-2.8973,-1.7628,-2.8973,-3.0718,-2.8973,-0.0175,-2.8973]); lim_hi = np.array([2.8973,1.7628,2.8973,-0.0698,2.8973,3.7525,2.8973])
k=0; s=seeds_tg[k]
for t in [0,20,40,60,100,200,300]:
    q_tg = O_tg[k,t,19:26]; q_tr = O_tr[s,t,19:26]
    print(f't={t:3d} q0 tg {np.round(q_tg,2)}  tr {np.round(q_tr,2)}  margin-to-limit tg {np.round(np.minimum(q_tg-lim_lo, lim_hi-q_tg),2)}')
print('eef0 pos tg t=200', O_tg[k,200,54:57], 'pot', O_tg[k,200,0:3], 'h0', O_tg[k,200,7:10])
print('eef0 pos tr t=200', O_tr[s,200,54:57], 'pot', O_tr[s,200,0:3], 'h0', O_tr[s,200,7:10])
# across all failing target eps: at t=300, offsets g->h and joint margins
for k in range(20):
    t=300
    q0 = O_tg[k,t,19:26]; q1 = O_tg[k,t,69:76]
    print(f'seed {seeds_tg[k]:2d} succ {int(tg["success"][k])} g0h0 {np.round(O_tg[k,t,13:16],3)} g1h1 {np.round(O_tg[k,t,16:19],3)} minmargin q0 {np.minimum(q0-lim_lo, lim_hi-q0).min():.2f} (j{np.argmin(np.minimum(q0-lim_lo, lim_hi-q0))}) q1 {np.minimum(q1-lim_lo, lim_hi-q1).min():.2f} (j{np.argmin(np.minimum(q1-lim_lo, lim_hi-q1))}) potz {O_tg[k,t,2]:.3f}')
```