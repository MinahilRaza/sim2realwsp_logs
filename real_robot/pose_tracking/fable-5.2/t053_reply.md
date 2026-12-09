HYPOTHESIS: Two causes: (1) the policy's fast frame-to-frame velocity feedback, passed to the arm by the robot's 0.2 s look-ahead and held for five steps at a time, has a loop gain above 1 and produces the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

Three results. For goal 0, the recorded goal position is 0.987 m from the shoulder while a fully straight arm reaches about 0.974 m, so on the robot that goal was about 1.3 cm out of reach; the saved policy's predicted 0.031 m is therefore within about 2 cm of the best achievable and cannot be improved much. On the recorded observations the saved policy's joint targets differ from the original's by 0.03-0.07 rad during the reach and 0.01-0.03 rad at hold in training, and by up to 0.22 rad in the oscillating hold phase of the target rollouts, which is where the change is intended. In the delay sweep on the training side the saved policy gives 99, 99, 99 and 96 of 100 at delays of 0, 0.04, 0.1 and 0.2 s, against 95, 94, 93 and 45 for the original, so it is more tolerant of delay than the original. At 0.2 s, though, 3 rollouts still oscillate, so the margin is finite. Next I will check whether a weaker velocity setting removes those: averaging at 0.35, 0.25 and 0 compared with the saved 0.5, at a 0.2 s delay on the training side and with 0.1 and 0.2 s of extra dead time on the robot side.

```python
route = lambda Wd: edit_body_route(Wd, 0.8, 0.8)
cand = [('avg x0.5 (saved)', Wsaved), ('avg x0.35', route(edit_vel_average(Wn, 0.35))), ('avg x0.25', route(edit_vel_average(Wn, 0.25))), ('velocity 0', edit_combo(Wn, 0.0, 0.8)), ('original', Wn)]
t0 = time.time()
print(f'{"candidate (+ routing 0.8)":22s} | training-side delay 0.2 s: succ/osc | delay 0.3 s | robot-side dead +0.1 s | dead +0.2 s | dead +0.2 s with sh1 play')
for name, Wv in cand:
    a = sim_train_batch2(Wv, TGT_tr, Q0_tr, AH0_tr, F1_tr, delay=10); a2 = sim_train_batch2(Wv, TGT_tr, Q0_tr, AH0_tr, F1_tr, delay=15)
    b = sim_target_batch(Wv, TGT_tr, Q0_tr, AH0_tr, dead=DEAD + 0.1); c = sim_target_batch(Wv, TGT_tr, Q0_tr, AH0_tr, dead=DEAD + 0.2); d = sim_target_batch(Wv, TGT_tr, Q0_tr, AH0_tr, dead=DEAD + 0.2, play=(0, 0.012, 0, 0, 0, 0))
    f = lambda r: f'{r["ok"].sum():3d}/{(r["vmax"] > 0.2).sum():3d}'
    print(f'{name:22s} | {f(a)} | {f(a2)} | {f(b)} | {f(c)} | {f(d)}')
# which rollouts oscillate for the saved policy at 0.2 s training delay, and in which joints?
a = sim_train_batch2(Wsaved, TGT_tr, Q0_tr, AH0_tr, F1_tr, delay=10, rec_actions=True); osc = np.where(a['vmax'] > 0.2)[0]
print('saved policy, training-side delay 0.2 s: oscillating rollouts', osc, 'goals', [np.round(R['goal'][i], 2).tolist() for i in osc])
for i in osc: print(f'   rollout {i}: tail action std a0..a5 {a["a"][-100:, i, :6].std(0).round(3)}, tail speed max {a["vmax"][i]:.2f}, final dist {a["dfin"][i]:.3f}')
print('time %.0f s' % (time.time() - t0))
```