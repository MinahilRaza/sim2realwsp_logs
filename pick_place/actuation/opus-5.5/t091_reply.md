HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. The arm therefore moves at ~0.5–0.7× the training speed, and the policy, which reads its low joint_vel as "arriving", closes the gripper too early and above or off the carton, toppling it or pinching weakly.

release_info needs the full recorded arrays (obs, actions, phases, phase_first_step, success, E). I'll load them from the npz files explicitly to avoid guessing kernel variable names. Then I'll compare the release position (carton x, y at the first sustained open command after lift), the hand velocity and the landing point between matched target and train episodes. A consistent x-shift across target episodes, rather than only ep 13, would indicate a systematic carry-phase effect of the slower servo.

```python
dtr = np.load('/data/train_rollouts.npz'); dtg = np.load('/data/target_rollouts.npz')
RI_tr = release_info(dtr['obs'], dtr['actions'], dtr['phases'], dtr['phase_first_step'], dtr['success'], 100)
RI_tg = release_info(dtg['obs'], dtg['actions'], dtg['phases'], dtg['phase_first_step'], dtg['success'], 20)
cols = ['e','t','mx','my','dz','vx','vy','vz','landx','landy','succ']
dtr_ = pd.DataFrame(RI_tr, columns=cols); dtg_ = pd.DataFrame(RI_tg, columns=cols)
print('train median', dtr_[cols[1:]].median().round(3).to_dict())
print('target median', dtg_[cols[1:]].median().round(3).to_dict())
m20 = dtr_[dtr_.e < 20].set_index('e'); t20 = dtg_.set_index('e')
j = m20[['t','mx','my','dz','vx','vy','landx','landy','succ']].join(t20[['t','mx','my','dz','vx','vy','landx','landy','succ']], lsuffix='_tr', rsuffix='_tg', how='inner')
print(j.round(3).to_string())
```