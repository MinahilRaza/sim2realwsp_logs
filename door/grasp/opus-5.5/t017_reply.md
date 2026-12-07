HYPOTHESIS: The target gripper's fingers are weak and slow (force-limited, about 0.05 m/s). The policy starts opening the gripper only when the hand is about 5–7 cm from the handle along its approach (local x), with the handle already about 2.3–3.7 cm to the side along the finger axis. The opening finger 1 then sweeps into the handle; the strong training finger pushes through, the weak target finger is blocked.

Contact is now quantified. In training, finger 1 lagged finger 2 by more than 1 cm while opening in only 3 of 100 episodes. In the target that happened in 5 of 20 episodes (5, 6, 7, 9, 16), with 14 at 0.008. Every one of these lagging episodes failed, or was delayed by 40–330 steps, except 6. Contact is more likely when the handle is laterally closer when opening starts (corr(ly, lag) = -0.5 in training). The two training jams (9, 56) look the same, so the target just makes an existing weak spot far more common. Physically, the gripper needs to be open before the handle enters finger 1's sweep, and the slower target finger needs more lead time: at 0.05 m/s it takes about 14 steps to open, during which the hand moves about 5 cm along local x. Next I'll find what drives the opening decision. I'll do finite-difference sensitivity of the a7 pre-activation to each input field group on approach states (steps 15–45), using counterfactual forward passes only. That should show whether opening is triggered by the hand-handle vector, by time-correlated arm state, or by the gripper's own readings.

```python
x_tr = np.asarray(res_tr[0]).reshape(100,500,64)
def pre_out_from_x(xn, Wd=None):
    Wd = Wd or W
    h0 = np.tanh(xn@Wd['W0'].T + Wd['b0']); h1=np.tanh(h0@Wd['W1'].T+Wd['b1']); return h1@Wd['W2'].T+Wd['b2'], h0, h1
W = {k:np.asarray(v) for k,v in current_weights().items()}
xs = x_tr[:, 15:46].reshape(-1,64)
base,_,_ = pre_out_from_x(xs)
print('a7 pre mean/std on approach', base[:,7].mean().round(3), base[:,7].std().round(3))
sens = {}
for k,s in OBS_FIELDS.items():
    # perturb each input dim by +1 std (normalized units) one at a time, record mean |delta a7| and mean delta
    for j in range(s.start, s.stop):
        xp = xs.copy(); xp[:,j]+=0.5
        d = pre_out_from_x(xp)[0][:,7]-base[:,7]
        sens[(k,j)] = (np.abs(d).mean(), d.mean())
df = pd.DataFrame([(k,j,v[0],v[1]) for (k,j),v in sens.items()], columns=['field','j','mean_abs','mean'])
print(df.sort_values('mean_abs',ascending=False).head(20).round(3).to_string())
print(df.groupby('field').mean_abs.sum().sort_values(ascending=False).round(3))
```