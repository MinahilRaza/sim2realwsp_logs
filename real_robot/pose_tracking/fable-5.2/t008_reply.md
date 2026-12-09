HYPOTHESIS: The robot's control loop sends the arm command only every 5th policy step (10 Hz) as a 0.2 s trajectory through a blocking SDK call, so the arm responds much later and more slowly than the 0.04 s delay of the training rollouts, and the policy then oscillates around goals it reaches.

The step test shows that a single command with the controller's 0.2 s duration starts moving the joint after about 0.06 s, is half done at 0.13 s and 90% done at 0.19 s; with a 0.1 s duration it is half done at 0.08 s. So the real arm has roughly 0.04 s of dead time plus a ramp as long as the commanded duration, with no overshoot (peak fraction 1.00). That is slower than the 0.04 s training delay, but the controller also sends a reference predicted 0.2 s ahead, which may cancel part of it, so the net lag is not known yet. Next I will load all 20 robot logs and measure the loop period, the interval between sent commands, and the hold gate activity. A loop period near 20 ms with sends every 100 ms would confirm the code reading; a longer loop period would add a time-scale mismatch on top.

```python
logs = []
for f in files:
    d = pd.read_csv(f, low_memory=False)
    logs.append(d)
names = [os.path.basename(f)[13:] for f in files]
T = np.load('/data/target_rollouts.npz', allow_pickle=True)
R = np.load('/data/train_rollouts.npz', allow_pickle=True)
print('target keys', T.files)
print('train keys', R.files)
print('target lengths', T['length'])

rows = []
for k, d in enumerate(logs):
    lt_ = d['loop_t'].values.astype(float)
    tt = d['t'].values.astype(float)
    dl = np.diff(lt_)
    st = d['sent_arm_t'].values.astype(float)
    new = np.r_[True, np.diff(st) != 0]
    send_idx = np.where(new)[0]
    send_gap_steps = np.diff(send_idx)
    send_gap_t = np.diff(st[send_idx])
    hh = pd.to_numeric(d['hold_held'], errors='coerce').values
    rows.append(dict(k=k, n=len(d), npz_len=int(T['length'][k]), ran=int(d['policy_ran'].sum()),
                     dt_med=np.median(dl)*1e3, dt_mean=dl.mean()*1e3, dt_p95=np.percentile(dl,95)*1e3, dt_max=dl.max()*1e3,
                     frac_gt25=(dl>0.025).mean(),
                     proc_med=np.median(tt-lt_)*1e3, proc_max=(tt-lt_).max()*1e3,
                     send_steps=np.median(send_gap_steps), send_ms=np.median(send_gap_t)*1e3, send_ms_max=send_gap_t.max()*1e3,
                     dur=d['sent_arm_duration'].iloc[5], held_frac=np.nanmean(hh), dur_s=lt_[-1]-lt_[0]))
tim = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(tim.round(2).to_string())
print('npz t column, rollout 1, first 8:', np.round(T['t'][1][:8],4), ' diffs median', np.nanmedian(np.diff(T['t'][1])))
```