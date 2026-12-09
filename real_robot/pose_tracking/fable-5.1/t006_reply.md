HYPOTHESIS: the real arm follows commands with a much larger lag than the training actuation (0.04 s delay + 0.10 s tracking), because the controller sends 0.2 s trajectory commands at 10 Hz and the SDK adds its own latency, so the policy's fast corrections arrive late and it overshoots/oscillates around the goal

The loop timing is mostly 20 ms with some 40–60 ms steps (likely the RPC sends), i.e. 2.4–20 s rollouts stopped by hand; none succeeded. The step test will quantify the real arm's response: I will compute the average step response curve for the 0.1 s and 0.2 s trajectory durations (time to 10%, 50%, 90% of the step) and compare with the training model's response (0.04 s delay, then a reference with 0.10 s tracking time constant, max 1.2 rad/s). Confirmation: the real arm's response to a step is delayed by more than ~0.1 s and reaches 90% only after ~0.3 s or more, i.e. substantially slower than training.

```python
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1,2, figsize=(12,4))
for i,(dur,g) in enumerate(lat.groupby('duration')):
    bins = np.arange(0, 1.25, 0.025)
    idx = np.digitize(g['t_rel_s'], bins)
    m = g.groupby(idx)['step_fraction'].median()
    tb = bins[np.clip(m.index.values-1,0,len(bins)-1)] + 0.0125
    ax[0].plot(tb, m.values, label=f"dur={dur}")
    for r, gg in g.groupby('repeat'):
        ax[1].plot(gg['t_rel_s'], gg['step_fraction'], '.', ms=3, label=f"d{dur} r{r}")
    # times to 10/50/90%
    def t_frac(f):
        s = gg_all = g.sort_values('t_rel_s')
        # per repeat
        ts=[]
        for r, gg in g.groupby('repeat'):
            gg = gg.sort_values('t_rel_s')
            above = gg[gg['step_fraction']>=f]
            ts.append(above['t_rel_s'].iloc[0] if len(above) else np.nan)
        return np.nanmedian(ts), np.nanmin(ts), np.nanmax(ts)
    print(f"duration {dur}: n_repeats={g['repeat'].nunique()}, t10={t_frac(0.1)}, t50={t_frac(0.5)}, t90={t_frac(0.9)}, t98={t_frac(0.98)}")
# training-side model: delay 0.04 then reference generator with tau 0.1 toward goal, step 0.08 rad
from importlib import reload
def ref_model(step=0.08, delay=0.04, tau=0.10, vmax=1.2, amax=8.0, T=1.2, dt=0.002):
    q=0.0; v=0.0; out=[]; ts=np.arange(0,T,dt)
    for t in ts:
        goal = step if t>=delay else 0.0
        cap = min(vmax, abs(goal-q)/tau)
        qn, vn = advance_ref_scalar(q, v, goal, cap, vmax, amax, dt)
        q, v = qn, vn
        out.append(q)
    return ts, np.array(out)/step
def advance_ref_scalar(q,v,goal,cap,vmax,amax,dt):
    # reuse wrapper's advance_reference on arrays of size 1
    import numpy as _np
    qn, vn = advance_reference(_np.array([q]), _np.array([v]), _np.array([goal]), _np.array([cap]), vmax, amax, dt)
    return float(qn[0]), float(vn[0])
# bring in the wrapper's advance_reference without importing the module (it imports onnxruntime lazily, config ok)
import importlib.util, sys
sys.path.insert(0,'/data/robot_code')
spec = importlib.util.spec_from_file_location('wrap', '/data/robot_code/spot_arm_pose_reach_policy_wrapper.py')
wrap = importlib.util.module_from_spec(spec); spec.loader.exec_module(wrap)
advance_reference = wrap.advance_reference
ts, frac = ref_model()
ax[0].plot(ts, frac, 'k--', label='train model (0.04 delay + ref gen)')
ax[0].legend(); ax[0].set_xlabel('t since command (s)'); ax[0].set_ylabel('step fraction'); ax[0].grid()
ax[1].set_xlim(0,0.8); ax[1].grid()
plt.savefig('/work/step_test.png', dpi=100)
for f in [0.1,0.5,0.9,0.98]:
    print("train model t%d = %.3f" % (f*100, ts[np.argmax(frac>=f)]))
```