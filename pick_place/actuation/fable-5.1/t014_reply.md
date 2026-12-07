HYPOTHESIS: the target arm has a 2-step command dead time and about half the stiffness; the arm is therefore slower and lags, and the policy's gripper-closing schedule (learned relative to a fast descent) runs ahead of the hand: fingers reach carton width before the hand is at grasp height, pushing the carton over or missing it.

The averaged signed Jacobians are mixed (damping on joints 0 and 4, anti-damping on 1 and 6), so a simple "PD gain" description of the policy is not adequate; the gripper command depends mostly on relative carton height and finger position. I will now test the timing hypothesis directly in the data: for every training and target episode, find the step when the fingers first close to 0.030 m (near carton width 0.025 per finger) and record the hand height above the carton centre and horizontal offset at that moment, plus the height at the first grasp. If in training the hand is already near grasp height (≈5–6 cm above the centre) when fingers reach 0.030 while in the target it is still much higher, the coordination hypothesis is confirmed.

```python
def timing(env, E):
    rows=[]
    for e in range(E):
        o=env['obs'][e]; g=o[:,60]; a7=env['actions'][e,:,7]
        milk=o[:,7:10]; eef=o[:,49:52]
        dz = eef[:,2]-milk[:,2]; dxy = np.linalg.norm(eef[:,:2]-milk[:,:2],axis=1)
        t30 = np.argmax(g<0.030) if (g<0.030).any() else -1
        tg_ = env['phase_first_step'][e,1]
        # first sustained close: first t where a7>0 for 5 consecutive steps
        pos = (a7>0).astype(int); run = np.convolve(pos, np.ones(5,int), 'valid'); tsc = np.argmax(run==5) if (run==5).any() else -1
        rows.append(dict(ep=e, succ=int(env['success'][e]), t_close=tsc, dz_close=dz[tsc] if tsc>=0 else np.nan, dxy_close=dxy[tsc] if tsc>=0 else np.nan,
                         t_f30=t30, dz_f30=dz[t30] if t30>=0 else np.nan, dxy_f30=dxy[t30] if t30>=0 else np.nan,
                         t_grasp=tg_, dz_grasp=dz[tg_] if tg_>=0 else np.nan, dxy_grasp=dxy[tg_] if tg_>=0 else np.nan))
    return pd.DataFrame(rows)
dtr = timing(tr,100); dtg = timing(tg,20)
pd.set_option('display.width',250)
print('TRAIN summary (median):'); print(dtr.median(numeric_only=True).round(3))
print(dtr.iloc[:20].round(3).to_string())
print('TARGET:'); print(dtg.round(3).to_string())
```