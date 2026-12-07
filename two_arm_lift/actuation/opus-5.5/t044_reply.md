HYPOTHESIS: Robot0's joint damping is about halved in the target environment, so robot0 approaches too fast and overshoots, pushing or rotating the pot before both grippers close, and holds it less steadily.

Close to the handle (target data, within 5 cm before the grasp), robot0's commands are saturated on 8-38% of joint-steps. The A correction is lost to clipping on only 4-23% of them, and on 6-34% at 5-12 cm. So A's damping acts on most of the approach where the pot gets pushed, but not on the fastest saturated stretches. One exception: joint 6 changes more than intended near the handle (0.26 versus a |K*v| of 0.17), which I should keep in mind.

Before deciding whether the saturated stretches need a second mechanism, I want to see again how the 10 target failures fail: never grasped, grasped but never lifted, or lifted then dropped. Each needs a different remedy, so I will print phase first-steps and returns for the matched training and target episodes (seeds 0-19) together with robot0's grasp activity. If most failures happen before or during the grasp, damping the approach is the right lever. If many are drops during the hold, the hold phase needs its own check.

```python
import pandas as pd
lab = pd.read_csv('/data/rollout_labels.csv')
t_tg = lab[lab.file.str.contains('target')].set_index('seed')
t_tr = lab[lab.file.str.contains('train')].set_index('seed').loc[t_tg.index]
cols = ['label','episode_return','reach0','reach1','grasp0','grasp1','lift','success']
m = t_tg[cols].join(t_tr[cols], lsuffix='_tg', rsuffix='_tr')
pd.set_option('display.width', 250)
print(m[[c+'_tg' for c in cols]+['label_tr','episode_return_tr','lift_tr','success_tr']].to_string())
# per target episode: fraction of last 100 steps with lift, grasp0, grasp1; final pot height
ph = tg['phases']; obs = tg['obs']
for e in range(20):
    potz = obs[e, :, 2]
    print(e, int(tg['seed'][e]), 'succ', bool(tg['success'][e]),
          'last100 lift %.2f g0 %.2f g1 %.2f' % tuple(ph[e, 400:, [4, 2, 3]].mean(1)),
          'potz max %.3f end %.3f' % (potz.max(), potz[-1]),
          'g0 onsets', int((np.diff(ph[e, :, 2].astype(int)) == 1).sum()),
          'g1 onsets', int((np.diff(ph[e, :, 3].astype(int)) == 1).sum()))
```