HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor). The policy's anticipatory close is timed for the training carton's top, and the network has no carton-height pathway, so it closes at or above the shorter carton's tapered top and the grasps pinch, miss or slip.

Repurposing units looks safe. Replacing the least-important layer-0 unit (88) or layer-1 unit (82) by its mean changes actions by only ~0.005 on average, versus natural step-to-step action changes of ~1.0 (arm) and ~1.3 (gripper), since the policy is very jittery. For the top-referenced gate I'll use the signal s = ez - (2·mz - 0.80), the hand's height above the carton top estimated from the carton's resting centre height and the 0.80 m floor. It must penalise the close only while the hand is above roughly the training-equivalent onset height, and be inactive while holding or lifting. To set the threshold without tuning it to target episodes, I'll measure s from the training data: at the anticipatory onset, at the clamp, during lift/carry hold, and in the first 30 steps, plus the gripper pre-activation in the first 30 steps. The gate's midpoint should sit just above the training onset range and well above all holding states.

```python
def s_gate(ob):
    return ob[...,O['eef_pos']][...,2] - (2*ob[...,O['milk_pos']][...,2] - 0.80)
str_ = s_gate(otr); stg_ = s_gate(otg)
on_tr = [(e,onset_step(otr,e)) for e in range(100)]
on_tg = [(i,onset_step(otg,i)) for i in range(20)]
s_on_tr = np.array([str_[e,t] for e,t in on_tr if t>0]); s_on_tg = np.array([stg_[i,t] for i,t in on_tg if t>0])
s_cl_tr = np.array([str_[int(r.ep),int(r.tclamp)] for _,r in cltr.iterrows() if r.tclamp>0])
print('train s at onset pct 5/25/50/75/95:', np.round(np.percentile(s_on_tr,[5,25,50,75,95]),3))
print('target s at onset:', np.round(s_on_tg,3))
print('train s at clamp pct:', np.round(np.percentile(s_cl_tr,[5,25,50,75,95]),3))
for name,ob,ph,sg in [('train',otr,tr['phases'],str_),('target',otg,tg['phases'],stg_)]:
    for k,pi in [('grasp',1),('lift',2),('carry',3)]:
        m = ph[:,:,pi]
        print(name,k,'s pct 50/95/99/max:', np.round(np.percentile(sg[m],[50,95,99,100]),3))
g_all_tr = preout(otr[:,:30].reshape(-1,64))[:,7].reshape(100,30)
print('train g_pre steps 0-30: frac>0', (g_all_tr>0).mean().round(3), 'median', np.median(g_all_tr).round(2), 'p95', np.percentile(g_all_tr,95).round(2))
print('train s steps 0-30 min', str_[:,:30].min().round(3))
```