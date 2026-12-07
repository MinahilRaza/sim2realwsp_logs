HYPOTHESIS: The target environment makes the arm respond more slowly or more weakly to the same joint-position actions, for example through a lower controller gain, a smaller action scale or more damping, so every phase is delayed and grasps are lost or never made.

Target success is 11/20 against 18/20 for the same initial states in training. In the target episodes that do succeed, every phase is reached 30 to 50 steps later; for example episode 0 grasps at step 113 instead of 80 and places at 190 instead of 133. The failures mostly grasp late or never, and only 3 of the 9 failed episodes ever reach lift. A uniform delay like this suggests the arm dynamics differ, rather than the perception. I will now measure the joint response per action, i.e. how far each joint moves in one step relative to 0.05·a, separately for each joint in each environment. I will also check the gripper finger response. If every joint in the target moves only a fraction of the commanded change, that confirms weaker actuation. A ratio that differs only on specific joints or only on the gripper would point to something more local.

```python
obs_tr, act_tr = tr['obs'], tr['actions']; obs_tg, act_tg = tg['obs'], tg['actions']
F = {str(k): v for k, v in zip(tr['obs_fields'], range(len(tr['obs_fields'])))}
print(tr['obs_fields'])
from collections import OrderedDict
print(OBS_FIELDS)
jp = OBS_FIELDS['joint_pos']; jv = OBS_FIELDS['joint_vel']; gq = OBS_FIELDS['gripper_qpos']
def resp(obs, act, steps=slice(0,499)):
    dq = obs[:,1:,jp] - obs[:,:-1,jp]           # E,499,7
    cmd = 0.05*np.clip(act[:,:-1,:7],-1,1)
    out=[]
    for j in range(7):
        x = cmd[:,steps,j].ravel(); y = dq[:,steps,j].ravel()
        out.append((np.dot(x,y)/np.dot(x,x), np.corrcoef(x,y)[0,1], np.abs(y).mean()))
    return np.array(out)
print('train (slope, corr, mean|dq|) per joint\n', resp(obs_tr[:20],act_tr[:20]).round(3))
print('target\n', resp(obs_tg,act_tg).round(3))
print('train early steps 0-60\n', resp(obs_tr[:20],act_tr[:20],slice(0,60)).round(3))
print('target early steps 0-60\n', resp(obs_tg,act_tg,slice(0,60)).round(3))
```