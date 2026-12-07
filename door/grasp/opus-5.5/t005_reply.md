HYPOTHESIS: The target environment has a weaker or slower gripper. Finger closing speed saturates near 0.05 m/s where training reaches 0.065 m/s or more, and late in the episode one finger is pushed fully open (0.040) where training holds about 0.026. The handle therefore isn't gripped as firmly, and the policy's open-loop grip and turn timing goes wrong.

In episode 2 the target fingers closed at a flat ~0.050 m/s for three steps even though the command (+0.27 to +0.31) was larger than in training (+0.09 to +0.22), where they reached 0.065 m/s. That points to a lower force limit or higher damping on the fingers. Late in the episode the target fingers sit at [0.040, -0.0004]: one finger is at its open limit, so the grip on the handle yields much more. Next I'll quantify the gripper response across all episodes. I'll compare peak finger speeds, finger speed versus the a7 command in free motion (handle far away), and finger positions while the handle is held (late phase), training versus target. A consistently lower speed cap and a consistently more open, asymmetric holding posture across all target episodes would confirm a weaker gripper. Identical free-motion response would point to the door or handle instead.

```python
h2e = OBS_FIELDS['handle_to_eef_pos']
def gstats(Ob,Ac):
    gvv = Ob[:,:,gv]; gqq = Ob[:,:,gq]
    dist = np.linalg.norm(Ob[:,:,h2e],axis=-1)
    return gvv,gqq,dist
for nm,Ob,Ac in [('train',O,A),('targ',Ot,At)]:
    gvv,gqq,dist = gstats(Ob,Ac)
    print(nm,'max closing speed finger1 (first 30 steps) per ep:', np.round(-gvv[:20,:30,0].min(1),3))
    print(nm,'max opening speed finger1 (steps 30-80):', np.round(gvv[:20,30:80,0].max(1),3))
    print(nm,'all-ep max |gv|', np.abs(gvv).max().round(3), ' 99pct', np.percentile(np.abs(gvv),99).round(3))
    late = gqq[:20,300:,:].mean(1)
    print(nm,'late mean finger qpos f1:', late[:,0].round(3))
    print(nm,'late mean finger qpos f2:', late[:,1].round(3))
    print(nm,'late mean dist handle-eef:', dist[:20,300:].mean(1).round(3))
```