HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy's hold feedback, tuned to the light cube, leaves a steady sink of the held cube (about 1.7 mm per 200 steps) and its marginal grasps lose or jam the heavy cube, with episode 6 being a stall whose mechanics I still need to explain.

The last run shows the hold feedback in numbers. In training the held cube does not sink (cube z change over steps 300-499 is +0.03 mm on average over 88 episodes), while in the target it sinks by 1.67 mm on average, final heights are lower (mean 0.8578 vs 0.8635, minimum 0.8431 vs 0.8502), and the mean lift action in the target is about -0.08 on joint 1 at every height from 0.848 to 0.868 m, twice the training value, without restoring the height. So the policy does push harder under the heavy load but not enough to stop the sink. The 792 target samples at 0.826-0.835 m (the episode 6 stall) are odd: mean a1 is +0.08, i.e. slightly downward, yet the arm does not descend, which the payload alone cannot explain. I will apply the joint response model to the episode 6 stall and to normal target holds to see what net external load each joint feels there, and look at the wrist joints and joint limits. If the inferred load in the stall has the opposite sign to the payload load, something is physically supporting the arm (contact or a joint limit) and the stall is a geometric jam; if it matches the payload, the policy is simply balancing the weight at too low a height and stronger lift would release it.

```python
def joint_load(O, A, e, lo, hi):
    out = []
    for j in range(7):
        coef = res[j][0]
        dq = O[e, lo+1:hi+1, 10 + j] - O[e, lo:hi, 10 + j]
        a = A[e, lo:hi, j]; v = O[e, lo:hi, 31 + j]
        r = (dq - (coef[0]*a + coef[1]*v + coef[2])).mean()
        out.append(r / coef[0])
    return np.array(out)

print('inferred external load per joint in action units (positive = pushes joint positive)')
print(' target ep 6 stall, steps 150-498 :', joint_load(Go, Ga, 6, 150, 498))
print(' target ep 6 stall, steps 150-300 :', joint_load(Go, Ga, 6, 150, 300))
print(' target ep 1 hold,  steps 150-498 :', joint_load(Go, Ga, 1, 150, 498))
print(' target ep 5 hold,  steps 150-498 :', joint_load(Go, Ga, 5, 150, 498))
print(' train  ep 6 hold,  steps 150-498 :', joint_load(To, Ta, 6, 150, 498))
print(' train  ep 1 hold,  steps 150-498 :', joint_load(To, Ta, 1, 150, 498))
print(' target ep 16 jam,  steps 150-398 :', joint_load(Go, Ga, 16, 150, 398))
print(' target ep 15 hover,steps 200-498 :', joint_load(Go, Ga, 15, 200, 498))

print('\nmean actions:')
print(' target ep 6 stall 150-498:', Ga[6, 150:498].mean(axis=0))
print(' target ep 1 hold  150-498:', Ga[1, 150:498].mean(axis=0))
print(' train  ep 6 hold  150-498:', Ta[6, 150:498].mean(axis=0))

print('\njoint positions (rad):')
print(' target ep 6 at 200:', Go[6, 200, 10:17], ' at 499:', Go[6, 499, 10:17])
print(' train  ep 6 at 200:', To[6, 200, 10:17], ' at 499:', To[6, 499, 10:17])
print(' range of joint positions over all train data: min', To[..., 10:17].min(axis=(0, 1)), 'max', To[..., 10:17].max(axis=(0, 1)))

# fingertip clearance: lowest eef z reached with fingers open or closed in train; and eef z in the stall
print('\nlowest eef z in train data: %.4f ; eef z in ep 6 stall: mean %.4f min %.4f' % (To[..., 47].min(), Go[6, 150:, 47].mean(), Go[6, 150:, 47].min()))
print('cube half height estimate (rest z - 0.80): ep 6 %.4f' % (Go[6, 20, 2] - 0.80))
# action chatter amplitude in the stall vs normal hold
print('std of a1,a3,a5 target ep 6 stall:', Ga[6, 150:498][:, [1, 3, 5]].std(axis=0), '| target ep 1 hold:', Ga[1, 150:498][:, [1, 3, 5]].std(axis=0))
print('fraction of clipped (|a|=1) arm actions target ep 6 stall:', (np.abs(Ga[6, 150:498, :7]) >= 0.999).mean(axis=0))
```