HYPOTHESIS: The target handle joint has much higher resistance (friction/damping-like: it no longer moves under light touches that swing the training handle by up to 0.15 rad, and it lags ≈0.3–0.5 s behind the push at contact); the policy, which learned on a free-swinging handle, reacts to the lagging handle and the resulting state deviations (eef x-overshoot, closing fingers, altered joint accelerations) by halving its push, so the handle stalls at ≈0.9 rad instead of reaching the ≈1.3 rad latch-release angle.

Strong evidence from the divergence table: in training the handle wobbles by up to −0.145 rad while the eef is still 11 cm away (ep0, 17: light contact with the lever end swings it), whereas in the target it never moves below −0.002 until a deliberate push, and even then starts 3–9 steps later than in training before turning at the same rate. So the handle in the target is "stiff" (a resisting torque threshold), while lever geometry and latch angle are unchanged. Next I localize what in the policy reduces the push: I define the turning phase, compute the mean training action there (push direction in joint space), and run counterfactual forward passes on target turning-phase observations where I replace single feature groups (gripper_qpos, handle_to_eef, joint_acc, joint_vel, handle_qpos, eef_quat) by their matched-training values at the same handle angle, to see which deviations account for the weaker push. If restoring one or two groups restores a saturated push, I know which input pathways to edit.

```python
W = {n: load(n) for n in NAMES}
print({n: W[n].shape for n in NAMES})
mean, var = NORM['obs_mean'], NORM['obs_var']
print('obs std joint_acc', np.sqrt(var[42:49]).round(2), ' joint_vel', np.sqrt(var[35:42]).round(2), ' h2e', np.sqrt(var[10:13]).round(3), ' grip', np.sqrt(var[60:62]).round(3), 'handle', np.sqrt(var[13]).round(3))
def phase_mask(O):
    d=np.linalg.norm(O[...,10:13],axis=-1)
    return (d<0.06)&(O[...,13]>0.1)&(O[...,13]<1.2)&(O[...,6]<0.1)
mtr=phase_mask(Otr); mtg=phase_mask(Otg)
Atr_turn=Atr[mtr]; Atg_turn=Atg[mtg]
print('turn-phase steps train',mtr.sum(),'target',mtg.sum())
print('mean action train turn:', Atr_turn.mean(0).round(2)); print('mean action target turn:', Atg_turn.mean(0).round(2))
print('frac |a_i|>0.95 train:', (np.abs(Atr_turn)>0.95).mean(0).round(2)); print('frac |a_i|>0.95 target:', (np.abs(Atg_turn)>0.95).mean(0).round(2))
push_dir = Atr_turn[:,:7].mean(0); push_dir/=np.linalg.norm(push_dir)
print('push dir', push_dir.round(2))
def push(A): return (A[...,:7]@push_dir)
print('push proj train %.2f target %.2f'%(push(Atr_turn).mean(), push(Atg_turn).mean()))
# verify forward pass reproduces recorded actions
out = policy_act(W, Otr[0,:50]); print('max |policy - recorded|', np.abs(out-Atr[0,:50]).max())
```