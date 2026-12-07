HYPOTHESIS: the target cube is ~20% larger and hence ~60% heavier; the policy hovers where its lift command balances the payload, and with the heavier cube (and wider finger spacing) this equilibrium drops ~1.3 cm to only ~1 cm above the success height, so the held cube sags below 0.84 m in some episodes; collisions of a finger with the top of the wider cube during the offset descent are a secondary failure mode.

The vertical-action proxy shows that during the hover the target policy is already commanding more upward motion than in training (joint-2 action ≈ −0.15 vs −0.03) yet the eef stays lower — consistent with a static equilibrium: a joint impedance controller (kp 50, gravity compensation for the arm only) sags under the cube weight until the policy's position-dependent lift command balances it, and a 4.9 cm cube weighs ~1.6× a 4.2 cm one. So the fix has to make the policy command more lift at a given height (raise its set point) rather than change what it perceives about the grasp — unless the counterfactuals show gripper_qpos is suppressing the lift. I will now run group-wise counterfactual forward passes on the target hover observations (replace gripper_qpos with training-like values; shift cube z, eef z, gripper_to_cube z, joint positions) and measure the change in the vertical action proxy, and do the reverse substitution on training hover observations. If gripper_qpos substitution barely changes the lift command while height-related inputs do, the payload/set-point explanation stands and the edit should raise the height set point via those inputs.

```python
mu = NORM['obs_mean']; sd = np.sqrt(NORM['obs_var']+NORM['epsilon'])
print('norm sd of cube z, dz, eef z, gripper_qpos:', sd[2].round(4), sd[9].round(4), sd[47].round(4), sd[56:58].round(4))
held_eps = np.where(htg.cubez.values>0.835)[0]
O_hover_tg = otg[held_eps,-100:,:].reshape(-1,60)
O_hover_tr = otr[succ_tr,-100:,:].reshape(-1,60)
def act(O): return policy_act(W, O)
base_tg = vz(act(O_hover_tg)).mean(); base_tr = vz(act(O_hover_tr)).mean()
print('baseline vz: target %.5f train %.5f' % (base_tg, base_tr))
def cf(O, fn, label, base):
    O2 = O.copy(); fn(O2); v = vz(act(O2)).mean()
    print('%-45s vz=%.5f  (delta %+.5f)' % (label, v, v-base))
print('--- target hover counterfactuals ---')
cf(O_hover_tg, lambda O: O.__setitem__((slice(None),slice(56,58)), np.array([0.0205,-0.0205])), 'gripper_qpos -> train hold (+-0.0205)', base_tg)
cf(O_hover_tg, lambda O: O.__setitem__((slice(None),slice(58,60)), 0.0), 'gripper_qvel -> 0', base_tg)
for dzv in [-0.005,-0.01,-0.02]:
    cf(O_hover_tg, lambda O: O.__setitem__((slice(None),2), O[:,2]+dzv), 'cube z %+.3f' % dzv, base_tg)
    cf(O_hover_tg, lambda O: O.__setitem__((slice(None),47), O[:,47]+dzv), 'eef z %+.3f' % dzv, base_tg)
    cf(O_hover_tg, lambda O: O.__setitem__((slice(None),9), O[:,9]+dzv), 'g2c z %+.3f' % dzv, base_tg)
    def f(O, dzv=dzv): O[:,2]+=dzv; O[:,47]+=dzv
    cf(O_hover_tg, f, 'cube z & eef z %+.3f' % dzv, base_tg)
print('--- train hover counterfactuals ---')
cf(O_hover_tr, lambda O: O.__setitem__((slice(None),slice(56,58)), np.array([0.025,-0.025])), 'gripper_qpos -> target hold (+-0.025)', base_tr)
cf(O_hover_tr, lambda O: O.__setitem__((slice(None),slice(56,58)), np.array([0.035,-0.035])), 'gripper_qpos -> target diag hold (+-0.035)', base_tr)
for dzv in [-0.01, +0.01]:
    cf(O_hover_tr, lambda O: O.__setitem__((slice(None),2), O[:,2]+dzv), 'cube z %+.3f' % dzv, base_tr)
    cf(O_hover_tr, lambda O: O.__setitem__((slice(None),47), O[:,47]+dzv), 'eef z %+.3f' % dzv, base_tr)
```