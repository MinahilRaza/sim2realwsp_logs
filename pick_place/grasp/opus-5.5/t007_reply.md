HYPOTHESIS: The target gripper ramps about 3x slower (finger speed plateau ~0.021 vs ~0.063 m/s). Contact comes ~16-22 steps after the close command instead of ~5, but the policy's lift/carry arm motion starts on its training schedule (~10 steps after closing begins) and drags the open gripper through the carton, knocking it over.

The aligned profiles show the target width falling only ~0.0024 m/step after the close command, against a full close within ~5 steps in training. The eef displacement after onset is the same in both environments, so the arm does not wait for the fingers. I need to know whether the network gates the lift on gripper state at all; if it does, the fix can work through that gate. Counterfactual test: at target failure steps just after close onset, swap the gripper_qpos/qvel inputs for (a) fully open fingers and (b) the training episode's closed-on-carton values, and measure how much the arm action changes. A large change means the arm already reads gripper state and only the timing mismatch matters; no change means lift is driven by other inputs (eef pose, carton relative position).

```python
W = current_weights()
def act(obs, W=W): return policy_act(W, obs)
e=0; ts=[78,80,82,85,88]
for t in ts:
    o = O_tg[e,t].copy()
    a0 = act(o[None])[0]
    oo = o.copy(); oo[60:62]=[0.04,-0.04]; oo[62:64]=0
    a_open = act(oo[None])[0]
    oc = o.copy(); oc[60:64] = Otr[e,84,60:64]  # training: closed on carton
    a_cl = act(oc[None])[0]
    oz = o.copy(); oz[62:64]=0
    a_z = act(oz[None])[0]
    print(t, 'w', round(o[60]-o[61],4),'qv',o[62:64].round(3), '\n  orig', a0.round(2), '\n  open', a_open.round(2), '\n  closed', a_cl.round(2), '\n  qvel0', a_z.round(2))
```