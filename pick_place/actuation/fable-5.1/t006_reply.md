HYPOTHESIS: the target environment applies the arm joint-position actions with a fixed delay of about 2–3 control steps (100–150 ms) while the gripper command may act with less or no delay; the policy, trained on an undelayed arm, mistimes reach/grasp/release.

All 20 target episodes show the first joint motion at step 3 and the best action→displacement lag at 3, so the arm latency is constant. The gripper picture is unclear: in several episodes the fingers start moving one step after the first close command (which would be no delay, as in training), so I need to check whether the gripper channel is delayed too. I will print raw finger positions and gripper actions around sustained close commands in training and target episodes, and compare the arm step-response magnitudes in the first steps (the actions are saturated ±1 in both environments there) to see if the delay is an integer number of steps or fractional (partial first-step response).

```python
np.set_printoptions(linewidth=200)
for e in [4,15,17,0]:
    ga = tg['actions'][e,:,7]; g = tg['obs'][e,:,60]; gv = tg['obs'][e,:,62]
    tc = np.argmax(ga>0.5)
    print('TARGET ep',e,'tc',tc); print(' cmd   ', np.round(ga[tc-2:tc+8],2)); print(' finger', np.round(g[tc-2:tc+8],4)); print(' fvel  ', np.round(gv[tc-2:tc+8],3))
for e in [0,4,15]:
    ga = tr['actions'][e,:,7]; g = tr['obs'][e,:,60]; gv = tr['obs'][e,:,62]
    tc = np.argmax(ga>0.5)
    print('TRAIN ep',e,'tc',tc); print(' cmd   ', np.round(ga[tc-2:tc+8],2)); print(' finger', np.round(g[tc-2:tc+8],4)); print(' fvel  ', np.round(gv[tc-2:tc+8],3))
# arm: first 8 steps joint 0 actions and positions, several eps
for e in [0,3,7]:
    print('ep',e,'train a0', np.round(a_tr[e,:8,0],2), 'jp0', np.round(jp_tr[e,:9,0],4))
    print('ep',e,'target a0', np.round(a_tg[e,:8,0],2), 'jp0', np.round(jp_tg[e,:9,0],4))
    print('   train jv0', np.round(jv_tr[e,:9,0],4)); print('   target jv0', np.round(jv_tg[e,:9,0],4))
```