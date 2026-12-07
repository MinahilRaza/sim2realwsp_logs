HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the pre-closing fingers do not catch the carton during the descent; the hand is therefore not braked at grasp height, runs on until the palm bumps the carton top, and that stop triggers firm close and lift together with the fingers still too wide; the release also finishes ~13 steps late.

The counterfactual gives clean causal evidence for the trigger. At the reversal, replacing only the joint velocities by their values from six steps earlier turns the lift command back into descent (a1 from -2.08 to +2.27, a3 from -0.88 to +1.64, lift share 100% to 0%) and also removes the firm close (a7 from +4.74 to -0.07). Opening the gripper, zeroing finger velocity, or changing the arm pose or carton-relative position leaves the lift in place. So "hand stopped" triggers both firm close and lift, and in training it is the pre-closing fingers catching the carton that stops the hand. That is the pathway the approach offset acts on. The arm slow-down alternative is ruled out by numbers: joints 1 and 3 are saturated in 94% and 74% of approach steps (median pre-activation 2.1-2.4), and a 3.1x slower arm would push the median first placement to step 365 and 16% of episodes beyond the 500-step limit. Last open design question: how much the training environment loses at each offset, so I will score the fast-gripper arrival window for offsets 0.7-0.9 next to the target numbers.

```python
rows = []
for dl in [0.0, 0.6, 0.7, 0.8, 0.9]:
    arrF = arrival_arrays(dl, 2.0 if dl > 0 else 0.0, S_TR, beta=B_TR, gamma=G_TR)
    karr, depth, clear = arrF
    rows.append(dict(delta=dl, gripper='FAST(train)', good=good_share(arrF, 4, 0.008, 4.0), good_lenient=good_share(arrF, 6, 0.004, 2.0), blocked=(clear < 4).mean(), top_edge=((clear >= 4) & (depth < 0.008)).mean(),
                     late=((clear >= 4) & (karr < -4)).mean(), karr_med=np.median(karr), depth_med_mm=np.median(depth)*1000))
    if dl > 0 and (dl, S_TG) in ARR: arrS = ARR[(dl, S_TG)]
    else: arrS = arrival_arrays(dl, 2.0 if dl > 0 else 0.0, S_TG)
    karr, depth, clear = arrS
    rows.append(dict(delta=dl, gripper='slow(target)', good=good_share(arrS, 4, 0.008, 4.0), good_lenient=good_share(arrS, 6, 0.004, 2.0), blocked=(clear < 4).mean(), top_edge=((clear >= 4) & (depth < 0.008)).mean(),
                     late=((clear >= 4) & (karr < -4)).mean(), karr_med=np.median(karr), depth_med_mm=np.median(depth)*1000))
print(pd.DataFrame(rows).round(3).to_string())
# by carton position group for the final edit in the target model
karr, depth, clear = ARR[(0.9, S_TG)]
blocked = clear < 4; early = (~blocked) & (depth < 0.008); late = (~blocked) & (karr < -4); good = ~(blocked | early | late)
for g_ in ['near', 'mid', 'far']:
    m_ = np.array(grp_v) == g_
    print('final edit, slow gripper, %-4s (n=%d): good %.2f, blocked %.2f, top-edge %.2f, late %.2f' % (g_, m_.sum(), good[m_].mean(), blocked[m_].mean(), early[m_].mean(), late[m_].mean()))
```