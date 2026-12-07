HYPOTHESIS: the target's handle-position observation carries a fixed world-frame +1.0 cm x bias plus ~3 mm i.i.d. noise; the bias moves the finger-opening point 1 cm toward the lever tip so the door-side finger hits the tip; subtracting the bias at the network input (b0 shift on channels 3 and 10) restores the training behaviour.

The counterfactual check behaves as predicted: in all eight failing/delayed target episodes, at the states where the original policy was opening its fingers (a7 ≈ −0.03…−0.19, clearance 1.2–1.6 cm), the edited policy outputs a7 = +0.07…+0.18 (keep closed) with a0 more negative (keep moving toward −x) and a3 ≈ 0 instead of +0.3, i.e. it continues the approach, while in the well-aligned turning and pulling phases of the fast successful target episodes the actions change only by RMS 0.02–0.16. Next, to decide whether a margin on top of the bias is warranted, I quantify the noise-induced jitter of the opening decision: on clean training trajectories I add 3 mm noise to the handle channels (many draws) and measure how much the 5-step running mean of the gripper command around the opening time changes and how many steps earlier/later the running mean crosses its clean opening level; converted with the eef speed this gives the clearance scatter attributable to noise. I also run the channel ablation (compensating only channel 3 or only channel 10) to show both pathways matter.

```python
rng = np.random.default_rng(1)
Wo = {k: load_original(k) for k in NAMES}
shifts = []; dmean=[]
speed=[]
for e in range(100):
    to = int(st_tr.set_index('ep').loc[e,'t_fingers_open'])
    seg = tr['obs'][e, max(0,to-25):to+6]
    a_clean_seg = policy_act(Wo, seg)[:,7]
    rm_clean = np.convolve(a_clean_seg, np.ones(5)/5, mode='valid')
    thr = rm_clean[-6]  # running-mean level 5 steps before the fingers are seen open
    t_clean = np.argmax(rm_clean <= thr)
    ed = -tr['obs'][e, :, F['door_to_eef_pos']]; speed.append(np.abs(np.diff(ed[to-10:to,0])).mean())
    for k in range(20):
        segn = seg.copy(); segn[:, [3,4,5,10,11,12]] += rng.normal(0,0.003,size=(len(seg),6))
        a_n = policy_act(Wo, segn)[:,7]
        rm_n = np.convolve(a_n, np.ones(5)/5, mode='valid')
        dmean.append((rm_n-rm_clean)[-8:].std())
        tn = np.argmax(rm_n <= thr) if (rm_n<=thr).any() else len(rm_n)-1
        shifts.append(tn - t_clean)
shifts=np.array(shifts); print("5-step running-mean a7 change due to noise (std):", np.mean(dmean).round(3))
print("opening-time shift (steps) due to noise: mean", shifts.mean().round(2), "std", shifts.std().round(2), " |shift|>=2 steps fraction", (np.abs(shifts)>=2).mean().round(3))
print("eef x speed near opening (m/step):", np.mean(speed).round(4), " -> clearance scatter from timing ~", (shifts.std()*np.mean(speed)).round(4), "m")
# channel ablation: compensate only channel 3 or only channel 10
for name, chans in [("only ch3 (handle_pos x)", [3]), ("only ch10 (h2e x)", [10]), ("both", [3,10])]:
    sh = np.zeros(64); sh[chans] = -0.01
    Wx = dict(Wo); Wx['b0'] = Wo['b0'] + Wo['W0'] @ (sh/std)
    ax = policy_act(Wx, Ob)  # training obs with +1cm bias applied to both channels
    print(f"{name}: RMS |edited(biased) - original(clean)| per action", np.sqrt(((ax-a_clean)**2).mean(0)).round(3))
```