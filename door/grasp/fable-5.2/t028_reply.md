HYPOTHESIS: The policy reads the gripper's state almost entirely from finger 1; with the target's weak fingers, finger 0 (the one that meets and carries the handle) behaves differently from finger 1: on entry it stalls against the handle while finger 1 opens, so the policy thinks the gripper is open and jams the arm forward; in the pull it is forced fully open while finger 1 closes on nothing, so the policy thinks the grasp is empty and pulls 20-30% less.

The transplant experiment identifies the cause of the weak pull: giving the target hold state the training twin's finger 1 reading alone raises the commanded pull by +17.4, more than the whole gap of 15.3 between the environments, while handle offset, arm pose and finger 0 contribute little or slightly negatively. In training holds finger 1 rests against the handle at about -0.007 m; in the target it closes completely (-0.0004) because finger 0 yields to its limit. So both failure modes come from the same misreading, with opposite signs of finger asymmetry. This suggests two coordinated changes to how the finger positions are read: read the opening as half the gap between the fingers (identical on symmetric fingers, restores the hold reading in the target), and reduce the perceived opening when finger 0 lags finger 1 (which makes the arm hold back until the finger has opened). The second needs a one-sided response, so I must make sure the lag signal is clean. I will now list when a lag above 3 mm occurs in the training and target data, by phase and episode outcome, to check that it marks stuck entries and not normal successful behaviour.

```python
def lag_events(O, succ, name, thr=0.003):
    lag = -(O[:,:,60]+O[:,:,61]); t = np.arange(500)[None,:].repeat(O.shape[0],0)
    h = O[:,:,13]; hinge = O[:,:,6]
    print(f'{name}: steps with lag>{1000*thr:.0f}mm: {100*(lag>thr).mean():.2f}% ; by phase:')
    for k,m in phases(O).items():
        print(f'     {k:20s} frac lag>thr {100*(lag[m]>thr).mean():6.2f}%   lag q50 {1000*np.quantile(lag[m],0.5):+6.1f} q95 {1000*np.quantile(lag[m],0.95):+6.1f} q99 {1000*np.quantile(lag[m],0.99):+6.1f} max {1000*lag[m].max():+6.1f} mm')
    rows=[]
    for e in range(O.shape[0]):
        idx = np.where(lag[e]>thr)[0]
        if len(idx)>=3:
            rows.append((e,int(succ[e]),len(idx),int(idx[0]),int(idx[-1]),round(1000*lag[e].max(),1), round(float(h[e,idx].min()),2), round(float(h[e,idx].max()),2), round(float(hinge[e,idx].max()),2)))
    df = pd.DataFrame(rows, columns=['ep','succ','n_steps','t_first','t_last','max_lag_mm','handle_min','handle_max','hinge_max'])
    print(df.to_string(index=False))
    return df
ev_tr = lag_events(To, tr['success'], 'TRAIN'); ev_tg = lag_events(Go, tg['success'], 'TARGET')
```