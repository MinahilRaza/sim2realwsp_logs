HYPOTHESIS: In the target environment the arm really oscillates around the goal after reaching it. The cause is the different command path (10 Hz SDK trajectory commands to a 0.2 s-ahead predicted reference, plus a jittery loop with 7–75 ms step periods), which adds lag the policy's near-goal feedback was not tuned for.

The log has all stages; timestamps need relative times to be readable. I will load all 20 policy logs. For each I will compute: the loop period (diff of loop_t) and its pattern modulo 5; the interval between new `sent_arm_t` values (the actual command rate); the time from `loop_t` to `sent_arm_t` (send latency); and how often the hold gate was latched. If the long periods coincide with send steps, the jitter comes from the blocking SDK call in the loop. The command rate tells me how stale the arm's command is.

```python
logs = [pd.read_csv(f) for f in pfiles]
for k,dfk in enumerate(logs):
    lt = dfk['loop_t'].values; dt = np.diff(lt)
    st = dfk['sent_arm_t'].values
    new = np.r_[True, np.diff(st)!=0]
    send_idx = np.where(new)[0]
    send_int = np.diff(st[send_idx])
    step = dfk['step'].values
    # dt by step mod 5 for steps preceding a send
    ph = (np.arange(len(dt))) % 5
    by = [dt[send_idx[1]%5::5].mean()] 
    if k<6 or k%4==1:
        print(k, len(dfk), 'dt mean %.4f'%dt.mean(), 'send interval mean %.3f std %.3f min %.3f max %.3f'%(send_int.mean(), send_int.std(), send_int.min(), send_int.max()),
              'hold frac %.2f'%np.nanmean(dfk['hold_held'].values), 'nsends', len(send_idx))
k=1; dfk=logs[k]; lt=dfk['loop_t'].values-dfk['loop_t'].values[0]; st=dfk['sent_arm_t'].values-dfk['loop_t'].values[0]
print(np.round(np.c_[dfk['step'].values[:40], lt[:40]*1000, np.r_[np.nan,np.diff(lt[:40])*1000], st[:40]*1000, (dfk['t'].values[:40]-dfk['loop_t'].values[0])*1000],1))
```