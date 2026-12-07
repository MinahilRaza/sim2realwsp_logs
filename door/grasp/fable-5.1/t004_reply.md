HYPOTHESIS: unknown (target failures 5 and 14 never open the door though the gripper reaches the handle; need to see whether the handle is turned)

The table got truncated; I need the turn/open timings and the handle angles. I will print the full table and then plot hinge and handle angle trajectories of matched episodes. If the handle turning phase differs (e.g. target max_handle smaller or turning slower), the latch/handle dynamics are the change; if the handle turns but the hinge does not open, the door is heavier/stiffer or the grip slips.

```python
cols = ['t_turn_tr','t_turn_tg','t_open_tr','t_open_tg','max_handle_tr','max_handle_tg','final_hinge_tr','final_hinge_tg','max_hinge_tr','max_hinge_tg','ret_tr','ret_tg']
print(pd.concat([ptr.add_suffix('_tr'), ptg.add_suffix('_tg')],axis=1)[cols].round(3).to_string())
```