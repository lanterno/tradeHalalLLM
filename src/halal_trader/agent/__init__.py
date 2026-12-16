"""The trading agent: one model that looks with tools, acts with tools, and is held by code.

* **Arms** (look.py): search every stock the halal screen passes, read prices,
  filings, results and news, and test an idea on ten years of daily bars.
* **Legs** (act.py, desk.py): buy with a written reason and a stop, hold for
  days, raise a stop, leave, and ask to be woken.
* **Reins** (reins.py, desk.py): the halal gate, sizes, loss limits and the
  kill-switch, checked by code at the order, whatever the model says.

Its **twin** runs the same prompt, reins and legs on a simulated account
(sim.py) with a fixed page of data instead of the arms. The difference between
the two is what the arms are worth (score.py). runner.py is the process.
"""
