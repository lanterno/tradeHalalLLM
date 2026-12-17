"""Foresight: forecasts written down before the fact, and the exam each forecaster sits.

* ``data.py``: what a forecaster may know about a stock on a day (the agent's
  price panel, and beside it earnings, insiders, accounts and news);
* ``exam.py``: the one examiner. Anything that ranks stocks on a day sits the same
  exam, whether a learned model, a rule Claude invented or the domino map;
* ``learned.py``: the model that learns from all the data together.

Nothing here places an order.
"""
