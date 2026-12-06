import copy

from self_assembling_games.core import Outcome
from self_assembling_games.metrics import Metrics


def test_restored_descendants_own_their_mutable_metrics():
    parent = Metrics(window=3)
    parent.add(Outcome(True, 1.0, owner_returns={"sender": 0.5}))
    snapshot = parent.state()
    retained = copy.deepcopy(snapshot)
    left = Metrics.restore(snapshot)
    right = Metrics.restore(snapshot)

    left.add(Outcome(False, 0.0, owner_returns={"sender": -0.25}))
    assert snapshot == retained
    assert parent.state() == retained
    assert right.state() == retained
    assert left.statuses == {"complete": 2}
    assert left.owner_returns == {"sender": 0.25}

    right.add(Outcome(True, 2.0, owner_returns={"receiver": 2.0}))
    assert snapshot == retained
    assert left.owner_returns == {"sender": 0.25}
    assert right.owner_returns == {"sender": 0.5, "receiver": 2.0}
