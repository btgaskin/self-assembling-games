import numpy as np
import pytest

from self_assembling_games import model, System
from self_assembling_games.core import Outcome
from self_assembling_games.generalization import reinforce_contexts


def test_exact_spread_and_frozen_destination():
    system = model('oconnor.generalization.binary').instantiate()
    rt = system._backend.simulation.runtime
    decision = rt.decide('actor', 0, 0)
    reinforce_contexts(rt, decision, Outcome(True, 2), [0, 1], {'kind':'binary','alpha':.1})
    assert rt.tables['actor/0'].weights[decision.option] == 3
    assert rt.tables['actor/1'].weights[decision.option] == 1.2
    rt.tables['actor/1'].frozen = True
    before = rt.tables['actor/1'].weights.copy()
    reinforce_contexts(rt, decision, Outcome(True, 2), [0,1], {'kind':'binary','alpha':.1})
    assert np.array_equal(before, rt.tables['actor/1'].weights)


@pytest.mark.parametrize('alpha', [0, 1])
def test_binary_invariants_and_restore(alpha):
    system = model('oconnor.generalization.binary', adaptation={'parameters':{'generalization':{'alpha':alpha}}}).instantiate(seed=3)
    system.advance(40)
    if alpha == 1:
        rt = system._backend.simulation.runtime
        assert np.array_equal(rt.tables['actor/0'].weights, rt.tables['actor/1'].weights)
        assert system.evaluate()['expected_net_payoff'] == pytest.approx(1.5)
        assert system.evaluate()['normalized_expected_payoff'] == pytest.approx(.75)
    restored = System.restore(system.snapshot())
    system.advance(10)
    restored.advance(10)
    assert system.snapshot() == restored.snapshot()


def test_gaussian_not_normalized_or_wrapped():
    system = model('oconnor.generalization.gaussian').instantiate()
    rt = system._backend.simulation.runtime
    d = rt.decide('actor', 0, 0)
    reinforce_contexts(rt, d, Outcome(True, 1), list(range(20)), {'kind':'gaussian','width':2})
    assert rt.tables['actor/0'].weights[d.option] == 2
    assert rt.tables['actor/1'].weights[d.option] == pytest.approx(1 + np.exp(-1/8))
    assert rt.tables['actor/19'].weights[d.option] == pytest.approx(1)


def test_zero_width_only_current_context():
    system = model('oconnor.generalization.gaussian', adaptation={'parameters':{'generalization':{'width':0}}}).instantiate()
    rt = system._backend.simulation.runtime
    d = rt.decide('actor', 0, 0)
    reinforce_contexts(rt,d,Outcome(True,1),list(range(20)),{'kind':'gaussian','width':0})
    assert rt.tables['actor/0'].total == 21
    assert rt.tables['actor/1'].total == 20


@pytest.mark.parametrize('parameters', [
    {'sigma':2}, {'payoff_heigth':1}, {'payoff_height':1},
])
def test_unknown_or_unused_binary_parameters_are_rejected(parameters):
    with pytest.raises(ValueError, match='Unknown approximation parameters'):
        model('oconnor.generalization.binary', interaction={'parameters':parameters})


def test_unknown_learning_parameters_are_rejected():
    with pytest.raises(ValueError, match='Unknown approximation learning parameters'):
        model('oconnor.generalization.binary', adaptation={'parameters':{'retention':0.5}})


def test_resolved_defaults_window_and_ownership_remain_valid():
    for preset in ['oconnor.generalization.binary', 'oconnor.generalization.gaussian']:
        declaration = model(preset, execution={'parameters':{'window':7}},
                            organisation={'owners':{'actor':'learner'}})
        system = declaration.instantiate(seed=4).advance(3)
        assert System.restore(system.snapshot()).snapshot() == system.snapshot()
        assert system._backend.simulation.runtime.owners == {'actor':'learner'}


@pytest.mark.parametrize('preset,parameters,origin', [
    ('oconnor.generalization.binary', {'alpha': .5}, 0),
    ('oconnor.generalization.gaussian', {'width': 2}, 0),
    ('oconnor.generalization.gaussian', {'width': 2}, 10),
    ('oconnor.generalization.gaussian', {'width': 0}, 19),
])
def test_column_normalization_distributes_one_reward(preset, parameters, origin):
    system = model(preset, source={'kind': 'deliberate_variant'}, adaptation={'parameters': {'generalization': {
        **parameters, 'normalization': 'column_sum',
    }}}).instantiate(seed=6)
    sim = system._backend.simulation
    rt = sim.runtime
    decision = rt.decide('actor', origin, origin)
    before = sum(table.total for table in rt.tables.values())
    reinforce_contexts(rt, decision, Outcome(True, 2), sim.profile.parameters['coordinates'],
                       sim.profile.learner['generalization'])
    assert sum(table.total for table in rt.tables.values()) - before == pytest.approx(2)
    restored = System.restore(system.snapshot())
    system.advance(10)
    restored.advance(10)
    assert system.snapshot() == restored.snapshot()


def test_normalization_does_not_redistribute_frozen_share():
    system = model('oconnor.generalization.binary', source={'kind': 'deliberate_variant'}, adaptation={'parameters': {
        'generalization': {'alpha': 1, 'normalization': 'column_sum'},
    }}).instantiate()
    rt = system._backend.simulation.runtime
    rt.tables['actor/1'].frozen = True
    decision = rt.decide('actor', 0, 0)
    reinforce_contexts(rt, decision, Outcome(True, 2), [0, 1],
                       {'kind': 'binary', 'alpha': 1, 'normalization': 'column_sum'})
    assert rt.tables['actor/0'].total == 3
    assert rt.tables['actor/1'].total == 2


@pytest.mark.parametrize('value', ['row_sum', True, [], None])
def test_invalid_normalization_rejected(value):
    with pytest.raises(ValueError, match='normalization'):
        model('oconnor.generalization.binary', adaptation={'parameters': {
            'generalization': {'normalization': value},
        }})


def test_explicit_none_preserves_default_trajectory():
    default = model('oconnor.generalization.gaussian').instantiate(seed=91).advance(50)
    explicit = model('oconnor.generalization.gaussian', adaptation={'parameters': {
        'generalization': {'normalization': 'none'},
    }}).instantiate(seed=91).advance(50)
    expected = default._backend.simulation.runtime.state()
    actual = explicit._backend.simulation.runtime.state()
    for table in actual['tables'].values():
        assert table['learner']['generalization'].pop('normalization') == 'none'
    assert actual == expected
    assert default.evaluate() == explicit.evaluate()


def test_normalization_requires_explicit_source_variant():
    with pytest.raises(ValueError, match='deliberate variant'):
        model('oconnor.generalization.binary', adaptation={'parameters': {
            'generalization': {'normalization': 'column_sum'},
        }})
