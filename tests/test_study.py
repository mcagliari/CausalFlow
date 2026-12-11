''' tests for causalflow.study (journal storage, best trials, trial table) '''
import optuna
import pytest

from causalflow import study as Study


def test_best_trials_order_and_layout(tmp_path):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(study_name='s', storage=Study.storage(str(tmp_path), 's'))
    for v in [3., 1., 2., 5.]:
        st.enqueue_trial({'x': v})
    st.optimize(lambda t: t.suggest_float('x', 0, 10), n_trials=4)
    assert (tmp_path / 's' / 's.journal').exists()
    assert Study.best_trials(str(tmp_path), 's', n=2) == [1, 2]
    assert Study.trial_file(str(tmp_path), 's', 3) == str(tmp_path / 's' / 's.3.pt')
    with pytest.raises(ValueError):
        Study.best_trials(str(tmp_path), 's', n=5)


def test_trials_completed_in_order_of_completion(tmp_path):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(study_name='s', storage=Study.storage(str(tmp_path), 's'))
    assert len(Study.trials(str(tmp_path), 's')) == 0
    # trial 0 completes after trial 1; trial 2 fails; trial 3 is left running
    t0, t1, t2, t3 = (st.ask() for _ in range(4))
    t1.set_user_attr('a', 1.)
    st.tell(t1, 2.)
    st.tell(t0, 1.)
    st.tell(t2, state=optuna.trial.TrialState.FAIL)
    df = Study.trials(str(tmp_path), 's')
    assert list(df['number']) == [1, 0]
    assert list(df['value']) == [2., 1.]
    assert df['user_attrs_a'].iloc[0] == 1.
    assert sorted(df['number'].iloc[:2]) == sorted(Study.best_trials(str(tmp_path), 's', n=2))
