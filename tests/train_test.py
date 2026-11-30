"""Unit tests for train.py."""

# pylint: disable=missing-function-docstring
# pylint: disable=wrong-import-position
# For most tests, it's quicker and cleaner to lock JAX to CPU.
import os

os.environ["JAX_PLATFORMS"] = "cpu"
import jax
import jax.numpy as jnp

from pareto_curve_trainer.example_fixtures import (
    NUM_METRICS,
    example_metrics_fn,
    example_model_fn,
    make_example_ranked_metrics_fn,
    test_population,
    test_xs,
)
from pareto_curve_trainer.train import history_population_train, population_train

POPULATION_SIZE = 5
NUM_STEPS = 100

# A tiny training run to ensure everything works.
learned_population, learned_metrics = population_train(
    xs=test_xs,
    population=test_population,
    metrics_fn=example_metrics_fn,
    model_fn=example_model_fn,
    population_size=POPULATION_SIZE,
    num_steps=NUM_STEPS,
    random_key=jax.random.key(5),
)


def test_population_size():
    assert learned_population.num_trials() == POPULATION_SIZE


def test_population_ids_with_limits():
    assert jnp.all(learned_population.trial_ids >= 0)
    assert jnp.all(learned_population.trial_ids <= NUM_STEPS)


def test_learned_metrics():
    assert len(learned_metrics) == NUM_METRICS
    for metric_array in learned_metrics.values():
        assert metric_array.shape == (POPULATION_SIZE,)
    assert learned_population.num_trials() == POPULATION_SIZE


def test_learned_something():
    assert learned_population != test_population


example_ranked_metrics_fn = make_example_ranked_metrics_fn(test_xs)


# A tiny training with a ranking metric.
learned_population_onranked, learned_metrics_onranked = population_train(
    xs=test_xs,
    population=test_population,
    metrics_fn=example_ranked_metrics_fn,
    model_fn=example_model_fn,
    population_size=POPULATION_SIZE,
    num_steps=NUM_STEPS,
    random_key=jax.random.key(5),
)


def test_ranking_learned_metrics():
    assert len(learned_metrics_onranked) == NUM_METRICS
    for metric_array in learned_metrics_onranked.values():
        assert metric_array.shape == (POPULATION_SIZE,)
    assert learned_population_onranked.num_trials() == POPULATION_SIZE


def test_ranking_learned_something():
    assert learned_population_onranked != test_population


# A tiny training with a ranking metric.
learned_pop, learned_metrics, history_pop, history_metrics = history_population_train(
    xs=test_xs,
    population=test_population,
    metrics_fn=example_ranked_metrics_fn,
    model_fn=example_model_fn,
    population_size=POPULATION_SIZE,
    num_steps=NUM_STEPS,
    random_key=jax.random.key(5),
)


def test_history_size():
    assert len(learned_metrics) == NUM_METRICS
    for metric_array in learned_metrics_onranked.values():
        assert metric_array.shape == (POPULATION_SIZE,)
    assert learned_pop.num_trials() == POPULATION_SIZE
    # History should have own row per step.
    assert len(history_metrics) == NUM_METRICS
    for metric_array in history_metrics.values():
        assert metric_array.shape == (NUM_STEPS,)
    assert history_pop.num_trials() == NUM_STEPS
    assert jnp.array_equal(history_pop.trial_ids, jnp.arange(1, NUM_STEPS + 1))


def test_history_learned_something():
    assert learned_pop != test_population
