import numpy as np

from fsdp.dp import compute_epsilon, fsdp_step, make_metric, per_example_gradients
from fsdp.train import train_logistic


def test_make_metric_isotropic_at_beta_one():
    rng = np.random.default_rng(0)
    G = rng.normal(size=(50, 8))
    metric = make_metric(G, beta=1.0)
    np.testing.assert_allclose(metric.sqrt, np.eye(8), atol=1e-8)
    np.testing.assert_allclose(metric.inv_sqrt, np.eye(8), atol=1e-8)


def test_per_example_gradients_shape_and_finite():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20, 5))
    y = rng.integers(0, 2, size=20)
    w = rng.normal(size=5)
    G = per_example_gradients(w, X, y)
    assert G.shape == (20, 5)
    assert np.isfinite(G).all()


def test_fsdp_step_preserves_shape_and_reports_stats():
    rng = np.random.default_rng(2)
    d = 6
    X = rng.normal(size=(30, d))
    y = rng.integers(0, 2, size=30)
    w = np.zeros(d)
    G = per_example_gradients(w, X, y)
    metric = make_metric(G, beta=0.3)
    avg_grad, stats = fsdp_step(G, metric, 1.0, 5.0, rng)
    assert avg_grad.shape == (d,)
    assert np.isfinite(avg_grad).all()
    assert stats["clip_fraction"] >= 0.0


def test_multiclass_gradients_shape():
    from fsdp.dp import multiclass_per_example_gradients

    rng = np.random.default_rng(4)
    d, k, n = 5, 3, 12
    w = rng.normal(size=d * k)
    X = rng.normal(size=(n, d))
    y = rng.integers(0, k, size=n)
    G = multiclass_per_example_gradients(w, X, y, k)
    assert G.shape == (n, d * k)
    assert np.isfinite(G).all()


def test_epsilon_decreases_with_noise_multiplier():
    e_small = compute_epsilon(5.0, 50)
    e_large = compute_epsilon(20.0, 50)
    assert e_large < e_small


def test_train_gd_runs():
    rng = np.random.default_rng(3)
    X_priv = rng.normal(size=(80, 4))
    y_priv = (X_priv[:, 0] + rng.normal(size=80) * 0.1 > 0).astype(int)
    X_pub = rng.normal(size=(30, 4))
    y_pub = (X_pub[:, 0] > 0).astype(int)
    X_test = rng.normal(size=(40, 4))
    y_test = (X_test[:, 0] > 0).astype(int)
    result = train_logistic(
        X_priv, y_priv, X_pub, y_pub, X_test, y_test,
        method="gd", steps=5, lr=0.1, seed=0,
    )
    assert result.epsilon is None
    assert len(result.history) >= 1
