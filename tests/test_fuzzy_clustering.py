import numpy as np
import pytest

from fuzzy_clustering import FCM, compute_distance_squared


def test_compute_distance_squared():
    assert compute_distance_squared(np.array([1, 2]), np.array([4, 6])) == 25


def test_initial_memberships_are_valid_and_reproducible():
    first = FCM(n_clusters=4, random_state=42)
    second = FCM(n_clusters=4, random_state=42)

    first.initiate_random_membership(20)
    second.initiate_random_membership(20)

    np.testing.assert_array_equal(first.u, second.u)
    np.testing.assert_allclose(first.u.sum(axis=1), 1.0)
    assert np.all(first.u >= 0)
    assert np.all(first.u <= 1)


def test_learn_produces_normalized_memberships_and_centers():
    data = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 10.0], [10.0, 11.0]])
    model = FCM(n_clusters=2, max_iter=10, random_state=42)

    membership = model.learn(data)

    assert membership.shape == (4, 2)
    np.testing.assert_allclose(membership.sum(axis=1), 1.0)
    assert len(model.cluster_centers_) == 2
    assert all(center.shape == (2,) for center in model.cluster_centers_)


def test_point_at_cluster_center_has_full_membership():
    data = np.array([[0.0], [2.0]])
    model = FCM(n_clusters=2, random_state=42)
    model.cluster_centers_ = [np.array([0.0]), np.array([2.0])]
    model.u = np.zeros((2, 2))

    model.update_membership(data)

    np.testing.assert_array_equal(model.u, np.array([[1.0, 0.0], [0.0, 1.0]]))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_clusters": 0}, "n_clusters"),
        ({"m": 1}, "m"),
        ({"max_iter": 0}, "max_iter"),
    ],
)
def test_invalid_parameters(kwargs, message):
    with pytest.raises(ValueError, match=message):
        FCM(**kwargs)
