"""Offline tests for bounded worker shutdown."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from reeman_ros2_bridge.reeman_bridge import ReemanBridge
from reeman_ros2_bridge.reeman_map_bridge import ReemanMapBridge
from reeman_ros2_bridge.worker_lifecycle import stop_workers


def test_empty_workers():
    """Set the stop event even without workers."""
    event = threading.Event()

    assert stop_workers(event, []) == []
    assert event.is_set()


def test_cooperative_worker():
    """Allow a cooperative worker to terminate."""
    event = threading.Event()
    worker = threading.Thread(target=event.wait)
    worker.start()

    try:
        assert stop_workers(event, [worker], 1.0) == []
        assert not worker.is_alive()
    finally:
        event.set()
        worker.join(timeout=2.0)


def test_blocked_worker():
    """Return a blocked worker without waiting indefinitely."""
    stop = threading.Event()
    release = threading.Event()

    worker = threading.Thread(
        target=release.wait, daemon=True
    )
    worker.start()

    try:
        assert stop_workers(stop, [worker], 0.01) == [
            worker
        ]
        assert stop.is_set()
    finally:
        release.set()
        worker.join(timeout=2.0)


def test_global_deadline():
    """Share a single deadline across all workers."""
    event = threading.Event()

    first = Mock()
    second = Mock()

    first.is_alive.return_value = True
    second.is_alive.return_value = False

    with patch(
        'reeman_ros2_bridge.worker_lifecycle.time.monotonic',
        side_effect=[100.0, 100.0, 109.0],
    ):
        result = stop_workers(
            event, [first, second], 10.0
        )

    first.join.assert_called_once_with(timeout=10.0)
    second.join.assert_called_once_with(timeout=1.0)

    assert result == [first]


@pytest.mark.parametrize(
    'timeout',
    [-1.0, float('nan'), float('inf')],
)
def test_invalid_timeout(timeout):
    """Reject invalid shutdown deadlines."""
    with pytest.raises(ValueError):
        stop_workers(threading.Event(), [], timeout)


@pytest.mark.parametrize(
    'bridge_class,method',
    [
        (ReemanBridge, 'stop'),
        (ReemanMapBridge, 'close'),
    ],
)
@pytest.mark.parametrize('blocked', [False, True])
def test_bridge_shutdown(bridge_class, method, blocked):
    """Close resources only after workers terminate."""
    worker = Mock()
    worker.name = 'test_worker'
    worker.is_alive.return_value = blocked

    bridge = SimpleNamespace(
        stop_event=threading.Event(),
        workers=[worker],
        session=Mock(),
        get_logger=Mock(),
    )

    result = getattr(bridge_class, method)(bridge)

    assert bridge.stop_event.is_set()
    assert result is not blocked

    if blocked:
        bridge.get_logger().error.assert_called_once()
        bridge.session.close.assert_not_called()
    elif method == 'close':
        bridge.session.close.assert_called_once()
