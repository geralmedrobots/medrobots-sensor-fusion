"""Offline HTTP regression tests for the REEMAN bridge."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

from builtin_interfaces.msg import Time
import pytest
from reeman_ros2_bridge.reeman_bridge import ReemanBridge
import requests


@pytest.fixture
def stamp():
    """Return a deterministic reception timestamp."""
    return Time(sec=123, nanosec=456)


@pytest.fixture
def bridge(stamp):
    """Create an isolated bridge without ROS or network workers."""
    instance = SimpleNamespace(
        base_url='http://127.0.0.1/reeman',
        timeout=2.0,
        stop_event=threading.Event(),
        publish_diagnostic=Mock(),
        get_logger=Mock(),
        get_clock=Mock(),
    )

    clock = instance.get_clock.return_value
    clock.now.return_value.to_msg.return_value = stamp

    return instance


def make_response(data=None, error=None):
    """Create a simulated HTTP response."""
    response = Mock()

    response.raise_for_status.side_effect = error
    response.json.return_value = data

    return response


def run_poll(bridge, responses, callback):
    """Run a bounded number of polling iterations."""
    session = Mock()
    session.get.side_effect = responses

    iterations = 0

    def wait_once(delay):
        nonlocal iterations

        assert delay >= 0.0

        iterations += 1

        if iterations >= len(responses):
            bridge.stop_event.set()

        return bridge.stop_event.is_set()

    with patch.object(
        bridge.stop_event,
        'wait',
        side_effect=wait_once,
    ):
        with patch(
            'reeman_ros2_bridge.reeman_bridge.requests.Session'
        ) as factory:

            context = factory.return_value
            context.__enter__.return_value = session

            ReemanBridge.poll_endpoint(
                bridge, 'pose', 5.0, callback
            )

            context.__exit__.assert_called_once()

    assert iterations == len(responses)

    return session


def test_http_success(bridge, stamp):
    """Publish a valid response and successful diagnostic."""
    data = {'x': 1.0, 'y': 2.0, 'theta': 0.5}
    callback = Mock()

    session = run_poll(
        bridge,
        [make_response(data)],
        callback,
    )

    session.get.assert_called_once_with(
        'http://127.0.0.1/reeman/pose',
        timeout=2.0,
    )

    callback.assert_called_once_with(data, stamp)

    args = bridge.publish_diagnostic.call_args.args

    assert args[0] == 'pose'
    assert args[1] >= 0.0
    assert args[2] is None


@pytest.mark.parametrize('status', [400, 404, 500, 503])
def test_http_error(bridge, status):
    """Reject unsuccessful HTTP status codes."""
    callback = Mock()

    response = make_response(
        error=requests.HTTPError(f'HTTP {status}')
    )

    run_poll(bridge, [response], callback)

    callback.assert_not_called()
    response.json.assert_not_called()

    args = bridge.publish_diagnostic.call_args.args

    assert args[0] == 'pose'
    assert f'HTTP {status}' in args[2]


@pytest.mark.parametrize(
    'exception',
    [
        requests.Timeout('timeout'),
        requests.ConnectTimeout('connect timeout'),
        requests.ReadTimeout('read timeout'),
        requests.ConnectionError('connection lost'),
    ],
)
def test_network_failure(bridge, exception):
    """Report transport failures without publishing data."""
    callback = Mock()

    run_poll(bridge, [exception], callback)

    callback.assert_not_called()

    args = bridge.publish_diagnostic.call_args.args

    assert args[0] == 'pose'
    assert str(exception) in args[2]

    bridge.get_logger.return_value.warning.assert_called_once()


def test_invalid_json(bridge):
    """Reject malformed JSON without publishing data."""
    callback = Mock()
    response = make_response()

    response.json.side_effect = ValueError('invalid JSON')

    run_poll(bridge, [response], callback)

    callback.assert_not_called()

    args = bridge.publish_diagnostic.call_args.args

    assert 'invalid JSON' in args[2]


def test_callback_failure(bridge):
    """Report errors raised during sensor data conversion."""
    callback = Mock(
        side_effect=ValueError('invalid sensor data')
    )

    run_poll(
        bridge,
        [make_response({'invalid': True})],
        callback,
    )

    callback.assert_called_once()

    args = bridge.publish_diagnostic.call_args.args

    assert 'invalid sensor data' in args[2]


def test_recovery_after_timeout(bridge, stamp):
    """Resume publication after a temporary network failure."""
    callback = Mock()
    data = {'x': 1.0, 'y': 2.0, 'theta': 0.0}

    session = run_poll(
        bridge,
        [
            requests.Timeout('temporary timeout'),
            make_response(data),
        ],
        callback,
    )

    assert session.get.call_count == 2

    callback.assert_called_once_with(data, stamp)

    diagnostics = bridge.publish_diagnostic.call_args_list

    assert len(diagnostics) == 2
    assert 'temporary timeout' in diagnostics[0].args[2]
    assert diagnostics[1].args[2] is None


def test_multiple_failures_and_recovery(bridge, stamp):
    """Recover after multiple consecutive HTTP failures."""
    callback = Mock()
    data = {'x': 3.0, 'y': 4.0, 'theta': 0.0}

    session = run_poll(
        bridge,
        [
            requests.ConnectionError('offline'),
            requests.Timeout('timeout'),
            make_response(
                error=requests.HTTPError('HTTP 503')
            ),
            make_response(data),
        ],
        callback,
    )

    assert session.get.call_count == 4

    callback.assert_called_once_with(data, stamp)

    diagnostics = bridge.publish_diagnostic.call_args_list

    assert len(diagnostics) == 4

    assert all(
        item.args[2] is not None
        for item in diagnostics[:3]
    )

    assert diagnostics[3].args[2] is None


def test_stop_before_polling(bridge):
    """Avoid HTTP requests when shutdown is already requested."""
    callback = Mock()

    bridge.stop_event.set()

    with patch(
        'reeman_ros2_bridge.reeman_bridge.requests.Session'
    ) as factory:

        session = factory.return_value.__enter__.return_value

        ReemanBridge.poll_endpoint(
            bridge, 'pose', 5.0, callback
        )

        session.get.assert_not_called()

    callback.assert_not_called()
    bridge.publish_diagnostic.assert_not_called()


def test_stop_during_response(bridge):
    """Avoid publishing a response received during shutdown."""
    callback = Mock()
    response = make_response()

    def stop_and_return():
        bridge.stop_event.set()
        return {'x': 1.0, 'y': 2.0, 'theta': 0.0}

    response.json.side_effect = stop_and_return

    with patch(
        'reeman_ros2_bridge.reeman_bridge.requests.Session'
    ) as factory:

        session = factory.return_value.__enter__.return_value
        session.get.return_value = response

        ReemanBridge.poll_endpoint(
            bridge, 'pose', 5.0, callback
        )

        session.get.assert_called_once()

    callback.assert_not_called()
    bridge.publish_diagnostic.assert_not_called()


def test_stop_during_network_failure(bridge):
    """Suppress network error publication during shutdown."""
    callback = Mock()

    def stop_and_fail(*args, **kwargs):
        bridge.stop_event.set()
        raise requests.Timeout('shutdown')

    with patch(
        'reeman_ros2_bridge.reeman_bridge.requests.Session'
    ) as factory:

        session = factory.return_value.__enter__.return_value
        session.get.side_effect = stop_and_fail

        ReemanBridge.poll_endpoint(
            bridge, 'pose', 5.0, callback
        )

        session.get.assert_called_once()

    callback.assert_not_called()
    bridge.publish_diagnostic.assert_not_called()


def test_worker_shutdown():
    """Verify bounded shutdown of cooperative workers."""
    workers = [Mock(), Mock(), Mock()]

    for worker in workers:
        worker.is_alive.return_value = False

    instance = SimpleNamespace(
        stop_event=threading.Event(),
        workers=workers,
        get_logger=Mock(),
    )

    result = ReemanBridge.stop(instance)

    assert result is True
    assert instance.stop_event.is_set()

    for worker in workers:
        worker.join.assert_called_once()

        timeout = worker.join.call_args.kwargs['timeout']

        assert 0.0 <= timeout <= 15.0

        worker.is_alive.assert_called_once()

    instance.get_logger().error.assert_not_called()
