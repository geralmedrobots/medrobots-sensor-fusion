"""Offline tests for REEMAN process lifecycle."""

import importlib
from unittest.mock import Mock, patch

import pytest


@pytest.fixture(params=[
    ('reeman_bridge', 'ReemanBridge', 'stop'),
    ('reeman_map_bridge', 'ReemanMapBridge', 'close'),
])
def component(request):
    """Provide either bridge module and its lifecycle contract."""
    module_name, class_name, stop_method = request.param

    module = importlib.import_module(
        f'reeman_ros2_bridge.{module_name}'
    )

    return module, class_name, stop_method


@pytest.mark.parametrize('interrupted', [False, True])
@pytest.mark.parametrize('context_active', [False, True])
def test_normal_process_shutdown(
    component, interrupted, context_active
):
    """Destroy the node only after cooperative shutdown."""
    module, class_name, stop_method = component

    node = Mock()
    getattr(node, stop_method).return_value = True

    ros = Mock()
    ros.ok.return_value = context_active

    if interrupted:
        ros.spin.side_effect = KeyboardInterrupt

    with patch.object(module, 'rclpy', ros):
        with patch.object(
            module, class_name, return_value=node
        ) as constructor:
            module.main()

    ros.init.assert_called_once()
    constructor.assert_called_once()
    ros.spin.assert_called_once_with(node)

    getattr(node, stop_method).assert_called_once()
    node.destroy_node.assert_called_once()

    methods = [
        call[0] for call in node.method_calls
    ]

    assert methods.index(stop_method) < methods.index(
        'destroy_node'
    )

    if context_active:
        ros.shutdown.assert_called_once()
    else:
        ros.shutdown.assert_not_called()


@pytest.mark.parametrize('interrupted', [False, True])
def test_blocked_worker_process_exit(
    component, interrupted
):
    """Avoid explicit node destruction on shutdown failure."""
    module, class_name, stop_method = component

    node = Mock()
    getattr(node, stop_method).return_value = False

    ros = Mock()
    ros.ok.return_value = True

    if interrupted:
        ros.spin.side_effect = KeyboardInterrupt

    with patch.object(module, 'rclpy', ros):
        with patch.object(
            module, class_name, return_value=node
        ):
            with pytest.raises(SystemExit) as exc:
                module.main()

    assert exc.value.code == 1

    getattr(node, stop_method).assert_called_once()

    node.destroy_node.assert_not_called()
    ros.shutdown.assert_not_called()


def test_spin_exception_cleanup(component):
    """Preserve unexpected spin errors after cleanup."""
    module, class_name, stop_method = component

    node = Mock()
    getattr(node, stop_method).return_value = True

    ros = Mock()
    ros.ok.return_value = True
    ros.spin.side_effect = RuntimeError('spin failure')

    with patch.object(module, 'rclpy', ros):
        with patch.object(
            module, class_name, return_value=node
        ):
            with pytest.raises(
                RuntimeError, match='spin failure'
            ):
                module.main()

    getattr(node, stop_method).assert_called_once()
    node.destroy_node.assert_called_once()
    ros.shutdown.assert_called_once()
