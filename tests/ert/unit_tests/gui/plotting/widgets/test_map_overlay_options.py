from unittest.mock import Mock

from PyQt6.QtWidgets import QCheckBox

from ert.gui.plotting.utils.plot_config import PlotConfig
from ert.gui.plotting.utils.plot_context import PlotContext
from ert.gui.plotting.widgets.plot_controls.map_overlay_options import MapOverlayOptions


def test_that_polygon_outline_is_disabled_by_default(qtbot):
    options = MapOverlayOptions(Mock())
    qtbot.addWidget(options.get_widget())

    assert options.polygon_outline_checkbox_state is False


def test_that_toggling_the_polygon_outline_invokes_the_connection_point(qtbot):
    connection_point = Mock()
    options = MapOverlayOptions(connection_point)
    widget = options.get_widget()
    qtbot.addWidget(widget)
    widget.show()

    checkbox = widget.findChild(QCheckBox, "polygon_outline_checkbox")
    assert checkbox is not None
    assert checkbox.isVisible()

    checkbox.click()

    connection_point.assert_called_once()


def test_that_polygon_outline_checkbox_state_is_written_to_the_plot_context(qtbot):
    options = MapOverlayOptions(Mock())
    qtbot.addWidget(options.get_widget())
    widget = options.get_widget()
    widget.findChild(QCheckBox, "polygon_outline_checkbox").setChecked(True)

    plot_context = PlotContext(PlotConfig(), [], [], "some_key")

    options.update_plot_context(plot_context)

    assert plot_context.polygon_outline is True
