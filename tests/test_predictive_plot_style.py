from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import predictive_assets as assets
from matplotlib.colors import to_rgba


class PredictivePlotStyleTests(unittest.TestCase):
    def capture_figure(self, plotter, *arguments):
        with patch.object(assets, "save_figure") as save_figure:
            plotter(*arguments)
        save_figure.assert_called_once()
        figure, name = save_figure.call_args.args
        self.addCleanup(assets.plt.close, figure)
        return figure, name

    def test_adapter_styles_are_distinct_and_logistic_color_is_unchanged(self):
        adapters = ("intercept", "logistic", "beta", "context")
        self.assertEqual(assets.COLORS["logistic"], "#E69F00")
        self.assertEqual(len({assets.COLORS[method] for method in adapters}), 4)
        self.assertEqual(len({assets.MARKERS[method] for method in adapters}), 4)
        self.assertEqual(assets.COLORS["continued_match"], "#0072B2")
        self.assertEqual(assets.COLORS["women"], "#D55E00")

    def test_detail_curves_and_legend_share_styles_without_changing_data(self):
        figure, name = self.capture_figure(assets.learning_curves, False)
        self.assertEqual(name, "learning_detail")
        self.assertEqual(len(figure.axes), 6)
        curves = assets.frame("learning_curves")
        direct = assets.frame("metrics_used").query('method == "direct"').set_index(["source", "target"])
        for row, source in enumerate(("A", "B", "C")):
            legend = figure.subfigs[row].legends[0]
            self.assertEqual([text.get_text() for text in legend.get_texts()], [
                *[f"{assets.MODELS[source]} + {label}" for label in assets.METHODS.values()],
                assets.MODELS[source], "W-1.59M"])
            for column, target in enumerate(("scores", "concedes")):
                axis = figure.axes[row * 2 + column]
                self.assertEqual(len(axis.lines), 7)
                self.assertEqual(len(axis.collections), 5)
                for index, method in enumerate(assets.METHODS):
                    with self.subTest(source=source, target=target, method=method):
                        selected = curves.loc[
                            curves.source.eq(source) & curves.target.eq(target)
                            & curves.method.eq(method)].sort_values("budget")
                        line = axis.lines[index]
                        np.testing.assert_array_equal(line.get_xdata(), selected.budget)
                        np.testing.assert_array_equal(line.get_ydata(), selected.mean_loss * 1000)
                        for handle in (line, legend.legend_handles[index]):
                            self.assertEqual(handle.get_color(), assets.COLORS[method])
                            self.assertEqual(handle.get_marker(), assets.MARKERS[method])
                        band = axis.collections[index]
                        np.testing.assert_allclose(band.get_facecolor()[0], to_rgba(assets.COLORS[method], .10))
                        bounds = band.get_paths()[0].vertices[:, 1]
                        for expected in ((selected.mean_loss - selected.sd_loss) * 1000,
                                         (selected.mean_loss + selected.sd_loss) * 1000):
                            self.assertTrue(np.isin(expected, bounds).all())
                for index, baseline in ((5, source), (6, "D")):
                    np.testing.assert_array_equal(axis.lines[index].get_ydata(),
                        [direct.loc[(baseline, target), "log_loss"] * 1000] * 2)

    def test_budget_scoring_axis_is_tighter_without_clipping_curves_or_bands(self):
        figure, _ = self.capture_figure(assets.women_budget)
        scoring_axis, conceding_axis = figure.axes
        self.assertEqual(scoring_axis.get_ylim(), (34.1, 39.0))
        self.assertEqual(conceding_axis.get_ylim(), (8.35, 10.25))
        lower, upper = scoring_axis.get_ylim()
        values = [np.asarray(line.get_ydata()) for line in scoring_axis.lines]
        values.extend(path.vertices[:, 1] for band in scoring_axis.collections
                      for path in band.get_paths())
        for plotted in values:
            finite = plotted[np.isfinite(plotted)]
            self.assertGreater(finite.size, 0)
            self.assertGreater(finite.min(), lower)
            self.assertLess(finite.max(), upper)

    def test_detail_legends_fit_without_overlapping_plot_content(self):
        figure, _ = self.capture_figure(assets.learning_curves, False)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        for panel in figure.subfigs:
            legend_bounds = panel.legends[0].get_window_extent(renderer)
            self.assertGreaterEqual(legend_bounds.x0, panel.bbox.x0)
            self.assertLessEqual(legend_bounds.x1, panel.bbox.x1)
            self.assertGreaterEqual(legend_bounds.y0, panel.bbox.y0)
            for axis in panel.axes:
                axis_bounds = axis.get_tightbbox(renderer)
                self.assertLess(legend_bounds.y1, axis_bounds.y0)
                self.assertGreater(axis.get_window_extent(renderer).height, 100)
        for axis in figure.axes[-2:]:
            self.assertEqual(axis.get_xlabel(), "Women's training data (in matches)")

    def test_budget_figure_uses_the_same_beta_style_and_data(self):
        figure, name = self.capture_figure(assets.women_budget)
        self.assertEqual(name, "women_budget")
        self.assertEqual(len(figure.axes), 2)
        curves = assets.frame("learning_curves_common")
        legend = figure.legends[0]
        self.assertEqual([text.get_text() for text in legend.get_texts()], [
            "M-4.58M + Beta", "M-4.58M + Continued training",
            "W-1.59M learning curve", "M-4.58M"])
        for axis, target in zip(figure.axes, ("scores", "concedes")):
            self.assertEqual(axis.get_xlabel(), "Women's training data (in matches)")
            for index, method in enumerate(("beta", "continued_match")):
                selected = curves.loc[
                    curves.source.eq("C") & curves.target.eq(target)
                    & curves.method.eq(method)].sort_values("budget")
                line = axis.lines[index]
                np.testing.assert_array_equal(line.get_xdata(), selected.budget)
                np.testing.assert_array_equal(line.get_ydata(), selected.mean_loss * 1000)
                for handle in (line, legend.legend_handles[index]):
                    self.assertEqual(handle.get_color(), assets.COLORS[method])
                    self.assertEqual(handle.get_marker(), assets.MARKERS[method])


if __name__ == "__main__":
    unittest.main()
