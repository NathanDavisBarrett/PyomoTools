"""Sampling-based plot of a formulation's feasible region.

Shared by the environ formulations; a copy of the kernel ``_Formulation.Plot_Scatter``
logic with the formulation-specific state passed in explicitly.
"""

from itertools import product
from typing import Callable, Dict, List

import numpy as np


def PlotFeasibleScatter(
    variableNames: List[str],
    bounds: Dict[str, List[float]],
    testFeasibility: Callable[[np.ndarray], bool],
    numSamples: int = 10000,
    color: str = "blue",
    dotSize: int = 10,
):
    """
    A method to plot the formulation. Plotting is handled by randomly sampling combinations of variables, testing their feasibility, and plotting the feasible points.

    Parameters
    ----------
    numSamples: int, optional
        The number of random samples to generate for plotting. Default is 1000.
    color: str, optional
        The color of the points in the plot. Default is 'blue'.
    dotSize: int, optional
        The size of the points in the plot. Default is 10.
    """
    import matplotlib.pyplot as plt

    fig = plt.figure()
    if len(variableNames) == 2:
        ax = fig.add_subplot(111)
    elif len(variableNames) == 3:
        ax = fig.add_subplot(111, projection="3d")

    variableSamples = np.random.uniform(
        low=[bounds[var][0] for var in variableNames],
        high=[bounds[var][1] for var in variableNames],
        size=(numSamples, len(variableNames)),
    )
    samplesPer = int(numSamples ** (1 / (len(variableNames))))
    if samplesPer < 1:
        variableSamples = np.random.uniform(
            low=[bounds[var][0] for var in variableNames],
            high=[bounds[var][1] for var in variableNames],
            size=(numSamples, len(variableNames)),
        )
    else:
        sampleRanges = [
            np.linspace(bounds[var][0], bounds[var][1], samplesPer)
            for i, var in enumerate(variableNames)
        ]
        variableSamples = np.array(list(product(*sampleRanges)))

    feasibleMask = np.array(
        [testFeasibility(point) for point in variableSamples]
    )

    feasiblePoints = variableSamples[feasibleMask]
    if len(variableNames) in [0, 1]:
        raise NotImplementedError(
            "Plotting is not available for this formulation due to insufficient number of variables."
        )
    if len(variableNames) == 2:
        ax.scatter(
            feasiblePoints[:, 0], feasiblePoints[:, 1], s=dotSize, color=color
        )
        ax.set_xlabel(variableNames[0])
        ax.set_ylabel(variableNames[1])
    elif len(variableNames) == 3:
        ax.scatter(
            feasiblePoints[:, 0],
            feasiblePoints[:, 1],
            feasiblePoints[:, 2],
            s=dotSize,
            color=color,
        )
        ax.set_xlabel(variableNames[0])
        ax.set_ylabel(variableNames[1])
        ax.set_zlabel(variableNames[2])
    else:
        # Plot the first three variables and leave the remainder as sliders
        from matplotlib.widgets import Slider

        # Create 3D subplot for the first three variables
        ax = fig.add_subplot(111, projection="3d")

        # Initial values for slider variables (midpoint of their bounds)
        initial_slider_values = []
        for i in range(3, len(variableNames)):
            var_name = variableNames[i]
            low, high = bounds[var_name]
            initial_slider_values.append((low + high) / 2)

        def update_plot(slider_values):
            """Update the 3D plot based on current slider values."""
            ax.clear()

            # Filter feasible points based on slider constraints
            # For higher dimensions, we only show points where the slider variables
            # are within a small tolerance of the slider values
            tolerance = 0.05  # 5% tolerance
            filtered_points = []

            for point in feasiblePoints:
                # Check if this point's slider dimensions match current slider values
                matches_sliders = True
                for i, slider_val in enumerate(slider_values):
                    dim_idx = i + 3  # slider dimensions start after first 3
                    var_name = variableNames[dim_idx]
                    var_range = bounds[var_name][1] - bounds[var_name][0]
                    if abs(point[dim_idx] - slider_val) > tolerance * var_range:
                        matches_sliders = False
                        break

                if matches_sliders:
                    filtered_points.append(
                        point[:3]
                    )  # Only first 3 dimensions for plotting

            if len(filtered_points) > 0:
                filtered_points = np.array(filtered_points)
                ax.scatter(
                    filtered_points[:, 0],
                    filtered_points[:, 1],
                    filtered_points[:, 2],
                    s=dotSize,
                    color=color,
                )

            ax.set_xlabel(variableNames[0])
            ax.set_ylabel(variableNames[1])
            ax.set_zlabel(variableNames[2])

            # Add title showing current slider values
            slider_info = ", ".join(
                [
                    f"{variableNames[i+3]}={val:.2f}"
                    for i, val in enumerate(slider_values)
                ]
            )
            ax.set_title(f"Feasible Region ({slider_info})")

            plt.draw()

        # Create sliders for dimensions 4 and beyond
        slider_axes = []
        sliders = []

        # Adjust figure to make room for sliders
        plt.subplots_adjust(bottom=0.1 + 0.05 * len(initial_slider_values))

        for i, slider_val in enumerate(initial_slider_values):
            var_name = variableNames[i + 3]
            low, high = bounds[var_name]

            # Create axis for this slider
            slider_ax = plt.axes([0.2, 0.05 + i * 0.04, 0.5, 0.03])
            slider_axes.append(slider_ax)

            # Create slider
            if samplesPer < 1:
                slider = Slider(slider_ax, var_name, low, high, valinit=slider_val)
            else:
                slider = Slider(
                    slider_ax,
                    var_name,
                    low,
                    high,
                    valinit=slider_val,
                    valstep=sampleRanges[i + 3],
                )
            sliders.append(slider)

        def on_slider_change(val):
            """Callback function for when any slider changes."""
            current_values = [s.val for s in sliders]
            update_plot(current_values)

        # Connect all sliders to the update function
        for slider in sliders:
            slider.on_changed(on_slider_change)

        # Initial plot
        update_plot(initial_slider_values)

    plt.show()
