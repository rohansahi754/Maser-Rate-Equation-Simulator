# data/

Put digitised published pulse traces here as CSV files (columns: time_us, power_uW, time measured from the laser flash), then run

    python scripts/fit_published_pulse.py data/your_trace.csv

See the docstring of scripts/fit_published_pulse.py for how to digitise a figure with WebPlotDigitizer.
