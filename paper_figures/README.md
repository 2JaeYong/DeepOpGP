# Paper figures

Figure 1 gives an overview of the DeepOpGP framework. This directory contains
the numerical plots for Figures 2–12 and lists the code that generates each one.

| Figure | File | Generator |
| --- | --- | --- |
| 2 | figure2_hyperparameters.png | plot_figure2_hyperparameters.py |
| 3–4 | figure3_differentiation_samples.png, figure4_differentiation_uncertainty_error.png | plot_sincos_extrapolation.py or the differentiation notebook |
| 5 | figure5_sensor_resolution.png | sensor_resolution_study/differentiation_output_sensors/summarize.py |
| 6–7 | Burgers figures | notebooks/plot_figures6_7_burgers.ipynb |
| 8–9 | Vlasov--Poisson figures | notebooks/plot_figures8_9_vlasov_poisson.ipynb; run scripts/render_vlasov_physical_coordinates.py after rendering Figure 8 |
| 10–12 | Climate figures | notebooks/plot_figures10_11_12_climate.ipynb |

figure8_vlasov_poisson_normalized_source.png is the intermediate raster before
the physical-coordinate annotation step. It is retained solely so that the final
Figure 8 can be regenerated without modifying its numerical panels.
