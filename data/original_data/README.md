# Raw-data note

The repository includes the processed .pt datasets required for the released
experiments, trained checkpoints, and paper figures. The following raw files are
not distributed because of size or source-data redistribution considerations:

- burgers_data_R10.mat — used only by data_preparation_burgers.ipynb and
  to redraw the high-resolution input trace in Figure 6.
- 441_m64_tstop13.00_nt651_data_all_numpy202.npy — used only by
  data_preparation_VP.ipynb and to redraw the high-resolution input panel in
  Figure 8.
- weather_dataset.npz — used only by data_preparation_weather.ipynb.

The published Figure 6, Figure 8, and climate figures are already provided in
paper_figures/. The processed datasets are sufficient to train and evaluate the
four released DeepOpGP experiments. Download locations for the raw source data are
to be announced.
