# Standalone motivation example

This optional example compares the predictive means and intervals of a standard
function-space GP and DeepOpGP. View the [example plot](motivation_standard_gp_vs_deepopgp.png).

The checked-in PNG is rendered from the saved result artifact. To regenerate it
from the bundled checkpoint and processed data, run from the repository root:

~~~
python generate_motivation_example.py --num_points_each 8 --num_train 200 --gpu 0
jupyter notebook notebooks/plot_motivation_example.ipynb
~~~

The first command writes `results/motivation_example/motivation_example.bin`;
the notebook reads that file and writes the PNG in this directory.
