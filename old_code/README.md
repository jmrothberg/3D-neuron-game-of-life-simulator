# NeuroSim desktop and early experiments

**[Run today’s NeuroSim in your browser](https://jmrothberg.github.io/3D-neuron-game-of-life-simulator/neurosim_web.html)** · [Browser guide](../README.md)

The desktop simulator grows neurons on a grid and stores incoming weights in a square around each neuron. Use this folder to run the Python edition, inspect a saved desktop network or explore the original experiments.

## Run the latest desktop edition

Start in the repository root on a computer with Python 3.11 or 3.12. Keep the terminal in [python](python/) when you run the program so it can find its help text and saved networks.

```sh
cd old_code/python
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python NeuroSim_python_Oct_29.py
```

On Windows, activate the environment with `.venv\Scripts\activate`. For the optional 3D view, install PyOpenGL with `python -m pip install PyOpenGL`.

| Key | What it does |
|---|---|
| **H** | Show the controls. |
| **A** | Switch growth on or off. |
| **Space** | Run or pause the simulation. |
| **M** | Load digit or clothing images prepared for the desktop simulator. |
| **T** | Switch training on or off. |
| **U** | Switch between individual neuron genes and shared settings. |
| **S** / **L** | Save or load a desktop network. |

## Find the files

- [NeuroSim_python_Oct_29.py](python/NeuroSim_python_Oct_29.py) opens [the desktop interface](python/neurosim_python/main.py). It imports [neuron behavior](python/neurosim/cell.py), [growth](python/neurosim/evolution.py) and [learning](python/neurosim/training.py) from the neighboring `neurosim` package. Keep both packages together.
- [Saved networks](python/saved_states/) use Python pickle files. Only open files you trust. For training, set the digit and clothing folders in [io_manager.py](python/neurosim/io_manager.py) to your own per-image pickle datasets. The browser opens JSON networks separately.
- [The MNIST converter](python/mnist_to_neurosim_web_json.py) prepares extra image data for the browser. Run `python mnist_to_neurosim_web_json.py --help` inside `python/` for options. The browser demos already include their data.
- [The single-file desktop simulator](3D_NeuroSim_Oct_29_back3D_visualization_cell.py), [the list-of-cells experiment](3D_NeuroSim_Feb_4_25_list_of_cells.py) and [the four-gene experiment](JMRGameOfLifewith4Genes.py) sit beside the original data, plots and recordings. Their settings and data paths can differ.

## Check the desktop calculations

From `old_code/python` with the environment active, run the checks for cell calculations, saving and restoring cells, and locating dendrite weights.

```sh
python -m neurosim.smoke_test
python -m neurosim_python.smoke_test
```
