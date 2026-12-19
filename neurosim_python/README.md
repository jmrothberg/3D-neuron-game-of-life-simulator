# Python desktop simulator

For the single-file JavaScript simulator, use [NeuroSim](../neurosim_web.html) and its [guide](../README.md). The Python desktop edition uses a separate square grid of dendritic weights and per-image pickle data.

Run these commands from the repository root in a Python environment with pygame support.

```sh
python3 -m pip install -r requirements.txt
python3 NeuroSim_python_Oct_29.py
```

The launcher imports `neurosim_python.main`, which resolves its simulation classes from `neurosim`. Both directories are included. The OpenGL view optionally uses PyOpenGL.

Press **H** for help, **M** for image loading, **A** for the growth rules, **Space** to run the simulation and **T** to train. **U** toggles individual network genes. **S** and **L** save and load Python states. Only use trusted pickle files in the desktop app. Browser networks use a separate JSON format.
