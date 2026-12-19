# NeuroSim · JMR’s Neural Game of Life

**[Open the simulator](https://jmrothberg.github.io/3D-neuron-game-of-life-simulator/neurosim_web.html)** · [Read the single source file](neurosim_web.html)

**Press Run MNIST demo.** The browser creates a population with random dendrite weights, teaches it handwritten digits and then runs a separate test. Every prediction, birth, death and score comes from the current simulation.

## Start with just three cells

1. Press **Plant cells**. This opens a blank set of hidden layers with the current images and network settings. Use **Edit cells** instead to add to an existing network. **Return to my network** brings back the previous experiment in manual mode. Save to keep an experiment beyond the current tab.
2. Drag across three neighboring sites in a straight line, or click **Plant 3 in a row**. The button plants in the center of the middle hidden layer, or the layer you enlarged. Start a drag on a living cell to erase. **Birth** sets the birth gene of the cells you plant. Try 3 first.
3. Leave **Grow** checked and press **Step selection**. Look for lime rings around new cells, pink crosses at deaths and the counts of dendrites added and lost. In 2D, **Fit cells** zooms all hidden layers together. **New wiring** draws the strongest newly connected dendrite per receiving cell, up to 350. For all incoming weights on a selected cell, open **Genes**.
4. Choose **Run selection** to repeat. Turn on **Train** to learn from images or **Prune** to remove cells. Adjust **Speed** while it runs. The individual controls below the checkboxes work independently.

With the opening seed 7 and the centered row, the first generation has eight births and two deaths. Nine living cells remain, three on each plane. A different location, seed or birth gene can give a different result. A lone cell with birth gene 3 has too few neighbors to reproduce.

```mermaid
flowchart LR
  A["Draw cells"] --> B["Step or run selection"]
  B --> C["Train if checked · one batch"]
  C --> D{"Life step due?"}
  D -->|Yes| E["Prune if checked"]
  E --> F["Grow if checked"]
  F --> G["Show cells and wiring"]
  D -->|No| G
  G -->|Run| B
```

With training off, each step runs the selected life rules. With training on, choose how many batches to run between life steps. Pruning precedes growth. Surviving cells keep their dendrites to surviving sources. The training strip shows real examples with the guesses made before the update. The large network view stays on a separate validation image so you can compare it across steps. Scores can change from wiring alone, even with learning off.

### See which cells would be pruned

In **Life rules**, choose a method and click **Preview on network**. Purple squares mark candidates. Click a cell to see its measurements in the inspector. **Prune once** applies the selected rule. Purple crosses mark removals. Training or editing can change which cells qualify.

| Rule | What keeps a cell alive during pruning |
|---|---|
| Learned thresholds | The cell is still in its learning grace period, or passes the enabled tests. Optional rank pruning can also remove eligible cells. |
| Forward OR reverse | The charge range exceeds the minimum in at least one direction. |
| Forward AND reverse | Both ranges exceed the minimum. |

The signal rules work without training. Each forward range is the maximum minus minimum charge across the training images. Each reverse range uses the ten class signals sent separately through the actual dendrites in reverse. This measures connectivity and never applies a gradient. These two rules use the minimum change setting directly, without a learning grace period. **Protect contributing cells** applies to crowding and isolation during growth. **Somatic mutation** is optional and lets a living cell change its birth, isolation and crowding genes at its own mutation rate.

## What am I looking at?

There are **five layers**. The first holds the 784 pixels of a 28 × 28 image. The next three contain growing neurons. The last has ten output cells, one per digit. The numbers beside L1, L2 and L3 count the living cells on each plane. The white ring follows the winning output until you select a cell.

| Stage | What happens on screen |
|---|---|
| **1 · Grow** | Three generations run before training. Green rings show births and pink crosses show deaths. The log gives counts and examples of the neighbor rules that fired. The preview digit stays fixed during growth. |
| **2 · Train** | Each pass shuffles the same 400 training images. The diagram shows the actual input, activations and prediction. Each guess is scored before learning from that image. After every 20 images the cells update their own dendrites and biases. Growth runs again after passes 1, 2 and 3. |
| **3 · Test** | After six passes and 120 batch updates the network freezes. It classifies 100 images from the separate MNIST test file, one at a time. The test percentage starts blank and uses only the examples scored so far. |

The six bars show **training accuracy during each pass**, measured as the network learns. The purple test score comes from one frozen network. Numbers below the handwritten digits are guesses. Orange indicates errors. After testing, click **Show mistakes only** or select any test digit to inspect its prediction.

## Watch one image learn

1. **Run MNIST demo** and wait for the first training image. At the default speed it plays one layer at a time. Teal dots carry signals toward the ten votes. Orange dots carry error back toward the pixels. Each receiving cell highlights its strongest contribution in the current direction. Learning uses all connected dendrites.
2. **Move Speed left** to keep following every image layer by layer. The three leftmost positions give 3, 1.5 or 1 second per layer. Move right for individual images or all the way right for **By batch**. Batch view draws the final image on the network and shows all 20 guesses underneath. Speed changes the presentation only.
3. **Pause trace** and use **‹ / ›** to move between layers. **End trace** returns to the ordinary view. **Trace signal** replays an image without applying another update. During the frozen test it only moves forward. Outside a trace, **Pause demo** and **Step** advance one generation, image or phase transition at a time.
4. **Click a cell** in 2D or 3D, a vote under the digit or **Cell lesson**. This pauses the simulation. Start with a hidden cell to explore all four tabs. Close the lesson and use **Resume demo** to continue the guided run.

### Follow the math inside a cell

Click a hidden neuron or a vote and choose **Backprop**. The lesson sits beside the network on a computer and below it on a phone. Choose **Try it with apples**. One box holds three bags and each bag holds four apples. An extra box changes the number of apples by 3 × 4 = 12. Press **Use this neuron** to follow the same two multiplications with the selected cell’s values.

```mermaid
flowchart LR
  A["1 box"] -->|"× 3 bags per box"| B["3 bags"]
  B -->|"× 4 apples per bag"| C["12 apples"]
  W["Change a weight by +0.01"] -->|"× input"| Z["Change in cell sum"]
  Z -->|"× local slope"| L["Estimated change in loss"]
```

Try **− 0.01** and **+ 0.01**. The arrows show whether each number goes up or down. The simulator checks the estimate by recomputing the image with that one change in temporary memory. The slope predicts small changes. Curvature or crossing an activation threshold can make the measured result differ.

| Tab | Try it |
|---|---|
| **1 · Life** | Toggle a neighbor on a different plane. Conway’s count stays the same. JMR’s count changes. Compare the trial count to the cell’s inherited limits and look for protection from learning. Reset restores its real neighborhood. |
| **2 · Forward** | Choose an incoming dendrite. Its source sends charge `x`. The receiving cell owns weight `w`. It adds `x × w` to the other inputs and the bias. A hidden cell scales a negative sum by its leak gene. The output scores become ten probabilities. |
| **3 · Backprop** | Loss is `−ln(probability of the correct digit)`. Each output starts with `δ = probability − target`. The target is 1 for the correct digit and 0 elsewhere. A hidden cell adds the returning signals and multiplies by its activation slope to get its own δ. Expand **Why multiply?** for the chain rule. |
| **4 · Weight** | Drag one weight and watch the browser recompute the loss on this image. The slope of the dashed line is the gradient at the original weight. Try a small step downhill. Expand the batch details to compare this experiment to the dendrite’s actual training history. |

```mermaid
flowchart LR
  X["Source charge x"] -->|"x × w"| Z["Receiving cell · weighted sum z"]
  Z -->|"activation"| N["Later cells and votes"]
  N -->|"returning signals"| E["Local error δ = ∂loss / ∂z"]
  E -->|"w × δ"| X
  E -->|"x × δ"| W["Dendrite gradient"]
  E -->|"δ"| B["Bias gradient"]
```

The two products answer different questions. **Weight × error** tells the source how much it contributed to the error. **Input × error** tells this dendrite how sensitive the loss is to its weight. A positive gradient suggests reducing that weight by a small amount. A negative gradient suggests increasing it.

The lesson uses the weights that produced the displayed prediction, including on the last image before a batch update. The trial graph changes only temporary values. During testing, the Backprop tab can calculate hypothetical gradients for inspection. These never enter the training state or test score.

### Explore the run

- **Genes** opens every incoming weight. **All rules & settings** shows the population’s gene ranges and learning settings. **Weight change** shows the most recent training update.
- **New seed** changes the starting cells, wiring, weights and shuffle. **Replay demo** reruns the same seed. **Explore network** keeps the cells and opens manual controls. **Return to my network** restores an experiment you interrupted in the same tab. Save a JSON copy before closing the tab.

### What counts as a test?

The guided run uses records 1–400 of the MNIST training file for learning. Only after all updates does it classify records 1–100 of the separate MNIST test file. The test images and labels are embedded from the [MNIST test image archive](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz) and [label archive](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz). The test label is used to score the prediction after calculating the ten votes.

The simulator compares the serialized cells immediately before and after the test, including source addresses, genes, weights, biases, optimizer state and learning statistics. Temporary activations can change while the network is frozen. A mismatch invalidates the displayed result. The demo uses 100 of the 10,000 test images. Repeated experiments reuse the same subset.

Manual mode uses records 401–500 of the training file for **validation**. Those are the examples used in the configuration studies below. Their scores are separate from the guided test.

## Run your own experiment

Choose **Manual controls** on the opening screen. **New network** lets you change the images, the size of the starting population and how far dendrites can reach. The demo starts at 8% density to make growth visible. The standard configuration uses 22% density. **The receiving cell owns every incoming weight.** Its genes govern which cells it can reach, how it learns, when it reproduces and how it responds to pruning.

For offline use, download [the HTML file](https://raw.githubusercontent.com/jmrothberg/3D-neuron-game-of-life-simulator/main/neurosim_web.html) and open it in a current browser. It contains the JavaScript, the 2D and 3D renderer, the guide, both 500-image collections and the 100-image test subset. No installation, server or build step is needed.

### Follow one prediction by hand

1. **Select the correct digit** under Prediction. The white ring marks its output cell. Teal lines are positive weights, orange lines negative. Close the cell lesson to see the inspector. Select an input there to go one cell farther back.
2. **Click Trace signal** to replay the forward signals and returning errors for that image. The animation shows one strongest contribution per receiving cell in each direction. It leaves the weights untouched.
3. **Press Step batch** for one batch, then **Train**. Watch the same validation image as learning proceeds. Choose **Weight change** to see where the last update was largest. Select **Genes** for individual weights, weighted inputs and changes.
4. **Switch to 3D** and drag to orbit. Choose **Layer skips** to highlight longer dendrites. Use **Grow once** for one generation or **Run growth** to watch the genetic rules alone. Lime rings mark births and pink crosses mark deaths.

```mermaid
flowchart LR
  I["28 × 28 image"] --> A["L1 · living cells"]
  A --> B["L2 · living cells"]
  B --> C["L3 · living cells"]
  C --> O["10 output cells"]
  I -.-> B
  A -.-> C
  B -.-> O
  O --> V["Class probabilities"]
  style I fill:#163450,color:#fff
  style O fill:#15584e,color:#fff
  style V fill:#53417c,color:#fff
```

Solid arrows span one plane. Dotted arrows span two. The diagram shows possible paths. Each cell chooses a sparse subset. Labels enter the error calculation only after the prediction is made.

## Inside a cell

```mermaid
flowchart LR
  A["Upstream cell A"] --> D1
  B["Earlier cell B"] --> D2
  subgraph R["Receiving cell"]
    D1["Dendrite A · weight + memory"] --> S["Sum inputs + bias"]
    D2["Dendrite B · weight + memory"] --> S
    S --> C["Charge"]
    E["Returning error"] --> D1
    E --> D2
    G["Genes"] --> E
    G --> C
  end
  C --> N["Other cells"]
  N -.-> E
```

**Wiring.** The default radius is at most 9 grid sites horizontally and vertically. A cell can reach up to two earlier planes. Each hidden cell inherits 36–48 slots by default. An output has 48. Roughly a quarter of the budget is reserved for longer paths when available. Either pool can fill unused slots. Each sampled source is unique. The simulation searches for candidates when wiring changes and visits only connected dendrites during learning.

**Initialization.** Each cell counts its actual inputs. For a hidden cell with `n` inputs and negative slope `a`, the starting weight standard deviation is `sqrt(2 / ((1 + a²) × n))`. An output uses `1 / sqrt(n)`. Bias starts at zero. A disconnected cell has no weight samples. The calibrated option centers each newborn's weighted input on up to 48 unlabeled training images and limits the gain to 0.25–3. Existing weights keep their learned values.

**Learning.** A hidden cell sums its weighted inputs and bias, then applies its own leaky ReLU. Ten linear output cells supply scores to a shared softmax. Cross-entropy measures the loss. Each output starts with probability minus the one-hot target. Each cell sends its error times its own weight back to that exact source. Contributions from all paths add before the source responds. Only after the batch does each cell update its own bias and dendrites using Adam moments and its own learning rate. Weight decay applies to dendrites. Learning is supervised. The simulator coordinates pass order, class comparison and batch timing.

**Growth.** Each hidden site sees up to 26 hidden neighbors. Everyone reads the same generation. A potential parent must match the local birth count. A child inherits traits separately from two randomly chosen neighbors, with possible mutation, and must match the birth count too. A cell dies at or below its isolation threshold or at or above its crowding threshold unless contribution protection applies. A surviving connection keeps both its weight and optimizer memory. Vacant slots can accept new inputs. A full cell keeps its connections even when new neighbors appear.

**Pruning.** Open **Life rules** to combine low activity, weak error, small weights or low contribution. Activity and error magnitude use exponential moving averages with 2.5% weight on the latest training sample. Contribution is their product. Each cell judges these quantities against its own thresholds after its grace period. Rank pruning optionally compares eligible cells across the population. For the individual Train and Step batch controls, optional epoch-end pruning precedes epoch-end growth. Both options start off. Run selection uses the interval above the network instead.

## Reading the display

| Control | What it shows or changes |
|---|---|
| Train / Pause · Space or T | Continuous learning. Speed controls the delay between batches. |
| Step batch · N | One update. The default batch contains 20 training images. |
| Accuracy / Loss | Toggle the training and validation curves for up to 100 epochs. Lower cross-entropy is better. Metrics refresh after each epoch and population edit. |
| ‹ / › · arrow keys | Browse validation images independently of the shuffled training sequence. The inspected output stays selected even if the winning class changes. |
| 2D / 3D · 2 or 3 | Flat planes or an orbiting stack. Scroll in 3D to zoom and use Fit view to reset. |
| Color selector · G | Charge and error show signs. Weight strength and change use mean absolute values. Brightness is scaled separately within each plane. |
| Reverse signal | Start with one vote at the selected output and sum weighted paths backward. This shows connectivity. Backprop error includes the target and activation derivatives. |
| Selected cell / Strongest paths / Layer skips | Trace a receiver or highlight one strongest eligible path per receiver, up to 350 lines. The display limit never changes the math. |
| Edit cells | In 2D, click a hidden site to plant or remove a cell. A starting density of zero gives a blank canvas. |
| Grow once · A / Prune once · P | Pause learning and apply one population change. Run growth repeats without training. |
| New network | Set seed, density, layers, radius, depth, budget, learning rate, batch and initialization. Turn off individual traits for uniform network settings. |
| Save · S / Open · L | Download or open a network JSON. Save before replacing the experiment. |
| Guide · H | Show the in-app controls. |

## Choosing the defaults

Each configuration trained for eight epochs on the first 400 bundled MNIST digits. The last 100 were used for validation. These are means over seeds 7, 29, 83, 117 and 241. Each row changes one setting with growth and pruning off. The fixed-five row uses clipped weights and a uniform ±0.01 bias. Random bias uses the same range with actual input counts. The timings cover training in local Chrome, excluding rendering, initialization and evaluation.

| Setting | Mean dendrites in network | Validation accuracy | Validation loss | ms / epoch |
|---|---:|---:|---:|---:|
| **Auto, zero bias, radius 9, depth 2, cap 48** | **21,712** | **84.0%** | **0.608** | **94** |
| Fixed fan-in of 5 | 21,712 | 62.4% | 2.993 | 92 |
| Random bias | 21,712 | 83.4% | 0.613 | 100 |
| Calibrated | 21,712 | 82.2% | 0.668 | 91 |
| Depth 1 | 20,904 | 82.8% | 0.674 | 91 |
| Depth 3 | 21,999 | 83.2% | 0.622 | 86 |
| Radius 3 | 8,540 | 71.0% | 0.955 | 42 |
| Radius 14 | 22,550 | 81.0% | 0.626 | 101 |
| Cap 24 | 11,253 | 80.4% | 0.633 | 54 |
| Cap 72 | 30,281 | 83.4% | 0.607 | 114 |
| Uniform network traits | 25,682 | 83.4% | 0.602 | 115 |

The defaults averaged 99.5% training accuracy and 84.0% validation accuracy. Training accuracy alone overstates performance. The small differences among the depth settings are uncertain on 100 shared validation images. A cap of 24 is useful for faster experiments.

With **growth every epoch**, validation averaged 84.0% and the final networks averaged about 49,663 dendrites. With **contribution pruning alone**, accuracy averaged 83.6% with about 18,899 dendrites. Combining both averaged 83.0%. On the separate Fashion demo the defaults averaged 82.6%. These runs use each demo's training split, with the same five seeds and eight epochs.

### Do longer dendrites help?

**Use depth 2 to explore skip paths. Use depth 1 as an accuracy baseline.** A separate check used the next 1,000 MNIST records (zero-based indices 500–1499) after training on the same 400. Adjacent-only averaged 77.5%, two-plane reach averaged 76.5%, and fixed-five initialization at depth 2 averaged 53.8%. The depth ranking reversed. Counting actual inputs was the more reliable improvement. These are small experiments on slices of the MNIST training corpus. They do not measure official MNIST test accuracy.

## Read and check the program

Open `neurosim_web.html` in a text editor. Start at `prepareDemo` for the initial settings and `advanceDemo` for the three stages. Search for these names to follow the main operations. The three compressed data blocks are at the very end.

```mermaid
flowchart TD
  Start["main → begin"] --> Frame["frame"]
  Frame --> Demo["advanceDemo"]
  Demo --> Batch["trainOnScreen → learnNextImage"]
  Frame --> Selection["stepSelection"]
  Selection -->|Train| Manual
  Selection -->|Life step| Life
  Frame --> Manual["Manual · advanceBatch → learnNextImage"]
  Manual --> Predict
  Demo --> Test["testOneImage → predict only"]
  Test --> Draw
  Batch --> Predict["predict → Cell.fire"]
  Predict --> Error["propagateError → Cell.sendError"]
  Error --> Update["Cell.learn → Cell.adjust"]
  Frame --> Life["changePopulation"]
  Life --> Grow["Tissue.prune / Tissue.grow"]
  Grow --> Connect["Tissue.connect → Cell.growDendrites"]
  Update --> Draw["displayImage or refresh → drawScene"]
  Connect --> Draw
```

In the browser console, `await checkLearning()` checks wiring limits, numerical gradients across a skip, pruning immunity, surviving synapses, growth from three planted cells and signal checks. `await studyMNIST()` runs the 55 trials behind the table in separate networks. Timing varies with hardware and browser load.

### Images and saved states

- **Open** accepts compact JSON with a `samples` array. Each sample has `c` with 784 row-major intensities in [0, 1] and `l` with a class from 0 through 9. The first 80% train and the remainder validate. Arrange the file so both splits represent all classes.
- For a larger slice, the optional data helper supports `python3 mnist_to_neurosim_web_json.py --count 1500 -o mnist_training_web.json`. Opening the file uses the standard 80/20 split. To reproduce the extra check, open that file and run `studyReach()` in the console. It trains separate networks on samples 0–399, evaluates samples 500–1499, and can occupy the tab for several seconds.
- **Save** stores cell genes, exact source addresses, weights, biases, optimizer moments, pruning statistics, selection rules, batch order, random streams and learning curves. Custom images are included. Large datasets produce larger saves.
- Browser version 1 JSON imports live square-mask connections up to 11 × 11 and the ten class sites. Missing class cells are seeded. Inactive mask slots and extra final-plane cells are omitted. Output scoring uses softmax and learning statistics restart. Keep the original save for exact comparisons.
- The [Python desktop simulator](neurosim_python/README.md) uses a separate pickle format. The browser opens JSON only.

Jonathan Marc Rothberg · [MIT license](LICENSE)
