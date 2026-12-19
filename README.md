# NeuroSim · JMR’s Neural Game of Life

**[Open the simulator](https://jmrothberg.github.io/3D-neuron-game-of-life-simulator/neurosim_web.html)** · [Read the single source file](neurosim_web.html)

**Choose a guided run**

- **Run Transformer demo** starts with random weights and two hidden planes. It predicts the next character in Tiny Shakespeare, shows a newborn’s inheritance and finishes with a frozen test. Press **Run** afterward to keep learning with that same network.
- **Run MNIST demo** grows and trains neurons on 400 handwritten digits, then tests on 100 different digits. **Continue training** keeps the trained network. **Replay demo** starts over.

**Run your own experiment** with the Grow, Train and Prune switches. **Until paused** repeats across passes. **To end of pass** stops at the next boundary. **To validation goal** checks your chosen percentage at the end of each pass. A goal may be unreachable. Use Pause at any time. The separate test set never determines when training stops.

## Watch a neuron learn

Click a neuron during training to follow it without pausing. The gold ring marks the watched neuron. **Live protein** displays one protein with a bead for each site. Choose a protein, then click a bead or select a character or wire. If the neuron dies, the watch moves to another living neuron and starts a new trace.

| What you see | What it means |
|---|---|
| Purple bead | Binding at a character site. Larger fill means stronger binding. |
| Teal or orange bead | Positive or negative value. Bead size is relative to this protein’s strongest site. |
| White ring and bright edges | The white ring marks the selected site. Colored outlines indicate sites changed since the batch began. |
| Before batch → Now | The selected site’s actual values. Binding changes are in percentage points. |
| Small line chart | Up to 60 recent batch states, with the current state while partway through a batch. |

**Births** follows the latest generation with newborns. Choose a child to hold its record. Select a colored gene to see both parents’ values and the child’s allele at birth. Teal A and violet B identify parents. Orange ✦ indicates a mutation draw, which can yield the same value. Both parent selections can refer to the same neuron.

A child can take genes from both parents. When protein inheritance is on, **one compatible donor** supplies the learning proteins. The chart shows the donor, the number of inherited sites and how many differed from their initial states. Pick a protein, then a site to see the transferred value. **Watch this neuron learn** follows the child’s independent changes. Open **Genome → Birth record** for another surviving neuron. Earlier saves may lack detailed birth snapshots.

**Grow your own neurons on Tiny Shakespeare**

1. Open **Data → Tiny Shakespeare**. Choose **Transformer** to let each first-layer neuron learn which earlier characters matter. Selecting a species leaves the network paused.
2. Expand **Starter chromosomes**. Click a gene to see its protein. Check **Use these exact genes for every neuron I draw** to give all your starting neurons that chromosome set. Leave it off to vary the founders.
3. Choose **Draw neurons**. Drag across three neighboring squares, or click **Draw 3 in a row**. The grid is a slice of the 3D network. Use the layer menu to draw on another plane.
4. Press **Run**. The first step grows and wires neurons before they learn their first batch. Watch the layer counts, dendrites, training updates and validation score. Choose **3D** to orbit the network.
5. Pause, click a neuron and choose **Genome**. In **Gene → Protein**, click **Binding**. Inspect a character site and compare its state at birth with its state now. After growth, **Find inherited memory** locates a child with a donor when available.

Use **Open Transformer network** to start with a populated network. Use **Apply to this network** to change the examples a population sees while keeping its neurons.

## Four neuron species

| Species | Genes and their proteins | Learning proteins | What it learns |
|---|---:|---:|---|
| Image | 17 | 2 | Ten image classes, including MNIST and Fashion MNIST |
| Letter | 18 | 2 | The next character from a fixed window with a heritable preference for recent positions |
| Temporal | 22 | 4 | The next character using sparse time reads, fading with age |
| Transformer | 25 | 6 | The next character using sparse causal attention and a direct path from the newest character |

Each species has its own population. Change **Neuron species** to switch. Returning to a population restores it paused in manual mode. Choose **Image** to return to digits or clothing. Save each network you want to keep before closing the tab. **Guide** contains interactive chromosome charts and protein models for all four species.

## Follow a gene to a molecule

Each gene produces **one simulated protein per neuron**. The allele sets a starting property. Rule proteins control local decisions such as birth, wiring and survival. Learning proteins have sites that change through training. Those changes model **post-translational modification**. A gene mutation changes the instructions for making a protein. Modifying a site changes what the current protein does.

For example, one Binding protein has 65 sites. When the A site goes from 0% to 25% bound, it multiplies A’s learned signal by 1.25. The B site can stay unchanged. Both sites belong to the same protein, and the allele stays the same.

```mermaid
flowchart LR
  G["bindingGene<br/>allele sets response speed"] --> P["One Binding protein"]
  P --> A["A site · 25% bound"]
  P --> B["B site · 0% bound"]
  A --> V["A signal × 1.25"]
  B --> W["B signal × 1.00"]
```

```mermaid
flowchart LR
  A["Parent A genes"] --> G["Child chromosome<br/>one allele per gene"]
  B["Parent B genes"] --> G
  M["Possible mutation"] --> G
  G -->|Synthesis| N["Fresh protein<br/>child allele"]
  P["Donor protein<br/>allele + working state"] -->|Independent copy| C["Inherited protein<br/>donor allele + state"]
  C --> L["Further learning in the child"]
  N --> L
```

**Read the chromosome.** Each color groups related genes. Click a band to see its function, allele and origin. A and B identify the neighbors chosen at birth. A star marks a mutation draw or a change during life. A random draw can return the same value. The X, Y and Z coordinates identify sites at birth. A different cell may occupy a site later.

| Chromosome | Genes and roles |
|---|---|
| Life | Birth, isolation, crowding and mutation probability |
| Wiring | Radius, depth, budget and the Letter species’ recent-input preference |
| Signal | Learning rate, leak and weight decay |
| Survival | Grace period and minimum activity, error, strength and contribution |
| Time | Span, read count and retention for both time species, plus attention temperature for Transformer |
| Proteins | Weight and bias in every species, plus binding and value in the time species |
| Attention | Query and key in Transformer |

| Gene | Protein | What a site remembers |
|---|---|---|
| `weightGene` | Dendrite | One site for each incoming wire stores its weight and learning history in the receiving neuron. |
| `biasGene` | Bias | A single site stores the resting offset and its learning history. |
| `bindingGene` | Binding | Each character site stores a bound fraction. Exposure adjusts it toward that character’s share. |
| `valueGene` | Value | A learned signal for each character. |
| `queryGene` | Query | The newest character’s site supplies the query. |
| `keyGene` | Key | Each remembered character’s site supplies the key that matches the query. |

**Inspect the state.** Each row links a gene and its allele to one learning protein. Bars show relative site magnitudes within that protein. Purple shows binding. Teal and orange show positive and negative values. Click the row to see the numbers. **All genes** shows the chromosomes and a list of rule genes with their protein products. A child can inherit a Fast gene and a protein made with a Slow allele. The protein keeps its original responsiveness.

**Try a change.** In manual mode, **Modify a site** changes one selected state. **Remake whole protein** uses the current allele and resets all sites on that protein, including their optimizer history. **Draw with these genes** starts a new drawing with the selected neuron’s alleles and fresh proteins. Keep Birth at the inherited value to use the exact genes.

**Inheritance.** Under **Pruning & life rules**, enable **Copy proteins and their states at birth**. A child can receive a copied bias, dendrites connected to the very same surviving source objects, and a compatible layer 1 memory bank. The first parent donates unless a layer 1 child needs the second parent’s memory. New connections start with fresh weight sites. Each rule protein takes its setting from the child’s allele. Learning averages on copied proteins transfer. Pending gradients, age, activity, fitness and the displayed example stay separate. Disable copying to compare with genes alone. Copying defaults on for Temporal and Transformer.

**Selection.** Transformer also starts with **Favor helpful parents in local contests**. For each parent, draw two neighboring cells and favor the one with the higher moving estimate of the cost of silencing it, computed from minus its signal times the incoming loss derivative. This local estimate can be wrong. The birth count, inheritance, mutation and survival rules still apply. Comparisons between species do not isolate the benefit of attention unless you match these switches.

## How sparse time reads work

Layer 1 time readers reserve a few slots inside their dendrite budget. Violet lines connect the active character sites to each reader. Click a bar to light up a wire. The most recent letter is one position back. The span gene ranges from 4 to 12 for random founders and the read count from 3 to 6. Older positions are spread across the inherited span. Only sites within the cell’s radius participate. Other planes carry these genes but do not express the time bank.

- **Temporal** gives position `lag` a score of `(lag − 1) × ln(retention)`.
- **Transformer** adds `query × key / temperature`. Each reader is a scalar attention head with its own learned projections shared across positions. This small single-stage model computes only the final position of a causal window. A direct input path adds to the memory signal. The following cells mix the results.
- **Both** apply softmax to the available scores. A position contributes `share × value × (1 + binding)`. The shares sum to one when at least one position is available. The attention lesson shows actual scores and gradients.
- **After each training example**, add the shares of repeated letters. Each encountered letter’s binding moves toward its total share by a fraction `(1 − retention) × protein responsiveness`, limited to 1. Unseen letters keep their state. Validation, tests and writing leave it unchanged. Binding is a local state update. Gradients train the projections with binding held fixed for that example.

The rolling input contains the last 12 characters. The molecular state stores learned responses and exposure statistics across shuffled examples. It does not store an ordered transcript of the book.

## See every cell and connection

1. Choose **3D**, then **All connections** in the menu beside the cell color. The legend counts the actual sites and wires drawn. Drag to orbit, scroll to zoom and use **Fit view** to return. In a crowded network, **2D** separates the layers. Click **Done drawing** to see the entire network.
2. Open **Lessons → Wiring & memory** to pause. Choose a plane and a cell by address, including a cell hidden behind another. You can also click a cell in the network and choose **Memory**. The coordinates are horizontal position x, vertical position y and plane z.
3. **Inputs** lists every incoming dendrite. **Receivers** lists every cell that reads this one. Choose a wire to light up both ends. Compare the signal going forward with the error coming back. **Visit** moves to the other cell. **Explain this weight** follows the math using that specific connection.
4. Compare **At prediction** and **Stored now**. The first is the weight used in the displayed calculation. The second includes any completed batch update. Expand **How it remembers past training** for the moving averages and pending gradient. Each dendrite and bias owns its own learning history. An input has no learned parameters.

```mermaid
flowchart LR
  S["Source cell<br/>sends signal x"] -->|"x"| W
  subgraph R["Receiving cell"]
    W["Dendrite<br/>weight w and Adam memory"] -->|"x × w"| C["Sum inputs and bias<br/>then fire"]
    C -->|"local error × x"| W
  end
  W -.->|"local error × w"| S
```

**What is local?** The hidden cells occupy a 28 × 28 grid on each plane. Growth checks adjacent sites in three dimensions. A cell chooses its own input sites within its inherited limits. Learning changes the receiving cell's dendrites. The simulator coordinates the shared clock, example order, output comparison and batch boundaries. Leave **Also prune by rank** off to use local thresholds without a population ranking. Input and output sites are fixed.

## Grow a character predictor

**Run Transformer demo** uses the same neuron, growth and learning code as a manual experiment. Each first-layer reader has a scalar attention head. The query for the newest character compares with the keys for a few positions in the last 12 characters. The 65 outputs vote on what comes next.

1. The first 32 examples advance by one character at a time. The rest of the 32,768 training examples are shuffled and shown one batch at a time.
2. Validation compares the same 512 held-out examples from the initial network through training. Lower loss means the model assigns more probability to the actual answers.
3. A new generation grows before each group of 256 batches. The guide shows what a newborn inherited unless you already chose your own neuron to watch.
4. The last 2,048 reserved examples are scored with learning off. The simulator compares neuron state before and after this test, and reports the accuracy of always guessing the most common training character on those same examples.

**Read the input plane.** The oldest character is at the top, the newest at the bottom. Each active site is one character in a row of 65 possibilities. Switch to **28 × 28 sites** to see the physical positions used by wiring. The row above the network shows the same characters from left to right. **␣** is a space and **↵** a line break. Violet highlights time reads, with fill proportional to the share. Teal marks direct inputs. The guess and actual answer appear separately.

**Read in order** advances one real training example at a time. If you switch midway through a shuffled pass, only the remaining examples are sorted. The next pass is continuous. The model still applies accumulated gradients at batch boundaries. Use **Speed** to slow down or **Step** to move one character at a time.

```text
12 previous characters      3D growing tissue       next character
12 × 65 input sites    →    Layer 1 → Layer 2   →   65 votes
      12 active             with layer skips         one answer
```

- **Context.** The most recent character occupies the first 65 sites. Each earlier position gets another 65. Four input sites stay quiet. The answer is withheld until scoring. The rolling text window supplies short-term context. The cells retain weights, biases and training statistics across examples. The Letter species uses a feedforward predictor. Temporal and Transformer add the memory mechanisms above.
- **Wiring.** In the Letter species, the first hidden layer initially tries to spend half of each cell's free slots on the two most recent characters, within that cell's radius. The default maximum is 48 dendrites per receiving cell, with reach up to 27 sites and two earlier planes. **Pruning & life rules** shows the settings. **Memory** shows the individual genes.
- **Run.** One default pass teaches 32,768 examples in batches of 32. The populated text demo’s life interval is 256 batches, giving four growth steps per pass. Switch **Grow**, **Train** and **Prune** independently. Slide **Speed** left for layer-by-layer playback. **Draw neurons** keeps the task and lets you draw the first neurons yourself.
- **Check learning.** The curve samples the first 512 training examples and the chosen validation range at regular updates. The default validation set has 512 examples. The demo scores 2,048 separate test examples. In manual mode choose **Test without learning** to score and pause. Use the arrows to inspect test predictions. Backprop in a test lesson is hypothetical. **Run** resumes according to the selected stopping rule. **Data** changes the ranges on the current network. Leave at least 12 unused examples between ranges so their contexts stay separate.
- **Write 100 characters.** Enter a prompt below the network. The simulator samples a character from the learned probabilities, appends it and repeats using the latest 12 characters. Short prompts use leading spaces. The sample uses its own repeatable random sequence and leaves training unchanged. Expect fragments and spelling patterns.

The single HTML file includes excerpts from [Andrej Karpathy’s Tiny Shakespeare corpus](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt). The first 100,012 characters provide up to 100,000 training examples. The final 2,584 characters supply the default validation and test passages with their contexts.

## Change data on the network you have

1. Open **Data** and keep the same neuron species. Pick **MNIST**, **Fashion MNIST** or **Tiny Shakespeare**, then expand **Edit sets**. For images, **Load JSON** imports a single row and **Split one JSON 80 / 20** fills training and validation. For text, choose separate character ranges with at least 12 unused examples between them.
2. Set **Start** and **Count**. Image numbers begin at 1. Example training range 1–350 uses Start 1 and Count 350. Validation 351–500 uses Start 351 and Count 150. Check the thumbnails.
3. Choose **Apply to this network**. The simulator pauses and keeps your living cells, wiring, genes, biases, learned weights and Adam memory. **Single actions → Train one batch** teaches those same neurons. **Run** repeats the checked actions. Applying from the guided MNIST demo opens manual mode with only Train checked. Existing manual switches stay as you set them.
4. To test without learning, check **Include test set**, choose a separate source or range and press **Apply & test**. Look under **Learning** for the score. Keep test data out of training. The panel checks overlapping rows in the same source. Different files can contain duplicates, and the simulator cannot tell which images a network saw in earlier experiments.

Changing validation alone keeps your current training order, epoch and unfinished batch. Changing training restarts the image order and epoch count. If a batch is unfinished, the panel shows how many images have pending gradients that will be cleared. Completed updates stay. Changing either set starts a fresh score chart so measurements from different sets stay separate. The total images trained and update counts follow the network.

**New network**, **Draw neurons** and both guided demos start fresh populations. Use **Data** to keep the current one.

## Grow and train at the same time

1. Click **Draw neurons**. Drag across three adjacent sites in a straight line, or press **Draw 3 in a row**. Start a drag on a neuron to erase it. The row goes on the enlarged hidden layer. Try birth gene 3 first.
2. Press **Run**. Grow and Train start checked, with Prune off. A drawing starts with one growth step per batch for images and one every 20 batches for text. The first growth step precedes the first batch in either case. Watch **Gen**, **images trained** or **characters trained**, and **updates**.
3. Change the **Grow**, **Train** and **Prune** checkboxes as it runs. Turn off Train for growth alone. Turn off Grow and leave Train on to keep teaching the same population. Prune is independent. Each round reads the switches again.
4. **Pause** stops the run. **Step** does one round. **Single actions** lets you grow, train or prune once. **Run** repeats the checked actions. **Life every** sets the spacing between life steps. At five batches the first life step is before batch 1, the next before batch 6.

**Draw neurons** starts empty hidden layers, a fresh training record and new output cells. It uses the chosen data and architecture. **Edit neurons** draws on your existing network. **Return to my network** restores the previous experiment in manual mode. Save a JSON copy before leaving the tab.

```mermaid
flowchart LR
  A["Run or step"] --> B{"Life step due?"}
  B -->|Yes| P["Prune if checked"]
  P --> G["Grow if checked"]
  G --> T["Train one batch if checked"]
  B -->|No| T
  T --> V["Display prediction and counters"]
  V -->|Running| A
```

With training off, each round runs the selected life actions. With training on, newborns can learn in the very same round. Surviving cells keep their dendrites to surviving sources. **Follow training** shows the final example in the last batch with the weights that produced the prediction. **Hold validation image** keeps an independent digit visible so you can compare it across updates. The strip under the network shows the real training images and guesses. Growth alone can change predictions by changing the wiring.

In 2D, **Fit neurons** zooms the hidden planes together. **New wiring** shows the strongest new dendrite per receiving cell, up to 350. Lime rings show births and pink crosses show deaths. For every incoming weight on a selected cell, open **Genes & proteins → All values & weights**.

### Choose how to prune

Open **Pruning & life rules**. Choose a rule and click **Preview pruning**. Purple squares mark the candidates. Click a cell to inspect its measurements. Press **Prune marked cells** or **Cancel**. Purple crosses show removals. To prune immediately use **Prune now** inside the rules window or **Prune once** in the toolbar. For recurring pruning, check **Prune** and press **Run**.

| Rule | What keeps a cell alive during pruning |
|---|---|
| Learned thresholds | The cell is still in its learning grace period, or passes the enabled tests. Optional rank pruning can remove eligible cells. |
| Forward OR reverse | The charge range exceeds the minimum in at least one direction. |
| Forward AND reverse | Both ranges exceed the minimum. |

The signal rules work even before training. The forward range is the maximum minus minimum charge across training examples. The reverse range uses all class signals sent separately through the actual dendrites in reverse. These scans never apply gradients. Higher minimum changes generally remove more cells. Preview first, especially with a small population.

**Protect contributing cells** applies to crowding and isolation during growth. Optional somatic mutation lets living cells change their birth, isolation and crowding genes at their own mutation rate.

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
4. **Click a neuron** during training to watch it live. For the math, pause and click a neuron or choose **Lessons → Cell lesson**. Close the lesson and resume the run.

### Follow the math inside a cell

Press **Lessons → Follow the error**. The network pauses and highlights the output it guessed. The lesson sits beside the network on a computer and below it on a phone.

1. **Vote.** The correct output should get 1 and the others 0. Subtract the target from the actual vote. If the answer is 8 and output 4 gets 0.27, its error is `0.27 − 0 = +0.27`. Lowering that score helps. If output 8 gets 0.12, its error is `0.12 − 1 = −0.88`. Raising that score helps. **Compare output** switches between them after a mistake.
2. **Slope.** Multiply the error by the input on one dendrite. This tells you how sensitive the loss is to the weight. Try lowering or raising that weight by 0.01. The program recomputes the loss for the same image without changing the network.
3. **Update.** One image suggests a direction. The receiving cell averages the gradients in the batch and uses its own Adam memory. A batch can move a weight the other way. During manual training the lesson shows the weight before and after the actual update.
4. **Follow this wire back one cell.** Multiply the error by the weight to see what returns to the source. The source adds all the other returning signals, then multiplies by its activation slope to get its own error. Repeat for the next dendrite.

```mermaid
flowchart TD
  P["Vote minus target"] --> E["Output error"]
  E -->|"× input"| W["Gradient for this weight"]
  E -->|"× weight"| X["One part sent to the source"]
  X --> S["Add all returning parts"]
  S -->|"× activation slope"| H["Source cell error"]
  H -->|"× its input"| G["Gradient for its own weight"]
```

Click a hidden cell to start at an output and follow the orange arrows into that cell. The highlighted path follows a strong returning signal. The math includes every connected path. A disconnected cell receives no error. The **Life**, **Forward** and **Weight** tabs let you change a trial neighborhood, check an input sum and explore the loss curve.

Open **See the chain rule with apples**. One box holds three bags and each bag holds four apples. An extra box changes the number of apples by 3 × 4 = 12. Choose **Use this neuron** to follow the same idea with the actual input and local error. Compare the estimated change in loss with the measured change.

Test scoring stays forward only. During testing, the lesson calculates hypothetical gradients in temporary memory.

### Explore the run

- **Genes & proteins → All values & weights** opens every incoming weight. **All rules & settings** shows the population’s gene ranges and learning settings. **Weight change** shows the most recent training update.
- **New seed** changes the starting cells, wiring, weights and shuffle. **Replay demo** reruns the same seed. **Explore network** keeps the cells and opens manual controls. **Return to my network** restores an experiment you interrupted in the same tab. Save a JSON copy before closing the tab.

### What counts as a test?

The guided run uses records 1–400 of the MNIST training file for learning. Only after all updates does it classify records 1–100 of the separate MNIST test file. The test images and labels are embedded from the [MNIST test image archive](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz) and [label archive](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz). The test label is used to score the prediction after calculating the ten votes.

The simulator compares the serialized cells immediately before and after the test, including source addresses, genes, weights, biases, optimizer state and learning statistics. Temporary activations can change while the network is frozen. A mismatch invalidates the displayed result. The demo uses 100 of the 10,000 test images. Repeated experiments reuse the same subset.

By default, manual mode uses records 401–500 of the training file for **validation**. Those are the examples used in the configuration studies below. Their scores are separate from the guided test.

## Run your own experiment

Choose **Manual controls** on the opening screen. **Data** selects the dataset, neuron species and example ranges. **New network** creates a new population and lets you choose its starting density and how far dendrites can reach. The demo starts at 8% density to make growth visible. The standard configuration uses 22% density. **The receiving cell owns every incoming weight.** Its genes govern which cells it can reach, how it learns, when it reproduces and how it responds to pruning.

For offline use, download [the HTML file](https://raw.githubusercontent.com/jmrothberg/3D-neuron-game-of-life-simulator/main/neurosim_web.html) and open it in a current browser. It contains the JavaScript, the 2D and 3D renderer, the guide, both 500-image collections and the 100-image test subset. No installation, server or build step is needed.

### Follow one prediction by hand

1. **Select the correct digit** under Prediction. The white ring marks its output cell. Teal lines are positive weights, orange lines negative. Close the cell lesson to see the inspector. Select an input there to go one cell farther back.
2. **Click Trace signal** to replay the forward signals and returning errors for that image. The animation shows one strongest contribution per receiving cell in each direction. It leaves the weights untouched.
3. **Choose Single actions → Train one batch**, then check **Train** and press **Run**. Choose **Hold validation image**. Watch the same validation image as learning proceeds. Choose **Weight change** to see where the last update was largest. Select **Genes & proteins → All values & weights** for individual weights, weighted inputs and changes.
4. **Switch to 3D** and drag to orbit. Choose **Layer skips** to highlight longer dendrites. Use **Single actions → Grow once** for one generation or **Run** with only Grow checked to watch the genetic rules alone. Lime rings mark births and pink crosses mark deaths.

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

**Learning.** A hidden cell sums its weighted inputs and bias, then applies its own leaky ReLU. The output cells (10 for images or 65 for characters) supply scores to a shared softmax. Cross-entropy measures the loss. Each output starts with probability minus the one-hot target. Each cell sends its error times its own weight back to that exact source. Contributions from all paths add before the source responds. Only after the batch does each cell update its own bias and dendrites using Adam moments and its own learning rate multiplied by the protein’s response allele. Weight decay applies to dendrites. Learning is supervised. The simulator coordinates pass order, class comparison and batch timing.

**Growth.** Each hidden site sees up to 26 hidden neighbors. Everyone reads the same generation. A potential parent must match the local birth count. A child inherits traits separately from two randomly chosen neighbors, with possible mutation, and must match the birth count too. A cell dies at or below its isolation threshold or at or above its crowding threshold unless contribution protection applies. A surviving connection keeps both its weight and optimizer memory. Vacant slots can accept new inputs. A full cell keeps its connections even when new neighbors appear.

**Pruning.** Open **Pruning & life rules** to combine low activity, weak error, small weights or low contribution. Activity and error magnitude use exponential moving averages with 2.5% weight on the latest training sample. Contribution is their product. Each cell judges these quantities against its own thresholds after its grace period. Rank pruning optionally compares eligible cells across the population. Optional epoch-end pruning and growth are off by default. Enabling one schedules it at epoch boundaries when the corresponding run switch is off.

## Reading the display

| Control | What it shows or changes |
|---|---|
| Run / Pause · Space | Repeat the checked actions. T toggles training. Speed controls the delay between steps. |
| Train one batch · N | One update. The default batch contains 20 training images. |
| Accuracy / Loss | Toggle the training and validation curves for up to 100 epochs. Lower cross-entropy is better. Metrics refresh after each epoch and population edit. |
| ‹ / › · arrow keys | Browse validation images independently of the shuffled training sequence. The inspected output stays selected even if the winning class changes. |
| 2D / 3D · 2 or 3 | Flat planes or an orbiting stack. Scroll in 3D to zoom and use Fit view to reset. |
| Color selector · G | Charge and error show signs. Weight strength and change use mean absolute values. Brightness is scaled separately within each plane. |
| Reverse signal | Start with one vote at the selected output and sum weighted paths backward. This shows connectivity. Backprop error includes the target and activation derivatives. |
| All connections / Selected cell | Draw every connection or focus on the selected cell's incoming wires. Selecting an input shows its receivers. |
| Strongest paths / Layer skips | Highlight one strongest eligible path per receiver, up to 350 lines. The display limit never changes the math. |
| Edit neurons | In 2D, click a hidden site to draw or erase a neuron. A starting density of zero gives a blank canvas. |
| Grow once · A / Prune once · P | Pause learning and apply one population change. Run with only Grow checked repeats without training. |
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
  Demo --> Batch["trainOnScreen → learnNextExample"]
  Frame --> Selection["stepSelection"]
  Selection -->|Train| Manual
  Selection -->|Life step| Life
  Manual["Manual · advanceBatch → learnNextExample"]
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

In the browser console, `checkMemoryLearning()` checks sparse reads, projection gradients, frozen evaluation and independent inheritance. `await checkLearning()` checks wiring limits, numerical gradients across a skip, pruning immunity, surviving synapses, growth from three drawn neurons and signal checks. `await studyMNIST()` runs the 55 trials behind the table in separate networks. Timing varies with hardware and browser load.

### Images and saved states

- **Open** accepts compact JSON with a `samples` array. Each sample has `c` with 784 row-major intensities in [0, 1] and `l` with a class from 0 through 9. Opening an image file brings up Data with an editable 80/20 split, or a validation preview for a single image. Load training, validation and optional test JSON separately using the buttons in Data.
- For a larger slice, the optional data helper supports `python3 mnist_to_neurosim_web_json.py --count 1500 -o mnist_training_web.json`. Opening the file proposes the standard 80/20 split. To reproduce the extra check, open that file and run `studyReach()` in the console. It trains separate networks on samples 0–399, evaluates samples 500–1499, and can occupy the tab for several seconds.
- **Save** stores cell genes, exact source addresses, weights, biases, optimizer moments, pruning statistics, selection rules, batch order, random streams and learning curves. The selected sources and ranges are saved. Built-in data is referenced by name. Imported files include all their images so you can adjust the ranges later. Large datasets produce larger saves.
- Browser version 1 JSON imports live square-mask connections up to 11 × 11 and the ten class sites. Missing class cells are seeded. Inactive mask slots and extra final-plane cells are omitted. Output scoring uses softmax and learning statistics restart. Keep the original save for exact comparisons.
- The [Python desktop simulator](neurosim_python/README.md) uses a separate pickle format. The browser opens JSON only.

Jonathan Marc Rothberg · [MIT license](LICENSE)
