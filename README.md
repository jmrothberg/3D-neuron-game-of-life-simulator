# Jonathan Rothberg’s NeuroSim

[![Watch the one-minute film — I taught cells to play chess](film/watch.jpg)](https://jmrothberg.github.io/3D-neuron-game-of-life-simulator/film/?play)

**[▶ Watch the film · 60 seconds](https://jmrothberg.github.io/3D-neuron-game-of-life-simulator/film/?play)** &nbsp; · &nbsp; **[Run the chess demo →](https://jmrothberg.github.io/3D-neuron-game-of-life-simulator/)** &nbsp; · &nbsp; [Choose digits, Shakespeare or chess](https://jmrothberg.github.io/3D-neuron-game-of-life-simulator/neurosim_web.html)

The chess link starts a fresh network in your browser. Watch the first 15 neurons grow. Press **Pause** to inspect one, **Run** to continue or **Save** to keep your network.

*JMR’s Neural Game of Life · A growing, learning extension of John Conway’s Game of Life*

**Can we grow intelligence the way biology does?**

In NeuroSim, you can start with a few simulated neurons and watch a network grow in three dimensions. Each neuron counts its neighbors, grows its own dendrites and learns from the signals that reach it. Together, these cells can learn to recognize a handwritten digit, predict the next letter in Shakespeare or play chess.

[Read the browser source](neurosim_web.html) · [Python desktop edition and earlier experiments](old_code/README.md)

## I taught cells to play chess

I started with **15 neurons in four hidden layers**. As they grew and learned, they studied 100,000 recorded Stockfish games in order. Then they revisited 1,024 games with extra feedback about how much each move helped or hurt. By test time, the network had **126 hidden neurons and 1,811 dendrites**.

**The neurons found checkmate on their first choice.** On test board 4,472, with learning off, the neurons scored all 4,096 pairs of starting and ending squares. Their top pick sent White’s rook from **e1 to e8**, taking Black’s rook. The black king was trapped behind its own pawns. The simulator checked the rules only after the neurons chose the move. Stockfish gave no advice during play.

Across 8,192 test positions held out of training, **7,751 first choices were legal (94.6%)**. On 2,044 boards (25.0%), the first choice also matched Stockfish’s move. A legal move can still lose a piece.

After training, choose **Play against model** to face your neurons. To play with a network you saved, choose **Open** first.

### What does one neuron remember?

- **Genes** carry instructions. A newborn receives a mix from two parents. A mutation can change one of those instructions.
- **Proteins** put those instructions to work. Each gene makes one simulated protein. Its state can change with experience, and a child can inherit a copy of that state.
- **Dendrites** carry incoming signals. The receiving neuron stores a weight on each dendrite. When an error travels back, the neuron learns how to adjust its own weights.
- **Neighbors** shape the network. Local rules decide where neurons are born and when they die. Optional pruning can remove weak connections and cells.

In the third round of growth, one newborn copied five dendrite weights from one parent. Learning had already changed three of them. Both parents could reach back one layer. A mutation let their child reach back two.

Select a neuron and open **Genes** to see what it inherited. Choose **Live protein** to watch a site change during training. Open **Births** to compare a child with its parents.

## Try it in one click

Choose **Run MNIST demo**. The bright squares on the left are pixels from a handwritten digit. Follow the wires to the ten votes on the right. Can you guess which digit will win?

```mermaid
flowchart LR
  A["1 · Grow<br/>Neurons count neighbors"] --> B["2 · Train<br/>Guess, check, adjust"]
  B --> C["3 · Test<br/>New examples, learning off"]
  C --> D["Keep training<br/>Same neurons and weights"]
```

| Choose | What to watch | How to keep learning |
|---|---|---|
| **Run MNIST demo** | Three hidden layers grow. Neurons practice on 400 digits for six passes, then try 100 separate MNIST test digits. | **Continue training** |
| **Run Transformer demo** | Two hidden layers read 12 characters from Tiny Shakespeare and guess the next one. Follow the purple lines into a neuron. | **Run** after the test |
| **Run chess demo** | Four hidden layers study every recorded turn in 100,000 Stockfish games, in order. Compare each first choice with the rules and Stockfish. | **Play against model** or **Run** |
| **Edit neurons** | Pause and draw or erase neurons in your current network. | Choose **Done editing**, then **Run** |

The demos start with random weights. Each test runs with learning off. **Replay** starts a new run. **Save** downloads your experiment before you replace it or close the tab.

## Pick the layers and starting neurons

Use **Hidden layers** at the top to choose 1–12 layers between the input and output. The network on the left keeps running while you review your choices in **Network settings**. Choose **Prediction** to go back without changing it.

| I want to… | What to do |
|---|---|
| Add or erase neurons in my current network | Choose **Edit neurons**. Drag from an empty spot to draw or from a neuron to erase. Choose **Done editing**. |
| Start with a few neurons I draw myself | Choose **Network settings → Start empty → Create network**. Draw on the grid or choose **Draw 3 in a row**. |
| Grow a new network with my own settings | Choose **Hidden layers**, adjust **Starting fill (%)**, **Wiring** and **Learning**, then choose **Create network → Run**. |
| See the starter settings for a dataset | Choose **Network settings**, pick the dataset and choose **Reset defaults**. The preview shows how many neurons will appear. |
| Bring back the network I just replaced | Choose **Return to my network**. This restores the previous population and its training progress in this tab. Use **Save** for a copy you can reopen later. |

**Run** uses your current network. The demo buttons start fresh with preset settings.

## What does Batch size do?

A **batch** is a set of examples a neuron learns from together. In **Network settings**, **Batch size** sets the starting **Batch gene**. Each neuron makes one **Batch counter protein**. It counts examples while each incoming wire saves its own share of the error.

```mermaid
flowchart LR
  G["Batch gene<br/>3 examples"] --> P["Batch counter protein"]
  P --> A["1 of 3<br/>Wire saves +4"]
  A --> B["2 of 3<br/>Wire adds −1"]
  B --> C["3 of 3<br/>Wire adds +3"]
  C --> D["Average<br/>(4 − 1 + 3) ÷ 3 = 2"]
  D --> E["Neuron adjusts this wire<br/>Counter goes back to 0"]
```

The numbers above are example slopes. A positive average tells the neuron that lowering the weight a little should help. Each wire has its own average. A neuron can learn while its neighbors are still counting.

**Try it with 12 boards.** Choose **Network settings → Data → Chess · Stockfish**, set **Batch size** to **12** and choose **Create network**. Leave only **Train** checked to keep the same neurons for this experiment.

1. Choose **Neuron → Live protein** and open the Batch counter. Change **Batch gene** to **5** and choose **Set for this neuron**.
2. Press **Step** once. This neuron updates twice, after boards 5 and 10. It has **2 of 5** toward its next update. A neighbor with a gene of 12 updates once.
3. Move **Speed** to **0.5 s / board** and press **Run**. Watch the counter fill. A gene change made partway through a batch takes effect when the counter next empties.

| Control | What it changes |
|---|---|
| **Batch size** beside Speed | Opens the starting gene for a new network. Defaults are 20 images, 32 next-character examples or 32 chess boards. |
| **Neuron → Live protein → Batch gene** | Changes just the selected neuron in your paused network. Its children can inherit the change. |
| **Speed** | Slow playback draws each example. Fast playback draws every 8 or 32 training steps after the opening steps. Every example is still used. |

A normal training step presents as many examples as the starting batch size, or the rest of the pass if fewer remain. **Grow** and **Prune** each run once per step when checked. **Follow book order** takes one step per character. A neuron with a partly filled counter keeps it through a pause, validation, testing, saving and the next pass. Changing the training set clears unfinished batches.

## Teach the neurons chess

Choose **Run chess demo** for a fresh four-layer network. One pass includes **100,000 games and 13,947,276 moves**. Each move is one turn by White or Black. The game counter shows completed games. **Prediction** shows which turn the network is studying.

**To continue a trained network**, choose **Open**, select your NeuroSim JSON and press **Run**. Choose **Play against model** to play the saved neurons. **Run chess demo** starts again from the first game with fresh neurons.

Watch the board on the left and the growing layers beside it. Orange squares in **Prediction** mark the neurons’ first choice. A move like **e2e4** goes from e2 to e4. **Legal** means the rules allow that move. **Stockfish match** means the neurons chose the same move as the teacher.

1. **Start from scratch** with **Network settings → Data → Chess · Stockfish**. Pick 1–12 hidden layers. **Reset defaults** sets four 8 × 8 hidden layers, 8% starting fill, seed 7 and a starting batch size of 32 boards. **Start empty → Create network → Draw 3 in a row** starts with just your three neurons.
2. **Watch one step** with **Step**. With all three switches on, the network prunes, grows one generation and studies the next 32 boards. Turn off any switch to leave that action out. **Run** repeats. At the default batch size, the two fastest speeds show every 256 or 1,024 boards. With 12 boards per step, they show every 96 or 384.
3. **Inspect a neuron** with **Neuron → Genes**. Tap a protein and choose a site. **Births** shows the copy received at birth. **Attention** draws purple paths from the proposed start and destination squares. **Wires** lists the regular dendrites that carry signals between layers.
4. **Check progress** on the first 96 training and validation boards or the entire range when smaller. The demo finishes one pass, checks all 4,096 validation boards and then scores 8,192 different test boards. Choose **Run until I pause** for more passes. The target score uses validation legality.
5. **Play against model** below the network pauses learning. Pick your color before starting. Click your piece and its destination. Games and tests try #1, #2, #3 and so on until they reach a legal move. You see the rank it used. Ties go to the lower pair number. The model promotes to a queen. You can choose your promotion. **End game** returns to the same neurons.

```mermaid
flowchart LR
  Board["8 × 8 real position"] --> Cells["Growing 3D neurons<br/>wired signal + square comparisons"]
  Cells --> Choices["Rank 4,096 square pairs"]
  Choices --> First["First choice"]
  First --> Test["Check legality and<br/>agreement with Stockfish"]
  Choices --> Play["Game and test<br/>Take the first legal choice"]
  Play --> Match["Does the played move<br/>match Stockfish?"]
  Teacher["Stockfish move"] --> Loss["Training errors"]
  Ratings["Optional cost of each choice"] --> Loss
  Rules["Allowed and illegal pairs"] --> Loss
  Loss -->|Backpropagation| Cells
```

### Games and separate checks

**Stockfish · games** contains 100,000 distinct games from the [official Stockfish Fishtest archive](https://huggingface.co/datasets/official-stockfish/fishtest_pgns/tree/main/23-10-26/653a3f3acc309ae83955f225). The engines play both sides from 51,469 prepared opening positions. A pair of games can share an opening. The simulator replays every recorded move through the recorded result. Many games end when the tournament awards a result before checkmate. The model learns both sides’ moves. Its own predictions never replace a recorded move.

**Data → Edit sets** lets you choose a starting game and a game count. Try 10 games for a short pass. Training follows the archive from beginning to end. The last batch can cross into the next game. A save keeps the exact place and every neuron’s unfinished work.

**Lichess · boards** contains 112,245 individual positions with recorded Stockfish analysis from the [Lichess evaluation database](https://database.lichess.org/#evals) under CC0. Each has at least eight pieces and a verified legal teacher move from an analysis at depth 14 or more. The default checks use 4,096 validation boards and 8,192 test boards. Comparing piece placement, turn, castling rights and en passant across all 13,947,276 moves excludes 43 shared positions. The last 12,288 remaining boards supply those checks in archive order.

#### How 100,000 games fit in one file

The embedded game data comes from [Fishtest run 653a3f3acc309ae83955f225](https://tests.stockfishchess.org/tests/view/653a3f3acc309ae83955f225), in the [original PGN](https://huggingface.co/datasets/official-stockfish/fishtest_pgns/resolve/main/23-10-26/653a3f3acc309ae83955f225/653a3f3acc309ae83955f225.pgn.gz). The selection keeps the first 100,000 distinct eligible games in file order. Each has a recorded opening, result and matching move count. Incomplete records, time forfeits and games requiring a pawn to promote to a piece other than a queen are omitted. The game data retains its [LGPL v3 license](https://www.gnu.org/licenses/lgpl-3.0.html). The notice and license are in the HTML.

Each record stores an opening position, result and one byte per move. The byte identifies the played move in the legal list produced by [chess.js 1.4.0](https://github.com/jhlywa/chess.js). Its BSD license is in the HTML. `GameBoards` reconstructs one game at a time and caches a small sample for progress checks. The network only receives the current board. The move list is used to replay games and compute training errors.

### How a neuron learns from mistakes

A move starts with the same chances as every other pair of squares before the neurons add their scores. The network considers empty starts, friendly destinations and even moves that go nowhere. The legality score counts the first choice **before** a rules check.

- **Teacher error** raises the score of the Stockfish move. Its slope is the move’s probability minus 1 for the teacher’s pair, or minus 0 for another pair.
- **Rules error** raises legal moves and lowers illegal moves. The neuron compares a separate estimate of legality with 1 for allowed and 0 for forbidden. Each group gets a total weight of 8, divided among its members.
- **Cost error** asks how expensive each legal choice is. Suppose the model splits its votes evenly between a move that costs 0 points and one that costs 6. Its average cost is 3. The costly move gets a push down and the cheaper one gets a push up. The Cost sensor multiplies each choice’s share of legal votes by its cost minus the average, then by its sensitivity.
- **Practice** uses all legal square pairs and a sample of wrong pairs on that same board. Training always uses the next real board. Only proposed moves within the current board are sampled. The screen recomputes a full ranking after an update. **How does the error travel back?** works through that full ranking with the current weights.

**Where the costs come from.** The first 1,024 recorded games have an extra score for each of 3,781,368 legal alternatives on 140,827 boards. Stockfish 19 analyzed all choices at depth 5. A cost point is a drop of about half a pawn compared with the recorded move, rounded and limited to 0–15. A better or equally good move gets zero. A forced mate counts as the extreme end of the scale. These short searches can make mistakes. Later games teach the recorded move and legality. To repeat just the rated examples, choose **Data → Edit sets**, set training to game 1, count 1,024, then **Apply to this network**. This restarts the training range and clears unfinished batches.

### How a neuron can recognize a pattern

Choose **Neuron → Genes → Association gene → Link memory**. Each shape shows a starting symbol in teal and an endpoint in orange. Only training can add marks. The protein remembers relative spacing, which symbol started the link and whether something was in the way. For example, it can learn that a particular symbol often links two squares across and one up.

```mermaid
flowchart LR
  A["Association gene<br/>e.g. 2 marks"] --> M["Link memory<br/>starts empty"]
  B["Allowed pairs between<br/>occupied spaces"] -->|Training only| M
  M --> C["Count familiar links near<br/>the two chosen spaces"]
  G["Context gene"] --> P["Context protein<br/>245 adjustable sites"]
  C --> P
  P --> Vote["This neuron's vote"]
  S["Symbol × offset × path and target"] --> Vote
  W["Signal from its own dendrites"] --> Vote
```

The Grid neuron treats the input as two groups of symbols. Its Link memory stores the patterns that have reached its threshold. The Context protein learns which patterns help. It compares links near the start with links at the end after lifting the starting symbol. It sees whether each group has zero, one or several links and where a single link came from. No protein is told what a knight does or how much a queen is worth.

The board reader encodes special rights and square contents. Each hidden neuron adds its learned context to its symbol, offset, path and target vote. Its wired signal changes the strength of its vote. A softmax converts all the votes into probabilities. A separate output neuron owns the bias, Validity sensor and Cost sensor. During a game the neurons rank all 4,096 pairs before the rules check. The game never calls Stockfish.

### How a neuron learns more cautiously

The **Maturity gene** sets how quickly a neuron slows down. Its **Update counter** counts the batches that this neuron has finished. Its **Learning rate protein** starts at its own Rate allele. Open **Neuron → Genes** to compare the starting and current rates. The same rule applies to images, text and grids.

`current rate = starting rate × (0.12 + 0.88 / √(1 + updates / maturity allele))`

A newborn that copies working proteins receives the donor’s count and its own copy of the Link memory, including marks waiting for the next update. A genes-only newborn starts with zero updates and empty memory. A mutation can change the child’s allele. An inherited Link memory retains the threshold of the copied molecule.

### How to tell whether it plays well

Four layers let neurons combine more signals from the current board. They do not search four moves ahead. The network has to learn which moves tend to work from the examples. Stockfish supplies the training moves. During a game only the neurons score moves.

A legal move can still leave a queen undefended. Check the moves played in real games as well as the first-choice legality and Stockfish match scores. To check for large mistakes independently, compare the move played with Stockfish’s top move from the same board. A drop worth two pawns or allowing a forced mate is a useful warning. These checks alone cannot establish a chess rating.

## Explore while the network runs

The controls above the network set **Speed** or **Trace signal**. The three slowest speeds show one layer at a time. **Trace signal** pauses for one replay.

The side panel stays beside the network, or below it on a phone. Pick a view at the top whenever you want to switch.

| View | What you can do |
|---|---|
| **Prediction** | Compare the answer with the network’s prediction. Choose **How does the error travel back?** to follow one mistake. |
| **Neuron** | Tap a hidden neuron. A gold ring follows it. Choose **Live protein** to watch a site change, **Genes** to see which gene makes each protein, or **Wires** to trace its connections. |
| **Births** | Pick a child and see which parent gave it each gene and which protein states it copied. A star marks a mutation or an edit. |

**2D** separates the layers. **3D** lets you drag to rotate them. Choose **All connections** to draw every wire. To find a neuron behind another one, use **Neuron → Wires** and select its layer and address.

**Guide**, **Data**, **Network settings** and the rules use the same space. Choose **Prediction**, **Neuron** or **Births** to switch back. Looking around keeps training running. Applying a new dataset, starting a network and previewing a prune are separate actions.

To try the growth rules, choose **Growth & pruning → Try changing the neighbors**. In the MNIST demo, open **Demo rules** instead. Change the neighbors in the picture and see whether the neuron would survive. The experiment leaves the real network alone.

## Follow one mistake

Choose **Prediction → How does the error travel back?** or tap a hidden neuron and choose **How it learns**. The panel holds one real example still while the network continues. Choose **Prediction** to see the live result again.

1. **Signal** shows one incoming signal multiplied by the weight on the receiving neuron’s dendrite. The neuron adds the other signals and its bias.
2. **Error** starts at a vote. If the right answer gets 60%, the error for that output is `0.60 − 1 = −0.40`. The negative sign says raising this score a little will help. Follow the orange wire back. **Slope** shows how much a small weight change could affect the loss, the cost of a mistake. Try the chain rule picture with apples.
3. **Weight** lets you move one weight and measure the loss again without editing the network.

```mermaid
flowchart LR
  W["Weight changes<br/>+0.01"] -->|"× input 2"| S["Neuron sum changes<br/>+0.02"]
  S -->|"× local error −0.4"| L["Estimated loss change<br/>−0.008"]
```

This example illustrates the chain rule. Multiply the rates along the path. The weight’s slope is `input × local error`. The message sent back to the previous neuron is `weight × local error`. Each neuron adds messages from all its receivers and accounts for its own activation. For an update it averages the slopes from a group of examples called a batch and uses Adam, so a single example may point a different way from the final adjustment.

## Pick data and keep the network

Open **Data**. The examples determine which neurons you get.

| Dataset | Neuron | Genes and corresponding proteins per neuron | Outputs |
|---|---|---:|---|
| MNIST or Fashion MNIST | Image | 19 | 10 digits or clothing classes |
| Tiny Shakespeare | Transformer | 27 | 65 possible next characters |
| Chess · Stockfish | Grid | 25 per hidden neuron | 4,096 square pairs and one rule bias |

1. Expand **Edit sets**. **Training** teaches, **validation** checks progress, and **test** measures the finished network. Set the first example and count for each. Examples start at 1. Keep the ranges separate. Leave 12 unused examples between text ranges so they share no context.
2. Choose **Apply to this network** to keep its neurons, genes, proteins, weights and learning history. A new validation range keeps the training order. A new training range restarts the order and pass count and clears any unfinished batch. Changes to either range restart the score graph.
3. Choose **Apply & test** for a read-only score. The test set is optional. A new set can contain examples seen earlier in your experiment, so keep test data out of training.

Image, text and chess networks are separate. Use **Data** to switch between them in the same tab. Digits and clothing have different label meanings even though they share the Image neuron type. **Start empty** opens blank layers for the chosen data. For your own images, open **Edit sets** and choose a JSON source in each row.

## Grow and prune

Choose **Manual controls** to work with your current network. **Step** does each checked action once. **Run** repeats those same steps. You can change the switches while it runs.

| Switch | What happens on each step |
|---|---|
| **Grow** | Neurons count their neighbors. New neurons can appear. Crowded or isolated neurons can die. |
| **Train** | Neurons learn from the next examples. They adjust the weights in their own dendrites. |
| **Prune** | Remove neurons that meet the rules you chose under **Growth & pruning**. |

Try **Network settings → Start empty → Create network → Draw 3 in a row**. Leave only **Grow** checked and press **Step**. Turn on **Train** too and press **Run**. Turn off **Grow** to keep learning with the same neurons. With all three on, each step prunes first, then grows, then trains. Some steps leave the same number of neurons because no site meets a birth or death rule.

**Run until I pause** keeps training. **Stop after one pass** finishes the current trip through the examples. **Stop at my target score** checks the score on separate validation examples after each pass. A target can be out of reach.

Choose **Growth & pruning → Pause & preview**. Purple squares mark exactly which neurons qualify. Choose **Prune marked cells** or **Cancel**. To remove just the lowest 5%, uncheck the other removal rules before choosing **Lowest 5%**. The learned rule checks each neuron's thresholds after a grace period. The two signal rules compare forward and reverse signal ranges. **OR** keeps cells that vary in either direction. **AND** requires both. Signal scans can remove cells even before training. Outputs always stay.

**Replace weak wires after training** lets each neuron release weights below its own strength limit after a grace period. It tries other sources within reach first. If none are available it can reconnect to the same source with a fresh weight. The remaining wires keep their learned states. For chess, forward and reverse pruning checks use up to the first 128 training boards.

## Genes and proteins

Use **Guide → Genes, proteins and memory** to compare chromosomes. Choose **Neuron → Genes → All genes** for its actual chromosome, or **Gene → Protein** to inspect changing sites. Pick one row, then choose **Live protein** to watch that same protein learn. The biological terms describe a computer model.

Input sites supply signals. Every trainable neuron has 19 common genes. Transformer neurons have 8 more. A Grid hidden neuron has 6 more, and a Grid output neuron has 2 more.

Each gene produces **one simulated protein per neuron**. The allele sets a starting property. Rule proteins control local decisions such as birth, wiring and survival. Learning proteins have sites that change through training. Those changes model **post-translational modification**. A gene mutation changes the instructions for making a protein. Modifying a site changes what the current protein does.

For example, one Binding protein has 65 sites. When the A site goes from 0% to 25% bound, it multiplies A’s learned signal by 1.25. The B site can stay unchanged. Both sites belong to the same protein, and the allele stays the same.

```mermaid
flowchart LR
  G["Binding gene<br/>allele sets response speed"] --> P["One Binding protein"]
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
| Growth | Birth, isolation, crowding and mutation probability |
| Wiring | Radius, depth and dendrite limit |
| Signal | Learning rate, maturity, leak, weight decay and batch size |
| Survival | Grace period and minimum activity, error, strength and contribution |
| Time | Span, read count, retention and attention temperature in Transformer neurons |
| Proteins | Weight and bias in all three types, plus binding and value in Transformer neurons |
| Attention | Query and key in Transformer |
| Grid | Symbol, offset, target, path and context |
| Feedback | Association in Grid hidden neurons, validity and cost in the Grid output |

| Gene | Protein | What a site remembers |
|---|---|---|
| Batch gene | Batch counter | How many training examples this neuron has counted and how many it needs before updating. |
| Weight gene | Dendrite | One site for each incoming wire stores its weight and learning history in the receiving neuron. |
| Bias gene | Bias | A single site stores the resting offset and its learning history. |
| Maturity gene | Update counter | Counts completed local updates. |
| Rate gene | Learning rate | The current step size, which falls as the counter goes up. |
| Association gene | Link memory | Marks and pending observations by symbol, spacing and path. |
| Symbol gene | Symbol query | Which input symbol starts the pair. |
| Offset gene | Offset key | 120 possible distances along and across the grid. |
| Target gene | Target value | Which symbol occupies the other end. |
| Path gene | Path value | 17 signals for intervening symbols, position and input labels. |
| Context gene | Context | How familiar links around the two spaces change this neuron’s vote. |
| Validity gene | Validity sensor | How much weight to give feedback about allowed actions. |
| Cost gene | Cost sensor | Sensitivity, last average cost and number of rated examples. |
| Binding gene | Binding | Each character site stores a bound fraction. Exposure adjusts it toward that character’s share. |
| Value gene | Value | A learned signal for each character. |
| Query gene | Query | The newest character’s site supplies the query. |
| Key gene | Key | Each remembered character’s site supplies the key that matches the query. |

**Inspect the state.** Each row links a gene and its allele to one learning protein. Bars show relative site magnitudes within that protein. Purple shows binding. Teal and orange show positive and negative values. Click the row to see the numbers. **All genes** shows the chromosomes and a list of rule genes with their protein products. A child can inherit a Fast gene and a protein made with a Slow allele. The protein keeps its original responsiveness.

**Try a change.** In manual mode, pause when the chosen neuron finishes its own batch and select it again. **Modify a site** changes one selected state. **Remake whole protein** uses the current allele and resets all sites on that protein, including their optimizer history. **Start empty with these genes** starts a new drawing with the selected neuron’s alleles and fresh proteins. Keep Birth at the inherited value to use the exact genes.

**Inheritance.** Under **Growth & pruning**, enable **Copy proteins and their states at birth**. A child can receive a copied bias, dendrites connected to the very same surviving source objects, and compatible memory or grid protein sites. The first parent donates unless a layer 1 child needs the second parent’s memory. New connections start with fresh weight sites. The child gets independent copies of the donor’s Batch counter, pending slopes on matching sites and learning averages. A new site starts with zero saved slope. Age, activity and fitness start fresh. Disable copying for genes alone and an empty counter.

The Batch gene comes from one parent. With individual traits on, a mutation can change the size by one within the range 1–100. The working counter can come from the other parent. For example, a child with gene 5 that inherits a counter at 2 of 3 finishes that batch with one more example, then counts in fives. Choose **Births → Batch** to compare the parents, the child’s allele and the counter at birth.

**Selection.** Grid and Transformer neurons start with **Favor helpful parents in local contests**. For each parent, draw two neighboring cells and favor the one with the higher moving estimate of the cost of silencing it, computed from minus its signal times the incoming loss derivative. This local estimate can be wrong. The birth count, inheritance, mutation and survival rules still apply. Compare the selection settings on the same text and seed to see how they affect growth.

## How the Transformer reads

Read the strip from left to right. The same characters run down the left side of the network, oldest first. **␣** means a space. **↵** means a new line. Tap a character to inspect that moment while training continues.

The text is one line. Why does **All connections** show a grid? Each of the 12 places has 65 possible characters. Think of them as switches. If the first character is **T**, the **T** switch at place 1 is on and the other 64 are off. The grid puts the 12 places in rows and the 65 choices in columns. **Wiring grid** shows their physical addresses on the 28 × 28 input layer. The network uses 780 of the 784 sites. The four spare sites stay off.

The first hidden layer uses sparse, local attention. Each reader owns a scalar query, key and value for each character, plus binding sites. It reserves a few slots within its wiring budget for positions in its inherited span. Positions are counted from the newest character, one step back. Brighter purple lines mean greater attention.

```text
12 characters × 65 choices  →  readers  →  hidden neurons  →  65 votes
12 active input sites          attention and direct wires     next character
```

One reader gives each available position a score of `query × key / temperature + (lag − 1) × ln(retention)`. Softmax converts these scores into shares. A position sends `share × value × (1 + binding)`. The model predicts only the last position of a causal window. It is a small character predictor with neuron-owned attention. It has no stack of standard Transformer blocks.

After each training example, a character’s binding moves toward its total attention share. Its response fraction is `(1 − retention) × protein responsiveness`, capped at 1. Repeated characters combine their shares. Unseen characters keep their state. Binding stores exposure, while the rolling window supplies the actual character order.

- The demo starts one character at a time so you can watch the text move. After the first 32 characters, each step trains on 32 examples in shuffled order. Grow runs once on every step. The network practices on 32,768 examples, checks progress on 512 others and takes a separate test on 2,048 more with learning off.
- **Follow book order** advances a character at a time. During a shuffled pass it sorts only the remaining examples. The next pass is continuous.
- **Write 100 characters** samples from the learned probabilities using the latest 12 characters. Short prompts use leading spaces. Writing, validation and testing leave the proteins unchanged.

The single HTML file includes excerpts from [Andrej Karpathy’s Tiny Shakespeare corpus](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt). The first 100,012 characters provide up to 100,000 training examples. The final 2,584 characters supply the default validation and test passages with their contexts.

## How the neurons work

**Wiring.** The default radius is at most 9 grid sites for images and 27 for text, measured horizontally and vertically. A cell can reach up to two earlier planes. Image and text neurons inherit 36–48 slots by default. Their outputs have 48. Chess neurons have a maximum radius of 7 and 12–16 ordinary inputs, plus 163 sites on their four chess proteins. Roughly a quarter of the budget is reserved for longer paths when available. Either pool can fill unused slots. Each sampled source is unique. The simulation searches for candidates when wiring changes and visits only connected dendrites during learning.

**Initialization.** Each cell counts its actual inputs. For a hidden cell with `n` inputs and negative slope `a`, the starting weight standard deviation is `sqrt(2 / ((1 + a²) × n))`. An output uses `1 / sqrt(n)`. Bias starts at zero. A disconnected cell has no weight samples. The calibrated option centers each newborn's weighted input on up to 48 unlabeled training images and limits the gain to 0.25–3. Existing weights keep their learned values.

**Learning.** A hidden cell sums its weighted inputs and bias, then applies its own leaky ReLU. The output cells (10 for images or 65 for characters) supply scores to a shared softmax. Cross-entropy measures the loss. Each output starts with probability minus the one-hot target. Each cell sends its error times its own weight back to that exact source. Contributions from all paths add before the source responds. When that cell’s Batch counter fills, it averages the slopes at each site and updates its own bias, dendrites and any attention sites using Adam moments and its own learning rate multiplied by the protein’s response allele. Weight decay applies to dendrites. Learning is supervised. The simulator coordinates example order, class comparison and growth steps. Each neuron decides when to use its stored slopes.

**Growth.** Each hidden site sees up to 26 hidden neighbors. Everyone reads the same generation. A potential parent must match the local birth count. A child inherits traits separately from two randomly chosen neighbors, with possible mutation, and must match the birth count too. A cell dies at or below its isolation threshold or at or above its crowding threshold unless contribution protection applies. A surviving connection keeps both its weight and optimizer memory. Vacant slots can accept new inputs. A full cell keeps its connections even when new neighbors appear.

**Pruning.** Open **Growth & pruning** to combine low activity, weak error, small weights or low contribution. Activity and error magnitude use exponential moving averages with 2.5% weight on the latest training sample. Contribution is their product. Each cell judges these quantities against its own thresholds after its grace period. Rank pruning optionally compares eligible cells across the population. Optional epoch-end pruning and growth are off by default. Enabling one schedules it at epoch boundaries when the corresponding run switch is off.

## Controls and shortcuts

| Control | What it shows or changes |
|---|---|
| Run / Pause · Space | Repeat the checked actions. T toggles training. Speed controls how often you see the work. |
| N | Pause and take one training step. With images the default group has 20 examples. **Follow book order** takes one character at a time. |
| Accuracy / Loss | Compare the last 100 scores. Higher accuracy and lower loss are better. Image training checks progress after each pass. Text training also checks along the way. |
| ‹ / › · arrow keys | Browse validation images independently of the shuffled training sequence. The inspected output stays selected even if the winning class changes. |
| 2D / 3D · 2 or 3 | Flat planes or an orbiting stack. Scroll in 3D to zoom and use Fit view to reset. |
| Color selector · G | Signal and error show positive or negative values. Weight strength and change use mean absolute values. Brightness is scaled separately within each plane. |
| Reverse signal | Start with one vote at the selected output and sum weighted paths backward. This shows connectivity. Error going back includes the target and activation derivatives. |
| All connections / Selected cell | Draw every connection or focus on the selected cell's incoming wires. Selecting an input shows its receivers. |
| Strongest paths / Wires that skip layers | Highlight one strongest eligible path per receiver, up to 350 lines. The display limit never changes the math. |
| Edit neurons | In 2D, click a hidden site to draw or erase a neuron. A starting density of zero gives a blank canvas. |
| Grow once · A / Prune once · P | Pause learning and apply one population change. Run with only Grow checked repeats without training. |
| Network settings | Set starting fill, seed, layers, reach, maximum inputs, learning rate, batch size and initial weights. Turn off individual traits for uniform network settings. |
| Save · S / Open · L | Download or open a network JSON. Save before replacing the experiment. |
| Guide · H | Show the in-app controls. |

## Choosing the defaults

Each configuration trained for eight epochs on the first 400 bundled MNIST digits. The last 100 were used for validation. These are means over seeds 7, 29, 83, 117 and 241. Each row changes one setting with growth and pruning off. The fixed-five row uses clipped weights and a uniform ±0.01 bias. Random bias uses the same range with actual input counts. The timings cover training in Node.js, excluding rendering, initialization and evaluation.

| Setting | Mean dendrites in network | Validation accuracy | Validation loss | ms / epoch |
|---|---:|---:|---:|---:|
| **Auto, zero bias, radius 9, depth 2, cap 48** | **21,712** | **83.6%** | **0.606** | **201** |
| Fixed fan-in of 5 | 21,712 | 62.2% | 3.019 | 197 |
| Random bias | 21,712 | 83.6% | 0.609 | 201 |
| Calibrated | 21,712 | 82.4% | 0.666 | 204 |
| Depth 1 | 20,904 | 83.0% | 0.670 | 191 |
| Depth 3 | 21,999 | 82.8% | 0.618 | 201 |
| Radius 3 | 8,540 | 70.6% | 0.963 | 91 |
| Radius 14 | 22,550 | 81.2% | 0.624 | 207 |
| Cap 24 | 11,253 | 80.0% | 0.634 | 113 |
| Cap 72 | 30,281 | 83.2% | 0.603 | 303 |
| Uniform network traits | 25,682 | 83.0% | 0.600 | 238 |

The defaults averaged 99.5% training accuracy and 83.6% validation accuracy. Training accuracy alone overstates performance. The small differences among the depth settings are uncertain on 100 shared validation images. A cap of 24 is useful for faster experiments. Times are approximate and depend on the machine. These are validation scores. The guided run uses a sparser starting population, growth, six passes and a separate test.

## Read and check the program

Start with `prepareDemo` and `advanceDemo` for MNIST. For Shakespeare, follow `startTransformerDemo`, `stepSelection` and `advanceBatch`. For chess, follow `chessDemo`, `chessStep`, `learnNextExample` and `PairAttention`. Manual runs share `runStepsForFrame`. Inside each cell, `finishExample` asks `BatchCounter.countExample` whether to adjust its weights. Each receiving neuron owns its weights. `captureLesson` copies one prediction and the cell graph for inspection. The live clock continues in `frame`.

```mermaid
flowchart TD
  Start["main → begin"] --> Frame["frame"]
  Frame --> Demo["advanceDemo"]
  Demo --> Batch["trainOnScreen → learnNextExample"]
  Frame --> Playback["runStepsForFrame"]
  Playback --> Selection["stepSelection"]
  Selection -->|Train| Manual
  Selection -->|Grow or Prune| Population
  Manual["Manual · advanceBatch → learnNextExample"]
  Selection --> Chess["chessStep → learnNextExample"]
  Chess --> Attention["PairAttention.predict → backpropagate"]
  Attention --> Error
  Manual --> Predict
  Demo --> Test["testOneImage → predict only"]
  Test --> Draw
  Batch --> Predict["predict → Cell.fire"]
  Predict --> Error["propagateError → Cell.sendError"]
  Error --> Counter{"Cell.finishExample<br/>Batch counter full?"}
  Counter -->|Yes| Update["Average slopes → Cell.adjust"]
  Counter -->|No| Wait["Keep pending slopes in this cell"]
  Wait --> Draw
  Demo --> Population["changePopulation"]
  Population --> Grow["Tissue.prune / Tissue.grow"]
  Grow --> Connect["Tissue.connect → Cell.growDendrites"]
  Update --> Draw["displayImage or refresh → drawScene"]
  Connect --> Draw
```

In the browser console, `await verifyChessArchive()` replays the entire game archive and checks the separation from the board sets. This can take several minutes. `checkBatchLearning()` checks neurons with different batch sizes, mutation, inheritance and read-only examples. `checkChessLearning()` checks game order, numerical slopes including cost, raw and ranked choices, inheritance and read-only scoring. `checkGridLearning()` tests the same proteins on symbols without a game engine. `checkMemoryLearning()` checks sparse reads, projection gradients, frozen evaluation and independent inheritance. `await checkLearning()` checks wiring limits, numerical gradients across a skip, pruning immunity, surviving synapses, growth from three drawn neurons and signal checks. `await studyMNIST()` runs the 55 trials behind the table in separate networks. Timing varies with hardware and browser load.

The single [HTML file](https://raw.githubusercontent.com/jmrothberg/3D-neuron-game-of-life-simulator/main/neurosim_web.html) includes the code and demo data. Download it to run offline in a modern browser.

- **Open** accepts compact JSON with a `samples` array. Each sample has `c` with 784 row-major intensities in [0, 1] and `l` with a class from 0 through 9. Opening an image file brings up Data with an editable 80/20 split, or a validation preview for a single image. Load training, validation and optional test JSON separately using the buttons in Data.
- **Save** stores cell genes, exact source addresses, weights, biases, optimizer moments, pruning statistics, selection rules, example order, each neuron’s counter and pending slopes, random streams and learning curves. The selected sources and ranges are saved. Built-in data is referenced by name. Imported files include all their images so you can adjust the ranges later. Large datasets produce larger saves.

Jonathan Marc Rothberg · [MIT license](LICENSE)
