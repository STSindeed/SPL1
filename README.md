# NeuralForge

A feedforward neural network engine written in plain Java, no external
libraries. Built for Software Project Lab 1 (SPL-1), IIT, University of Dhaka.

Everything is written from scratch: matrices, forward pass, backpropagation,
optimizers, training loop, data loading, evaluation, model saving, and a Swing
window where you draw a digit and the network tells you which digit it is.

## What it can do

- **Matrix class** with the operations a network needs (multiply, transpose,
  element-wise operations, adding a bias row, row selection)
- **Dense layers** with ReLU, Leaky ReLU, Sigmoid, Tanh, Softmax and Linear
  activations, and Xavier and He weight initialisation
- **Loss functions:** mean squared error and cross-entropy
- **Backpropagation** with mini-batches, checked against numerical gradients
  (gradient checking)
- **Optimizers:** SGD, Momentum, Nesterov momentum, RMSProp and Adam. The ones with
  memory keep their own numbers for every weight between two updates.
- **Learning rate schedules:** constant, step, exponential, inverse-time and cosine
  decay
- **Regularization against overfitting:** L2 weight decay, dropout on the hidden
  layers (inverted dropout, so nothing changes at prediction time) and early
  stopping that goes back to the weights of the best epoch
- **Optimizer comparison:** trains the same network from the same starting weights
  with every optimizer and prints the results side by side
- **Regularization comparison:** trains the same network with L2, dropout and early
  stopping, alone and together, and shows the train/test gap and the validation loss
- **Data pipeline:** CSV reader (quoted fields, missing values), label encoder,
  stratified train/test split, standard and min-max scalers, IDX reader for MNIST
  (plain or `.gz`)
- **Performance:** a cache-friendly blocked matrix product, no wasted gradient for the first layer, and
  optional multithreading that gives exactly the same model as one thread (`--threads N`). `run bench` measures it
- **MNIST tuning:** recipes (network, optimizer, schedule, dropout, L2, picture augmentation) compared on a validation
  set (`run tune`), and the tuned recipe trained on all training images (`run mnist-tuned`): 99.05% on the 10000 test images
- **Picture augmentation:** every training picture is shifted, turned and zoomed a little (bilinear interpolation)
  each time it is used, which teaches the network that a digit stays the same digit
- **Hyperparameter search** (grid and random) scored by stratified k-fold cross-validation. The settings
  to search and the values they may take are written in the config file, the preprocessing is fitted again
  inside every fold, and the best candidate is trained on all training rows and tested once on rows that no
  choice has seen. A report with every candidate and the best settings as a ready config file are written
- **Command line** with `train`, `predict`, `evaluate`, `inspect` and `template`. A training
  run is described by a small config file (data, preprocessing, network, training, output),
  settings can be changed with `--set`, and a typo in a setting, an option or a command is
  answered with "did you mean ...?". A trained model is saved together with its preprocessor,
  so it can answer for a new CSV file in a later run, and the answers are written to a CSV
- **Robust data handling** for any CSV with a header: the delimiter is detected, the
  type of every column is guessed (numeric or categorical), missing values are filled
  (median or mean), text columns are one-hot encoded, useless columns (constant,
  identifiers, too many holes) are dropped, and the task is detected from the target
  (binary, multiclass, or regression, which is refused with an explanation). Everything
  is learned from the training rows only, and every automatic decision is written to a report
- **Clear error messages** for bad input: line and column of a bad cell, missing files,
  Excel files, duplicate column names, a target that cannot be used
- **Training loop** that reports loss, accuracy and learning rate after every epoch
  on the training and test data, and saves the history as a CSV file
- **Metrics:** accuracy, confusion matrix, precision, recall, F1, top-k accuracy,
  most common mistakes
- **Model save and load** in its own binary format with a checksum
- **Digit recognizer window:** draw a digit with the mouse and the answer appears while you draw, with a bar
  for the probability of every digit, automatic centering of the drawing like in MNIST, and a second page
  with the training curve (loss, accuracy, learning rate) of the model

## Requirements

- JDK 11 or newer (checked with JDK 21)
- Nothing else. The window uses Swing, which is part of the JDK.

## Build and run

Linux / macOS / Git Bash:

    ./build.sh                    # compile and run the quick demos
    ./build.sh run iris           # compile and run one demo (see the table below)
    ./build.sh run mnist 10000 3  # arguments after "run" go to the program
    ./build.sh test               # compile and run all tests
    ./build.sh clean              # delete the out/ folder

Windows (cmd):

    build.bat
    build.bat run iris
    build.bat run mnist 10000 3
    build.bat test
    build.bat clean

Run the scripts from the project folder, because the demos look for `data/` and
`models/` relative to it. Loading all of MNIST needs about 2 GB of memory, the
scripts ask Java for that. If you get an `OutOfMemoryError`, set `JAVA_OPTS`
to a bigger value, for example `JAVA_OPTS=-Xmx4g ./build.sh run mnist`
(on Windows: `set JAVA_OPTS=-Xmx4g` first).

### The demos

| Command                                   | What it does                                                         | Needs              |
|-------------------------------------------|----------------------------------------------------------------------|--------------------|
| `run`                                     | runs `check`, `xor`, `blobs` and `iris` one after the other          | `data/iris.csv`    |
| `run check`                               | compares backpropagation gradients with numerical gradients         |                    |
| `run xor`                                 | learns XOR, which a single layer cannot do                           |                    |
| `run blobs`                               | classifies three groups of random points                             |                    |
| `run iris`                                | whole pipeline on a CSV file: load, split, scale, train, evaluate    | `data/iris.csv`    |
| `run mnist [n [e [optimizer [schedule [l2 [dropout [patience]]]]]]]` | trains on `n` images (0 = all 60000) for `e` epochs | MNIST files |
| `run optimizers [iris or mnist [n [e]]]`  | trains with every optimizer and prints a comparison table            | iris or MNIST      |
| `run decay [n [e [optimizer [rate]]]]`    | trains with every learning rate schedule and prints a table          | MNIST files        |
| `run bench [quick]` | speed of the matrix product (4 ways, several thread counts) and of one training step | - |
| `run tune [n [e]]` | compares 8 MNIST recipes on a validation set | MNIST files |
| `run mnist-tuned [epochs]` | trains the tuned recipe on all training images, tests once, saves `models/mnist.nfm` | MNIST files |
| `run regularize [n [e [l2 [dropout [patience]]]]]` | trains with L2, dropout and early stopping and prints a comparison table | MNIST files |
| `run train <config> [--set key=value]...` | trains as the config file says, saves model and preprocessor | `configs/*.cfg` |
| `run search <config> [--set key=value]... [--dry-run] [--top N]` | hyperparameter search with cross-validation, saves the best model | `configs/churn_*.cfg` |
| `run predict <model> <csv> [--output file]` | answers for every row of a CSV, written to a new CSV | saved model |
| `run evaluate <model> <csv> [--errors file]` | accuracy, confusion matrix and F1 on a CSV with labels | saved model |
| `run inspect <model>` / `run template` | shows a saved model / prints an example config | |
| `run data [csv [target [epochs]]]` | data handling on any CSV with a header, then trains a network on it | `data/messy_customers.csv` |
| `run eval [file]`                         | loads a saved model and measures it on the 10000 test images         | MNIST files, model |
| `run gui [file]`                          | opens the window: draw a digit, and look at the training curve       | model              |

Optimizers: `sgd`, `momentum`, `nesterov`, `rmsprop`, `adam`.
Schedules: `constant`, `step`, `exp`, `inverse`, `cosine`.

The last three arguments of `mnist` switch on regularization: `l2` is the strength of
the L2 penalty (for example 0.001), `dropout` the share of hidden neurons that is
switched off in every step (for example 0.3) and `patience` the number of epochs without
improvement before early stopping ends the training. With `patience` above 0, 10% of the
training images are held back for early stopping to watch, so the test images stay
untouched and the final test accuracy is honest.

`mnist` without arguments trains on all 60000 images for 5 epochs with `sgd` and a
constant rate of 0.1. The other optimizers start with their usual rates (0.02 for
momentum and nesterov, 0.001 for rmsprop and adam). The trained model is saved to
`models/mnist.nfm` and the loss curve, with the learning rate of every epoch, to
`results/mnist_history.csv`.

`optimizers` uses `n` = 10000 images and 5 epochs on MNIST by default, and 60
epochs on Iris. `decay` uses 10000 images and 10 epochs, with Adam at a start rate
of 0.01, which is a bit too high on purpose (see Results).

**Careful:** `mnist` always overwrites `models/mnist.nfm`. A short test run such
as `run mnist 1000 1` replaces a good model with a weak one. Copy the model
somewhere else first if you want to keep it.

### A typical session

    ./build.sh run mnist 0 10 adam cosine   # train on all images, save the model
    ./build.sh run eval                     # check the saved model: accuracy, confusion matrix
    ./build.sh run gui                      # draw digits (left mouse button), the answer appears at once

## The window

`run gui` opens a window with two pages.

**Recognize.** Draw a digit with the left mouse button. The answer appears while you draw, and again as soon as you
let go of the button. The right side of the page shows

- the answer as a big digit (blue when the network is sure, grey below 60% confidence),
- the picture that the network really received, 3 times enlarged, so you can see what the centering did,
- one bar for every digit with its probability, the bar of the answer in blue (the bars slide to their new length),
- the confidence, and the runner-up digit with its probability.

Two check boxes: **Live prediction** (when it is off, the answer comes only when you press Predict) and
**Auto-center** (see below). **Clear** empties the canvas.

*Auto-center* does with your drawing what was done to every MNIST picture: the digit is zoomed so that its longer side
is 20 pixels (of 28), and then moved so that its center of mass is in the middle of the picture. Both numbers were
measured on the 10000 test images (center of mass at (14.008, 13.993), longer side 20.00 pixels on average). The drawing
on the canvas is not changed, only the copy that goes to the network. The zoom is limited to 0.4 to 3 times, so a
single dot is not blown up to a digit. See `DigitCentering`, and the numbers in the section "Centering of hand-drawn digits".

**Training curve.** The loss and the accuracy of every epoch on the training and on the validation data, and the
learning rate of every epoch, one chart at a time (three buttons). Moving the mouse over the chart shows the numbers of the
nearest epoch. A dashed line marks the epoch with the best validation accuracy. Under the chart: the number of epochs, the
training time, the last and the best validation accuracy, and the last losses.

The chart shows a history file as written by the training demos. At the start the window looks in
`results/mnist_tuned_history.csv` and `results/mnist_history.csv` and takes the one that was written at the same time as
the model file (both demos write the model to `models/mnist.nfm`, so the file that is closest in time belongs to it). The
button **Open history...** loads any other history file, for example one written by `run train` with `output.history` set.
A file that is not a history, or a broken one, gets a message that says what is wrong. `results/` is not committed, so train
a model first (`run mnist-tuned`) if there is nothing to show.

## Data

**Iris** (`data/iris.csv`) is part of the repository.

**MNIST** is not, the files are too big. Download the four files and put them
in `data/mnist/`, with exactly these names (hyphens, not dots):

    train-images-idx3-ubyte     60000 training images
    train-labels-idx1-ubyte
    t10k-images-idx3-ubyte      10000 test images
    t10k-labels-idx1-ubyte

They must be files, not folders. The `.gz` versions work too, the reader looks at
the content of the file and not at its name. See `data/mnist/README.txt`.

## Command line

    ./build.sh run template --output run.cfg          # an example config with every setting
    ./build.sh run train run.cfg                      # train (edit data.file in the config first)
    ./build.sh run train run.cfg --set train.epochs=50 --set model.dropout=0.2
    ./build.sh run template --search --output search.cfg   # the same, with a [search] and a [space] section
    ./build.sh run search configs/churn_grid.cfg --dry-run # list the candidates, train nothing
    ./build.sh run search configs/churn_random.cfg --top 10
    ./build.sh run inspect models/model.nfm
    ./build.sh run predict models/model.nfm new_rows.csv
    ./build.sh run evaluate models/model.nfm labelled_rows.csv --errors mistakes.csv
    ./build.sh run help predict                       # the details of one command

A config file is a list of `key = value` lines in sections, with comments after `#`:

    [data]
    file = data/messy_customers.csv
    target = churned
    missing_indicators = true

    [model]
    hidden = 34
    activation = relu

    [train]
    epochs = 80
    optimizer = adam
    learning_rate = 0.001

    [output]
    model = models/churn.nfm

Only `data.file` is required, everything else has a default. `template` prints every setting
with its default and a short explanation. Two ready examples are in `configs/`.
Every value is checked when the file is read, and a wrong one is reported with the file and the
line, for example `run.cfg, line 12: train.epochs must be a whole number, got 'ten'`.

Training saves two files that belong together: `churn.nfm` (the network) and `churn.nfp` (the
preprocessor, the class names and notes about the run, as text with a checksum). `predict` and
`evaluate` read the new file with the saved preprocessor, so the columns are found by name, in any
order, and holes, categories and scaling are treated as in training. `predict` adds the columns
`predicted_<target>`, `confidence` and `prob_<class>` after the original columns. `evaluate` needs
the true labels in the target column, leaves out rows without a usable label (and counts them), and
`--errors` writes the rows the model got wrong.

`evaluate` is only honest on rows the model has not trained on. On the file it was trained on the
result is too optimistic, because it includes the training rows.

Exit codes: 0 ok, 1 a problem with the data, the model or the config, 2 a command used wrongly,
3 a bug in the program. Paths in a config are relative to the folder the program is run from.

## Performance

Every command and demo takes `--threads N` (0 means as many threads as the computer has processors), for example
`./build.sh run mnist-tuned --threads 8`. Without it everything runs on one thread. What was changed, and what it
gave on one processor (training step of a 784-256-128-10 network, batch 64, measured back to back, the numbers of a
shared computer vary by about 10%):

| Change                                                          | Effect                                      |
|-----------------------------------------------------------------|---------------------------------------------|
| matrix product in blocks of 64, four rows of B per step         | 1.3 to 1.8 times the old i-k-j loop, 3 to 6 times the textbook i-j-k loop |
| the first layer no longer calculates a gradient for its input   | backward pass without the biggest product of the network |
| transpose in small square pieces                                | fewer cache misses                          |
| together                                                        | forward 1.6x, backward 2.5x, whole step 1.9 to 2.2x (34.8 ms to 18.1 ms in the controlled run) |

The rules of the speed-up are written so that **the numbers never change**: every number of a product is a sum
of products added in the order k = 0, 1, 2 ..., in the textbook loop, in the old loop, in the blocked version
and on any number of threads. The tests compare the blocked and the threaded product with the textbook loop, bit
for bit, for 120 random shapes and for 2 to 16 threads, and a network trained on 1 and on 8 threads has exactly the
same weights. So a model trained with `--threads 8` is the same model, only earlier. `run bench` also checks
this ("identical" column).

Multithreading shares the rows of the result between threads (`Parallel`). It starts only for products with at
least 200000 multiplications, so the small ones do not pay for the hand-over, and the worker threads are created
once. The computer where this was developed had one processor, so the **speed-up of the threads was not
measured**, only that they give the same numbers. Run `./build.sh run bench` on your computer to see it: it tries
2, 4, 8 ... threads up to the number of processors, and also shows a training step with batches of 64 and of 256
(bigger batches give the threads more work at a time). What does not run in parallel yet: the optimizer update
(about 10% of a step for Adam), the activations and the other small operations.

## Tuning MNIST

Tuning means trying ideas and keeping the ones that help, and the order of the data matters: the recipes are
compared on a **validation set** (a part of the training images), and the 10000 **test images are looked at once,
at the end**, for the recipe that was chosen. A recipe compared on the test images would be chosen for doing well on
exactly these images.

`run tune` trains eight recipes, each one changing one thing of the one before it (15000 training and 5000
validation images, 8 epochs each, one run per recipe):

| Recipe           | Settings                                                  | Train  | Valid  | Gap   | Val loss |
|------------------|-----------------------------------------------------------|--------|--------|-------|----------|
| baseline         | 128, SGD 0.1                                              | 96.61% | 95.00% | 1.61% | 0.1860   |
| adam             | 128, Adam 0.001                                           | 98.63% | 95.94% | 2.69% | 0.1444   |
| two layers       | 256, 128, Adam                                            | 99.73% | 96.64% | 3.09% | 0.1291   |
| cosine decay     | + cosine learning rate schedule                           | 99.79% | 97.02% | 2.77% | 0.1115   |
| dropout 0.2      | + dropout 0.2                                             | 99.29% | 96.92% | 2.37% | 0.1133   |
| l2 1e-5          | + L2 0.00001                                              | 99.35% | 96.96% | 2.39% | 0.1101   |
| augment          | dropout 0.2 + augmentation (2 px, 8 degrees, 8% zoom)     | 97.71% | 96.96% | 0.75% | 0.1028   |
| bigger + augment | 512, 256, dropout 0.3, augmentation                       | 98.14% | 97.50% | 0.64% | 0.0825   |

What the table says, and what it does not: Adam, a second layer and the decaying learning rate each help by
about half a point to one point. Dropout, L2 and augmentation do **not** raise the validation accuracy in 8 epochs, but
they lower the gap between training and validation accuracy (augmentation most: 2.4% to 0.75%) and the validation
loss, which means the network overfits less and has room for a bigger network and for more epochs, and the
last row uses it. One picture of the 5000 validation images is 0.02 percentage points, but the accuracy of one run
also depends on the starting weights and the order of the examples, so differences of 0.1 to 0.3 points
between neighbours are within chance. The loss column is the steadier one.

The tuned recipe (512, 256, Adam 0.001 with cosine decay, dropout 0.3, augmentation) was then trained on 54998 training
images for 30 epochs (`run mnist-tuned`, 16 minutes on one processor), with 5002 images held back only to watch the progress:

| Images       | Accuracy | What it is                                              |
|--------------|----------|---------------------------------------------------------|
| validation   | 99.14%   | watched during training, the recipe was chosen on it    |
| **test**     | **99.05%** | 9905 of 10000, looked at once after the training      |

Top-3 accuracy is 99.95%. The digit 9 has the lowest recall (98.1%), it is most often called 4 (8 images) or 7 (6 images).
The target of the plan was 97%; this model is at 99%. The earlier plain models of this project (SGD, one hidden layer)
are around 97.7%. Picture augmentation is a form of regularization that fits pictures. It should also help with
hand-drawn digits in the GUI that are not exactly centred, because they look like the shifted pictures the model was
trained on. The window also centers the drawing itself before the network sees it, see the next section.

## Centering of hand-drawn digits

The tuned model was tested on the 10000 MNIST test pictures after they were moved and resized by random amounts, like a
careless drawing, once as they are and once after `DigitCentering` (the same model, nothing retrained). Every picture got
its own random shift (up to the given number of pixels, in both directions), zoom and turn:

| Change made to every test picture           | Without centering | With centering |
|---------------------------------------------|-------------------|----------------|
| none                                        | 99.05%            | 99.12%         |
| shifted by up to 3 pixels                   | 98.20%            | 99.01%         |
| shifted by up to 5 pixels                   | 85.06%            | 98.97%         |
| shifted by up to 7 pixels                   | 57.75%            | 98.45%         |
| 50% to 70% of the size, shifted up to 5     | 41.71%            | 98.76%         |
| 120% to 160% of the size, shifted up to 5   | 77.59%            | 95.73%         |
| 43% to 58% of the size, no shift            | 56.00%            | 98.52%         |
| turned by up to 25 degrees                  | 97.66%            | 97.19%         |

Centering helps a lot when the digit is in the wrong place or has the wrong size, it does not hurt a picture that is already
right, and it costs half a point when the digit is turned (the zoom blurs the picture a little, and centering cannot fix a tilt).
This test moves real MNIST pictures by computer. It is not a test with digits that people drew, and drawn digits have another
stroke, so the numbers are a guide and not a promise.

## Hyperparameter search

A search is a normal run config with two more sections. `[space]` lists the settings to search, one line each,
`[search]` says how:

    [search]
    mode = random            # random (some candidates) or grid (every combination)
    trials = 15              # random search: how many candidates
    folds = 5                # cross-validation: the training rows are split into this many parts
    metric = macro_f1        # accuracy, macro_f1 or loss (loss is minimized)
    seed = 7                 # makes the folds and the random candidates reproducible
    report = results/search.csv
    best_config = configs/best.cfg

    [space]
    train.learning_rate = log 0.0003 0.03       # random number on a log scale
    model.hidden = grid 8 | 16 | 34 | 34, 16    # an explicit list, | separates the values
    model.dropout = uniform 0 0.4               # random number between 0 and 0.4
    train.batch_size = range 16 64 16           # 16, 32, 48, 64
    train.patience = int 5 20                   # random whole number (only random search)

Only settings of `[model]` and `[train]` can be searched, the data settings are fixed for a whole search
(candidates that saw differently prepared data could not be compared). `grid`, `range`, `uniform`, `log` and
`int` are the kinds of values. A learning rate is searched with `log`: a plain uniform draw between 0.0001 and
0.1 would put only 10% of the candidates below 0.01, a log draw puts two thirds there.

What a search does, in order:

1. The data is prepared once and the test rows are set aside. They are not used again until step 6.
2. The candidates are made: every combination (grid, the last setting changes fastest), or random ones
   (all different, reproducible with `search.seed`). A combination that makes no sense, for example dropout
   with no hidden layer, is skipped and reported.
3. The training rows are split into `folds` stratified parts, once. Every part has the class shares of the whole,
   and the parts differ in size by at most one row.
4. Every candidate is trained `folds` times, each time measured on the part that was left out. All candidates use
   the same folds and the same starting weights, so they are compared on equal terms. The preprocessor (fill
   values, categories, scaling) is fitted again inside every fold, on the training part of the fold only.
5. The candidates are ranked by the mean score. Equal means are decided by the smaller spread, then by the
   earlier candidate.
6. The best candidate is trained on all training rows, tested once on the test rows, and saved like a normal
   `train` run (`inspect` shows the search in its notes).

The best cross-validation score is a little too good on average, because the best of many candidates was picked
for having a good score. The final test is there to show the real size of this. `--dry-run` lists the candidates
without training, `--top N` changes the size of the table, and `--set` changes any setting like in `train`.

## Data handling

`DataPipeline` turns a CSV file into a training set and a test set. The steps are always
the same, and the order matters:

1. read the file (the delimiter is found by looking at the first lines)
2. drop the rows that have no label
3. profile every column: numeric or categorical, missing count, distinct values
4. detect the task from the target column
5. split into training and test rows, keeping the class shares
6. fit the preprocessor on the **training rows only**, then transform both parts

How a column is treated:

| Column looks like                               | What happens                                              |
|-------------------------------------------------|-----------------------------------------------------------|
| numbers (a few typos are tolerated, see below)  | holes filled with the median, then scaled                 |
| text, up to 20 different values                 | one-hot encoded, "Red" and "red" are one category         |
| text, many different values, nearly all unique  | dropped (name, e-mail, id)                                |
| same value in every row                         | dropped                                                   |
| more than half of the values missing            | dropped                                                   |
| a number column called id, index, ..._id        | dropped if every value is different                       |

A stray text in a numeric column stops the run with a message like
`line 18, column 'v': '12o' is not a number`. With `badNumbersAsMissing` it is treated as a hole
instead. A category in the test rows that was never seen in training is encoded as all zeros and
reported. With `missingIndicators` a 0/1 column tells the network which numbers were missing.

Task detection: two distinct values is binary classification. Text is classification.
Whole numbers with few distinct values (up to 20) are class codes. Anything else numeric
(decimals, or many distinct values) is regression, which NeuralForge cannot do, so the
file is refused with an explanation, unless `forceClassification` says the numbers are class codes.

All settings are in `DataOptions`, for example
`new DataOptions().missingIndicators(true).maxCategories(30).testFraction(0.25)`.

## Tests

    ./build.sh test

runs all 74 test classes. They use a small test runner of our own
(`TestHelper`), no JUnit. Every class prints how many checks passed and failed.
The script runs all classes even if one fails, lists the failed ones at the end
and exits with an error.

The optimizer tests check every update rule against numbers worked out by hand,
and check that every optimizer really learns a simple function.

The data handling tests cover the strict number parser, the column profile, the task detector,
imputation (also that test rows never influence the fill value), one-hot encoding, the
preprocessor (dropped columns, case, unseen categories, indicators, columns found by name), the
pipeline from file to datasets, a network that learns from the prepared data, and the text of the
error messages.

The command line tests cover the edit distance behind "did you mean", the argument parser, the config
file format and every kind of wrong setting, saving and loading the preprocessor (the loaded one must give
exactly the same numbers), the checksum of the model files, predictions in pieces (the answers must not
depend on where the pieces are cut), the evaluation with skipped rows, a complete training run with every
optimizer and schedule, and the commands themselves with their output and exit codes.

The performance tests check that the thread pool handles every row exactly once, passes errors on and cannot
deadlock, that the blocked and the threaded matrix product give exactly the bits of the textbook loop (also
for sizes around the block and unrolling sizes, and for NaN and infinity), that skipping the first-layer gradient changes no other
gradient, that a network trained on 1 and on 8 threads has identical weights, the picture changes (a shift by
whole pixels is exact, 90 and 180 degree turns map pixels onto pixels, values stay between 0 and 1), the hook that
lets the trainer change the batches, the `--threads` option, the benchmark and the recipes.

The search tests cover the stratified split (every row once, fold sizes and class counts differing by at most
one), reading and sampling every kind of value (a log draw really is log-uniform), the grid counter and the
random candidates, the search settings and their error messages, cross-validation (the preprocessing is fitted
inside every fold, the standard deviation), a complete search (a candidate's score is reproduced by hand, ranking
and ties, skipped candidates, the final test, the files), and the search command.

The window tests check the centering (the center of mass and the bounding box on hand-made pictures, that the same
digit drawn in different places gives exactly the same picture after centering, the zoom limits, empty pictures), the
choice of the axis numbers, the bars (values cut to 0..1, the best bar, the slide), the mouse events of the drawing area
sent in by the tests (the left button draws, other buttons do not, one call for the press and one for the release), the
answer of the window while drawing (the wait before a live answer, the immediate answer on release, Clear stopping a
wait, the check boxes), reading history files back (also with another column order, empty cells and wrong files), finding
the history of a model, and the chart (the position of every epoch and its inverse, the colours that are painted, gaps and
NaN values, runs without validation data).

The regularization tests check the dropout mask (values, share of dropped neurons,
average output), the dropout gradient against a numerical gradient with a fixed mask,
the L2 penalty and its gradient (also through the gradient checker), and the early
stopping rule with made-up loss curves, including restoring the best weights.

## Folder layout

    build.sh, build.bat                     build and run scripts
    configs/                                example configs for the train and search commands
    models/mnist.nfm                        the tuned MNIST model (99.05%), used by the gui and eval demos
    data/iris.csv                           the Iris dataset
    data/messy_customers.csv                small messy demo file for the data handling
    data/mnist/                             put the MNIST files here (not committed)
    models/mnist.nfm                        trained model used by eval and gui
    results/                                loss curves written by the demos (not committed)
    presentations/                          proposal and presentation files
    resources/                              learning material (videos.txt)

    src/main/java/neuralforge/              main source code
        Main.java                           the demos, and the hand-over to the command line
        cli/                                commands, argument parser, config file, training run,
                                            predictor, evaluator, "did you mean"
        search/                             stratified k-fold, search space and settings,
                                            cross-validation, hyperparameter search
        math/                               Matrix class (blocked product), thread pool
        augment/                            picture augmentation (shift, rotation, zoom)
        activation/                         activation functions
        init/                               weight initialisers
        layer/                              dense layer, with optional dropout
        loss/                               loss functions
        optimizer/                          SGD, Momentum, RMSProp, Adam and a factory
        schedule/                           learning rate schedules
        network/                            network and mini-batch training
        gradcheck/                          gradient checking
        data/                               CSV and IDX readers, Dataset, label encoder, split,
                                            column profiling, task detection, data pipeline,
                                            labeled rows (the split that cross-validation reuses)
        preprocess/                         standard and min-max scalers, imputer, one-hot encoder
        training/                           training loop, evaluation, history (and reading it back), early stopping
        experiment/                         comparison of optimizers, schedules and regularization,
                                            benchmark, MNIST recipes and tuning
        metrics/                            confusion matrix, top-k accuracy
        io/                                 saving and loading models, model bundle (model + preprocessor),
                                            safe text file writing
        gui/                                the window: drawing, centering, probability bars, training curve
    src/test/java/neuralforge/              tests, one test class per main class
    out/                                    compiled classes (not committed)

## How the parts fit together

    CSV or IDX file
      -> DatasetLoader -> Dataset
      -> stratified split, then scaler (fitted on the training part only)
      -> Trainer: NeuralNetwork + loss + optimizer, mini-batches, every epoch measured
      -> Evaluation -> ConfusionMatrix, top-k accuracy
      -> ModelIO.save -> models/mnist.nfm -> ModelIO.load -> DigitApp (the window)

While the trainer runs the mini-batches, the network is in training mode and dropout
is active. Before every measurement on the validation or test data the trainer switches
back to prediction mode, so measurements never depend on chance. After every epoch the
early stopping rule looks at the validation loss, and when it gives up, the weights of the
best epoch are put back.

At the start of every epoch the trainer tells the optimizer which epoch begins, so
an optimizer with a learning rate schedule can switch to the rate of that epoch.

The window draws directly on a 28 x 28 grid, the same size as an MNIST image. A prediction goes

    canvas pixels -> DigitCentering (if Auto-center is on) -> DigitClassifier -> Prediction -> bars and labels

and the picture after the centering is shown as "network input", so what the network gets is always visible.

## Results

The random seeds are fixed in `Main`, so a run should give the same numbers again.

**Final models** (MNIST, 784-128-10, batch size 64, test accuracy):

| Optimizer and schedule              | Epochs | Test accuracy                  |
|-------------------------------------|--------|--------------------------------|
| sgd 0.1, constant                   | 5      | 96.76%                         |
| sgd 0.1, constant                   | 10     | 97.58%                         |
| adam 0.001, cosine decay            | 10     | 97.71% (the saved model)       |

Iris (4-8-3, SGD 0.1, 120 training and 30 test samples): 93.3%, that is 28 of 30.
The test set is small, so one sample changes the result by 3.3 points.

**Optimizers** (`run optimizers mnist`: 10000 training images, 5 epochs, every
optimizer with its usual start rate, same starting weights and same shuffling):

| Optimizer | Test accuracy | Epochs to reach 92% |
|-----------|---------------|---------------------|
| sgd       | 92.21%        | 5                   |
| momentum  | 93.44%        | 3                   |
| nesterov  | 93.27%        | 3                   |
| rmsprop   | 93.78%        | 3                   |
| adam      | 93.69%        | 3                   |

All the others are ahead of plain SGD. On Iris (60 epochs, only 30 test samples)
RMSProp and Adam with their small usual rate of 0.001 are behind SGD and momentum,
they need a bigger rate or more epochs on such a tiny problem.

**Learning rate decay** (`run decay`: 10000 training images, 10 epochs):

| Schedule  | Adam, start rate 0.01 (too high) | Nesterov, start rate 0.02 (well chosen) |
|-----------|----------------------------------|------------------------------------------|
| constant  | 95.01%                           | 94.17%                                   |
| step      | 95.92%                           | 93.11%                                   |
| exp       | 95.90%                           | 93.04%                                   |
| inverse   | 95.82%                           | 92.80%                                   |
| cosine    | 96.05%                           | 93.77%                                   |

When the rate is too high, a constant rate keeps the weights jumping around and
every decay schedule is better. When the rate is already well chosen for a short
training, decay gives nothing and even costs a little, because the rate gets small
before the network has finished learning. These are single runs, so differences of
a few tenths of a percent should not be over-read.

(The second column was made with `run decay 10000 10 nesterov 0.02`, the first with
the defaults of `run decay`.)

**Regularization** (`run regularize`: 1698 training, 302 validation and 10000 test images,
784-256-10 network, Adam 0.001, up to 30 epochs, L2 0.003, dropout 0.4, patience 6):

| Setup        | Epochs run | Train acc | Test acc | Gap    | Test loss |
|--------------|------------|-----------|----------|--------|-----------|
| none         | 30         | 100.00%   | 91.16%   | 8.84%  | 0.3317    |
| l2           | 30         | 99.94%    | 90.84%   | 9.10%  | 0.3028    |
| dropout      | 30         | 100.00%   | 91.73%   | 8.27%  | 0.2993    |
| early        | 13         | 98.23%    | 90.32%   | 7.91%  | 0.3277    |
| l2+dropout   | 30         | 99.65%    | 90.90%   | 8.75%  | 0.2971    |
| all three    | 18         | 98.35%    | 90.44%   | 7.91%  | 0.3253    |

Without regularization the validation loss is lowest at epoch 9 (0.2907) and then rises to
0.3289 at epoch 30 while the training accuracy is already 100%, which is overfitting. L2
and dropout keep the validation loss from rising and lower the test loss by about
10%. The test accuracy changes by less than a point, which is within what a single run
can vary, so it should not be over-read. Early stopping cuts the training time by more than
half, but it watches the loss, and the accuracy was still creeping up slightly after the
loss turned, so it ends a little lower here. These are single runs on a small training set.

**Hyperparameter search** (`search configs/churn_grid.cfg`: grid over 3 learning rates, 4 layer layouts and
2 dropout values = 24 candidates, 5 folds, 120 trainings in 9 seconds; the same churn file as below).
The best candidate has a cross-validation accuracy of 70.9% +- 5.9%, the second 69.7% +- 4.2%, the third 69.4% +- 7.2%.
These differences are smaller than the spread over the folds, so the search cannot really tell the top candidates
apart. Trained on all 333 training rows and tested once on the 84 test rows, the best candidate reaches 64.3%,
below the 65.5% of always answering the most common class. The file is small (and made up), its signal is weak, and
this is the picture the final test is meant to show: the cross-validation number of the best candidate was too good.
A random search (`churn_random.cfg`, 15 candidates, scored by macro F1) found a candidate with 75.0% on the same
test rows, which is mostly luck of a small test set: with 84 rows one row is 1.2 percentage points.

**Data handling** (`run data`, the messy demo file `data/messy_customers.csv`: 420 customers,
synthetic, with holes written as empty cells, `?` and `NA`, an id column, a constant column, an
e-mail column and mixed capital letters). 3 rows without a label are dropped, 3 columns are dropped, the
others give 17 features. A network 17-34-2 trained for 80 epochs reaches 73.8% on the 84 test rows. Always
answering the most common class would give 65.5%, and the model finds only 41% of the customers that
churn, so the accuracy alone says little. The file is small and the model is basic, the point of the demo
is the data handling, not the score.

## Known limits

- Digits that are drawn in an unusual style, or turned, are not always recognized. The window centers and zooms
  the drawing (see "The window"), but it does not straighten a tilted digit.
- The training curve page shows a finished training from a file. It does not show a training that is still running.
- Only dense layers. Training runs on one CPU thread.
- The optimizer state is not saved with the model, so training cannot be resumed
  exactly where it stopped. L2, dropout and early stopping are training settings only,
  the model file holds weights and biases, nothing else.
- Numbers must use a decimal point, "3,5" is not read as a number. Dates are not understood
  and are treated as text. A regression target is refused, the network only classifies.
- Categories that differ in spelling (for example "Dhaka" and "Dacca") are different categories.
  Only capital letters and spaces around the text are ignored.
- Only the matrix products run on several threads. The optimizer update, the activations and the picture
  augmentation are sequential, so the speed-up of the threads is below the number of threads (the larger the batch, the closer).
  The speed-up of the threads has not been measured by the author, see `run bench`.
- The tuned MNIST recipe is started with `run mnist-tuned`, and the config-file commands (`train`, `search`) read
  CSV files only, so MNIST cannot be tuned with `search` yet. Augmentation changes pictures in a fixed way (shift,
  rotation, zoom); it has no elastic distortions, which are the next step for an even better model.
- A search trains candidates one after the other on one CPU thread, and every candidate is trained to the
  end (there is no early abandoning of bad candidates). Only one train/test split is used for the final test,
  so the test score has the chance spread of a single small test set.
- The model file and the preprocessor file must stay together and keep the same name (only the
  extension differs). Moving one of them alone makes `predict` stop with a message.
- A config run always splits the file into training and test rows itself, there is no way yet to give a
  separate test file. Use `evaluate` for that.
- L2 is added to the gradient (classic L2), which for Adam is not the same as the
  decoupled weight decay of AdamW.

## Planned

A faster optimizer update on several threads, a training report, and tests on more datasets.
