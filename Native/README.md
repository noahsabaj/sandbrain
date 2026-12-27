# Native value fitting

This optional C++20 experiment trains a small relative value network from matched game trajectories. It runs outside the engine. The original actor and world model stay fixed. The library never selects a new player automatically.

The encoder targets the Duel actor layout and archive revision checked in `trajectory.hpp` and `encode.cpp`. A different observation or action layout needs its own adapter. The batched value scorer uses BLAS to project the common state once per decision, then scores all the predicted alternatives. The reader validates the weight package before use. Equal commands reuse their rollouts. Inactive trajectories leave the simulation batch as they stop.

## Build and test

Install json-c and use Apple Accelerate on macOS or a CBLAS implementation and OpenSSL on Linux. The compiler must support 16-bit floating-point data. Use the following from the repository root.

```sh
cmake -S Native -B obj/value -DCMAKE_BUILD_TYPE=Release
cmake --build obj/value -j 4
ctest --test-dir obj/value --output-on-failure
```

For the Duel lab, set `DUEL_TOOLS` to the absolute path of its `Lab/Valuation` directory at configure time. Those optional tools also use libarchive. Set `CMAKE_RUNTIME_OUTPUT_DIRECTORY` to the lab's `native` directory. The experiment files are separate from this repository.

## Running an experiment

Use `encode MODEL ARCHIVE CACHE WORKERS` to convert a captured set of alternatives into features, then `fit TRAIN SELECT AUDIT TEMPLATE OUTPUT SEED TREATMENT` to learn and export an evaluator. Supply distinct caches with matching actor, dynamics, stopping model and horizons. Treatments are `standard`, `broad` and `finish`. The last expects 256-step archives from tied endgames. The others use 32 steps. The template contains the compatible network description and all frozen components. Trained evaluator parameters start from a fresh initialization. Use a new output directory to preserve previous models.

In the full lab, `native/pipeline encode 4` and `native/pipeline fit` repeat the six named fits. `native/pipeline check` requires the original study package. Hold out whole game starts for evaluation. Check match wins against a fixed actor and against deliberately misassigned predictions before using a new model in play.

## Existing engine integration

A Lookahead with no evaluator keeps its original decision rule. Explicit forecast recording is available through `Imagining.RecordForecasts()`. An attached evaluator or an offline call to `Examine` enables recording automatically. Compact GPU reports are restricted to frozen sampling. They share the initial observation and require the original recurrent context. Normal training still retains its full rollout layout.

## Fitting on completed games

`Readout` retrains only the last 128 coefficients from paired match outcomes. Pass each distinct command once, with the actor's first choice first. Keep all samples from one match under the same start key. Five grouped folds estimate the regularization strength and the 90th percentile of predicted improvements. The reported cross-validation error helped select the model. Use new game keys to evaluate it against both the parent and a control that rotates forecasts between commands.

## Equivalent first commands

`distinctAlternatives` takes an ordered set of commands, a function that maps each one to its effective controls in the current state, a sampler and a retry limit. Set the limit to zero to keep the first representative of each group. Remaining duplicates reuse that representative’s simulation. Positive limits sample replacement moves using a separate random stream. This can change strength substantially. Only discard a control if it cannot affect the entire first command window.

The optional `Imagining.PrepareAlternatives` partial method is the integration point for a game or offline host. It runs after proposals are sampled and before rollout. Leave it unimplemented for existing behavior. The Duel experiment implements it only in the instrumented trial host. No game-specific rules enter the library.
