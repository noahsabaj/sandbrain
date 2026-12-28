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

## Adapting to one opponent

`adaptation.hpp` trains a selector over two existing controllers. A segment can be one round of a match. The host chooses the boundaries and supplies the two players. The network learns which one works better given its experience so far. Use a distinct record for every match. Share the fitted network across matches.

```cpp
using Net = sb::Adaptation<159>;
auto policy = Net::load("policy.net");
Net::History history{};
// At the start of each round
int arm = policy.estimate(history) > 0;
sb::Summarizer<159> round;
// For each sample from the controlled player's sensors
round.observe(localSensors, stride);
// At round end, pass -1 for a loss, 0 for a draw or +1 for a win
history.add(round.finish(arm, result));
```

The summary is channel-wise mean, standard deviation, total absolute change divided by sample count, and maximum. The record keeps each controller's average summary, mean duration, mean outcome and count. A 48-unit tanh layer and a scalar readout predict the advantage of the second controller. A positive value selects it. The first choice uses a learned constant. An estimate is a ranking score and can exceed one.

Collect training matches by choosing each controller with equal probability independently at each boundary. The signed outcome then estimates the difference in expected round points. Greedy behavior logs violate this sampling assumption. Feed whole matches, in order, to `StudyAdaptation<N>::Samples::ingest`. The optional last argument includes additional examples masking one controller's history. Split by opponent before training. The fit normalizes its two sample buffers in place using training statistics and picks the lowest validation loss. Keep the final test opponents separate.

`Evidence::Feedback` keeps only results and counts. `Evidence::Perception` removes the explicit result, but a score or outcome might still be visible through a sensor. The test target `adaptation_test` exercises a hidden preference reversal, chronology, partial histories, channel masking, reset, serialization and damage detection. The separate Duel lab supplies the host and weights.

## Conditioning one actor's actions on experience

The direct alternative is a single actor with a changing final layer. `ConditionalHead<N,F,P>` produces P numbers from a match's sensor history. `Modulation<K,H>` takes K logit offsets and H log gains, one gain per categorical group. Apply the transform to a private score buffer between the actor's forward pass and its usual action sampler. Leave recurrent state and random streams intact.

```cpp
using Output = sb::Modulation<55,13>;
using Policy = sb::ConditionalHead<159,8,Output::count>;
auto policy = Policy::load("player.net");
Policy::Memory past{};
constexpr std::array<int,13> groups{9,11,7,2,2,2,2,6,2,2,2,5,3};
// Prepare once at the start of a segment.
auto readout = Output::affine(policy(past),groups);
sb::Summarizer<159> inputs;
// At each decision, before sampling commands
inputs.observe(localSensors,stride);
Output::apply(scores,readout);
// On completion, use the signed outcome. The arm field is unused here.
past.add(inputs.finish(0,outcome));
```

For fitting, split each training episode into two disjoint sets of segments. Feed their summaries to `learnFeatures`. It extracts directions with positive cross-covariance. The encoder is fit on training data only. During play, its input is the mean of summaries completed so far. An empty history uses only the population bias.

Collect independent standard Gaussian perturbations and scale them for each score group. Keep them constant throughout each segment. The policy fitter in `response_fit.hpp` takes the **unscaled** noise vector, pre-segment memory and reward. Its ridge regression estimates how reward varies with the perturbations given the memory. The fitted interaction terms change the actor's logits at inference. The auxiliary prediction of reward has no role in the deployed model. Keep the exploration scales, regularization and learning rates with the training manifest. A positive response under noisy exploration does not guarantee better play at deployment.

The tests exercise a synthetic context reversal, removal of a dominant alternating signal, malformed observations and checkpoints, chronology, neutral modulation, clipping and resets. For a real task, compare against a constant learned readout, freeze the history after one segment and swap matched histories between opponents. The base actor can have its own existing memory in every condition.

## Learning what to retain at every decision

`gated.hpp` supplies `sb::Gated<I,H,O>`, a recurrent network with I input channels, H trainable memory cells and O scores. Each cell computes its own write gate and candidate from the current input and the entire previous state. At one extreme the gate keeps the old value. At the other it replaces the value with the candidate. The new state generates the action scores. There is no segment summary, switch between players or clock in the cell.

```cpp
using Net = sb::Gated<159,32,55>;
Net net;
net.init(5431);
Net::State state{};
std::array<float,55> delta{};
// For each decision in the episode
net.step(localSensors, state, delta.data());
```

Initialize the weights once. The gate biases begin with varied retention rates and are all trainable. Start each independent episode with a fresh state. During training pass one whole episode to `forward`. The input and derivative spans are row-major with one row per decision. `backward` accumulates the derivative of the scalar objective into a separate zero-initialized network, including gradients through all earlier writes. It consumes the tape's saved gate and candidate values. Run forward again before another backward pass. Projection of the entire sensor stream and parameter-gradient reductions use BLAS. The sequential loop uses only the smaller recurrent matrix.

`policy_gradient.hpp` computes a clipped policy objective with one likelihood ratio per sampled joint command. Feed the unnormalized behavior scores, current scores, sampled categories and a signed advantage. The optional penalty is KL from behavior to current policy. Use `PolicyUpdate` to sum gradients from different episodes, normalize and apply Adam. The host owns sampling, rewards and checkpoints. It can add the network's scores to an existing policy and leave that policy frozen.

With tests enabled, run the `recall` executable to train from sampled terminal rewards on a delayed binary cue. The marked cue and query are specific to this synthetic check. It compares full training to a frozen recurrent core, erased state, unchanged initialization and a swapped cue. The other tests check recurrent derivatives by finite differences, causal ordering, carry of a final reward through prior steps, joint-action clipping and KL gradients. Use matched full-game comparisons to test the benefit in any particular game.

## Counterfactual memory credit

`counterfactual.hpp` compares alternative continuations of one state. The host owns the environment, reconstruction of the prefix, stochastic action sampling and outcome logs. Require agreement on the entire opening before computing a contrast. Keep the control fixed. A positive gap favors the intact continuation. A negative gap favors the changed continuation. Use signed win, draw and loss values of +1, 0 and −1.

`Counterfactual<M,O,G>` takes the memory width, total number of logits and number of categorical groups. Its methods support two different interventions.

- For a single changed command followed by normal recurrent updates, `preference` returns the paired category difference times the return gap. Groups with identical choices cancel. One can train a preference model on this signed signal.
- For a sustained intervention, `credit` computes the log-probability gradient for the intact trajectory's joint command, weighted by the difference in returns. A whole-trajectory gap can include downstream reactions. Assigning that gap to every step is a heuristic, not an unbiased causal estimate for each action.

`Normal::add` accumulates weighted sufficient statistics using the memory **before** the decision. `fit` solves a ridge regression in double precision and sets a requested training RMS change in logits. An optional constraint makes the correction vanish at the training mean as well as at zero state. Normalize only with training data, and check fresh games because sparse or noisy targets can be amplified by the requested RMS. The readout has no bias. `apply` adds its result to existing scores.

Alternatively, pass the paired signal back through `Gated::backward`. Use `carryOnly` on accumulated gradients to limit updates to the columns that multiply old state. Start from fresh optimizer moments and disable weight decay. With zero incoming memory the new network must then produce exactly the base output. Compare against the original full actor, the identical trained actor with the bank erased at each decision, and a matched state swap before attributing improvement to a useful memory of the opponent.

## Paired continuations and opponent-conditioned planning

The C++20 headers use the existing CPU BLAS backend. They do not depend on Duel or a particular number of opponents. Each application supplies a simulator adapter, its observable feature representation, a mapping from continuous choices to controls and the terminal condition.

- `Continuations<A,R>::sample` draws two opposite directions in a learned action space of width A. For every repeat it supplies a triple of independent seeds for the world and both actors. Reuse the triple within that pair. Clone the same world, including histories and both recurrent states, before either choice. Check that identical choices produce identical observations. Only one predesignated branch supplies the next real prefix. `Outcomes` reports the mean paired difference and its standard error over the R repeats.
- `Foresight<D,A,M,R>` uses a gated recurrent state of width M. For each action it predicts the probability of winning the next exchange, a D-dimensional observation forecast conditional on the outcome, and a value for the match from the current state. The action enters both the outcome and observation models. During play start with `fresh()`, then call `observe` once per real event with the selected action, observed features and signed result. Keep all imagined beliefs separate from this state.
- `Imagination<Model>::decide` evaluates continuous alternatives, including a joint proposal from both sides of each coordinate. At depth one it optimizes immediate win probability. Greater depths roll out both win and loss branches. Predicted observations update hypothetical recurrent states, subsequent controls depend on those states, and a learned terminal value closes the tree. Supply a copyable boundary with `bool advance(int outcome, float& value)`. It returns true at a terminal state and sets the payoff in [0,1]. Only the first action is executed. The next planner call uses the real observation. Horizon and search radius are external choices.

For training, pack an episode in chronological order as `Event` records. The second option of the last repeat is always the realized transition. Use bounded features in [−1,1], reward in {−1,0,1} and a signed terminal match outcome. A zero reward is scored as half a point. The search uses two branches and approximates a draw as an equal mixture for forecasts. Passive pretraining reads only the realized transition. Full training combines binary outcome loss, mean squared latent error, a paired return-gap loss and final match prediction. `backward` accumulates into a distinct gradient network, with backpropagation through the realized history. Normalize by the number of events before the optimizer step. Reuse a separate tape for each worker and clear gradients between optimizer steps.

The tests check scalar finite differences, paired seeds, history and label isolation, recovery of delayed credit, branch termination and a hand-set synthetic planning fixture. A forecast can improve without improving play. To measure adaptation, compare identical starts with and without the new belief, matched history transfers, and real play against opponents withheld from training. Separate round windows that all matches reach from statistics conditional on surviving longer.

## Learning when to look farther ahead

The planner can learn a horizon from paired terminal feedback. It has no opponent identifier, predetermined optimal depth or fixed schedule for choosing a horizon. The caller defines a context containing only information available at the decision and supplies the maximum feasible remaining horizon.

1. Generate competing proposals using the current predictor. Within a pair, randomize their order, clone the same game and actor memories, and use common random draws. Continue one predesignated branch independently of its result. For a second training pass, use a frozen copy of the predictor's `Foresight::rollIn` to replace selected prior features with the model's own conditional predictions. Pass this sequence to `backward` while preserving the real observations and outcomes as targets. The teacher is detached. This tests recovery from forecast errors without training on the model's opinion of who should win.
2. Freeze the refitted world model. For each new prefix, sample one legal alternative horizon and play it against the one-step counterfactual. Keep the follow-up policy identical on both branches. Store terminal points from the same player's perspective with the baseline in column zero. `Horizon<I,H,L>::Trial::paired<A,R>` turns those R paired outcomes into a signed target. The context has I inputs. A hidden layer of H units combines that context, a learned embedding for each extra depth and normalized budget information. Its output estimates the change in terminal points over the one-step baseline.
3. Initialize the horizon model with `init(seed)`. Use a fresh `Adam` of size `count` for each training run. Feed shuffled batches to `learn`. Select a checkpoint on separate validation examples, then call `select(context,remaining)` before any future is simulated. This scores feasible depths cheaply, then the planner runs only the selected search. There is no bonus for choosing more computation. Exact gain ties retain the shortest horizon. A model that always selects one is a valid outcome.
4. `Imagination::race<L>` is a search for two-score races where the terminal test and payoff depend only on the score. The boundary type must be default constructible and copyable. It must implement `advance` as above. The caller clips to the number of decisive events the race still permits. The exact solver handles short searches. Longer searches keep probability mass separately by score and latest outcome, averaging recurrent beliefs in each group. Nonlinear updates after a merge are approximate. The number of evaluated states per proposal scales at most quadratically in the horizon. This is a structural optimization, not an extra learned stopping rule.
5. Set `valueAtOne=true` when comparing depths with a common backed-up match value and proposal scale. The historical one-step policy maximizes the immediate exchange instead. Compare both. Record the horizon actually used, the number of model evaluations and alternative decisions at the same history. Compare held-out complete matches across paired starts before attributing a gain to lookahead.

Tests cover the hidden-state gradients of the frozen-teacher fit, complete horizon-network derivatives, schedule and scoring isolation, exact shallow search, merged-history propagation, termination and a synthetic contextual budget task. The synthetic task checks the mechanics. Real game performance must be measured separately.

## Stopping inside an imagined future

Use `Stopping<Model,Hidden>` with a frozen `Foresight` predictor to decide separately after each hypothetical result. Give the race boundary a `progress()` method that returns two normalized scores. Its `advance(sign, payoff)` method must terminate within the supplied limit of at most 16 decisive events. Draws in live data can update the belief without advancing either score. The hypothetical tree models wins and losses.

1. For each candidate control, call `cache` with the true predecision belief, current score and a legal upper bound. This constructs an exact binary tree, including distinct histories that reach the same score. Trees can grow exponentially. Cache them for fitting only while the predictor and continuation rule stay frozen.
2. Initialize the gate with `init(seed)`. A gate sees the predicted child's hidden state, progress, latest imagined result, depth and local forecasts. It cannot inspect its descendants. The root always runs one step. Each nonterminal child backs up a mixture of its own match value and the expected value of continuing. A terminal outcome supplies the actual payoff.
3. `forward(tree,tape)` returns the soft value. For two cloned continuations, compare the value difference against the difference in realized terminal points. Call `backward` on each tape with its own loss derivative and accumulate into a separate parameter gradient. The optional final derivative charges for expected extra expansions, available in `tape[0].work`. Both children count toward computation. Their predicted probabilities weight value only. Use a fresh tape per concurrent call.
4. Validate with `forward(tree,tape,true)`. During play call `decide` to visit only open branches. A positive gate logit continues. A nonpositive logit stops. Pass a search configured for the same backed-up match objective, radius and proposal scale as training. Update the real belief only after observing the game.
5. `Trace` records nodes beyond the roots, the probability-weighted mean depth, maximum depth, and how often two eligible siblings disagree. To measure the effect of independent stops, enable the final argument of `decide` to average sibling logits before thresholding. This also changes work, so report node counts and the paired win difference together.

`Priority::assess` ranks paired interventions before their outcomes are available using action distance, round uncertainty and disagreement between short and long forecasts. These are heuristic weights. Use `allocate` to assign a fixed number of paired draws across a slate, honoring each case's capacity. Apply the counts to independent draws with shared randomness within each pair. Check an equal-count uniform baseline. Equal pair counts can still require different numbers of simulated events.

## Learning the value of one extra computation

`ValueOfThought<Gate>` trains a `Stopping` gate from the effect of searching on realized outcomes. Use it when a better prediction might leave the action unchanged.

1. Freeze the predictor and the reference gate. For a saved state, `sample` records the reachable nonterminal sites of the reference search. Each site is a proposal number and the binary path from that proposal, starting at 1 and appending a 0 for a loss or a 1 for a win. `force` changes exactly one decision, verifies its input and reruns the optimizer. The joint action is regenerated if an earlier probe changes. A terminal or unreachable site is inadmissible.
2. For a uniform sample, set attempts to one. With more attempts, the caller's predicate can prefer interventions that change the plan. If none qualifies the first sampled pair is retained. Make this choice before observing winners. Report the sampling rule since this changes the distribution. The reference plan supplies one of the two potential actions, avoiding a redundant search.
3. Clone the environment and all participant states. Play both actions from that point using shared draws within each pair and the same downstream policy. Compute the mean payoff of continuing minus stopping in units of terminal points in [0,1]. Exact duplicates may share one simulation only when the next internal state and all future inputs are identical too. The signed work difference is the change in total visited nodes, including downstream changes to the proposal.
4. Construct a `Trial` from the predecision features, soft reference probability, observed gap and net work. `gradient` adds the derivative of negative expected gain after computational cost, plus optional cross entropy to the reference probability. It returns the scaled loss. Accumulate into a separate gradient buffer with scale equal to the reciprocal batch size and update only the new gate. Neither outcome nor extra work is a live input.
5. For a gate above the planner, compare the original control with the entire search. Use features available before starting the search. Count the original work in both arms if the new player first calculates the original proposal. Validate by measuring the selected action's actual return, then play full independent games. A local improvement under a frozen reference can disappear when many decisions change at once.

Tests cover site addresses, forced siblings and descendants, stale inputs, joint-proposal regeneration, terminal states, paired credit signs, computational cost, numerical gradients and a synthetic learning problem.

## Iterative on-policy counterfactual learning

`OnPolicy<Width,Hidden,A>` is a shared action scorer. For each distinct complete action, supply an `Option` with A control values, Width predecision features and a frozen forecast in [0,1]. The network adds a residual to that forecast. Its output is a ranking score and can lie outside [0,1]. Include an explicit constant feature if you want a bias. A new head starts with zero residual. `best` retains the first proposal on ties.

1. Set an environment identifier covering the fixed model, action decoder and feature contract. Take a snapshot of the actor at the start of a cycle. Construct `Batch(actor, environment)`. Stamp each generated record with `actor.identity(environment)`. A host restoring saved records must verify that stamp, restore the original input and regenerate the option list before appending.
2. Play up to a decision with the snapshot. Compute the complete slate of executable controls. For an imagined branch planner, `Stopping::evaluate` scores one control with the same semantics as `decide`. Keep a common trace and node counter when evaluating several controls. Pick the actor's actual winner plus a distinct alternative sampled without using any realized outcome.
3. Clone the game and participant memories, randomize which arm plays the current control, and use matched randomness within each pair. Apply the intervention once and play both continuations with the same actor snapshot. Replan independently as observations diverge. Pass pairs of terminal points in [0,1] and the index of the actor arm to `Pair::target`. The target favors the alternative when positive. Keep zero effects.
4. Use `batch.append(actor, options, played, alternative, gap)`. It checks the checkpoint and its deterministic choice. `actor.update(batch, environment, schedule)` fits paired score differences by squared error over shuffled minibatches with fresh Adam state. A cycle can include multiple passes over a single snapshot. The result replaces the actor only after a successful fit. Training the changed actor again on the old batch requires explicit `replay`.
5. Freeze the resulting actor as the next snapshot. Play new prefixes and continuations, collect new pairs, fit and repeat. Count how often the updated winner was outside the two evaluated actions. Never assign an untested third action either arm's payoff. The next cycle must evaluate the new choices.

For a controlled comparison, keep a frozen data-generating policy on the same evolving training population, starts and optimizer schedule. Separately replay a single unchanging batch. Measure full matches on disjoint opponents and starts. A lower loss on a previous cycle cannot establish improvement in live play. The host owns cloning, rollout collection, environment identity, checkpoint storage and experimental splits.

For stability, retain the pre-update network and call `limitChange(before, slates, fraction)` on the fitted model before collecting more data. Pass complete candidate lists for the calibration positions, including alternatives that did not receive a measured payoff. The method tries the full step, then successively halves the weight displacement until the fraction of changed winning controls is within the limit. If no tested step qualifies it restores the prior weights and returns zero. This bounds changes on the given positions only. It does not guarantee that a change will help, or that the bound will hold on new states.

## Evolving recurrent circuits from scratch

`Evolving<I,H,O,Fan>` in [evolving.hpp](evolving.hpp) is a standalone policy with H interchangeable gated cells. Each incoming edge chooses a sensor or a cell's preceding value. Its coefficients contribute to a candidate and a write gate. A step reads the same old state for every cell, commits the new values together, and returns O logits. A cell can affect any output and can modulate another cell's future updates. Every call permits every state and action to change. The caller chooses when an episode begins, supplies observations and interprets the outputs. Keep the state across intermediate events. The optional final argument to `step` records write fractions in a separate buffer.

[League](league.hpp) trains policies by paired competition. Construct it with a population size, survivor count and seed. Each generation follows these steps.

1. Use `schedule(n)` for a positive multiple of the population size. The first n indices identify the first seat, the next n identify the second. Consecutive games swap seats. Use the same initial conditions within each pair and distinct state objects for the two players.
2. Run complete matches with `players()`. Pass one winning seat (0 or 1) per game to `score`. Save models indexed by `elite()` before reproduction. For an offline replay of an already recorded generation, call `restoreStandings` with all win counts in player order in place of scoring.
3. Call `reproduce()` to retain the winners and mutate their descendants. Mutations change both real coefficients and source indices. No earlier model, teammate labels, tactic assignments, timing objective or intermediate rewards are needed. Use the same standard library to replay distributions and shuffles from a seed.

The native checkpoint stores dimensions, weights and the graph with a checksum. It needs the same input order and action interpretation at deployment. It is a research format separate from a game NeuralNet asset. Measure the effect of removing feedback or changing memory on held-out episodes before attributing any function to particular cells. A diversity of gate values alone does not establish hierarchy.

## Multi-population self-play with learning inside a lifetime

[Islands](island.hpp) starts each population with a distinct random stream. It balances seat swaps, local play, cross-population games and meetings with frozen champions. History grows by one champion per population and generation. Archived players cannot be selected for updates. This training API expects an environment that can replay a prefix under matched randomness.

* Construct `Islands<Policy>` with population count, even population size, survivors per population and a seed. Supply a positive multiple of four times the active count to `schedule`. Each returned pair indexes `players()` in seat order. Simulate consecutive entries as seat swaps. Save indices across scoring, since the player vector can grow.
* Send the primary winners to `score` or `halfPoints`. Both accept seat indices 0 and 1. The latter also accepts 2 for a draw and gives 2, 1 or 0 points. Alternative continuations must stay out of standings. The archive snapshots are made before training.
* Use `elite()` and `train(id)` for the survivors, then `reproduce(true)` to retain an unchanged copy of each island's champion and generate the other children from updated parents. With `false`, all inherited parameters include the updates. Copy any external prediction heads according to `lineage()`, using the corresponding pre-update head for any unchanged champion.

[Opportunity](opportunity.hpp) estimates which sampling choices have often changed the winner. Weights combine a decaying estimate of the second moment of the change probability with a uniform exploration share. Keep separate estimators for each sampling dimension. Call `observe` once per proposed intervention, including those never reached, and `age` when the policy changes. This sampling heuristic measures sensitivity. It does not establish which choice is better. [SingleChange](opportunity.hpp) validates a one-category intervention and returns absolute logit indices and a signed winner difference. Check the simulator state, inputs, recurrent states and random streams separately.

[EvolvingFit](evolving_fit.hpp) differentiates both objectives through the same sparse recurrent graph. Pass a `Sample` with contiguous observations and one-hot actions for each categorical head, the recurrent state immediately before the first sample, and the next observation. A signed preference compares two logits on the final tick. Zero omits that comparison. The auxiliary decoder uses state, actions and lag to predict changes in observations. Offset zero skips prediction for terminal examples. A positive integer offset up to the window length compares all available targets at that lag. Only the decoder sees this offset.

Call `add` for each snippet under unchanged weights. Then call `apply` once to bound the L2 update of each objective separately and clear accumulated gradients. The three step limits are for action preference, self-supervision on the recurrent graph, and the auxiliary head. Zero disables a stream. Use `loss` for scoring without accumulation. Never carry a gradient across a mutation or a change of parent. The decoder is only needed during training and analysis. The policy itself has no added decision interval, tactical labels or decoder dependency.

## Competitive validation for counterfactual policy changes

[competitive.hpp](competitive.hpp) separates proposing a readout update from accepting it. The host owns the simulation. Use one bank of training opponents, different opponents and keys for choosing step size, and a fresh paired validation set whose outcomes cannot influence the proposal.

1. Run the incumbent twice with identical initial states and random streams. Override one sampled categorical command in just one branch, then continue both with the same frozen policy. Verify that both reached the same prefix, activation vector and raw choice scores, and that only the selected command differed. Keep draws as one half-point, wins as two and losses as zero.
2. Pass the shared features, scores, command bounds, indices and terminal half-points to `CounterfactualReadout<H,O>::learn`. The pairwise logistic gradient favors the better outcome. A tie contributes nothing. The feature-major readout includes untouched output columns such as the critic. Generate candidate copies with `propose`. A zero-information batch cannot produce a step.
3. Use `Competitive::compare` on development starts to select a single candidate. Freeze it before opening the promotion set. Use a `Competitive::Gate` with a fixed attempt count and risk budget. Mark training and screening keys with `exclude`. Use distinct candidate and incumbent identities derived from their actual weights.
4. Give `challenge` aligned, complete matches as seen by the policy being tested. Both seats are required per independent key. A key includes one layout and opponent. The gate rejects stale identities, reused starts and partial fixtures. Replace the incumbent only on an accepted verdict, and verify the resulting identity with `current()`. The caller is responsible for content hashes, random-stream parity, selection and storage of the weights. Keep the gate alive across attempts for a given budget.

The verdict requires an increase in terminal match points and a one-sided probability at most the risk budget divided by the planned number of proposals. The exact sign-flip calculation assumes independence between keys and label exchangeability within a key under the null. It flips both seats together. This protects a promotion decision on the tested distribution. Generalization still needs an untouched evaluation roster. The dynamic program is intended for panels of hundreds of independent starts.

The gate can also score a model trained by another optimizer. Keep skill development separately from deployment selection when a binary score has a floor, so that a failed proposal does not erase a potentially useful training branch.

## Training against a population without losing earlier abilities

[Ecosystem](ecosystem.hpp) is an environment-independent scheduler. Assign each independently initialized lineage a stable integer ID. Submit one complete wave of immutable snapshots with `publish`. A snapshot supplies its family, a strictly increasing checkpoint ID, and a fixed array of skill measurements, all oriented so higher is better. Only change the population after every learner has finished the preceding wave. A single-family population is supported for control experiments.

`schedule(learner, selfPairs, repeats, rng)` returns consecutive seat swaps. For each repeat the learner faces one contemporary and one retained policy from each family, including its own. Use identical initial conditions for both seats in a pair. When the source is Self, update both seats from the current learner. Otherwise freeze the opponent and mask its loss. The caller owns the actual weights, training rule, and parallel simulator.

[SkillArchive](skill_archive.hpp) keeps one leader per family per skill, independently of its win rate. Measure checkpoints on a common panel. A tie retains the earliest checkpoint. The same checkpoint can lead multiple skills and gets one ticket in the sample pool. When scheduling a specialist, an earlier leader is preferred if the latest model already occupies another slot. Preserve the underlying checkpoint files independently of promotion and keep the history of measurements for replay.

## Promotion across multiple opponent families

[FamilyGate](family_gate.hpp) extends paired validation with a fixed set of external-to-training family IDs. Use one immutable opponent per family within a test, and put its family ID in `Competitive::Match::opponent`. Use a distinct starting key for each layout and opponent pairing, with both seats under that key. Reserve equal exposure per family. Keep fitting, proposal ranking, promotion and final evaluation on separate fixtures. The caller must ensure genuine independence of opponents and weights.

A promotion needs a positive pooled gain and the same corrected significance check as the single-panel gate. It must also improve against a strict majority of registered families and regress against none. The per-family checks constrain the observed direction of change. They are not separate claims of statistical significance. A veto still consumes an attempt and reserves the keys. Only the top-level verdict may authorize promotion. Review `byFamily`, `pooledPass`, `improved` and `regressed` for the decision details. An easy panel where every model wins every game cannot distinguish improvements. Keep a separate, more demanding evaluation set.

## Learning an update alongside a frozen policy

[PolicyBlend](policy_blend.hpp) lets a learner vary the contribution of a frozen reference for each categorical action. The host owns the two networks and their recurrent states. Initialize the proposal as a copy of the reference and zero the final layer for the gate logits. Both networks then choose the original policy distribution at initialization.

1. Run both policies on the same observations and actual previous commands. Keep their recurrent states separate. Generate one gate logit from the trainable network per category group.
2. Call `PolicyBlend::forward` on each group, retaining the returned gate. The new logits equal the original logits plus the sigmoid gate times the difference between proposal and original logits. Sample from the resulting distribution. Keep both raw inputs for backpropagation.
3. Compute the loss gradient with respect to the blended logits. Optionally call `regularize` to add the gradient of the forward KL divergence from the reference to the blend. Both inputs to this call must include any common sampling bias. Keep the gradient buffer separate. It returns the unscaled divergence in nats.
4. Pass that gradient to `backward`. Send the output gradient and the returned scalar gate derivative through the proposal's action and gate heads. The reference must never be updated. Exact in-place buffer reuse is supported by forward and backward when the original scores are otherwise available.
5. Use a separate `DivergencePenalty` per group. Start with a positive target and weight. Read `weight()` for the next batch. Call `observe` with the mean divergence on learner rows at a chosen sampling frequency. The coefficient increases for above-target drift and decreases for below-target drift. A single observation changes it by at most a factor of 1.5. The coefficient stays between 0.001 and 8.

The gate is learned through the policy loss. The penalty feedback rule and target are supplied by the trainer. Average divergence on visited states cannot guarantee retained wins or bound the effect of repeated actions. Compare with the frozen parent, plain training and constant gates on independent starts. For inference preserve the complete frozen and trainable models, the grouping and the gate mapping together.

Use `Competitive::select` when several updates are ready at the same time, for example a plain continuation and a protected continuation. Supply each policy's full outcomes on one identical panel, the parent outcomes and a minimum number of paired starts. Freeze every proposal and the tie preference order before drawing the panel. The method divides the one-sided risk budget by the number of alternatives. Only candidates with a positive gain and a passing paired test compete for selection. The highest scoring one wins, with ties going to the earlier entry. An empty winner retains the parent. Only the selected verdict has its accepted flag set. Reserve new keys for each new decision and account separately for repeated decisions. For sequential challenges with identity and start tracking, use `Competitive::Gate` instead.

## Learning when to use an update

[UpdateGate](update_gate.hpp) fits a small, regularized binary classifier to paired terminal outcomes. Use it with two frozen policies and contexts that are available to the deciding player at the instant of disagreement. It learns a conditional preference for a concrete update. A deployment decision about replacing the entire network still needs independent games.

1. Roll out the parent and proposal on the same observations, including their own recurrent states and the commands that actually ran. Pair their random draws. At a disagreement, capture the pre-action input once, then simulate four continuations under matched randomness. Check that all branches share the same state before the intervention. Repeating the same intervention must reproduce the outcomes.
2. Store each comparison as `UpdateGate<D>::Fork`. Use terminal scores of 0 for a loss, 1 for a draw and 2 for a win. Both branches use their own resulting trajectory after the choice.

| Outcome index | Command at the fork | Controller after the fork |
|---|---|---|
| 0 | Parent | Parent |
| 1 | Proposal | Parent |
| 2 | Parent | Proposal |
| 3 | Proposal | Proposal |

3. Split by original starts before making examples. `comparisons(forks, Target::Action)` pairs 0 with 1 and 2 with 3. Each pair measures one command while holding the continuation policy constant. `Target::Remainder` pairs 0 with 3 and measures a change lasting until termination. These comparisons share starts. Keep those starts together in uncertainty estimates.
4. Pass the training examples and a finite positive L2 coefficient to `fit`. Each fit starts at zero. The optimizer minimizes mean weighted logistic loss plus half the coefficient times the squared norm of the weights and intercept. Loss weights are the absolute difference in outcome points. Ties add no training signal. Wholly tied or empty data give a zero readout. Feature scaling belongs to the caller.
5. Use the proposal for a strictly positive `logit(input)` and the parent otherwise. A positive score predicts a preference among outcome-changing trials. It is not the probability of a match win. Record disagreement and routing rates. Evaluate the complete policy against the parent, the proposal and a random switch with the fitted proposal frequency. Applying the classifier on every disagreement changes future states and can perform differently from either training contrast.

Preserve the policy pair, normalization and feature order with the classifier. Bind the parameters to their exact parent and proposal weights. Refit when either changes. Reserve unseen opponents and starts to measure retention independently of the gate's training accuracy.

## Iterating from the policy that actually plays

[PolicyIteration](policy_iteration.hpp) keeps a counterfactual action gate and learns from disagreements reached by that gate's current behavior. Use one instance per frozen parent, proposal and feature definition. Give the constructor an identity covering both weight files and the experiment context. Initially the zero classifier chooses the parent on ties.

1. Call `begin()` and freeze `current()` before collecting any results. Play the current gate up to the sampled intervention. Capture features before acting, pair the random draws and change one action in the cloned game. Resume the same gate in both branches on the very next decision. Keep each branch's own state, executed commands and recurrent feedback.
2. Add both seats of every independent starting key to the batch. Report outcomes as 0, 1 or 2 half-points. If the game ended before a disagreement, give both branches the same terminal result and set `reached` to false.
3. Call `advance` with the batch and a positive regularization strength. It checks the policy stamp, rejects reused starts and fits only the new data. Its statistics describe choices made before fitting. Successive informative fits are combined by an equal-weight average of their logits. Uninformative batches consume their keys but leave the policy unchanged.
4. Refresh the experience immediately. Never relabel a rollout generated by an older controller as current. Keep a separate frozen-controller experiment with matching starts, update count and simulation budget. Measure the resulting controllers on disjoint full matches. The host owns pairing, rollout correctness, storage and evaluation.

## Learning edits to a single action readout

[LearnedUpdate](learned_update.hpp) turns paired outcomes into a change in the action weights. The fitted readout can run by itself. The host supplies the current hidden activations, the signed difference between the proposal and parent one-hot commands, the two terminal half-point scores, and the starting key. Include both seats under the same key. Each example compares one joint decision. At every other step let the currently edited network control both trajectories.

Pass `fit` a hidden-major ordinary readout delta computed independently of these outcome labels, the count of leading action columns eligible to change, L2 strength and a maximum Euclidean step length. The editor learns coefficients for four unit directions. One follows the ordinary training change. Three use outcome-weighted differences between commands, with raw, root-sum-square normalized and sign scaling. The direction family and norm limit are design choices. The coefficients, including their signs, are fitted from experience.

Each starting key belongs to one of three folds. Form directions from the other folds and score the held-out example's change in preference under each direction. Fit the coefficients on those scores and mirrored pairs. Mirroring removes the intercept as a shortcut and adds no independent observations. Rebuild the directions on all decisive examples and cap the combined edit. Inspect the returned fold counts, coefficients and norms. The remaining readout columns receive exact zero deltas. Hidden parameters are outside this operation.

Apply the delta to a copy of the current model. Collect fresh paired examples with the resulting model for another step. Preserve the original, and test both on independent matches. Small weight changes, held-out action preferences and an unmodified encoder cannot guarantee retention of a previous skill.

## Repeated counterfactual comparisons

[ReplayEvidence](replay_evidence.hpp) estimates the value of an intervention under several matched possible futures. It learns a separate measure of repeatability for a single decision, a segment and the remainder of play. The simulator supplies the segment boundary. A branch can sample a fresh action at every step. These scopes do not change the actor's clock.

1. Snapshot the current policy, its opponent and both recurrent states at a disagreement. Keep the initial alternatives fixed. Run two pilot pairs in each position. Use the same world and future random numbers within each pair and independent future streams between draws. Include equal scores. A draw ID in `PairedOutcomes::add` must be unique within a position and below 64. Use 0, 1 and 2 half-points for loss, draw and victory.
2. Build `ReplayPilot` rows for reached starts. Give both seats of a key the same key ID. Fit `ReplayEvidence` on pilots. Allocate a separate confirmation budget with `allocate` using only pilot scores. The allocator starts at a per-position floor and assigns remaining draws by estimated marginal reduction in variance, weighted by plausible effect size. Run it separately per stratum when opponent exposure must be fixed. Retain an equal-budget uniform control.
3. Collect confirmations on unused draw IDs and call `estimate`. Use `expectedScores()` to inspect both sample means in current-side and proposal order. The raw estimate is the mean proposal score minus the mean current-side score. The reliability multiplies that estimate by a number from zero to one. It is a shrinkage factor, not a calibrated probability of winning. Unobserved or unstable scopes may get zero credit.
4. Give `sequenceCredit` a span of paths sampled from the pilots and the signed effect. Supply actual disagreement features from both branches in equal numbers of paths. Each path receives equal total credit and splits it among its samples. Sampling uniformly along the sequence bounds storage without giving long games extra weight. Whole-path comparisons measure a policy intervention. They cannot establish the causal contribution of any one sampled action.
5. For the learned readout, pass the absolute credit share as `LearnedUpdate::Example::weight` and encode the preferred side with scores 2 and 0. Group samples and both seats by key in the same fold. For `PolicyIteration`, aggregate path features into one weighted mean input per seat, with the absolute estimated effect as `UpdateGate::Example::weight`. Keep a real unreached pair inert. Recompute all estimates with fresh experience after updating the policy.

The estimator uses the average product of *different* pilot differences to estimate the mean squared true effect. Only other key folds (`key % 3`) contribute to this estimate. Negative estimates of this nonnegative quantity are clipped to zero. The variance estimate pools the confirmation residuals with two degrees of freedom of pilot variance from those other folds. For signal second moment S, variance V and confirmation count n, reliability is S / (S + V / n) when S is positive. This estimates a linear shrinkage rule toward zero, and assumes independent, exchangeable draws conditional on the position. There is no inference-time replay requirement.

Both fitters accept relative weights in [0, 1] with default 1. Zero weight excludes a preference. A common rescaling of all weights does not reduce a normalized classifier's confidence. Use a separate step cap to limit overall parameter movement, for example the ordinary cap times the ratio of total absolute shrunken effect to total absolute raw effect. With no signal, skip the edit. Keep validation games and an additional confirmation stream separate from all fitting and allocation. Measure held-out error against predicting zero, fixed allocation, and a state-independent baseline, then measure actual victories. A lower prediction error alone cannot establish a better policy.

### Learning the value of additional trials

[LearnedReplayBudget](learned_replay_budget.hpp) is an optional experimental alternative to the fixed priority rule. It learns expected usefulness by scope, absolute pilot mean and pilot variance. It sees no commands or game features. Use separate calibration games and keep the calibration data out of the final evaluation.

1. For each calibration position, record exactly two pilots and several more independent matched outcomes. Pass the latter as individual single-draw `PairedOutcomes` objects to `observe`. All draw IDs must be distinct at this position. The number of extra outcomes must exceed the maximum confirmation count.
2. Choose `Objective::Decision` to value selecting the proposal when its estimated effect is positive. Each subset of a given size makes a choice and its complement supplies the score difference. A histogram of signed sums computes the average over all such splits. Choose `Objective::Precision` to minimize estimated squared error of the unweighted paired mean. These objectives can favor different allocations.
3. Call `allocate` with new two-draw pilots and a fixed budget of additional confirmations. The default range is two to eight. For a block of 32 reached positions and an average of four confirmations each, the argument is 128 and the overall cost including pilots is 192 matched pairs. Keep new confirmation draws separate from pilots and use them for the actual policy update.

Each conditional curve is pooled toward the scope average with a configurable prior mass. A scope without examples gets an even allocation. Counts are optimized jointly because decision value can decrease for some additional samples. For N positions, B confirmations and cap M, the dynamic program takes O(N × (B − 2N + 1) × M) time and O(N × (B − 2N + 1)) space. Use small independent strata. Calibration costs and held-out comparisons with a uniform budget should be reported separately. The estimated value assumes exchangeable draws and a stable relationship between pilots and subsequent outcomes.

### Projecting a two-policy switch into a single readout

[RoutedMarginals](routed_marginals.hpp) computes soft training targets for an actor with categorical heads. Supply each policy's normalized probabilities, the head boundaries, the linear weights on the difference between the two sampled action indicators and the rest of the gate logit. Each head must use the same action order for both policies. Include any prior-action bias when computing the distributions.

The two proposals share a quantile within each head. The gate selects the entire proposal when its score is strictly positive. The routine integrates each head over all intervals of its quantile where both actions are fixed. Independent samples of the remaining heads account for their influence on the gate. Their randomness comes from the caller. For example, `RoutedMarginals<3, 7, 64>` can handle three heads of sizes 2, 3 and 2 with boundaries `{0, 2, 5, 7}` and 64 vectors of three quantiles each. The [test](routed_marginals_test.cpp) compares the output against exhaustive enumeration.

These are estimates of the separate action probabilities. A single model fit to them may lose dependencies between heads, memories and decisions. Hold out complete games when measuring approximation error. Evaluate the student under its own recurrent feedback and compare with an equally trained independent mixture. A faithful projection can preserve a bad teacher's mistakes.

## Practice environments and opponent selection

[ArenaStarts](arena_starts.hpp) draws two placements at a requested distance in a rectangular arena. Supply the world bounds, axis-aligned obstacles and a positive clearance for the player. Every obstacle blocks movement. Set `opaque` only for obstacles that also block the sight line. The segment checks include grazing contact. This is a conservative square clearance, so the sampler can reject some physically legal placements. Pass a predicate to restrict both points to a reachable region. For example, build a connected grid from a regular spawn with `free` and `traversable`, then check that a free segment connects each candidate to that region. An empty optional means the attempt budget ran out. Keep failed draws explicit. A line of sight between points does not guarantee an observation through a player's view cone.

[PracticeLeague](practice_league.hpp) samples training partners from a fixed roster. It accepts a complete panel of `Competitive::Match` results in half-points from the learner's perspective. Use an integer situation index as the layout, beginning at zero. Every opponent and situation must have the same number of keys, at least two, with both seats for each. Record the same keys at each measurement. Freeze the opposing models and evaluation setup across panels. Keep validation and test fixtures out of this process.

Call `observe(step, games)` in order. Use `schedule(wave, slots, coverage, adaptive)` once per training wave. Each protected slot advances the rotation by one opponent. The remaining slots use the rotation in the control condition. With adaptation, the scheduler ranks the remaining opponents by the sum of priorities over situations. Each priority combines the variance of a smoothed win probability with the largest decline from any earlier panel, discounted by one paired standard error. Inspect `measurements()` to see those terms. The score is a sampling heuristic and does not certify a regression. Each opponent appears at most once per schedule.

The caller controls how to distribute these opponents across batches. A training host can keep additional slots for live self-play, earlier versions of the learner and contemporaries. Freeze the roster for a wave, put the learner in both seats on paired starts, mask the other actors' losses and normalize by the number of learning actions. Keep optimizer moments with their owner. These tools supply neither tactics nor features at inference. Compare the updated actor with its saved starting policy against independent opponents and on normal openings before accepting it.

## Retention across opponent families

[RetentionScreen](retention_screen.hpp) compares a frozen parent to a fixed list of candidate policies on a reserved panel. Use it when evaluation games share random starts across opponents, maps or several saved versions of one opponent. Provide each opposing checkpoint with a distinct ID, its lineage as a family and a group containing that family. For example, a cohort of archived opponents and one of new opponents can have different group IDs.

Each supplied start and layout must include every opponent and both seats. Use the same key for every match sharing a source of randomness. Assign distinct keys to independent starts. A family gets the same total weight regardless of how many of its checkpoints are in the roster. Return values in `Scores` are weighted half-points. Its `delta()` is the signed difference as a fraction of attainable points. A change of 0.05 means five percentage points.

Call `select` once with the parent games, all candidates in tie preference order, the minimum number of distinct keys, a per-family loss tolerance and the overall one-sided risk. The test assumes exchangeable signs under the null. It uses one sign per key, including all layouts, seats and opponents that share the key. The cutoff divides the risk by the number of supplied candidates. An update must also have positive aggregate gain, avoid regression in every group and satisfy the family tolerance. An empty `best` keeps the parent. The tolerance is an observed performance check. An accepted candidate can still regress on held-out data. Keep final evaluation games separate.

[Competitive::clusterTail](competitive.hpp) computes the inclusive upper probability of the observed signed sum. It removes zeros, divides integer scores by their greatest common divisor and convolves the distribution up to the observed negative mass. Use integer units with a small total mass. The [test](retention_screen_test.cpp) compares the result with exhaustive enumeration.

## Choosing opponents from current and past players

[AdversaryArchive](adversary_archive.hpp) combines two kinds of training match. Each learner plays the current peers in its population and a fixed set of independent practice partners. Pass the resulting score fractions to `publish` in a complete wave with a strictly increasing step number. Use the learner's perspective throughout. The diagonal entry in the peer matrix is ignored in selection and should be a finite fraction like the other entries.

For each learner, `choose` returns its strongest current head-to-head counter, a different peer lineage's best historical policy against the fixed partner giving the learner the most trouble, and the learner's own highest recorded mean against the fixed partners. The host owns the immutable policies. Stable fixed opponents and comparable fixtures matter because the archive compares performances across time. Keep the final test opponents and selection matches separate. The returned opponents are for practice only. See the [unit test](adversary_archive_test.cpp) for how a previously useful opponent can remain available after a later regression.

### Separating uncertainty from regression

[RecoverySlot](recovery_slot.hpp) builds two controlled alternatives from an observed practice panel. The first ranks flexible places by summed uncertainty alone. The second reserves one flexible place for the largest positive discounted decline in any single situation. A partner already receiving guaranteed exposure cannot displace another. If the uncertainty ranking already included the partner, leave its position unchanged. This keeps a change in membership separate from changes in fixture order. Both alternatives preserve the rotation of the guaranteed places.

Use `RecoverySlot::choose(league, wave, slots, coverage)` after a complete training-only probe. Inspect `uncertain`, `recovery`, `priority` and `decline`. To evaluate the treatment, train each alternative on its own subsequent observations. Comparing the rankings on frozen scores can explain the allocation but cannot measure the resulting player.

## Simultaneous self-play and cross-play

[LiveLeague](live_league.hpp) maps contiguous logical training rows to physical seats in parallel games. All policies learn at once. Each policy keeps its own parameters, optimizer, history, value and gradient. The host gathers observations from the physical seats, writes commands back to those seats and gathers rewards from the same seats. It accumulates gradients in each policy's logical rows. The host can retain its single-player training path as a correctness reference.

Call `arrange(players, pairedBlocks, width, visits, rng)`. A paired block contains two groups of `width` games. They reverse seats at the same opening ID. Use independent action draws per logical seat so that self-play does not duplicate a trajectory. Each other policy appears in exactly `visits` paired blocks per side. Remaining blocks use self-play. No decisions about game behavior or action duration are made here.

For example, six learners, eight paired blocks, width 32 and one visit give 3,072 games. Each policy learns on 1,024 seats. It faces itself on 384 seats and each other policy on 128 seats. Using zero visits gives a matched self-play control with the same per-policy training budget. [The test](live_league_test.cpp) checks permutations, reversed matchups, counts and reproducible sampling.
