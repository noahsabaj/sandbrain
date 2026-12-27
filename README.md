# s&brain

Neural networks for [s&box](https://sbox.game) games, in plain C# with nothing to install.

- **Playtesters.** Point it at your game and get a report of what's broken, where people get stuck and
  what nobody ever finds. There's nothing to add to your game first.
- **Opponents.** The same trained players work as bots inside the game.
- **Things that learn while you play.** A creature that works out where you like to hide, or a double
  that moves the way you do.

**Players learn in your real game.** There's no copy of the rules to write and nothing to keep in step
with it. s&brain starts your game several times without a window, runs it as fast as it will go, and
learns from what happens. Physics, pathfinding, other people's code: whatever is in the game is
what they learn.

## Playtest a game

    dotnet run -c Release --project Playtest -- ../my_game minutes=10

It copies your game, puts a tester in the copy, and plays it over and over without a window, pressing the
same buttons a person would. Your game isn't changed. The report has a map of everywhere players went, and:

- **Broken:** errors in your code with the line they came from, places players get stuck, places they fall
  out of the world, controls that stop working, and pits with no way out.
- **Worth a look:** rooms with no way in, and places players kept heading for but never reached.
- **Never found:** parts of the level nobody got to, and states that never came up, such as an ending
  nobody reached.
- **How far plays get:** how many plays saw each thing happen, and how long it took them.

It notices what happens by watching your components' public properties, so a `State` or `Score` that other
code can read is one it can report on.

The tester finds its own way about and does what prompts like "Hold E" say, and that's enough to see most of a
game. It doesn't use a network. One that learned as it played, and went looking for whatever surprised it, found no more in six
side-by-side runs of up to ten minutes.

[`Playtest/Faulty`](Playtest/Faulty) is a small game with seven things wrong with it on purpose, and one that
was a mistake until the playtester found it. Open it in the s&box editor once so that it's compiled, then see
whether they're all found:

    dotnet run -c Release --project Playtest -- Playtest/Faulty minutes=2 play=120

| | |
|---|---|
| `minutes=10` | How long to play for |
| `play=240` | The longest one play can be, in seconds of game time |
| `scene=` | Play a scene that isn't the one the game starts with. Name several with commas between them, or say `all` to go on to every scene that players find a way to. Each gets this many minutes, and a report of its own |
| `player=` | The name of the player's object or component, if it can't tell |
| `report=` | Where to put the report |

`games=`, `frame=` and `engine=` work as they do [below](#options).

**What it can't do:** it can't see, so it won't notice anything that only looks or sounds wrong. It can't
click on menus, so if your game starts with one, use `scene=` to start past it. It plays alone, and it
knows games where you walk around best. In a very big level it only knows its way round the 26,000 m² or so nearest
the start, so `scene=all` won't find doors further off than that.

## Teach a player

Describe them with one component. What can they see, what can they do, and what's good?

    public sealed class Runner : LearnedPlayer
    {
        public override Parts Choices => [("walk", 5), ("jump", 2)];    // one of five directions, and whether to jump

        protected override void Look( Senses see )
        {
            see.Add( "me", WorldPosition );
            see.Add( "coin", Coin.WorldPosition - WorldPosition );
            see.Add( "on the ground", Controller.IsOnGround );
        }

        protected override void Act( ReadOnlySpan<byte> chosen )
        {
            Walk( chosen[0] );
            if ( chosen[1] == 1 ) Jump();
        }

        public void GotCoin() { Reward( 1f ); RoundOver(); }
        public void Fell()    { Reward( -1f ); RoundOver(); }
    }

Your game has to be able to start its next round by itself. `Practice.IsOn` says when nobody's there to
press a button. Then:

    ./install.sh ../my_game
    dotnet run -c Release --project Practice -- ../my_game minutes=10

It prints how they're getting on, and when it's done it leaves the network in `Code/Sandbrain/Brains` in your
game. The same component plays with it from then on, and its `Skill` property makes it worse on purpose. If you
change the game, practise again. It starts afresh each time unless you say `resume=true`, and keeps the last network beside
the new one as a hidden file, in case that was better.

The names are for telling you what's wrong. A network remembers what it was taught to see and decide, and if that's
changed since, the game says what's different instead of letting it play badly. Change `Rules` when the game's rules have changed
so much that everybody has to be trained again.

### What a network says about itself

Each network is one file, and it says everything about itself:

    dotnet run -c Release --project Practice -- ../my_game/Code/Sandbrain/Brains/Striker.safetensors

    Striker 1.0 (2b7eaa6e841a)
      sees       me 6, ball 9, ready to kick 1, team 6, opponents 12, which is 34 numbers
      decides    run 9, kick 2
      thinks     hidden layers of 64 and 64, a memory of 0 and 0 pages of notes
      taught     with s&brain 0.5.0, decisions 237668, seed 23188974, on 2026-12-23 22:00 UTC, settings rate 0.001, ...
      results    reward a round 0.117, goals a round 0.321

- **The version** goes up by a whole number when what it sees, what it decides or the rules have changed, so the one before
  can't take its place, and by a tenth each time it's taught more.
- **The id** is worked out from the network itself. Two that think differently, or were taught to see or decide something else, have different ones.
  Write `net.Id` in a recording and you'll always know who somebody was playing against. A file that's been changed or damaged in any way won't load.
- **The results** are whatever your game's `Practice.Note`s came to, or your own tests if you teach it yourself.

In the game, `Brains.All` lists what they all say, and `Brains.Find( name )` gets one. s&box puts the files in your game by itself
when it's published or exported. They can come from anywhere else too, such as a download while the game's running:
`NeuralNet.Load( bytes )`. The layout is safetensors, which other programs can read.

### Or try the one that's here

[`Football/`](Football) is two-a-side football, in two files, where everything is physics. There was no
simple way to copy it, so its players learned in the real thing. After six minutes they beat a team
that plays almost at random by 34 goals to 4 in 72 minutes of play. To teach them again:

    ./install.sh Football
    dotnet run -c Release --project Practice -- Football minutes=6 frame=0.1

Open it in the s&box editor once first, so that it's compiled, and again afterwards to watch them.

### Give them senses

`Look` can add anything you like, but you don't have to work out what matters. Give them eyes, ears and
skin, and they'll learn what to make of it:

    readonly Eyes eyes = new() { Kinds = ["enemy", "door"] };       // tags they can tell apart
    readonly Ears ears = new() { Kinds = ["footstep"] };
    readonly Skin skin = new();

    protected override void Look( Senses see )
    {
        eyes.Look( see, Scene, head, GameObject );
        ears.Listen( see, Scene, head, GameObject );
        skin.Feel( see, Scene, WorldTransform, velocity, GameObject );
    }

- **`Eyes`** see a coarse picture, finest straight ahead: how near things are, and what kind they are. They
  can't see behind them or through walls. It works without graphics. Walls that don't move should have `Static` ticked on
  their colliders, because then looking around costs next to nothing. It's right to within about 8 units, or 24 in a very big level.
- **`Ears`** hear which direction a noise came from and how loud it was, and it's quieter through walls. Tell
  them about noises with `Noises.Make( Scene, position, loudness, "footstep", by: GameObject )`.
- **`Skin`** feels what's pressing against each side, the ground, and knocks.

The same senses do for any game, and players can be fooled by the things that would fool a person.

### Give them a memory

    public override int Memory => 64;

Without one, players only ever react to what's in front of them, and someone who steps behind a door has
stopped existing. With one, they carry some numbers from each decision to the next until the round ends, and
learn what's worth keeping in them. It's more to learn, so leave it at 0 if everything they need is always in
view.

    public override int Notes => 4;

`Notes` are for facts that change, such as which door is locked or who has the key. Each is a page where players
learn to write things down, look them up, and replace what's out of date. They take more memory (256 numbers for
each page) and a little longer to think. They can be used with a `Memory` or instead of one.

### Or have them think some other way

    public override Plan Thinks( int sees, int decides )
    {
        var plan = new Plan( sees, "three turns round the same loop" );
        var x = plan.Layer( plan.Seen, 64 );
        Block? loop = null;
        for ( var turn = 0; turn < 3; turn++ )
        {
            var made = plan.Layer( plan.Norm( x ), 64, like: loop );      // the same weights every time
            loop ??= made;
            x = plan.Add( x, plan.Tanh( made ) );
        }
        plan.Layer( x, decides );
        return plan;
    }

A `Plan` is how a network thinks, step by step: layers, adding, multiplying, gates, softmax, and remembering things from one decision
to the next. Write it once, and players think by it, practice teaches by it, and it's kept in the network's file. `Plan.Usual` is
what they do if you don't say.

### Learning when to remember

`Temporal` builds ordinary `Plan` objects. Try the same observations, opponents and training budget with a plain recurrent control.

| Constructor | Which state can change on a decision |
|---|---|
| `Feedback` | One memory feeds the next hidden layer as well as its own gate. All channels can update on every decision. |
| `Adaptive` | A second memory receives the updated first memory. Its learned gate can be shared across channels with `joint: true`. The previous second memory can influence the first. |
| `Clocked` | Append a pulse input of 0 or 1. The second memory changes only on 1. With `feedback: true`, a learned gate also controls how far it moves. |
| `Conditioned` | The last input channels reach both the encoder and the output layer. The caller supplies them. |

The first argument to `Clocked` excludes the pulse. `Conditioned` counts all inputs. A long retention time alone does not establish that a player learned a useful strategy. Change the memory at a fixed observation and compare what the player does and how often it wins.

`Temporal.Actions(net, n)` keeps the first `n` groups when later groups are auxiliary predictions in an independent final layer. The resulting model has a different output schema. Keep the original model for resuming training. `Temporal.SelectOutputs(source, outputs, rows)` keeps the specified logit rows in the requested order. This allows a network that predicts a large next state to deploy only its conditional scores.

Both graphics backends share identical generated programs within one device. The source comparison includes the workgroup shape and exact-math setting. Up to 4 MiB of comparison data is retained per device.

### Comparing several possible actions

Allocate a single `Alternatives` for each active player. Call `Begin( thinker )`, edit the branch inputs, and use `Sample( random, temperature )` to share the control draws across proposals. `Explore` can give nonbaseline proposals an independent random stream. Inspect each `Choice` and `ScoresOf` before calling `Commit( index, thinker, actions )`. Only that branch writes to the original thinker. The game supplies the scoring method.

### Training predictors

Use `BatchLearner` with a stateless network and pre-scaled examples. Fill contiguous rows in `Input`, run `Predict( rows )`, put per-example loss derivatives in `OutputGradient`, then call `Update( rate )`. The trainer averages once over the rows. `Snapshot()` returns a network for the ordinary runtime. To resume training, keep the exact weights and Adam state with `Keep()` and restore them with `BatchLearner.Resume( bytes, capacity )` before creating any device batches. For a linear fit, add feature and target batches with `Ridge.Add` and call `Fit( penalty )`. Add a constant feature for an intercept. It is regularized too.

Custom on-card trainers can call `OnCard( players, sampling: true )` and `Collect` on frozen policies. Set `SaveContexts` before the first step. Borrowed arrays can be read after completion and should be consumed before the next run. Context snapshots are taken at stretch starts. Each player has an additional final row for bootstrapping.

- `Enabled` uses the layout of `Chosen`. A zero for an action group excludes it from recorded log probability, entropy and gradient. The simulator still receives the sampled control. Use this only if it is ignored in that state.
- `PolicyBonus` adds one value per rollout row to the policy advantage, leaving critic targets intact. A bonus must include its own intended temporal credit.
- `Trace` defaults to 0.95. `Continuation` defaults to zero. Positive continuation already includes the discount and only pays the next value when a segment ends without an episode reset. The trace stops at that boundary.
- `DrawGroup` shares randomness across adjacent replicas. Copy all simulator and opponent state too. `IndependentDraws` can override that coupling for particular interventions.
- `RolloutPieces(players, steps)` builds the matching training indices. Shuffle them and batch them using the effective length `ppo.Along`. A memoryless policy uses one row per decision regardless of the requested recurrent stretch.
- `Follow(teacher, weights)` sets an optional reference policy before the first on-card rollout. Supply one nonnegative cross-entropy weight per control group. The teacher reads the matching observation prefix with its own memory. Only the matching leading actions are retained. Prediction outputs after those actions are removed when the output layer can be sliced. Zero-weight and masked groups receive no penalty. Compare match quality and capability retention with the extra training cost measured. The reference is absent at inference.
- `GpuRival(gpu, net, players, actionGroups)` accepts the exact number of leading control groups. This works even when a control is named `guess`. The older constructor keeps its original name convention.
- `Statistics()` reads metrics and resets the counters. Request `Statistics( true )` or `Finish()` before exporting the latest parameters.

### What they're worth

Senses are more to learn from than a list of the right numbers, so add them for how players behave, not to
save time. In a hide and seek with a seeker and three hiders, all trained for 15 minutes with nothing but
their senses, this is how many of the three were found when one was switched off. Normally it was 0.9.

| Without | the seeker found | from the hiders |
|---|---|---|
| Sight | 0.0 | 1.6 |
| Touch | 0.2 | 1.6 |
| Hearing | 0.8 | 1.4 |
| Memory | 0.8 | 0.9 |

Memory made no difference there. It's essential when the answer depends on something seen earlier, as in the
tests, but players only learn to use it if it pays, and that can take longer than everything else.

### If they aren't getting better

These all came from teaching cars and pedestrians to share a road.

- **Watch for the lazy answer.** The first drivers learned that the safest way never to hit anyone is to park. It took a small cost for
  dawdling on a clear road to get them moving.
- **Only blame them for what they could have helped.** The next ones sped straight into people. They were being punished when somebody
  walked into the side of a passing car, which careful driving can't prevent, so being careful hardly paid.
- **Give them the number the choice depends on.** Drivers knew how far away everybody was and how fast they were going, and still
  crashed. Once they could also see how hard they'd have to brake to miss them, and were punished for leaving it late, they lasted four times as long between accidents.
- **Keep a safety net out of practice.** In the finished game those cars have an emergency brake, whatever the driver decides. With
  `Practice.IsOn` it's off while they learn, or they'd leave the braking to it.
- **Build them a small place to practise.** Theirs was a plain street full of traffic and careless pedestrians, where something
  happened every few seconds. Say which scene it is with `scene=`.

### Options

| | |
|---|---|
| `minutes=10` | How long to practise |
| `decisions=` | How many million decisions each kind of player practises for, instead of minutes. It's the same amount of practice however fast or busy the computer is, so it's fairer for comparing players |
| `games=` | Games to run at once. Each wants a processor core and about 1 GB of memory |
| `copies=8` | Copies of the scene in each game. Use 1 if your game keeps things in static variables |
| `frame=0.02` | Seconds of game time in each frame. If your rules are all in `OnFixedUpdate`, `0.1` is quicker and plays the same |
| `scene=` | Practise in a scene that isn't the one the game starts with |
| `bodies=true` | Keep character models, for games that depend on them |
| `engine=` | The folder s&box is in, if it can't be found |

You need the .NET 11 SDK, and an s&box that includes `sbox-server`. Your players' saved data is put away
during practice and brought back afterwards.

## Learn from the person playing

This happens inside the game, while they play, with only what s&box allows in game code:

    var memory = new LiveClassifier( new NeuralNet( [inputs, 32, choices], seed: 1 ) );
    memory.Remember( whatItSaw, whatHappened );
    memory.Practise( 4 );
    memory.Predict( whatItSeesNow, chances );

`LiveClassifier` learns which of several things happens next, such as where somebody will hide.
`LiveImitator` watches someone and learns to behave like them.

## If the real game isn't fast enough

Real games are slower to learn from than bare rules. On an M5 Pro, twelve games at once with `frame=0.1` make 185,000
decisions a second in a hide and seek where everybody has eyes, ears and a memory, and 860,000 where the senses
are simpler. That's 10 to 50 million a minute. Simple skills take minutes and hard ones can take hours. If your game
is slower than that, or needs billions of decisions, you can still write the rules by themselves, and
`Ppo.Run` will play that instead at more than a million a second. A game is one method, which does what everybody chose and
shows them what comes of it:

    public void Step( ReadOnlySpan<Place> places )
    {
        var me = places[0];
        if ( me.Chose.Length > 0 ) (me.Reward, me.Ended) = Move( me.Chose[0] );
        if ( !me.Ended ) me.See( x, y, coinX - x, coinY - y );
    }

[`Example/`](Example/Program.cs) does it in one file, and learns in ten seconds:

    dotnet run -c Release --project Example

To have a program like that beside your own game, run `./install.sh ../my_game core trainer` and put this in its `.csproj`. It
uses the very files that are in your game:

    <Import Project="../Sandbrain/Sandbrain.props" />

**If the network is large,** learn on the graphics card, with `Graphics = true` in the settings and a lot at once: thousands of worlds, and batches
of 16,000 decisions or more. There's little to gain with a small one. It works on a Mac with macOS 26, and on a PC with Vulkan 1.3, which comes with the
graphics driver. Nothing has to be installed. It's meant for Nvidia's RTX cards, and others should take several times as long. It hasn't been tried on
Windows, or on a card from AMD or Intel.

## What's where

| Folder | |
|---|---|
| `Runtime/` | The networks, in plain C# with no s&box in it. In folders of their own: learning during play, and voices |
| `Game/` | What needs s&box: finding the networks, and in folders of their own `LearnedPlayer`, senses and voices |
| `Trainer/` | PPO, for learning from millions of tries |
| `Practice/` | The program that runs your game and teaches it |
| `Playtest/` | The program that plays your game and reports on it |

To teach players, your game needs some of this inside it. s&box no longer supports library projects, so
`install.sh` copies the first two into `Code/Sandbrain` in your game. Run it again to update. If you don't need all of it, say
which parts you want, and it remembers for next time:

| `./install.sh ../my_game …` | |
|---|---|
| `core` | Only the networks: thinking, choosing and remembering |
| `players` | `LearnedPlayer`, and practice |
| `senses` | Eyes, ears and skin for them |
| `voices` | Throats, and ears that hear what's really there |
| `live` | Learning from the person playing |
| `trainer` | For a program of your own that teaches them. It goes in `Sandbrain`, beside `Code`, where s&box doesn't compile it |

It's a shell script, so on Windows run it from Git Bash or WSL.

## Worth knowing

- **In multiplayer, whoever owns a player does their thinking.** For everybody else they're just somebody who moves.
- **Trained players can't tell you whether a game is fun.** They can tell you whether it's fair, whether
  it can be won, and whether anybody bothers with the thing you spent a week on.
- **They'll do what you reward, not what you meant.** If a player has found something silly that scores
  well, you've found an exploit. Real people will find it too.
- **Count first.** For simple habits, counting what a player has done is a strong rival to a network.
- **It's quickest on a Mac.** On Apple chips, training uses the matrix hardware through macOS's own
  Accelerate library. Everywhere else it uses ordinary vector instructions: one thread of an i7-14700F takes about five times
  as long as one of an M5 Pro. The trainer and the tests run on Linux as well. Practice in the real game has only been tried on macOS.
- **It's young.** Until version 1.0, names may change from one minor version to the next. [CHANGELOG.md](CHANGELOG.md)
  says what's different.

### Memory and attention experiments

`Plastic.Programmed` gives each feedback value a learned write gate and a way to change the weights applied to the current features. All channels can update at every call. They start with the same bias. A bias of zero does not guarantee that they develop different time scales. Test the trained network before relying on that behavior.

For state-dependent writes, use `Plastic.Programmed(inputs, first, second, memory, outputs, lean: 0f, recurrent: true)`. Each old state value multiplies a bounded projection of the current features. The gate and candidate layers read these products along with the usual inputs. The projection shares its weights with the readout. The extra cost is `2 × memory²` parameters. `Ppo.GrowFeedback` can add this path to an existing modulated policy. All new connections into its original gates and candidates start at zero. Growth rejects configurations that would remove a learned path.

For parameter editing on the GPU, call `GpuMaths.RestrictPolicy(open)` once before learning. Use the same order as `ForGame().GetParameters()`. True means trainable. False excludes the entry from the gradient norm and protects the parameter and both Adam moments exactly. The step counter still advances for the network as a whole. The value network learns as usual. This setting belongs to the current training session, so reapply the mask after a restart.

`Attention.Read` has no recurrent activations. Supply one current observation and a list of earlier observations with one recency feature per entry. A shared layer encodes each old record as a key and a value. The query comes from the current observation. The caller owns the record buffer and must clear it between independent games.

`Ppo.GrowFeedback` takes a full checkpoint and a compatible larger feedback plan. It transfers controls, the value network, input scaling and matching optimizer state. A modulated readout can grow from an ordinary feedback readout. The optional logit row map can initialize one joint action from the product of existing independent choices. Only one-to-one copies keep their original optimizer moments. Validate the probabilities before continuing training.

`Plastic.Gate` writes a conditional correction into an independent last layer. Supply a projection of its existing features or the concatenation of the scaled input and those features, an intercept and one change per output. The new projection is passed through a sigmoid and multiplied by that direction. The original actor is unchanged. Keep a separate training checkpoint and verify the packaged result against fresh games.

An actor with two feedforward hidden layers can gain feedback through `GrowFeedback` with `freshValue: true`. The old critic consumes observations and the new one consumes hidden features. Warm the new critic before updating the actor. With `encoder:` set to a compatible feedforward network, expansion can reuse exactly its two hidden layers. The extra widths must match that encoder. Its output weights are ignored. The original action distribution stays intact and subsequent training can use the extra features.

### Learning from possible futures

`Discovery.Recurrent` makes a gated policy that can change its mind on every observation.
It accepts the same dimensions as `Plastic.Programmed`. Neither the meaning of a memory
channel nor an interval between decisions is specified. The game supplies the controls and
chooses when they are physically available.

Record full games as `ExperienceStream` objects. On each turn store the public input,
the features entering the final layer (`Thinker.OnItsMind`) and the actual categorical
choices in the network's own encoding. Record the outcome once per game. Split whole
games and seeds before fitting. Keep a separate evaluation roster.

```csharp
var q = DiscoveryFit.LearnQuestions(actor, fit, held, seed);
var predictions = Discovery.Predictive(actor, q.Answers);
var w = DiscoveryFit.LearnDynamics(actor, fit, held, seed, depth: 3);
var imagination = Discovery.Imagine(actor, w.Encoder, w.Changes, w.Outcome, w.Proposals, 3);
```

The first fit learns signals and continuation probabilities from future observations.
For each example, estimates from other games must help predict the outcome. A second
network learns to answer those questions from present features. Only that answer network
runs during play. `MeanHorizon` is a summary of continuations under a constant-rate
approximation. It does not measure how long a player pursues a tactic.

The other fit compresses the current features, predicts the next latent change given
a command and estimates the outcome. The command sequences are drawn from experience.
At play time they are fixed alternatives. All rollouts start together on every decision.
The output layer can use their changes and predicted values and remains free to issue
any legal command. The rollout length determines how far to imagine, never how long to act.
If a simulator can fork from the same position, `DiscoveryFit.Calibrate` fits the same
transition through several steps and gives extra weight to differences between alternatives.
It takes only encoded trajectories. Keep the actual game state inside your simulator.

Both extensions initially have zero weight on the new inputs. Train the expanded decision
layer before expecting any change. Keeping the original representation fixed during this
stage preserves the predictors' input distribution. Changing it calls for refitting and
fresh checks. Save the result as an ordinary network. The fitted question generator and
the simulator that collected samples stay out of the game. Use `Discovery.Intervene`
to test zero gain, pooled paths, rearranged alternatives or removed value estimates.
Check both the decisions on identical observations and full match outcomes. A lower
prediction error alone cannot establish that a player plans.

### Adaptive simulation

`InteractionModel` predicts simultaneous play in the latent coordinates of an existing
encoder. `PairedGame` contains two local views and the observed commands from training.
`DiscoveryFit.LearnInteraction` fits four networks. They estimate the other view from
your own, propose moves conditioned on a possible destination, predict a reply and
advance the two latent states. Both sides use the same categorical command schema.
During play `Simulation.Observe` needs only the live actor's own features.

`DiscoveryFit.LearnStopping` trains a match-outcome estimate and a continuation
probability on disjoint games. It optimizes the expected error of stopping at
each simulated depth plus a price per transition and an entropy term. The limit
is a compute cap. The return at each depth forecasts the eventual match outcome. The optional `DiscoveryFit.LearnRanking` scores alternatives
from matched simulator forks by regressing differences in terminal results.
Keep independent games for evaluation. These objectives need separate checks
for predicting observations, choosing better moves and winning games.

Create one `Imagining` workspace per player per match. First sample the original
command. Then call `Decide` before decoding any joint controls.

```csharp
var search = new Imagining(policy, actor.Decides.Lengths, searchSeed);
// At each legal decision, after the normal Think and action sample
search.Decide(thinker.OnItsMind, thinker.Output, command);
```

On a search turn, the first proposal is the live sample. Other proposals combine
the original scores with a learned conditional distribution. A compatibility
estimate decides whether to keep the last selected latent destination. Rollouts
share random draws across alternatives. Matching first moves therefore share
a complete simulation. `Considered` counts steps including these duplicate paths,
while `Computed` counts actual transitions. Diagnostics are workspace views, so
copy them before the next turn if you want a permanent trace. Reset the workspace
by starting a new instance for a new match. `Reset()` clears only the carried goal.

### Rare controls in GPU training

When an environment marks some controls as available only occasionally, a custom GPU trainer can call `BalanceAvailability(maximum, uniform)` once on its `GpuMaths` instance after the first training rollout. It counts eligible rows per action group, excluding padding, bootstrap values and auxiliary predictions. It returns the measured fractions and the weights it will use. Leave it off for ordinary PPO.

For an eligible fraction `f` over `N` decisions, the actor gradient is multiplied by `min(maximum, 1/sqrt(max(f, 1/N)))`. The optional regularizer adds `uniform * (1-f) * KL(uniform || policy)` before scaling. This gives saturated but legal choices a gradient. Unavailable rows still get zero credit. The sampled probabilities, critic targets and exported player stay unchanged by the calibration itself. These factors change the training objective. They stay fixed for this instance and should be measured again when restarting. Use a representative rollout and compare against an unmodified run.

### Standalone CPU evaluation

Programs built with the trainer use 256-bit fused multiply-add on supported x86 CPUs for one player at a time. The weights stay in their existing layout. The wider calculation keeps the four partial sums and the same addition order as the portable game code. It has no effect on the GPU trainer, four-player batches or the model file. Programs that include only the runtime use the portable calculation.

### Evaluating imagined moves

An optional `FutureValue` scores the change predicted for each candidate action. Ordinary
`Lookahead` players keep their decision rule and skip recording trajectories. The runtime
shares the first simultaneous opponent draw across candidates, reuses an accepted proposal
and skips inactive input columns in compatible networks.

The [native fitting tools](Native/README.md) batch these computations on CPU. Their current
archive adapter targets Duel. Training a scorer does not replace a deployed controller.

## Tests

The [native pre-commit checker](Build/README.md) can be installed per clone.

    dotnet run -c Release --project Tests

They check the fast code against simple versions of the same thing, and the graphics card against the processor. Set `SANDBRAIN_PLAIN=1` to
test the version other computers use.

## Licence

[MIT](LICENSE). Use it in anything, including games you sell, and keep the copyright notice.
