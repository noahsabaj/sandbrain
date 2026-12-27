# Changelog

s&brain follows [semantic versioning](https://semver.org). It's still 0.x, so a new minor version (0.**3**.0) can
change how things are used, and a patch (0.3.**1**) never does. After updating, run `install.sh` on your game again.

## Unreleased

- Senses and voices are gone: `Eyes`, `Ears`, `Skin`, `Noises`, `Throat`, `Mouth` and `RawEars`, with the parts `senses` and `voices` of `install.sh`. No game here used them any more. Tell your players what matters in `Look` instead, or stay on 0.5.0 for them.
- Learning during play is gone: `LiveClassifier`, `LiveImitator` and `NetTrainer`, with the part `live` of `install.sh`. So are `LearnedPlayer.HasBrain` and `Senses.Erase`. Nothing used them. 0.5.0 still has them all.
- `Babble/` is gone: nothing used it any more.
- Allow device-side experiments to sample a rival after observing its scores. Use separate random streams for the two roles in paired simulations.
- Support study-specific additions to the card policy gradient. A build without the optional partial method emits no extra call.

- Learn from the final partial minibatch in `Ppo.Study` on the CPU and GPU. A previously discarded tail now contributes an optimizer step.
- Size fragment study GPU buffers for the requested batch with a safe tile of complete stretches. Dispose the worker crew on initialization failure.
- During masked training skip parameter derivatives for wholly frozen layers. Retain propagation to earlier trainable layers, gradient diagnostics and the exact protected optimizer state.

- Refresh the weights of a frozen sparring partner between rollouts while retaining buffers, memory and random draws.
- Freeze selected actor parameters exactly in GPU practice, with no change to their Adam moments or contribution to clipping.
- Group independent frozen opponents on the GPU. Sharing synchronization leaves each network's state, random draws and output rows separate.
- Allow previous memory to modulate gate and candidate inputs in `Plastic.Programmed`. Grow an existing feedback checkpoint into this topology while preserving its controls and optimizer state.

- Add recurrent feedback, two coupled memories with independent or shared write gates, external pulses and conditioning vectors. The new constructors use the existing plan format.
- Compare actions from the same recurrent state with `Alternatives`. A committed branch carries its output, memory and intermediate features. The live random stream advances by a single decision.
- Add resumable minibatch supervision and regularized linear prediction to the trainer.
- Support frozen collection, decision masks, policy-only credit, configurable trace decay and continuation across segment boundaries in the on-card trainer.
- Make the effective unroll length explicit in `RolloutPieces` and reject oversized learning pieces before they can undercount gradients. Stateless policies use one row per piece.
- Regularize selected legal actions towards a reference network with independent recurrent state during on-card practice. Correct the frozen rival code cache for different offsets and strides.
- Remove repeat allocations in inference and skip optimizer, gradient and reverse-pass storage when networks are frozen.

## 0.5.0 (25 December 2026)

What a network knows and somebody who's thinking with it are now two things, a game to practise in is one method, and networks know what
they were taught. Players trained with 0.4.0 have to be converted once. A few names have changed: see the end.

### Added
- **A network is one file that says everything about itself:** its version, an id worked out from the network, what it sees and decides, how it was
  taught, and how good it is. A damaged one is found out, and one that was taught something else is refused with what's different. s&box puts
  them in a published game by itself. `NeuralNet.Load( bytes )` takes one from anywhere. The layout is safetensors.
- **Names for what's seen and decided:** `Choices => [("walk", 5), ("jump", 2)]` and `see.Add( "coin", … )`. They're optional.
- **`Plan`:** other ways to think, described step by step. Layers that add to what's there, loops, normalising, softmax and other memories all work, in the game and in
  practice, from the one description. Every step knows how to be worked back through, so there are no gradients to write. `Hidden` makes several plain layers at once.
- **`Rules`:** the version of your game's rules, for when they've changed so much that everybody has to be trained again.
- **Learning on the graphics card:** `Graphics = true` in `PpoSettings`, on a Mac or a PC. It's for large networks, and any `Plan` works.
- `install.sh` takes the names of the parts you want, and can put the trainer in your game as well.
- Practice's program says what a network's file says: give it the file instead of the game.

### Changed
- **Anybody can share a `NeuralNet`,** on any number of threads. It never changes. Each character has a `Thinker` with their own `Input`, `Output` and
  memory, and a new one has a clear head. Learning gives you a new network, and whoever's thinking with the old one isn't disturbed.
- **Practising in bare rules is one method.** `IWorld.Step` is told what everybody chose, and says how it went and what they see now. Worlds are
  built anew for every round, so nothing can be left over from the last one.
- **Learning is much quicker on PCs with many cores.** With 26 threads on a busy i7-14700F it makes 4 to 5 times as many decisions a second. On a Mac it's about
  1.4 times as many. It uses all of the computer's cores unless you say otherwise.
- Practice leaves networks in `Code/Sandbrain/Brains` as `.safetensors`, and the one before as a hidden file, which isn't published with the game.

### Fixed
- The games it starts each have ports of their own again. s&box calls that option something else now.

### Removed
- Playtests with `mode=learned` and `mode=curious`, which never found more than the usual tester.
- `KeepsLearning` and `LifeLearner`, because no game used them.
- Looking ahead: `LooksAhead`, `Wonder`, `Guess`, `Imagine`, `Surprise` and `Curiosity`. Players who did it were no better for it, and those who
  guessed at what they couldn't see were worse. A memory learns what to keep from what it's good for.
- `Nearby`. No game used it, and `Look` can add the same few numbers.

### Moving to it
- Run `install.sh` on your game. Then in each `LearnedPlayer`, `int[] Choices` becomes `Parts Choices`. `[5, 2]` still works.
- `net.Input`, `net.Think( memory )` and `net.OnItsMind` are on a `Thinker`: `var who = new Thinker( net )`. `Copy()` is gone, because nobody needs one.
- `NeuralNet.Save()` gives a file's bytes, and takes a `Label`.
- `net.Sizes`, `Memory` and `Notes` are gone. There's `net.Sees.Total`, `net.Decides.Total` and `net.Remembers`.
- `NetTrainer.Net` is a new network each time something's learned. Set your `Thinker`'s `Net` to it.
- `NetTrainer` learns from what its own `Pupil` has just thought, so that's who to show each example to. It says so if you forget.
- `new Ppo( new Kind { Sees = …, Decides = …, Hidden = … }, seed )`, `ppo.Run( n => new MyWorld( n ), … )` and `ppo.ForGame()`.
- `ppo.Keep()` and `ppo.Resume( bytes )` put training away and carry on from it.

## 0.4.0 (23 December 2026)

### Added
- **Voices.** A `Throat` has five muscles and makes whatever sound they shape. `Mouth` puts one in the world.
- **`RawEars`:** two ears that hear how loud each pitch is, with everything mixed together and nothing labelled.
- **`Nearby`:** a sense for who's close and how they're moving, in a handful of numbers. For crowds, traffic and chases.
- **Colour:** `Eyes` with `Colours` see what things look like instead of being told what they are. `Painted` gives
  things a colour, and lets characters be seen and felt without a collider.
- **`Babble/`:** two players with throats and ears invent a language from nothing, in under a minute.
- Practice keeps what's been learned every five minutes, and `resume=true` carries on from it.
- **Notes:** a second kind of memory, for facts that change. `LearnedPlayer.Notes` gives players pages they can write
  on, look things up in and overwrite. Asked what was in one of eight rooms after the contents had changed, players with
  notes were right every time and players with only a `Memory` 43-68% of the time.
- **Simulated games can have players with a memory** or who look ahead: `Ppo.Run` now does everything `Practice` does.
- `stretch=`, for learning from more decisions in a row.
- `measure=true` has the games say where their time goes.
- `decisions=` practises for so many decisions, however fast the computer is, so that players can be compared fairly.
- `as=` keeps several versions of the same player.
- `Surroundings`: the walls and furniture as simple boxes, so that looking around costs very little.
- `Practice.Progress`, for help that beginners get and lose as they learn.
- Playtests can follow doors: `scene=all` goes on to every scene that players find a way to, and `scene=` takes several.
- If the games need more memory than the computer can spare, some of them are stopped.
- The README says what to do when players aren't getting better.
- Practice says if a game is compiled for debugging, which makes networks many times slower.

### Changed
- **Practice is two to three times as fast.** A hide and seek played with eyes, ears and a memory makes 185,000 decisions a second instead of
  58,000, and a road with simpler senses 860,000 instead of 410,000, with twelve games on an M5 Pro. Most of that is from looking in every direction at once, walking without the physics engine,
  checking the level less often, and not working out how sounds nobody hears echo round the rooms.
- **Players who share a network think together,** up to four at a time, in about half the time. They now all look before any of
  them acts. `NeuralNet.ThinkTogether` does the same for your own code.
- **Learning is several times faster,** because the trainer's threads no longer wait for each other to wake up. Each kind of player
  learns at the same time as the others, while more is coming in.
- Live learning goes over four memories at once.
- `Surroundings.LookAround`, `Room` and `Sweep` are there for your own characters too.
- **Senses are right to within about 8 units now**, or 24 in a very big level, instead of exactly. Tick `Static` on the colliders of walls that
  don't move, or they'll be much slower to see. Players with `Eyes`, `Ears` or `Skin` are best trained again.
- `Surprise` is only worked out for games that ask for it, which halves the thinking of players who look ahead.
- Games run at a lower priority than everything else, so the computer's easier to use during practice.
- Players' memories start out lasting up to 1,024 decisions. Before, they rarely lasted more than about 100.
- What the games and the trainer pass each other stays in memory on Macs and Linux. It used to go through the disk, at
  up to 175 MB a second.
- **Players with a memory learn more from the same practice.** They learn at twice the rate, 0.002 instead of 0.001, from 4,096 decisions
  at a time instead of 2,048. In a game about driving and crossing the road, drivers scored 5.8 after ten million decisions, and 5.3 with
  the old settings, over at least four tries each. Nothing has changed for players without one.
- **Looking ahead no longer gets in the way of playing well.** It counts for a tenth of what it did, and guesses about what players can't
  see are judged by how much each thing varies. Drivers who also learned to look ahead scored -0.9 when it counted for as much as before, and now score 5.9.
- A `Memory` has to be a multiple of four, and a `LiveClassifier` can tell up to 256 things apart.
- `Fragment` has changed, for anyone who gives them to `Ppo.Study` themselves. `Ppo.Memory` and `Ppo.Wonders` are in `Ppo.Kind`, and
  `Practice.Settings` is called `PracticeSettings`.
- In multiplayer, players only think on the computer of whoever owns them.
- `install.sh` clears out files that aren't needed any more, and leaves your trained players alone. If you copy the files yourself, delete
  everything in `Code/Sandbrain` except `Brains` first.

### Fixed
- A game could stop practising for good if the trainer opened a file at the same moment as the game was making it. With several
  games running, the rest just carried on, more slowly. Practice also stops now if none of the games send anything for two minutes.
- Stopping practice with `kill` saves what's been learned and closes the games, as Ctrl+C does.
- **Learning with a memory:** players who forgot everything in the middle of a round, with `Forget`, were taught as if they hadn't. So were
  players whose round had ended exactly between two of the stretches that are gone over together.
- Playtests of games where doors lead to other scenes kept using the map of the first one. Now a play ends when it leaves, and testers go
  through any one door less often.
- Testers with nowhere to go stood still, so places that trapped them often weren't reported.
- Playtest reports could blame a game for the errors of another that was running at the same time.
- Playtests work whatever the game's own files are called.
- In big levels, half the plays set off for the far side instead of all looking round the start. Reports no longer say that somewhere's
  blocked when nobody has had time to get there, or that the top of a shelf is a room with no way in.
- Stopping practice before anybody had learned anything replaced the trained players with untrained ones.
- `KeepsLearning` can be turned off again, and goes on working if `Own` is replaced. Saving `Own` could spoil it if what they see
  comes in very different sizes.
- Practice saves what's been learned even if the games stop or go quiet, and a playtest still writes its report.
- One player whose code goes wrong no longer stops the others from thinking, and nobody thinks while a scene's being edited.
- Players who have been trained again are used straight away, without restarting the editor.
- A reward given between two rounds counted towards the next one.
- `Ppo.Run` learned nothing if there were too few worlds for a whole batch.
- Giving a player a different network in the middle of a game could leave every learned player standing still, if the new one
  remembers more than the old one did.

## 0.3.0 (22 December 2026)

### Added
- **Playtester.** Plays any game without changing it, and reports errors, places players get stuck or fall
  out, rooms with no way in, and states that never come up, with maps.
- **Senses:** `Eyes`, `Ears` and `Skin`, with `Noises.Make` for things that can be heard.
- **Memory:** players can remember things from one decision to the next, with `LearnedPlayer.Memory`.
- **Looking ahead:** `LooksAhead`, `Wonder`, `Guess`, `Imagine`, `Surprise` and `Curiosity`.
- **Individuals:** `KeepsLearning` gives each player a network of its own that goes on learning as it plays.
- `LearnedPlayer.Habits`, for how likely each choice is before anything's been learned.
- Practice says why a game wouldn't start.

### Changed
- Networks trained with 0.2 still work. The trainer and the copy of s&brain in your game have to be the same
  version, so run `install.sh` before practising.

## 0.2.0 (21 December 2026)

- **Players learn in the real game.** Add a `LearnedPlayer` and run `Practice`, with no simulator to write.
- Football, an example game where everything is physics.

## 0.1.0 (21 December 2026)

- The first version: fast networks for s&box, learning during play, and a PPO trainer for rules written as an `IWorld`.
