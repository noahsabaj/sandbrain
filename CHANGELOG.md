# Changelog

s&brain follows [semantic versioning](https://semver.org). It's still 0.x, so a new minor version (0.**3**.0) can
change how things are used, and a patch (0.3.**1**) never does. After updating, run `install.sh` on your game again.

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
