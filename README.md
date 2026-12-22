# s&brain

Small neural networks for [s&box](https://sbox.game) games, in plain C# with nothing to install.

- **Playtesters.** Teach players to play your game, then let them play it thousands of times. They find
  the rules that don't matter, the exploits, and the places people get stuck.
- **Opponents.** The same trained players work as bots inside the game.
- **Things that learn while you play.** A creature that works out where you like to hide, or a double
  that moves the way you do.

It was made alongside two games: an arena where the bots learned to play by playing, and a horror game
whose players are neural networks too, so that its balance could be tested without anyone sitting down
to play it.

## How it works

There are two halves, and you can use either one.

**`Runtime/` goes inside your game.** It thinks and learns using only what s&box allows in game code.

| File | What it's for |
|---|---|
| `NeuralNet.cs` | The network: think, save, load, copy |
| `NetTrainer.cs` | Teaches a network inside the game, one example at a time |
| `LiveClassifier.cs` | Learns from experience which of several things happens next, such as where a player will hide |
| `LiveImitator.cs` | Watches someone and learns to behave like them |
| `Scores.cs` | Turns a network's scores into chances and choices |

**`Trainer/` stays outside it.** It's for behaviour that takes millions of tries to learn. You write a
fast copy of your game's rules, without graphics, and it plays hundreds of them at once with PPO.

## Try it

You need the .NET 11 SDK. This teaches a player to reach a coin without a guard getting it, in ten
seconds, starting from nothing:

    dotnet run -c Release --project Example

[`Example/Program.cs`](Example/Program.cs) is the whole thing, game included, and a good place to copy from.

## Use it in a game

s&box no longer supports library projects, so the runtime is copied into each game:

    ./install.sh ../my_game

That puts it in `my_game/Code/Sandbrain`. Run it again to update. On Windows, copy the files in
`Runtime/` there yourself, along with `LICENSE`.

To play with a network you trained outside the game:

    var brain = NeuralNet.Load( [inputs, 32, 32, choices], scale, text );   // from trained.Save( out scale )
    brain.Input[0] = whatItSees;
    var choice = Scores.Choose( brain.Think(), 0, choices, temperature: 0.5f, random: Game.Random.Float() );

A higher temperature makes it play worse, which is an easy way to set the difficulty.

To learn from the player as they play:

    var memory = new LiveClassifier( new NeuralNet( [inputs, 32, choices], seed: 1 ) );
    memory.Remember( whatItSaw, whatHappened );
    memory.Practise( 4 );
    memory.Predict( whatItSeesNow, chances );

## Worth knowing

- **Trained players can't tell you whether a game is fun.** They can tell you whether it's fair, whether
  it can be won, and whether anybody bothers with the thing you spent a week on.
- **They learn your copy of the rules, not your game.** If the two differ, they learn the wrong thing.
  Sharing the same code between both is the best way round that.
- **Count first.** For simple habits, counting what a player has done is a strong rival to a network.
- **It's quickest on a Mac.** On Apple chips, training uses the matrix hardware through macOS's own
  Accelerate library. Everywhere else it uses ordinary vector instructions, which are several times
  slower. It has only been run on macOS so far.
- It's young, and names may change.

## Tests

    dotnet run -c Release --project Tests

They check the fast code against simple versions of the same thing. Set `SANDBRAIN_PLAIN=1` to test the
version other computers use.

## Licence

[MIT](LICENSE). Use it in anything, including games you sell, and keep the copyright notice.
