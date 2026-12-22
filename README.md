# s&brain

Small neural networks for s&box games, including ones that keep learning while you play.

s&box no longer supports library projects, so this is a folder of code that gets copied into each
game. Change it here, then run `./install.sh ../my_game` to update a game's copy in `Code/Sandbrain`.

| File | What it's for |
|---|---|
| `NeuralNet.cs` | The network: think, save, load, copy |
| `NetTrainer.cs` | Teaches a network inside the game, one example at a time |
| `LiveClassifier.cs` | Learns from experience which of several things happens next, such as where a player will hide |
| `LiveImitator.cs` | Watches someone and learns to behave like them |
| `Scores.cs` | Turns a network's scores into chances and choices |

    var memory = new LiveClassifier( new NeuralNet( [inputs, 32, choices], seed: 1 ) );
    memory.Remember( whatItSaw, whatHappened );
    memory.Practise( 4 );
    memory.Predict( whatItSeesNow, chances );

It uses only what s&box allows in game code. Check it with `dotnet run -c Release --project Tests`.

## Players that learn by playing

Some behaviour takes millions of tries to learn. `Trainer/` does that outside the game, on every core:
write a fast copy of your game as an `IWorld`, give `Ppo` a few hundred of them, and load the result
into a `NeuralNet`. `it_remembers/Lab` trains its players this way.
