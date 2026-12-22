# s&brain

Neural networks for [s&box](https://sbox.game) games, in plain C# with nothing to install.

- **Playtesters.** Teach players to play your game, then let them play it thousands of times. They find
  the rules that don't matter, the exploits, and the places people get stuck.
- **Opponents.** The same trained players work as bots inside the game.
- **Things that learn while you play.** A creature that works out where you like to hide, or a double
  that moves the way you do.

**Players learn in your real game.** There's no copy of the rules to write and nothing to keep in step
with it. s&brain starts your game several times without a window, runs it as fast as it will go, and
learns from what happens. Physics, pathfinding, other people's code: whatever is in the game is
what they learn.

## Teach a player

Describe them with one component. What can they see, what can they do, and what's good?

    public sealed class Runner : LearnedPlayer
    {
        public override int[] Choices => [5, 2];          // one of five directions, and whether to jump

        protected override void Look( Senses see )
        {
            see.Add( WorldPosition );
            see.Add( Coin.WorldPosition - WorldPosition );
            see.Add( Controller.IsOnGround );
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

It prints how they're getting on, and when it's done it saves the network as a C# file in your game. The
same component plays with it from then on, and its `Skill` property makes it worse on purpose. If you
change the game, practise again. It starts afresh each time, and keeps the last network as
`….cs.before` in case that was better.

### Or try the one that's here

[`Football/`](Football) is two-a-side football, in two files, where everything is physics. There was no
simple way to copy it, so its players learned in the real thing. After six minutes they beat a team
that plays almost at random by 34 goals to 4 in 72 minutes of play. To teach them again:

    ./install.sh Football
    dotnet run -c Release --project Practice -- Football minutes=6 frame=0.1

Open it in the s&box editor once first, so that it's compiled, and again afterwards to watch them.

### Options

| | |
|---|---|
| `minutes=10` | How long to practise |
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

Real games are slower to learn from than bare rules. On an M5 Pro, twelve games at once make 14,000 to
22,000 decisions a second, which is about a million a minute. Simple skills take minutes and hard ones
can take a night. If you need hundreds of millions of decisions sooner, you can still write the rules by
themselves as an `IWorld`, and `Ppo.Run` will play that instead at more than a million a second.
[`Example/`](Example/Program.cs) does it in one file, and learns in ten seconds:

    dotnet run -c Release --project Example

## What's where

| Folder | |
|---|---|
| `Runtime/` | The networks, and learning during play. Plain C# with no s&box in it |
| `Game/` | `LearnedPlayer`, and what plays your game for practice |
| `Trainer/` | PPO, for learning from millions of tries |
| `Practice/` | The program that runs your game and teaches it |

s&box no longer supports library projects, so `install.sh` copies the first two into `Code/Sandbrain` in
your game. Run it again to update. On Windows, copy them there yourself, with `Game/` in a folder of its
own, and `LICENSE` beside them.

## Worth knowing

- **Trained players can't tell you whether a game is fun.** They can tell you whether it's fair, whether
  it can be won, and whether anybody bothers with the thing you spent a week on.
- **They'll do what you reward, not what you meant.** If a player has found something silly that scores
  well, you've found an exploit. Real people will find it too.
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
