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
game. It doesn't use a network unless you ask: with `mode=curious` it learns as it plays, and goes looking for
whatever surprises it. That's more interesting than useful so far. In six side-by-side runs of up to ten minutes,
it found no more than the usual tester did.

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
- **`Nearby`** knows where the closest few people or things are and how they're moving. It's only a handful of numbers, so it's
  much quicker to learn from than eyes. Use it for crowds, traffic and chases.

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

### Let them look ahead

    public override bool LooksAhead => true;

    protected override void Wonder( Senses truth )
    {
        foreach ( var room in Rooms ) truth.Add( room.Contains( Enemy ) );   // things they can't see
    }

Players who look ahead learn to predict what they'll sense next, from what they remember and what they've just
decided to do. `Wonder` is for things they can't sense at all but should be trying to work out. In practice
they're told how good each guess was, and in the finished game they only have the guess. It gives you:

- **`Guess()`**: what they think is true of the things they can't see, such as which room you're in.
- **`Imagine( steps )`**: what they think is about to happen.
- **`Surprise`**: how unexpected the last moment was. Give them some `Curiosity` and they'll go looking for it.

It needs a `Memory`.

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
tests, but players only learn to use it if it pays, and that can take longer than everything else. Looking ahead
doesn't make better players by itself. Drivers who learned to share a road with pedestrians did equally well with
and without it, over five tries each. Use it for what it tells you, such as their guesses and surprise.

What the seeker imagined was a good guide to the next fifth of a second, with 23% less error than expecting
nothing to change, but only 5% less a second ahead. When she was over 60% sure which room somebody was in she
was right 88% of the time. The rest of the time, her guesses were no better than knowing which rooms are popular.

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

### Let them become individuals

Players of the same kind share a network, so they're all the same person to begin with. Turn on
`KeepsLearning` and each gets a copy of its own that goes on changing as it plays, by the same `Reward`s as
in practice. Two that have lived different lives play differently. Their `Own` network can be saved to have
the same one back another day.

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
`LiveImitator` watches someone and learns to behave like them. `LifeLearner` is what `KeepsLearning` uses.

## If the real game isn't fast enough

Real games are slower to learn from than bare rules. On an M5 Pro, twelve games at once with `frame=0.1` make 185,000
decisions a second in a hide and seek where everybody has eyes, ears and a memory, and 860,000 where the senses
are simpler. That's 10 to 50 million a minute. Simple skills take minutes and hard ones can take hours. If your game
is slower than that, or needs billions of decisions, you can still write the rules by themselves as an `IWorld`, and
`Ppo.Run` will play that instead at more than a million a second.
[`Example/`](Example/Program.cs) does it in one file, and learns in ten seconds:

    dotnet run -c Release --project Example

## What's where

| Folder | |
|---|---|
| `Runtime/` | The networks, and learning during play. Plain C# with no s&box in it |
| `Game/` | `LearnedPlayer`, their senses, and what plays your game for practice |
| `Trainer/` | PPO, for learning from millions of tries |
| `Practice/` | The program that runs your game and teaches it |
| `Playtest/` | The program that plays your game and reports on it |

To teach players, your game needs some of this inside it. s&box no longer supports library projects, so
`install.sh` copies the first two into `Code/Sandbrain` in
your game. Run it again to update. On Windows, copy them there yourself, with `Game/` in a folder of its
own, and `LICENSE` beside them. To update, first delete everything in `Code/Sandbrain` except `Brains`, which has your trained players.

## Worth knowing

- **In multiplayer, whoever owns a player does their thinking.** For everybody else they're just somebody who moves.
- **Trained players can't tell you whether a game is fun.** They can tell you whether it's fair, whether
  it can be won, and whether anybody bothers with the thing you spent a week on.
- **They'll do what you reward, not what you meant.** If a player has found something silly that scores
  well, you've found an exploit. Real people will find it too.
- **Count first.** For simple habits, counting what a player has done is a strong rival to a network.
- **It's quickest on a Mac.** On Apple chips, training uses the matrix hardware through macOS's own
  Accelerate library. Everywhere else it uses ordinary vector instructions, which are several times
  slower. It has only been run on macOS so far.
- **It's young.** Until version 1.0, names may change from one minor version to the next. [CHANGELOG.md](CHANGELOG.md)
  says what's different.

## Tests

    dotnet run -c Release --project Tests

They check the fast code against simple versions of the same thing. Set `SANDBRAIN_PLAIN=1` to test the
version other computers use.

## Licence

[MIT](LICENSE). Use it in anything, including games you sell, and keep the copyright notice.
