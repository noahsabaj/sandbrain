using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;

namespace Sandbrain;

/// <summary>
/// A fast copy of a game for players to learn in. It has a fixed number of places for players, and
/// looks after its own rounds. Each world is only ever used by one thread at a time.
/// </summary>
public interface IWorld
{
	/// <summary>How many players there's room for, up to 128.</summary>
	int Places { get; }

	/// <summary>Whether someone in this place needs to make a decision now.</summary>
	bool Playing( int place );

	/// <summary>Write what they can see, starting at <paramref name="start"/>.</summary>
	void Look( int place, float[] output, int start );

	/// <summary>One choice from each group of actions.</summary>
	void Act( int place, ReadOnlySpan<byte> choices );

	/// <summary>Move the game on by one decision.</summary>
	void Step();

	/// <summary>The truth about things they can't see but should be trying to work out, if the trainer was told there'd be any. See <see cref="Fragment.Wondered"/>.</summary>
	void Wonder( int place, Span<float> truth ) { }

	/// <summary>How good or bad the last step was for them. For somebody who wasn't playing, it only counts if their round has just ended.</summary>
	float Reward( int place );

	/// <summary>Their round ended in the last step, so nothing after it is their doing. It can end while they aren't playing.</summary>
	bool Ended( int place );

	/// <summary>Called after each step, once everything about it has been read. Start new rounds here.</summary>
	void Continue();
}

public sealed class PpoSettings
{
	public int Workers = Math.Min( 16, Environment.ProcessorCount ), Horizon = 32, Epochs = 3, BatchSize = 2048;

	/// <summary>Higher learns faster but less steadily.</summary>
	public float Rate = 0.003f;

	/// <summary>How far ahead they care, per decision. 0.99 is about 100 decisions.</summary>
	public float Patience = 0.99f;

	/// <summary>How much they're rewarded for trying different things. It fades as training goes on.</summary>
	public float Exploration = 0.02f;
	public double Seconds = 60, ReportEvery = 10;

	/// <summary>Slow down towards the end, to settle on what works. Turn off when there's more training to follow.</summary>
	public bool Fade = true;

	/// <summary>Work out the usual size of everything players see in a world. Leave it off if it's all from about -1 to 1 already. A real game's always gets worked out.</summary>
	public bool Rescale;

	/// <summary>Set this from a progress report to finish early.</summary>
	public bool Stop;
}

/// <summary>How training is going.</summary>
public readonly record struct PpoProgress( double Seconds, long Decisions, double PerSecond, double AverageReward, double Entropy, double ValueLoss, double Playing );

/// <summary>
/// Learns to play a game by playing it, with PPO. Give <see cref="Run"/> many copies of the game's <see cref="IWorld"/>, and it plays
/// them all with one network, on every core. Or play the game somewhere else, and give what happened to <see cref="Study"/>.
/// The result loads into <see cref="NeuralNet"/>.
/// </summary>
public sealed partial class Ppo
{
	/// <summary>What the players see and decide, and how much they can remember.</summary>
	public Kind Kind { get; }
	public int[] PolicySizes { get; }
	public int[] ForesightSizes { get; } = [];
	int Remembers => Kind.Remembers;

	readonly int inputs, actions;
	readonly int[] groups, groupStart;
	readonly Network policy, value, foresight;
	Rng rng;

	/// <param name="groups">How many options each decision has, for each decision made at once.</param>
	/// <param name="habits">How likely each option is before anything's been learned, group after group. Equal if it's null.</param>
	/// <param name="memory">How many numbers they can remember from one decision to the next.</param>
	/// <param name="foresee">Have them learn to predict what they'll see next, which teaches them what's worth noticing and what's worth remembering.</param>
	/// <param name="wonders">How many things they're to work out that they can't see. See <see cref="Fragment.Wondered"/>.</param>
	/// <param name="notes">How many pages of notes they keep, for facts that change.</param>
	public Ppo( int inputs, int[] groups, int[] hidden, ulong seed, float[] habits = null, int memory = 0, bool foresee = false, int wonders = 0, int notes = 0 )
	{
		Kind = new Kind { Inputs = inputs, Choices = groups, Memory = memory, Notes = notes, Wonders = wonders };
		(this.inputs, this.groups, actions, rng) = (inputs, groups, groups.Sum(), new Rng( seed ));
		groupStart = groups.Select( ( _, g ) => groups.Take( g ).Sum() ).ToArray();
		PolicySizes = [inputs, .. hidden, actions];
		policy = new Network( PolicySizes, ref rng, 0.01f, memory, notes );

		// With a memory, how good things are is judged from what's on the player's mind, which is a lot less to go through than everything they see
		value = new Network( Remembers > 0 ? [policy.Mind, hidden[^1], 1] : [inputs, .. hidden, 1], ref rng, 1f );
		if ( foresee || wonders > 0 )
			foresight = new Network( ForesightSizes = [policy.Mind + actions, hidden[0], inputs + wonders], ref rng, 0.1f );
		if ( habits is null )
			return;
		if ( habits.Length != actions )
			throw new ArgumentException( $"There are {actions} options but {habits.Length} habits" );

		// The last numbers in the network are the last layer's biases, one for each option
		for ( var a = 0; a < actions; a++ )
			policy.Parameters[^(actions - a)] = MathF.Log( MathF.Max( habits[a], 1e-4f ) );
		policy.Changed();
	}

	/// <summary>The network that plays, ready for NeuralNet if it learned with <see cref="Run"/> and nothing was rescaled. Otherwise use <see cref="PolicyForGame"/>.</summary>
	public float[] Policy => policy.Parameters;

	/// <summary>The usual middle and spread of each number players see, as worked out by <see cref="Study"/>.</summary>
	public (float[] Middle, float[] Spread) InputScale => ((scaling ?? new Scaling( inputs )).Middle, (scaling ?? new Scaling( inputs )).Spread);

	/// <summary>The network that plays, ready to be given what players see just as it is.</summary>
	public NeuralNet PolicyForGame() => new NeuralNet( PolicySizes, Policy, Kind.Memory, Kind.Notes ).TakeUnscaled( InputScale.Middle, InputScale.Spread );

	/// <summary>
	/// The network that predicts, ready for the game: from what the player's last layer worked from and one number for each
	/// option, 1 if it was chosen, to what will be sensed, just as it is, and then the guesses.
	/// </summary>
	public NeuralNet ForesightForGame() => ForesightAsTaught().GiveUnscaled( InputScale.Middle, InputScale.Spread );

	/// <summary>The same, with what it predicts still to be put back to its usual size. It takes up less room when it's saved.</summary>
	public NeuralNet ForesightAsTaught() => new( ForesightSizes, foresight.Parameters );

	/// <summary>Save or load everything, to carry on another time. It has to be for the same senses, choices and sizes.</summary>
	public void Pass( Parcel p )
	{
		(scaling ??= new Scaling( inputs )).Pass( p );
		foreach ( var net in new[] { policy, value, foresight } ) net?.Pass( p );
	}

	/// <summary>Train for a while. Can be called again to carry on, with the same worlds or changed ones.</summary>
	public void Run( IWorld[] worlds, PpoSettings s, Action<PpoProgress> report )
	{
		if ( worlds[0].Places > BlockSize )
			throw new ArgumentException( $"A world can have up to {BlockSize} places, and this one has {worlds[0].Places}. Use more worlds instead" );
		if ( scaling is null || scaling.KnowsNothing ) scaling = new Scaling( inputs, asItIs: !s.Rescale );

		// Everybody stays awake between jobs while this is going on, and goes home afterwards
		Dismiss();
		try { PlayAndStudy( worlds, s, report ); }
		finally { Dismiss(); }
	}

	void PlayAndStudy( IWorld[] worlds, PpoSettings s, Action<PpoProgress> report )
	{
		float[] middle = null, over = null;
		var (team, crew) = Hire( s, eager: true );
		var places = worlds[0].Places;
		var perJob = Math.Max( 1, Math.Min( BlockSize / places, 16 ) );
		var lines = Enumerable.Range( 0, worlds.Length * places ).Select( _ => new Fragment( Kind, longest: s.Horizon ) ).ToArray();
		var minds = lines.Select( _ => new float[Remembers] ).ToArray();

		// Who has done anything since their last round ended, and who did something in this step
		var (inRound, acted) = (new bool[lines.Length], new bool[lines.Length]);
		var (clock, nextReport, playing, entropy, total, sets) = (Stopwatch.StartNew(), s.ReportEvery, 0.0, 0.0, 0L, 0);
		while ( true )
		{
			var began = clock.Elapsed.TotalSeconds;
			(middle, over) = (scaling.Middle, scaling.Spread.Select( x => 1f / x ).ToArray());
			crew.Run( (worlds.Length + perJob - 1) / perJob, ( w, job ) => Play( team[w], job * perJob, Math.Min( worlds.Length, (job + 1) * perJob ) ) );
			playing += clock.Elapsed.TotalSeconds - began;
			total += lines.Sum( f => (long)f.Steps );
			entropy += Study( lines.Where( f => f.Steps > 0 ).ToArray(), s, (float)Math.Min( 1.0, clock.Elapsed.TotalSeconds / s.Seconds ) );
			sets++;

			var done = clock.Elapsed.TotalSeconds >= s.Seconds || s.Stop;
			if ( clock.Elapsed.TotalSeconds < nextReport && !done ) continue;
			nextReport = clock.Elapsed.TotalSeconds + s.ReportEvery;
			report?.Invoke( new PpoProgress( clock.Elapsed.TotalSeconds, total, total / clock.Elapsed.TotalSeconds, team.Sum( k => k.Reward ) / Math.Max( 1, team.Sum( k => k.Rounds ) ), entropy / sets, ValueLoss, playing / clock.Elapsed.TotalSeconds ) );
			(entropy, sets) = (0, 0);
			foreach ( var k in team ) (k.Reward, k.Rounds) = (0, 0);
			if ( done || s.Stop ) return;
		}

		void Play( Worker k, int firstWorld, int lastWorld )
		{
			var (here, count) = (new int[BlockSize], 0);
			var (memory, fresh) = (new float[BlockSize * Remembers], new bool[BlockSize]);
			for ( var line = firstWorld * places; line < lastWorld * places; line++ )
			{
				lines[line].Clear();
				minds[line].CopyTo( lines[line].Remembered, 0 );
			}
			for ( var t = 0; t < s.Horizon; t++ )
			{
				count = 0;
				for ( var line = firstWorld * places; line < lastWorld * places; line++ )
				{
					var f = lines[line];
					if ( !worlds[line / places].Playing( line % places ) )
					{
						// Whatever they did last was the end of it, for now
						if ( f.Steps > 0 && f.Ended[f.Steps - 1] == 0 ) f.Ended[f.Steps - 1] = 2;
						continue;
					}
					worlds[line / places].Look( line % places, k.Policy.Input, count * inputs );
					var seen = k.Policy.Input.AsSpan( count * inputs, inputs );
					f.See( seen );
					Rows.Change<Rescale>( seen, middle, over );
					worlds[line / places].Wonder( line % places, f.Wondered.AsSpan( f.Steps * Kind.Wonders, Kind.Wonders ) );
					minds[line].CopyTo( memory, count * Remembers );
					here[count++] = line;
					inRound[line] = acted[line] = true;
				}
				if ( count > 0 ) policy.Forward( k.Policy, count, 1, memory, fresh );
				for ( var n = 0; n < count; n++ )
				{
					var f = lines[here[n]];
					var chosen = f.Choices.AsSpan( f.Steps * groups.Length, groups.Length );
					f.LogChances[f.Steps] = Scores.Choose( k.Policy.Output.AsSpan( n * actions, actions ), groups, chosen, 1f, k.Dice );
					Array.Copy( k.Policy.Remembered, n * Remembers, minds[here[n]], 0, Remembers );
					worlds[here[n] / places].Act( here[n] % places, chosen );
				}
				for ( var world = firstWorld; world < lastWorld; world++ ) worlds[world].Step();
				for ( var n = 0; n < count; n++ )
				{
					var (f, world, place) = (lines[here[n]], worlds[here[n] / places], here[n] % places);
					k.Reward += f.Rewards[f.Steps] = world.Reward( place );
					var ended = world.Ended( place );
					f.Ended[f.Steps++] = (byte)(ended ? 1 : 0);
					if ( !ended ) continue;
					k.Rounds++;
					inRound[here[n]] = false;
					Array.Clear( minds[here[n]] );
				}
				for ( var line = firstWorld * places; line < lastWorld * places; line++ )
				{
					var (waited, f, world) = (inRound[line] && !acted[line], lines[line], worlds[line / places]);
					acted[line] = false;
					if ( !waited || !world.Ended( line % places ) ) continue;

					// It ended without them, perhaps on somebody else's turn, but it's still how their round went
					var reward = world.Reward( line % places );
					k.Reward += reward;
					k.Rounds++;
					inRound[line] = false;
					Array.Clear( minds[line] );
					if ( f.Steps > 0 ) (f.Rewards[f.Steps - 1], f.Ended[f.Steps - 1]) = (f.Rewards[f.Steps - 1] + reward, 1);
					else Array.Clear( f.Remembered );
				}
				for ( var world = firstWorld; world < lastWorld; world++ ) worlds[world].Continue();
			}
			for ( var line = firstWorld * places; line < lastWorld * places; line++ )
				if ( worlds[line / places].Playing( line % places ) ) worlds[line / places].Look( line % places, lines[line].After, 0 );
				else if ( lines[line].Steps > 0 && lines[line].Ended[lines[line].Steps - 1] == 0 ) lines[line].Ended[lines[line].Steps - 1] = 2;
		}
	}
}
