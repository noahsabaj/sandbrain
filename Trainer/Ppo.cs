using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;

namespace Sandbrain;

/// <summary>How to train. Everything but the workers, the worlds and the horizon can be changed along the way, from a progress report.</summary>
public sealed class PpoSettings
{
	public int Workers = Environment.ProcessorCount, Horizon = 32, Epochs = 3, BatchSize = 2048;

	/// <summary>How many worlds are played at once.</summary>
	public int Worlds = 256;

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

	/// <summary>Learn on the graphics card. It takes a lot at once to keep one busy, so it's for large networks and batches of about 16,000 or more.</summary>
	public bool Graphics;

	/// <summary>Set this from a progress report to finish early.</summary>
	public bool Stop;
}

/// <summary>How training is going.</summary>
public readonly record struct PpoProgress( double Seconds, long Decisions, double PerSecond, double AverageReward, double Entropy, double ValueLoss, double Playing, double Foreseen, double Moved );

/// <summary>
/// Learns to play a game by playing it, with PPO. Tell <see cref="Run"/> how to build the game's <see cref="IWorld"/>, and it plays
/// hundreds at once with one network, on every core. Or play the game somewhere else, and give what happened to <see cref="Study"/>.
/// The result loads into <see cref="NeuralNet"/>.
/// </summary>
public sealed partial class Ppo
{
	/// <summary>What the players see and decide, and how much they can remember.</summary>
	public Kind Kind { get; }
	int Remembers => Kind.Remembers;

	/// <summary>
	/// One of the things they decide can be a guess about something they can't see, such as where somebody is. The world knows the right answer, and that's what they
	/// learn to say, instead of whatever paid off. It teaches them to work things out from what they've seen and heard, a lot faster than winning and losing does.
	/// It only goes for practice on the card. This is the number of the first of those, and all that come after it are guesses too, and how much they count.
	/// </summary>
	internal int Guess = int.MaxValue;
	internal float Caring;

	readonly int inputs, actions;
	readonly int[] groups;
	internal readonly Network policy, value;
	readonly Random luck;

	/// <param name="kind">Who's to learn: what they see and decide, and what they think with.</param>
	public Ppo( Kind kind, int seed )
	{
		(Kind, inputs, groups, actions, luck, this.seed) = (kind, kind.Sees.Total, kind.Decides.Lengths, kind.Decides.Total, new Random( seed ), seed);
		var (hidden, habits) = (kind.Hidden, kind.Habits);
		scaling = new Scaling( inputs );
		policy = new Network( new NeuralNet( kind.Plan, luck, last: 0.01f ) );

		// With a memory, how good things are is judged from what's on the player's mind, which is a lot less to go through than everything they see
		var mind = kind.Plan.Mind.Length;
		value = new Network( new NeuralNet( Plan.Usual( Remembers > 0 ? [mind, .. hidden.TakeLast( 1 ), 1] : [inputs, .. hidden, 1] ), luck, last: 1f ) );
		if ( habits is null or [] )
			return;
		if ( habits.Length != actions )
			throw new ArgumentException( $"There are {actions} options but {habits.Length} habits" );

		// The last numbers in the network are the last layer's biases, one for each option
		for ( var a = 0; a < actions; a++ )
			policy.Parameters[^(actions - a)] = MathF.Log( MathF.Max( habits[a], 1e-4f ) );
		policy.Changed();
	}

	/// <summary>The usual middle and spread of each number players see, as worked out by <see cref="Study"/>.</summary>
	internal (float[] Middle, float[] Spread) InputScale => (scaling.Middle, scaling.Spread);

	/// <summary>Everything they've learned, ready for the game.</summary>
	public NeuralNet ForGame() => new NeuralNet( policy.Plan, policy.Parameters ).Taught( Kind.Sees, Kind.Decides, Kind.Rules ).Taking( InputScale.Middle, InputScale.Spread );

	/// <summary>Everything there is to keep besides the network itself, by name.</summary>
	IEnumerable<(string Name, Array All)> Rest => [.. scaling.Pieces, .. policy.Pieces( "player" )[1..], .. value.Pieces( "judge" )];

	/// <summary>How many decisions they've learned from.</summary>
	public long Decisions { get; private set; }
	readonly int seed;
	PpoSettings settings = new();
	Label last;

	/// <summary>Anything else about how it was taught that its file should say.</summary>
	public Dictionary<string, string> Notes { get; } = new();

	Dictionary<string, string> Story => new( Notes )
	{
		["with"] = $"s&brain {SandbrainVersion.Current}", ["decisions"] = $"{Decisions}", ["seed"] = $"{seed}", ["on"] = FormattableString.Invariant( $"{DateTime.UtcNow:yyyy-MM-dd HH:mm} UTC" ),
		["settings"] = FormattableString.Invariant( $"rate {settings.Rate:0.######}, patience {settings.Patience}, exploration {settings.Exploration:0.######}, {settings.Epochs} times over in {settings.BatchSize}s, stretches of {Stretch}" )
	};

	/// <summary>
	/// Package what they know as a file, for the game. If there's one there already, this is its next version, and the old one is kept beside
	/// it as a hidden file in case that was better.
	/// </summary>
	/// <param name="about">A line about it for people.</param>
	/// <param name="results">How good it is, by whatever tests the game has.</param>
	public Label Save( string path, string name, string about = "", Dictionary<string, double> results = null )
	{
		var (net, before) = (ForGame(), last);
		try { if ( File.Exists( path ) ) before = Label.Read( File.OpenRead( path ) ); }
		catch ( ArgumentException ) { } // Whatever that is, it's kept, and this one takes its place
		if ( last is not null && (last.Major, last.Minor).CompareTo( (before.Major, before.Minor) ) > 0 ) before = last;
		var fits = before is null || (before.Rules == net.Rules && Parts.Difference( before.Sees, net.Sees ) is null && Parts.Difference( before.Decides, net.Decides ) is null);
		var label = new Label { Name = name, About = about, Taught = Story, Results = results ?? new(), Parent = last?.Id ?? "", Major = before?.Major ?? 1, Minor = before?.Minor + 1 ?? 0 };
		if ( !fits ) (label.Major, label.Minor) = (before.Major + 1, 0);
		if ( last?.Id == net.Id ) (label.Major, label.Minor, label.Parent) = (last.Major, last.Minor, last.Parent);

		var folder = Directory.CreateDirectory( Path.GetDirectoryName( Path.GetFullPath( path ) ) ).FullName;
		if ( File.Exists( path ) ) File.Copy( path, Path.Combine( folder, $".{Path.GetFileName( path )}.before" ), true );
		File.WriteAllBytes( path + ".new", net.Save( label ) );
		File.Move( path + ".new", path, true );
		return last = label;
	}

	/// <summary>Everything it takes to carry on another time. It's the same kind of file as <see cref="Save"/> makes, with more in it.</summary>
	public byte[] Keep() => ForGame().Save( new Label { Name = Kind.Name, Major = last?.Major ?? 1, Minor = last?.Minor ?? 0, Parent = last?.Id ?? "", Taught = Story }, exact: true, Rest.Select( x => (x.Name, new[] { x.All.Length }, x.All) ) );

	/// <summary>Carry on from what was kept. If it's for a different kind of player, this says what's different.</summary>
	public void Resume( byte[] kept )
	{
		// Whoever's teaching could have a copy of the networks somewhere else
		Dismiss();
		var (label, pieces) = Package.Open( kept );
		var net = NeuralNet.Load( (label, pieces) );
		var was = new Kind { Sees = net.Sees, Decides = net.Decides, Plan = net.Plan };
		if ( Kind.Difference( was, Kind ) is { } difference ) throw new ArgumentException( $"That was kept from learning something else. {difference}" );
		if ( Rest.FirstOrDefault( x => !pieces.TryGetValue( x.Name, out var it ) || it.All.Length != x.All.Length ).Name is { } missing ) throw new ArgumentException( $"It can't carry on from that, because it hasn't the right {missing}. Is it only the network?" );
		foreach ( var (name, all) in Rest ) Array.Copy( pieces[name].All, all, all.Length );
		net.GetParameters().CopyTo( policy.Parameters, 0 );
		policy.Changed();
		value.Changed();
		(Decisions, last) = (long.Parse( label.Taught["decisions"] ), label.Parent == "" ? null : new Label { Name = label.Name, Major = label.Major, Minor = label.Minor, Id = label.Parent, Sees = label.Sees, Decides = label.Decides, Rules = label.Rules });
	}

	/// <summary>Train for a while. Can be called again to carry on, with the same worlds or changed ones.</summary>
	/// <param name="build">Builds a world, ready to start. It's given a different number each time, for the world to get its luck from, and several can be built at once.</param>
	public void Run( Func<int, IWorld> build, PpoSettings s, Action<PpoProgress> report )
	{
		var tables = Enumerable.Range( 0, s.Worlds ).Select( n => new Table( Kind, build, built + n, s.Worlds ) ).ToArray();
		if ( tables[0].Places.Length > BlockSize )
			throw new ArgumentException( $"A world can have up to {BlockSize} places, and this one has {tables[0].Places.Length}. Use more worlds instead" );
		if ( scaling.KnowsNothing && !s.Rescale ) scaling = new Scaling( inputs, asItIs: true );

		// Everybody stays awake between jobs while this is going on, and goes home afterwards
		Dismiss();
		try { PlayAndStudy( tables, s, report ); }
		finally
		{
			Dismiss();
			built = tables.Max( t => t.Number ) + 1;
		}
	}
	int built;

	/// <summary>Working space for each thread that plays, and how it's going.</summary>
	sealed class Player
	{
		public Network.Tape Tape;
		public Random Dice;
		public double Reward;
		public int Rounds;
	}

	void PlayAndStudy( Table[] tables, PpoSettings s, Action<PpoProgress> report )
	{
		float[] middle = null, over = null;
		Hire( s );
		var team = Enumerable.Range( 0, s.Workers ).Select( _ => new Player { Tape = new Network.Tape( policy, BlockSize ), Dice = new Random( luck.Next() ) } ).ToArray();
		var places = tables.SelectMany( t => t.Places ).ToArray();

		// A few worlds at a time, so that at least six players can think together, or more with the hardware in Apple's chips. But with few enough of
		// them that everybody's busy to the end
		var (seats, least) = (tables[0].Places.Length, Matrix.HasHardware ? 16 : 6);
		var perJob = Math.Clamp( s.Workers == 1 ? 16 : Math.Clamp( tables.Length / (s.Workers * 4), Math.Min( 16, (least + seats - 1) / seats ), 16 ), 1, BlockSize / seats );
		var fragments = places.Select( _ => new Fragment( Kind, longest: s.Horizon ) ).ToArray();
		var (clock, nextReport, playing, entropy, total, sets) = (Stopwatch.StartNew(), s.ReportEvery, 0.0, 0.0, 0L, 0);
		while ( true )
		{
			var began = clock.Elapsed.TotalSeconds;
			(middle, over) = (scaling.Middle, scaling.Spread.Select( x => 1f / x ).ToArray());
			crew.Run( (tables.Length + perJob - 1) / perJob, ( w, job ) => Play( team[w], job * perJob, Math.Min( tables.Length, (job + 1) * perJob ) ) );
			playing += clock.Elapsed.TotalSeconds - began;
			total += fragments.Sum( f => (long)f.Steps );
			entropy += Study( fragments.Where( f => f.Steps > 0 ).ToArray(), s, (float)Math.Min( 1.0, clock.Elapsed.TotalSeconds / s.Seconds ) );
			sets++;

			var done = clock.Elapsed.TotalSeconds >= s.Seconds || s.Stop;
			if ( clock.Elapsed.TotalSeconds < nextReport && !done ) continue;
			nextReport = clock.Elapsed.TotalSeconds + s.ReportEvery;
			report?.Invoke( new PpoProgress( clock.Elapsed.TotalSeconds, total, total / clock.Elapsed.TotalSeconds, team.Sum( k => k.Reward ) / Math.Max( 1, team.Sum( k => k.Rounds ) ), entropy / sets, ValueLoss, playing / clock.Elapsed.TotalSeconds, Foreseen, Moved ) );
			(entropy, sets) = (0, 0);
			foreach ( var k in team ) (k.Reward, k.Rounds) = (0, 0);
			if ( done || s.Stop ) return;
		}

		// A thread plays a few worlds, and thinks for everybody in them
		void Play( Player k, int firstTable, int lastTable )
		{
			var (first, last) = (firstTable * seats, lastTable * seats);
			var (here, memory, fresh) = (new int[BlockSize], new float[BlockSize * Remembers], new bool[BlockSize]);
			for ( var n = first; n < last; n++ ) Begin( n, places[n].Remembered );
			for ( var t = 0; t < s.Horizon; t++ )
			{
				var count = 0;
				for ( var n = first; n < last; n++ )
				{
					if ( !places[n].IsPlaying ) continue;
					See( n, k.Tape.Input.AsSpan( count * inputs, inputs ) );
					places[n].Remembered.CopyTo( memory, count * Remembers );
					here[count++] = n;
				}
				if ( count > 0 ) policy.Forward( k.Tape, count, 1, memory, fresh );
				for ( var n = 0; n < count; n++ )
				{
					if ( Remembers > 0 ) k.Tape.Remembered( n, places[here[n]].Remembered );
					Choose( k, here[n], k.Tape.Output.AsSpan( n * actions, actions ) );
				}
				MoveOn( k, firstTable, lastTable );
			}
			for ( var n = first; n < last; n++ ) End( n );
		}

		void Begin( int n, ReadOnlySpan<float> remembered )
		{
			fragments[n].Clear();
			remembered.CopyTo( fragments[n].Remembered );
		}
		void See( int n, Span<float> seen )
		{
			var (p, f) = (places[n], fragments[n]);
			f.See( p.View );

			p.View.CopyTo( seen );
			Rows.Change<Rescale>( seen, middle, over );
		}
		void Choose( Player k, int n, ReadOnlySpan<float> scores )
		{
			var f = fragments[n];
			var chosen = f.Choices.AsSpan( f.Steps * groups.Length, groups.Length );
			f.LogChances[f.Steps++] = Scores.Choose( scores, groups, chosen, 1f, k.Dice );
			places[n].Choose( chosen );
		}
		void MoveOn( Player k, int firstTable, int lastTable )
		{
			for ( var n = firstTable; n < lastTable; n++ ) tables[n].Step();
			for ( var n = firstTable * seats; n < lastTable * seats; n++ )
			{
				// It can end without them, perhaps on somebody else's turn, but it's still how their round went. Whatever happens between rounds isn't their doing
				var (p, f) = (places[n], fragments[n]);
				if ( p.InRound )
				{
					k.Reward += p.Reward;
					f.CameTo( p.Reward, p.Ended, started: p.Decided );
					if ( p.Ended )
					{
						k.Rounds++;
						Array.Clear( p.Remembered );
					}
				}
				(p.InRound, p.Decided) = (p.InRound && !p.Ended, false);
			}
		}
		void End( int n )
		{
			if ( places[n].IsPlaying ) places[n].View.CopyTo( fragments[n].After, 0 );
			else fragments[n].Pause();
		}
	}
}
