using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;

namespace Sandbrain;

/// <summary>One kind of player, learning from every game at once.</summary>
sealed class Learner
{
	/// <summary>How many decisions to learn from at a time.</summary>
	public const int Lot = 16384;

	public readonly Kind Kind;
	public int Waiting { get; private set; }

	/// <summary>How many decisions it has been given to learn from this time.</summary>
	public long Practised => total - before;

	readonly Ppo ppo;
	readonly PpoSettings settings;
	readonly List<Fragment> waiting = new();
	readonly ConcurrentBag<Fragment> spare = new();
	readonly Dictionary<string, (double Sum, int Count)> notes = new();
	Task learning = Task.CompletedTask;
	readonly string ending;
	int version, rounds, late;
	bool resumed;

	/// <summary>Whether it's learned anything this time. If it hasn't, there's nothing worth keeping.</summary>
	public bool HasLearned { get; private set; }
	long total, before, reported;
	double reward, unsure, lastReport;

	public Learner( Kind kind, Options options, ulong seed )
	{
		Kind = kind;
		ppo = new Ppo( kind.Inputs, kind.Choices, kind.Hidden, seed, kind.Habits.Length > 0 ? kind.Habits : null, kind.Memory, kind.LooksAhead, kind.Wonders, kind.Notes ) { Stretch = Math.Min( options.Whole( "stretch", 32 ), Fragment.Longest ) };
		ending = options["as", ""];
		settings = new PpoSettings { Workers = 4, Patience = kind.Patience, Rate = options.Number( "rate", kind.Remembers > 0 ? 0.002f : 0.001f ), BatchSize = kind.Remembers > 0 ? options.Whole( "batch", 4096 ) : 1024, Epochs = options.Whole( "epochs", 4 ), Exploration = options.Number( "explore", 0.01f ) };
	}

	/// <summary>Take in what a game has sent.</summary>
	public void Read( Parcel p )
	{
		var (fragments, said) = (0, 0);
		p.Pass( ref fragments );
		for ( var n = 0; n < fragments; n++ )
		{
			if ( !spare.TryTake( out var f ) ) f = new Fragment( Kind );
			f.Clear();
			f.Pass( p, Kind );
			reward += f.Rewards.Take( f.Steps ).Sum();
			rounds += f.Ended.Take( f.Steps ).Count( e => e > 0 );

			// Something they'd hardly do any more isn't worth learning from
			if ( version - f.Version > 12 )
			{
				late += f.Steps;
				spare.Add( f );
				continue;
			}
			waiting.Add( f );
			Waiting += f.Steps;
			total += f.Steps;
		}
		p.Pass( ref said );
		for ( ; said > 0; said-- )
		{
			var (name, value) = ("", 0f);
			p.Pass( ref name );
			p.Pass( ref value );
			var (sum, seen) = notes.GetValueOrDefault( name );
			notes[name] = (sum + value, seen + 1);
		}
	}

	/// <summary>Whether it's in the middle of learning. It can still be sent more in the meantime.</summary>
	public bool IsLearning => !learning.IsCompleted;

	/// <summary>Start learning from everything that's waiting, and then give the games what comes of it.</summary>
	/// <param name="keep">Where to keep everything afterwards, if it's time to.</param>
	public void Learn( float progress, string post, string keep )
	{
		Finish();
		var (lot, learned) = (waiting.ToArray(), total);
		waiting.Clear();
		Waiting = 0;
		learning = Task.Factory.StartNew( () =>
		{
			unsure = ppo.Study( lot, settings, progress );
			HasLearned = true;
			foreach ( var f in lot ) spare.Add( f );
			Publish( post, progress );
			if ( keep is not null ) Keep( keep, learned );
		}, TaskCreationOptions.LongRunning );
	}

	/// <summary>Wait for it to finish, and pass on anything that went wrong.</summary>
	public void Finish() => learning.GetAwaiter().GetResult();

	/// <summary>Keep everything, in case training's cut off or there's more to do another day.</summary>
	public void Keep( string folder ) => Keep( folder, total );

	void Keep( string folder, long learned )
	{
		using var p = new Parcel();
		var about = About;
		p.Pass( ref about );
		p.Pass( ref learned );
		ppo.Pass( p );
		Directory.CreateDirectory( folder );

		// Starting afresh might have been a mistake, so what was there is kept until the next time
		var path = PathIn( folder );
		if ( !resumed && File.Exists( path ) ) File.Copy( path, path + ".before", true );
		resumed = true;
		Leave( path, p.Seal() );
	}

	/// <summary>Everything about them that has to be the same for them to carry on from last time.</summary>
	string About => $"{Kind.Name}, who sees {Kind.Inputs}, decides {string.Join( ' ', Kind.Choices )}, thinks with {string.Join( ' ', Kind.Hidden )}, remembers {Kind.Memory}, keeps {Kind.Notes} pages of notes and wonders about {Kind.Wonders} things{(Kind.LooksAhead ? ", looking ahead" : "")}";
	string PathIn( string folder ) => Path.Combine( folder, Kind.Name + ending + ".state" );

	/// <summary>Carry on from last time. Returns how many decisions it had learned from, or null if there's nothing to go on from.</summary>
	public long? Resume( string folder )
	{
		var path = PathIn( folder );
		if ( !File.Exists( path ) ) return null;
		var bytes = File.ReadAllBytes( path );
		using var p = new Parcel( bytes, bytes.Length );
		var about = "";
		p.Pass( ref about );
		if ( about != About )
			throw new Exception( $"{Kind.Name} isn't the same as last time, so it can't carry on. Leave out resume=true to start afresh.\nLast time: {about}\nNow:       {About}" );
		p.Pass( ref total );
		ppo.Pass( p );
		resumed = true;
		return before = reported = total;
	}

	/// <summary>Give the games the latest network, and say how far through training it is.</summary>
	public void Publish( string folder, float progress )
	{
		var ahead = ppo.ForesightSizes.Length > 0;
		var lesson = new Lesson { Version = ++version, Progress = progress, Sizes = ppo.PolicySizes, Weights = ppo.PolicyForGame().GetParameters(), AheadSizes = ppo.ForesightSizes, AheadWeights = ahead ? ppo.ForesightForGame().GetParameters() : null, Spread = ahead ? ppo.InputScale.Spread : null };
		using var p = new Parcel();
		lesson.Pass( p );
		Leave( Path.Combine( folder, $"net_{Kind.Name}.bin" ), p.Seal() );
	}

	/// <summary>Put a file there all at once, so nobody finds half of it.</summary>
	static void Leave( string path, byte[] bytes )
	{
		File.WriteAllBytes( path + ".new", bytes );
		File.Move( path + ".new", path, true );
	}

	public string Report( double seconds )
	{
		var speed = (total - reported) / Math.Max( seconds - lastReport, 0.1 );
		var line = $"{seconds / 60,5:0.0} min  {Kind.Name}: {total / 1e6:0.00} million decisions ({speed:N0} a second), reward {reward / Math.Max( rounds, 1 ):0.00} a round, {unsure:0.00} unsure"
			+ (Kind.LooksAhead ? $", foresees {ppo.Foresees:P0}" : "") + (Kind.Wonders > 0 ? $", guesses {ppo.Guesses:P0}" : "")
			+ string.Concat( notes.OrderBy( n => n.Key ).Select( n => $", {n.Key} {n.Value.Sum / n.Value.Count:0.##}" ) ) + (late > 0 ? $", {late:N0} too late" : "");
		(reported, lastReport, reward, rounds, late) = (total, seconds, 0, 0, 0);
		notes.Clear();
		return line;
	}

	/// <summary>Write the network as code, so it's part of the game from then on.</summary>
	public string Save( string folder )
	{
		string Number( float x ) => x.ToString( "R", System.Globalization.CultureInfo.InvariantCulture ) + "f";
		string List( float[] all ) => string.Join( ", ", all.Select( x => Number( (float)Math.Round( x, 5 ) ) ) );
		string Whole( int[] all ) => string.Join( ", ", all );
		var (name, middle, spread, ahead) = (Kind.Name + ending, ppo.InputScale.Middle, ppo.InputScale.Spread, "");
		if ( ppo.ForesightSizes.Length > 0 )
			ahead = $"\n\tpublic override int[] AheadSizes => [{Whole( ppo.ForesightSizes )}];\n\tpublic override string AheadData => \"{ppo.ForesightAsTaught().Save( out var aheadScale )}\";\n\tpublic override bool AheadIsScaled => true;\n\tpublic override float AheadScale => {Number( aheadScale )};";
		var text = new NeuralNet( ppo.PolicySizes, ppo.Policy, Kind.Memory, Kind.Notes ).Save( out var scale );

		// A short practice can come out worse than the last one, so that one's kept beside it
		var path = Path.Combine( Directory.CreateDirectory( folder ).FullName, name + "Brain.cs" );
		if ( File.Exists( path ) ) File.Copy( path, path + ".before", true );
		File.WriteAllText( path, $$"""
			// Trained by s&brain {{SandbrainVersion.Current}}. Don't edit it: practise again instead.
			namespace Sandbrain;

			public sealed class {{new string( name.Where( char.IsLetterOrDigit ).ToArray() )}}Brain : SavedBrain
			{
				public override string Name => "{{name}}";
				public override int[] Sizes => [{{Whole( ppo.PolicySizes )}}];
				public override int Memory => {{Kind.Memory}};
				public override int Notes => {{Kind.Notes}};
				public override float Scale => {{Number( scale )}};
				public override float[] Middle => [{{List( middle )}}];
				public override float[] Spread => [{{List( spread )}}];
				public override string Data => "{{text}}";{{ahead}}
			}

			""" );
		return path;
	}
}

/// <summary>Collects what the games send, and teaches everyone in it.</summary>
/// <param name="post">Where the games and this program leave things for each other.</param>
/// <param name="kept">Where to keep what's been learned so far, if anywhere.</param>
sealed class School( string post, Options options, string kept = null )
{
	public readonly Dictionary<string, Learner> Players = new();
	public double? LearningSince { get; private set; }

	/// <summary>When the games last sent anything, in minutes since the start.</summary>
	public double HeardAt { get; private set; }

	/// <summary>How far through training it is. It's over at 1.</summary>
	public double Progress { get; private set; }

	readonly Dictionary<Learner, double> keptAt = new();
	readonly string only = options["only", null];
	byte[] parcel;
	double nextReport;

	/// <summary>Collect what the games have sent, and learn from it if there's enough.</summary>
	/// <param name="now">Minutes since the start.</param>
	/// <param name="length">Minutes to learn for.</param>
	/// <param name="enough">Or how many decisions everybody has to learn from, if it's more than 0.</param>
	/// <returns>Whether there was anything to do.</returns>
	public bool Attend( double now, double length, double enough = 0 )
	{
		var found = false;
		foreach ( var file in Directory.EnumerateFiles( post, "player_*.bin" ).ToArray() )
			if ( Games.Take( file, ref parcel ) is > 0 and var size ) Meet( new Parcel( parcel, size ) );
		foreach ( var file in Directory.EnumerateFiles( post, "moves_*.bin" ).ToArray() )
		{
			// When there's plenty to be going on with, leave the rest where it is. The games wait if it isn't picked up
			if ( Players.Values.Any( p => p.Waiting >= Learner.Lot * 2 ) ) break;
			if ( Games.Take( file, ref parcel ) is not (> 0 and var size) ) continue;
			using var p = new Parcel( parcel, size );
			var name = "";
			p.Pass( ref name );
			Players.GetValueOrDefault( name )?.Read( p );
			HeardAt = now;
			found = true;
		}

		// Each kind of player learns at the same time as the others, and as more is coming in
		foreach ( var p in Players.Values.Where( p => p.Waiting >= Learner.Lot && !p.IsLearning ) )
		{
			LearningSince ??= now;
			Progress = enough > 0 ? Players.Values.Min( x => x.Practised ) / enough : (now - LearningSince.Value) / length;
			var keep = kept is not null && now - keptAt[p] > 5;
			if ( keep ) keptAt[p] = now;
			p.Learn( (float)Math.Min( 1.0, Progress ), post, keep ? kept : null );
			found = true;
		}

		void Meet( Parcel about )
		{
			var kind = new Kind();
			kind.Pass( about );
			if ( Players.ContainsKey( kind.Name ) || (only is not null && only != kind.Name) ) return;
			var p = Players[kind.Name] = new Learner( kind, options, (ulong)Random.Shared.NextInt64() );
			keptAt[p] = HeardAt = now;
			if ( options["resume", "false"] == "true" && p.Resume( kept ) is { } before ) Console.WriteLine( $"{kind.Name} carries on from {before / 1e6:0.0} million decisions" );
			p.Publish( post, 0f );
			Console.WriteLine( $"{kind.Name}: sees {kind.Inputs} numbers, decides {string.Join( " and ", kind.Choices.Select( c => $"one of {c}" ) )}" );
		}
		return found;
	}

	/// <summary>Print how everyone's getting on, every quarter of a minute.</summary>
	public void Report( double seconds )
	{
		if ( LearningSince is null || seconds < nextReport )
			return;
		nextReport = seconds + 15;
		foreach ( var p in Players.Values ) Console.WriteLine( p.Report( seconds ) );
	}
}
