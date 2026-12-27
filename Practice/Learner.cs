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
	string Name => Kind.Name + ending;
	public int Waiting { get; private set; }

	/// <summary>How many decisions it has been given to learn from this time.</summary>
	public long Practised => total - before;

	readonly Ppo ppo;
	readonly PpoSettings settings;
	readonly List<Fragment> waiting = new();
	readonly ConcurrentBag<Fragment> spare = new();
	readonly Dictionary<string, (double Sum, int Count)> notes = new();
	Dictionary<string, double> results = new();
	Task learning = Task.CompletedTask;
	readonly string ending;
	int version, rounds, late;
	bool resumed;

	/// <summary>Whether it's learned anything this time. If it hasn't, there's nothing worth keeping.</summary>
	public bool HasLearned { get; private set; }
	long total, before, reported;
	double reward, unsure, lastReport;

	public Learner( Kind kind, Options options, int seed )
	{
		Kind = kind;
		ppo = new Ppo( kind, seed ) { Stretch = Math.Min( options.Whole( "stretch", 32 ), Fragment.Longest ) };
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
		var lot = waiting.ToArray();
		waiting.Clear();
		Waiting = 0;
		learning = Task.Factory.StartNew( () =>
		{
			unsure = ppo.Study( lot, settings, progress );
			HasLearned = true;
			foreach ( var f in lot ) spare.Add( f );
			Publish( post, progress );
			if ( keep is not null ) Keep( keep );
		}, TaskCreationOptions.LongRunning );
	}

	/// <summary>Wait for it to finish, and pass on anything that went wrong.</summary>
	public void Finish() => learning.GetAwaiter().GetResult();

	/// <summary>Keep everything, in case training's cut off or there's more to do another day.</summary>
	public void Keep( string folder )
	{
		Directory.CreateDirectory( folder );

		// Starting afresh might have been a mistake, so what was there is kept until the next time
		var path = PathIn( folder );
		if ( !resumed && File.Exists( path ) ) File.Copy( path, path + ".before", true );
		resumed = true;
		Leave( path, ppo.Keep() );
	}
	string PathIn( string folder ) => Path.Combine( folder, "training_" + Package.FileFor( Name ) );

	/// <summary>Carry on from last time. Returns how many decisions it had learned from, or null if there's nothing to go on from.</summary>
	public long? Resume( string folder )
	{
		var path = PathIn( folder );
		if ( !File.Exists( path ) ) return null;
		try { ppo.Resume( File.ReadAllBytes( path ) ); }
		catch ( ArgumentException e ) { throw new Exception( $"{Kind.Name} isn't the same as last time, so it can't carry on. Leave out resume=true to start afresh. {e.Message}" ); }
		resumed = true;
		return before = reported = total = ppo.Decisions;
	}

	/// <summary>Give the games the latest network, and say how far through training it is.</summary>
	public void Publish( string folder, float progress )
	{
		var lesson = new Lesson { Version = ++version, Progress = progress, Net = ppo.ForGame() };
		using var p = new Parcel();
		lesson.Pass( p );
		Leave( Path.Combine( folder, $"{Protocol.Net}{Kind.Name}.bin" ), p.Seal() );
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
		var average = reward / Math.Max( rounds, 1 );
		results = new[] { (Key: "reward a round", Value: average) }.Concat( notes.OrderBy( n => n.Key ).Select( n => (n.Key, n.Value.Sum / n.Value.Count) ) ).ToDictionary( x => x.Item1, x => x.Item2 );
		var line = $"{seconds / 60,5:0.0} min  {Kind.Name}: {total / 1e6:0.00} million decisions ({speed:N0} a second), reward {average:0.00} a round, {unsure:0.00} unsure"
			+ string.Concat( results.Skip( 1 ).Select( r => $", {r.Key} {r.Value:0.##}" ) ) + (late > 0 ? $", {late:N0} too late" : "");
		(reported, lastReport, reward, rounds, late) = (total, seconds, 0, 0, 0);
		notes.Clear();
		return line;
	}

	/// <summary>Package the network, so it's part of the game from then on.</summary>
	public string Save( string folder )
	{
		return $"{ppo.Save( Path.Combine( folder, Package.FileFor( Name ) ), Name, results: results )}\nin {folder}";
	}
}

/// <summary>Collects what the games send, and teaches everyone in it.</summary>
/// <param name="post">Where the games and this program leave things for each other.</param>
/// <param name="kept">Where to keep what's been learned so far.</param>
sealed class School( string post, Options options, string kept )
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
	public bool Attend( double now, double length, double enough )
	{
		var found = false;
		foreach ( var file in Directory.EnumerateFiles( post, $"{Protocol.Player}*.bin" ).ToArray() )
			if ( Games.Take( file, ref parcel ) is > 0 and var size ) Meet( new Parcel( parcel, size ) );
		foreach ( var file in Directory.EnumerateFiles( post, $"{Protocol.Moves}*.bin" ).ToArray() )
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
			var keep = now - keptAt[p] > 5;
			if ( keep ) keptAt[p] = now;
			p.Learn( (float)Math.Min( 1.0, Progress ), post, keep ? kept : null );
			found = true;
		}

		void Meet( Parcel about )
		{
			var (version, kind) = ("", new Kind());
			about.Pass( ref version );
			if ( version != SandbrainVersion.Current ) throw new Exception( $"The game has another version of s&brain in it than this one, which is {SandbrainVersion.Current}. Run install.sh on it again" );
			kind.Pass( about );
			if ( Players.ContainsKey( kind.Name ) || (only is not null && only != kind.Name) ) return;
			var p = Players[kind.Name] = new Learner( kind, options, Random.Shared.Next() );
			keptAt[p] = HeardAt = now;
			if ( options.Flag( "resume" ) && p.Resume( kept ) is { } before ) Console.WriteLine( $"{kind.Name} carries on from {before / 1e6:0.0} million decisions" );
			p.Publish( post, 0f );
			Console.WriteLine( $"{kind.Name}: sees {kind.Sees.Total} numbers ({kind.Sees}), and decides {string.Join( " and ", kind.Decides.Select( d => $"{d.Name} out of {d.Length}".Trim() ) )}" );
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
