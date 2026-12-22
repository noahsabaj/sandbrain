using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Sandbrain;

/// <summary>Puts together what every play found, and says what's worth looking into.</summary>
sealed partial class Report
{
	const float Cell = 32f;

	public sealed class Problem
	{
		public string Kind { get; set; }
		public float Time { get; set; }
		public float[] Where { get; set; }
		public string[] State { get; set; }
		public float[][] Trail { get; set; }
	}
	sealed class SpotSent { public int[] At { get; set; } public int[] Ways { get; set; } }
	sealed class PlaySent
	{
		public float Time { get; set; }
		public Problem[] Problems { get; set; }
		public Dictionary<string, float> Happened { get; set; }
		public string[] Began { get; set; }
		public int Falls { get; set; }
		public int Finish { get; set; }
		public float[][] Been { get; set; }
		public string[] CouldBe { get; set; }
		public bool NewMap { get; set; }
		public SpotSent[] Spots { get; set; }
		public int[][] Tries { get; set; }
	}
	sealed class Named { public string Name { get; set; } public int[] At { get; set; } }
	sealed class PlaceSent { public string Player { get; set; } public float[] Start { get; set; } public int[][] ClosedOff { get; set; } public Named[] Names { get; set; } }

	/// <summary>Somewhere to stand, as every game together knows it.</summary>
	sealed class Spot
	{
		public int[] At;
		public int Visits, Tries, Trapped, Entered;
		public float Seconds;
		public bool NoWayBack;
	}

	/// <summary>One game's own numbering of the spots.</summary>
	sealed class Map
	{
		public readonly List<Spot> Spots = new();
		public readonly List<int[]> Ways = new();
		public HashSet<int> OneWay = new();
		public readonly Dictionary<int, int> Tries = new();
		public int Judged;
	}

	/// <summary>Something the report says.</summary>
	public sealed record Finding( string Level, string Title, string Text, float[] Where, float[][][] Trails, string[] Lines );

	readonly string title, scene;
	readonly Dictionary<(int, int, int), Spot> spots = new();
	readonly Dictionary<string, Map> maps = new();
	readonly List<PlaySent> plays = new();
	readonly HashSet<string> couldBe = new(), seen = new();
	readonly List<(Problem Problem, int Play)> problems = new();
	readonly Dictionary<string, (int Count, string Title, string Message, string[] Frames)> errors = new();
	PlaceSent place;
	double played;

	public Report( string title, string scene ) => (this.title, this.scene) = (title, scene);
	public int Plays => plays.Count;
	public bool Started => place is not null || plays.Count > 0;
	public string Progress => $"{plays.Count} plays, {played / 3600:0.0} hours of game time. Been to {Share( spots.Values.Count( s => s.Visits > 0 ), spots.Count )} of the floor, seen {plays.SelectMany( p => p.Happened.Keys ).Distinct().Count()} things happen, {problems.Count} got stuck or fell out";

	static string Share( double part, double whole ) => whole == 0 ? "none" : part >= whole ? "all" : $"{Math.Clamp( part / whole * 100, part > 0 ? 1 : 0, 99 ):0}%";

	// --- Listening ---

	[GeneratedRegex( @"\t(?:[\w.]+\.)?(\w*Exception): ([^\n]*)\n((?:\s+at [^\n]*\n?)+)" )] private static partial Regex Error();
	[GeneratedRegex( @"^\s*at (.+?)(?: in (.+):line (\d+))?\s*$" )] private static partial Regex Frame();
	[GeneratedRegex( @"\d+" )] private static partial Regex Numbers();

	/// <summary>Find errors in the engine's own logs, which say what line of code they came from.</summary>
	public void ReadErrors( string logs, DateTime since )
	{
		if ( !Directory.Exists( logs ) ) return;
		foreach ( var file in Directory.EnumerateFiles( logs, "sbox-server*.log" ).Where( f => File.GetLastWriteTimeUtc( f ) >= since ) )
		{
			string text;
			using ( var stream = new FileStream( file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite ) )
			using ( var r = new StreamReader( stream ) ) text = r.ReadToEnd();
			foreach ( Match m in Error().Matches( text.Replace( "\r", "" ) ) )
			{
				var frames = new List<(string Text, string Place)>();
				foreach ( var line in m.Groups[3].Value.Split( '\n' ) )
				{
					// The games share these files, and sometimes write over each other
					if ( line.Contains( '[' ) || Frame().Match( line ) is not { Success: true } f ) continue;
					var from = f.Groups[2].Value;
					if ( from.Contains( "SandbrainPlaytest" ) || f.Groups[1].Value.StartsWith( "Sandbrain." ) || f.Groups[1].Value.Contains( "TimedCallbackList" ) ) continue;
					var own = from.Length > 0 && !Path.IsPathRooted( from );
					frames.Add( (f.Groups[1].Value + (own ? $"   {from}:{f.Groups[3].Value}" : ""), own ? $"{from}:{f.Groups[3].Value}" : null) );
				}
				var place = frames.Select( f => f.Place ).FirstOrDefault( f => f is not null );
				if ( frames.Count == 0 ) continue;
				var key = $"{m.Groups[1].Value} {place ?? Numbers().Replace( m.Groups[2].Value, "#" )}";
				if ( !errors.TryGetValue( key, out var e ) )
					e = (0, $"{m.Groups[1].Value}{(place is null ? "" : $" in {place}")}", m.Groups[2].Value.Trim(), frames.Select( f => f.Text ).Take( 6 ).ToArray());
				errors[key] = e with { Count = e.Count + 1 };
			}
		}
	}

	/// <summary>Take in what the games have sent.</summary>
	public bool Collect( string post )
	{
		var any = false;
		foreach ( var file in Directory.EnumerateFiles( post, "place_*.bin" ).ToArray() )
			if ( Read<PlaceSent>( file ) is { } p ) place ??= p;
		foreach ( var file in Directory.EnumerateFiles( post, "play_*.bin" ).OrderBy( f => int.Parse( Path.GetFileNameWithoutExtension( f ).Split( '_' )[2] ) ).ToArray() )
			if ( Read<PlaySent>( file ) is { } p ) { Add( p, Path.GetFileName( file ).Split( '_' )[1] ); any = true; }
		return any;
	}

	static T Read<T>( string file ) where T : class => Games.Take( file ) is { } bytes ? JsonSerializer.Deserialize<T>( bytes.AsSpan( 4 ) ) : null;

	void Add( PlaySent p, string game )
	{
		played += p.Time;
		plays.Add( p );
		couldBe.UnionWith( p.CouldBe );
		seen.UnionWith( p.Began );
		seen.UnionWith( p.Happened.Keys );
		foreach ( var problem in p.Problems ) problems.Add( (problem, plays.Count) );

		if ( p.NewMap || !maps.ContainsKey( game ) ) maps[game] = new Map();
		var map = maps[game];
		foreach ( var s in p.Spots )
		{
			var key = ((int)MathF.Floor( s.At[0] / Cell ), (int)MathF.Floor( s.At[1] / Cell ), (int)MathF.Round( s.At[2] / 24f ));
			if ( !spots.TryGetValue( key, out var spot ) ) spots[key] = spot = new Spot { At = s.At };
			map.Spots.Add( spot );
			map.Ways.Add( s.Ways );
		}
		foreach ( var b in p.Been )
		{
			var spot = map.Spots[(int)b[0]];
			spot.Visits++;
			spot.Seconds += b[1];
		}
		foreach ( var t in p.Tries )
		{
			map.Spots[t[0]].Tries += t[1] - map.Tries.GetValueOrDefault( t[0] );
			map.Tries[t[0]] = t[1];
		}

		// Places you can walk into but not out of
		if ( map.Judged != map.Spots.Count )
		{
			map.Judged = map.Spots.Count;
			var into = new List<int>[map.Spots.Count];
			for ( var i = 0; i < into.Length; i++ ) into[i] = new();
			for ( var i = 0; i < into.Length; i++ )
				foreach ( var way in map.Ways[i].Where( w => w < into.Length ) ) into[way].Add( i );
			// The main part of the level is the biggest piece you can go all round. Some games start you off outside it
			static HashSet<int> Spread( int from, Func<int, IEnumerable<int>> ways )
			{
				var all = new HashSet<int> { from };
				var next = new Queue<int>( all );
				while ( next.TryDequeue( out var i ) )
					foreach ( var to in ways( i ) )
						if ( all.Add( to ) ) next.Enqueue( to );
				return all;
			}
			var random = new Random( 1 );
			var (back, biggest) = (new HashSet<int>(), 0);
			for ( var attempt = 0; attempt < 8; attempt++ )
			{
				var from = attempt == 0 ? 0 : random.Next( into.Length );
				var home = Spread( from, i => into[i] );
				var round = Spread( from, i => map.Ways[i].Where( w => w < into.Length ) );
				round.IntersectWith( home );
				if ( round.Count > biggest ) (back, biggest) = (home, round.Count);
			}
			map.OneWay = Enumerable.Range( 0, map.Spots.Count ).Where( i => !back.Contains( i ) ).ToHashSet();
			foreach ( var spot in map.Spots ) spot.NoWayBack = false;
			foreach ( var i in map.OneWay ) map.Spots[i].NoWayBack = true;
		}
		foreach ( var b in p.Been.Where( b => map.OneWay.Contains( (int)b[0] ) ) )
		{
			map.Spots[(int)b[0]].Entered++;
			if ( map.OneWay.Contains( p.Finish ) ) map.Spots[(int)b[0]].Trapped++;
		}
	}

	// --- Making sense of it ---

	/// <summary>Spots that touch each other, in groups, biggest first.</summary>
	static List<List<T>> Together<T>( IEnumerable<T> all, Func<T, int[]> at )
	{
		var left = all.GroupBy( s => ((int)MathF.Floor( at( s )[0] / Cell ), (int)MathF.Floor( at( s )[1] / Cell )) ).ToDictionary( g => g.Key, g => g.ToList() );
		var groups = new List<List<T>>();
		while ( left.Count > 0 )
		{
			var first = left.First();
			var start = first.Value[^1];
			Take( first.Key, start );
			var group = new List<T> { start };
			for ( var i = 0; i < group.Count; i++ )
			{
				var p = at( group[i] );
				for ( var x = -1; x <= 1; x++ )
					for ( var y = -1; y <= 1; y++ )
					{
						var key = ((int)MathF.Floor( p[0] / Cell ) + x, (int)MathF.Floor( p[1] / Cell ) + y);
						if ( !left.TryGetValue( key, out var here ) ) continue;
						foreach ( var s in here.Where( s => Math.Abs( at( s )[2] - p[2] ) < 50 ).ToArray() ) { Take( key, s ); group.Add( s ); }
					}
			}
			groups.Add( group );
		}
		return groups.OrderByDescending( g => g.Count ).ToList();

		void Take( (int, int) key, T s )
		{
			left[key].Remove( s );
			if ( left[key].Count == 0 ) left.Remove( key );
		}
	}

	static float[] Middle( IEnumerable<int[]> all )
	{
		// The member nearest the average, so it's always somewhere real
		var list = all.ToList();
		var mean = Enumerable.Range( 0, 3 ).Select( i => (float)list.Average( p => p[i] ) ).ToArray();
		return list.MinBy( p => Enumerable.Range( 0, 3 ).Sum( i => (p[i] - mean[i]) * (p[i] - mean[i]) ) ).Select( x => (float)x ).ToArray();
	}

	HashSet<string> common;

	string Near( float[] where )
	{
		var spot = $"({where[0]:0}, {where[1]:0}, {where[2]:0})";
		var dull = new[] { "Object", "GameObject", "Collider", "Mesh", "Cube", "Block", "Wall" };
		// A name that lots of things have doesn't say where
		common ??= place?.Names.GroupBy( n => n.Name ).Where( g => g.Count() > 6 ).Select( g => g.Key ).ToHashSet() ?? new();
		var near = place?.Names.Where( n => !common.Contains( n.Name ) && !dull.Contains( n.Name ) && !n.Name.StartsWith( "s&brain" ) )
			.Select( n => (n.Name, Far: Math.Sqrt( Enumerable.Range( 0, 3 ).Sum( i => (n.At[i] - where[i]) * (n.At[i] - where[i]) ) )) ).Where( n => n.Far < 200 ).OrderBy( n => n.Far ).Select( n => n.Name ).FirstOrDefault();
		return near is null ? spot : $"{spot}, near \"{near}\"";
	}

	static string Times( int n ) => n == 1 ? "once" : n == 2 ? "twice" : $"{n:N0} times";
	static string Size( int cells ) => $"{cells * Cell * Cell / 1550f:0} m²";

	List<Finding> Findings()
	{
		var all = new List<Finding>();
		foreach ( var e in errors.Values.OrderByDescending( e => e.Count ) )
			all.Add( new( "Broken", e.Title, $"{e.Message} The game's code went wrong here at least {Times( e.Count )}.", null, null, e.Frames ) );

		if ( plays.Count > 0 && spots.Values.Count( s => s.Visits > 0 ) < 4 )
			all.Add( new( "Broken", $"The player hardly moved in any play", $"The object it took for the player is \"{place?.Player}\". If that's wrong, say which it is with player=<name>, and take no notice of the rest of this.", null, null, [] ) );

		var explain = new Dictionary<string, string>
		{
			["Stuck in place"] = "The player was shut in and couldn't get out in any direction, even by jumping or pressing every button.",
			["Controls do nothing"] = "There was room to move, but nothing the player pressed did anything for at least half a minute.",
			["Fell out of the world"] = "The player went on falling and the game never brought them back.",
			["No player"] = "Nobody could find who the player is. Say which object it is with player=<name>."
		};
		foreach ( var kind in problems.GroupBy( p => p.Problem.Kind ) )
		{
			var left = kind.ToList();
			while ( left.Count > 0 )
			{
				var first = left[0].Problem;
				// Losing the controls has to do with what had just happened, and not with where they were standing
				var news = kind.Key == "Controls do nothing" ? first.State.Where( f => !place_start( f ) ).ToHashSet() : [];
				var alike = left.Where( p => first.Where is null || news.Overlaps( p.Problem.State ) || (p.Problem.Where is { } w && Math.Abs( w[0] - first.Where[0] ) < 130 && Math.Abs( w[1] - first.Where[1] ) < 130 && Math.Abs( w[2] - first.Where[2] ) < 130) ).ToList();
				left = left.Except( alike ).ToList();
				if ( first.Where is not null )
					first = alike.MaxBy( a => alike.Count( b => a.Problem.Where is { } p && b.Problem.Where is { } q && Math.Abs( p[0] - q[0] ) < 60 && Math.Abs( p[1] - q[1] ) < 60 ) ).Problem;
				var always = alike.Select( a => a.Problem.State.AsEnumerable() ).Aggregate( ( a, b ) => a.Intersect( b ) ).Where( f => !place_start( f ) ).Take( 8 ).ToArray();
				all.Add( new( "Broken", first.Where is null ? kind.Key : $"{kind.Key} at {Near( first.Where )}",
					$"{explain.GetValueOrDefault( kind.Key )} It happened in {Times( alike.Count )[..].Replace( " times", "" ).Replace( "once", "1" ).Replace( "twice", "2" )} of {plays.Count:N0} plays, usually {alike.Select( a => a.Problem.Time ).Order().ElementAt( alike.Count / 2 ):0} seconds in.",
					first.Where, alike.Take( 12 ).Select( a => a.Problem.Trail ).ToArray(), always.Length > 0 ? ["Each time:", .. always] : [] ) );
			}
		}
		bool place_start( string fact ) => plays.Count > 0 && plays.All( p => p.Began.Contains( fact ) );

		foreach ( var trap in Together( spots.Values.Where( s => s.NoWayBack ), s => s.At ) )
		{
			var (entered, trapped) = (trap.Max( s => s.Entered ), trap.Max( s => s.Trapped ));
			if ( entered < 2 || trapped < entered * 0.8 ) continue;
			var where = Middle( trap.Select( s => s.At ) );
			all.Add( new( entered >= 3 ? "Broken" : "Look at", $"No way back from {Near( where )}", $"Players can get in here but there's no walking or jumping out ({Size( trap.Count )}). {entered:N0} went in, and {(trapped == entered ? "none of them" : $"only {entered - trapped}")} came back. If that's how the level is meant to go, ignore this.", where, null, [] ) );
		}

		foreach ( var part in Together( spots.Values.Where( s => s.Visits == 0 ), s => s.At ).Where( g => g.Count >= 6 ).Take( 8 ) )
		{
			var where = Middle( part.Select( s => s.At ) );
			var tries = part.Sum( s => s.Tries );
			all.Add( new( tries > 5 ? "Look at" : "Never found", $"Nobody reached {Near( where )}", $"{Size( part.Count )} of floor that looks possible to walk to. {(tries > 0 ? $"Players set out for it {Times( tries )} and never got there, so something may be in the way." : "Nobody tried, so more time may find it.")}", where, null, [] ) );
		}
		if ( place is not null )
			foreach ( var part in Together( place.ClosedOff.Where( p => !spots.Values.Any( s => s.Visits > 0 && Math.Abs( s.At[0] - p[0] ) < 40 && Math.Abs( s.At[1] - p[1] ) < 40 && Math.Abs( s.At[2] - p[2] ) < 40 ) ), p => p ).Where( g => g.Count >= 8 ).Take( 8 ) )
			{
				var where = Middle( part );
				all.Add( new( "Look at", $"No way into {Near( where )}", $"{Size( part.Count )} of floor under a roof, with no way to walk or jump there from the start.", where, null, [] ) );
			}

		var never = couldBe.Where( c => !seen.Contains( c ) ).GroupBy( c => c[..c.IndexOf( " = " )] ).ToList();
		foreach ( var m in never.Where( m => !m.First().EndsWith( "true" ) && !m.First().EndsWith( "false" ) ) )
			all.Add( new( "Never found", $"{m.Key} was never {string.Join( " or ", m.Select( x => x[(x.IndexOf( " = " ) + 3)..].Replace( "some ", "" ) ) )}", $"It could be, going by the code, but it never happened in {plays.Count:N0} plays. Either it's hard to get to, or nothing sets it.", null, null, [] ) );
		var flags = never.Where( m => m.First().EndsWith( "true" ) || m.First().EndsWith( "false" ) ).SelectMany( m => m ).ToArray();
		if ( flags.Length > 0 )
			all.Add( new( "Never found", $"{flags.Length} thing{(flags.Length == 1 ? "" : "s")} never changed", "These were the same in every play from beginning to end. Something that's switched off or destroyed at the moment it changes would be missed.", null, null, flags.Select( f => f.EndsWith( "true" ) ? $"{f[..f.IndexOf( " = " )]} was never true" : $"{f[..f.IndexOf( " = " )]} was never false" ).ToArray() ) );

		var order = new[] { "Broken", "Look at", "Never found" };
		return all.OrderBy( f => Array.IndexOf( order, f.Level ) ).ToList();
	}

	/// <summary>How many plays saw each thing happen, and how long it took them.</summary>
	List<(string What, double Share, float Usual)> Reached()
		=> plays.SelectMany( p => p.Happened ).GroupBy( h => h.Key )
			.Select( g => (g.Key, (double)g.Count() / plays.Count, g.Select( h => h.Value ).Order().ElementAt( g.Count() / 2 )) )
			.OrderByDescending( x => x.Item2 ).ToList();

	/// <summary>Write the report, and say the main points.</summary>
	public string Write( string file, double minutes )
	{
		var findings = Findings();
		var reached = Reached();
		Directory.CreateDirectory( Path.GetDirectoryName( file ) );
		using var r = new StreamReader( typeof( Report ).Assembly.GetManifestResourceStream( "report.html" ) );
		var data = JsonSerializer.Serialize( new
		{
			title, scene, minutes = Math.Round( minutes, 1 ), plays = plays.Count, hours = Math.Round( played / 3600, 1 ), start = place?.Start,
			cell = Cell, findings, reached = reached.Select( x => new { what = x.What, share = Math.Round( x.Share, 4 ), usual = Math.Round( x.Usual ) } ),
			spots = spots.Values.Select( s => new[] { s.At[0], s.At[1], s.At[2], s.Visits, (int)MathF.Round( s.Seconds ), s.NoWayBack ? 1 : 0 } ),
			closed = place?.ClosedOff ?? []
		}, new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase } );
		File.WriteAllText( file, r.ReadToEnd().Replace( "/*DATA*/null", data ) );

		var text = new StringBuilder();
		text.AppendLine( $"{plays.Count:N0} plays, {played / 3600:0.0} hours of game time in {minutes:0.0} minutes. They reached {Share( spots.Values.Count( s => s.Visits > 0 ), spots.Count )} of the floor." );
		foreach ( var group in findings.GroupBy( f => f.Level ) )
		{
			text.AppendLine().AppendLine( group.Key.ToUpper() );
			foreach ( var f in group )
			{
				text.AppendLine( $"  {f.Title}" ).AppendLine( $"      {f.Text}" );
				foreach ( var line in f.Lines.Take( 5 ) ) text.AppendLine( $"      {line}" );
			}
		}
		return text.ToString();
	}
}
