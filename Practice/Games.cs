using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.Json;

namespace Sandbrain;

/// <summary>
/// Runs a game without a window, several times over. The player's saves are put away first and brought
/// back afterwards, and nothing's left running, even if the last time was cut off.
/// </summary>
sealed class Games : IDisposable
{
	static readonly string serverName = OperatingSystem.IsWindows() ? "sbox-server.exe" : "sbox-server";

	/// <summary>The game's .sbproj, from its folder or the file itself.</summary>
	public static string FindProject( string folder )
		=> folder is null ? null : File.Exists( folder ) ? Path.GetFullPath( folder ) : Directory.Exists( folder ) ? Directory.GetFiles( Path.GetFullPath( folder ), "*.sbproj" ).FirstOrDefault() : null;

	/// <summary>The folder s&box is in, or null.</summary>
	public static string FindEngine( string said, string project )
	{
		var nearby = new List<string>();
		for ( var up = new DirectoryInfo( Path.GetDirectoryName( project ) ).Parent; up is not null; up = up.Parent ) nearby.Add( Path.Combine( up.FullName, "sbox-public", "game" ) );
		return new[]
		{
			said, Environment.GetEnvironmentVariable( "FACEPUNCH_ENGINE" ),
			@"C:\Program Files (x86)\Steam\steamapps\common\sbox", @"C:\Program Files (x86)\Steam\steamapps\common\sbox-server",
		}.Concat( nearby ).FirstOrDefault( f => f is not null && File.Exists( Path.Combine( f, serverName ) ) );
	}

	/// <summary>What to say when it can't be found.</summary>
	public static string NoEngine => $"Can't find {serverName}, which comes with s&box. Say where it is with engine=<folder>";

	/// <summary>Where the games and this program leave things for each other.</summary>
	public string Post { get; }

	/// <summary>What the games print goes here.</summary>
	public string Logs { get; }
	public string StartupScene { get; }

	/// <summary>Why the game can't start, if it can't.</summary>
	public string Broken { get; private set; }
	public bool AllStopped => running.All( g => g.HasExited );

	readonly string project, engine, data, kept, started;
	readonly FileStream only;
	readonly List<Process> running = new();
	bool ready;

	public Games( string project, string engine )
	{
		(this.project, this.engine) = (project, engine);
		using var details = JsonDocument.Parse( File.ReadAllText( project ) );
		var (org, ident) = (details.RootElement.GetProperty( "Org" ).GetString(), details.RootElement.GetProperty( "Ident" ).GetString());
		StartupScene = details.RootElement.GetProperty( "Metadata" ).TryGetProperty( "StartupScene", out var scene ) ? scene.GetString() : null;
		data = Path.Combine( Path.GetFullPath( engine ), "data", org, ident );
		Post = Path.Combine( data, "sandbrain" );
		kept = data.TrimEnd( Path.DirectorySeparatorChar ) + ".before-practice";
		Logs = Path.Combine( Path.GetTempPath(), "sandbrain-logs", $"{org}.{ident}" );
		started = Path.Combine( Logs, "games.txt" );
		Directory.CreateDirectory( Logs );

		try { only = new FileStream( Path.Combine( Logs, "practising" ), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None ); }
		catch ( IOException ) { throw new Exception( $"{ident} is already being played by s&brain. Let that finish, or stop it, first." ); }

		// If the last time was cut off, its games may still be going
		if ( File.Exists( started ) )
			foreach ( var line in File.ReadAllLines( started ) )
				try { using var old = Process.GetProcessById( int.Parse( line ) ); if ( old.ProcessName.Contains( "sbox-server" ) ) { old.Kill( true ); old.WaitForExit( 5000 ); } }
				catch ( Exception e ) when ( e is ArgumentException or InvalidOperationException ) { }

		// Games save things as they play. Put the real saves away first, and bring them back afterwards
		if ( Directory.Exists( kept ) ) BringBackSaves();
		if ( Directory.Exists( data ) ) Directory.Move( data, kept );
		else Directory.CreateDirectory( kept );
		Directory.CreateDirectory( Post );
		ready = true;
		AppDomain.CurrentDomain.ProcessExit += ( _, _ ) => Dispose();
	}

	/// <summary>Start this many games, and tell them all what they're for.</summary>
	public void Start( int count, Practice settings )
	{
		File.WriteAllText( Path.Combine( Post, "practice.json" ), JsonSerializer.Serialize( settings ) );
		for ( var i = 0; i < count; i++ )
			running.Add( StartOne( i ) );
		File.WriteAllLines( started, running.Select( g => g.Id.ToString() ) );
	}

	Process StartOne( int number )
	{
		var start = new ProcessStartInfo( Path.Combine( engine, serverName ) ) { WorkingDirectory = engine, RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true };
		foreach ( var a in new[] { "-nooverlay", "-port", (27200 + number).ToString(), "+net_hide_address", "1", "+game", project } ) start.ArgumentList.Add( a );
		var process = Process.Start( start );
		var log = TextWriter.Synchronized( new StreamWriter( Path.Combine( Logs, $"game{number}.txt" ) ) { AutoFlush = true } );
		void Heard( string line )
		{
			if ( line is null ) return;
			log.WriteLine( line );
			if ( new[] { "Error | ", "Failed to load startup scene", "Missing Component" }.Any( line.Contains ) )
				Broken ??= $"The game wouldn't start: {line}\nIt has to compile, and its scenes have to be compiled. Opening it once in the s&box editor does both.";
		}
		process.OutputDataReceived += ( _, e ) => Heard( e.Data );
		process.ErrorDataReceived += ( _, e ) => Heard( e.Data );
		process.BeginOutputReadLine();
		process.BeginErrorReadLine();
		return process;
	}

	/// <summary>Read a file that a game may still be writing. Null if it isn't all there yet.</summary>
	public static byte[] Take( string file )
	{
		try
		{
			byte[] bytes;
			using ( var stream = File.OpenRead( file ) )
			{
				var head = new byte[4];
				if ( stream.Length < 4 || stream.Read( head ) < 4 || BitConverter.ToInt32( head ) != stream.Length )
					return null;
				bytes = new byte[stream.Length];
				stream.Position = 0;
				stream.ReadExactly( bytes );
			}
			File.Delete( file );
			return bytes;
		}
		catch ( IOException ) { return null; }
	}

	public void Dispose()
	{
		lock ( running )
		{
			if ( !ready ) return;
			ready = false;
			foreach ( var g in running.Where( g => !g.HasExited ) ) g.Kill( true );
			foreach ( var g in running ) g.WaitForExit( 5000 );
			if ( Directory.Exists( kept ) ) BringBackSaves();
			only.Dispose();
		}
	}

	void BringBackSaves()
	{
		if ( Directory.Exists( data ) ) Directory.Delete( data, true );
		Directory.Move( kept, data );
	}

	/// <summary>What the games are told. They read it as Practice.Settings.</summary>
	public sealed class Practice
	{
		public string Scene { get; set; }
		public int Copies { get; set; } = 8;
		public float Frame { get; set; } = 0.02f;
		public bool Bodies { get; set; }

		/// <summary>Whether it's the playtester playing, instead of the game's own learned players.</summary>
		public bool Playtest { get; set; }
	}
}

/// <summary>Everyone who's learning, and the post between them and the games.</summary>
sealed class School
{
	public readonly Dictionary<string, Learner> Players = new();
	public double? LearningSince { get; private set; }

	/// <summary>Teach just this kind of player.</summary>
	public string Only;
	readonly string post;
	readonly Random random = new();
	double nextReport;

	public School( string post ) => this.post = post;

	/// <summary>Collect what the games have sent, and learn from it if there's enough.</summary>
	/// <param name="now">Minutes since the start.</param>
	/// <param name="length">Minutes to learn for.</param>
	/// <returns>Whether there was anything to do.</returns>
	public bool Attend( double now, double length )
	{
		foreach ( var file in Directory.EnumerateFiles( post, "player_*.json" ).ToArray() )
			Meet( file );
		var found = false;
		foreach ( var file in Directory.EnumerateFiles( post, "moves_*.bin" ).ToArray() )
		{
			if ( Games.Take( file ) is not { } bytes )
				continue;
			using var r = new BinaryReader( new MemoryStream( bytes ) );
			r.ReadInt32();
			if ( Players.TryGetValue( r.ReadString(), out var player ) )
				player.Read( r );
			found = true;
		}

		foreach ( var p in Players.Values.Where( p => p.Waiting >= 16384 ) )
		{
			LearningSince ??= now;
			p.Learn( (float)Math.Min( 1.0, (now - LearningSince.Value) / length ) );
			p.Publish( post );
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

	void Meet( string file )
	{
		try
		{
			using var about = JsonDocument.Parse( File.ReadAllText( file ) );
			var e = about.RootElement;
			var name = e.GetProperty( "Name" ).GetString();
			if ( Players.ContainsKey( name ) || (Only is not null && Only != name) )
				return;
			int[] List( string n ) => e.GetProperty( n ).EnumerateArray().Select( x => x.GetInt32() ).ToArray();
			var habits = e.TryGetProperty( "Habits", out var h ) && h.ValueKind == JsonValueKind.Array ? h.EnumerateArray().Select( x => x.GetSingle() ).ToArray() : null;
			var p = Players[name] = new Learner( name, e.GetProperty( "Inputs" ).GetInt32(), List( "Choices" ), List( "Hidden" ), e.GetProperty( "Patience" ).GetSingle(), habits, e.TryGetProperty( "Memory", out var m ) ? m.GetInt32() : 0, e.TryGetProperty( "LooksAhead", out var l ) && l.GetBoolean(), e.TryGetProperty( "Wonders", out var w ) ? w.GetInt32() : 0, (ulong)random.Next() );
			p.Publish( post );
			Console.WriteLine( $"{name}: sees {p.Inputs} numbers, decides {string.Join( " and ", p.Choices.Select( c => $"one of {c}" ) )}" );
		}
		// Still being written. It will be there next time
		catch ( Exception e ) when ( e is JsonException or IOException ) { }
	}
}
