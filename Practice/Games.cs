using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text.Json;

namespace Sandbrain;

/// <summary>What somebody asked for when they started the program: a game's folder, and options such as minutes=10.</summary>
sealed class Options
{
	/// <summary>What there is to say about running games, whatever for.</summary>
	public const string Help = """
		  games=         games to run at once. It's two thirds of the computer's cores if you don't say. Each
		                 needs a core and about 1 GB of memory
		  frame=0.02     seconds of game time in each frame
		  engine=        the folder s&box is in, if it can't be found
		""";

	readonly string[] args;
	readonly List<PosixSignalRegistration> heeded = new();

	/// <summary>The game's .sbproj, and the folder s&box is in. Null if they can't be found.</summary>
	public string Project { get; }
	public string Engine { get; }

	/// <summary>Set when somebody asks for it to stop early.</summary>
	public bool Stopping { get; private set; }

	/// <param name="help">What to say if there's no game.</param>
	public Options( string[] args, string help )
	{
		this.args = args;
		Console.SetOut( new Patient( Console.Out ) );
		var folder = args.FirstOrDefault( a => !a.Contains( '=' ) );
		Project = File.Exists( folder ) ? Path.GetFullPath( folder ) : Directory.Exists( folder ) ? Directory.GetFiles( Path.GetFullPath( folder ), "*.sbproj" ).FirstOrDefault() : null;
		if ( Project is null )
		{
			Console.WriteLine( help );
			return;
		}
		var places = new List<string> { this["engine", null], Environment.GetEnvironmentVariable( "FACEPUNCH_ENGINE" ), @"C:\Program Files (x86)\Steam\steamapps\common\sbox", @"C:\Program Files (x86)\Steam\steamapps\common\sbox-server" };
		for ( var up = new DirectoryInfo( Path.GetDirectoryName( Project ) ).Parent; up is not null; up = up.Parent ) places.Add( Path.Combine( up.FullName, "sbox-public", "game" ) );
		Engine = places.FirstOrDefault( f => f is not null && File.Exists( Path.Combine( f, Games.ServerName ) ) );
		if ( Engine is null ) Console.WriteLine( $"Can't find {Games.ServerName}, which comes with s&box. Say where it is with engine=<folder>" );
		foreach ( var signal in new[] { PosixSignal.SIGINT, PosixSignal.SIGTERM, PosixSignal.SIGHUP } ) heeded.Add( PosixSignalRegistration.Create( signal, c => c.Cancel = Stopping = true ) );
	}

	/// <summary>If the window's been closed there's nobody to talk to, but there may still be things to save.</summary>
	sealed class Patient( TextWriter to ) : TextWriter
	{
		public override System.Text.Encoding Encoding => to.Encoding;
		static void Try( Action what ) { try { what(); } catch ( IOException ) { } }
		public override void Write( char c ) => Try( () => to.Write( c ) );
		public override void Write( string s ) => Try( () => to.Write( s ) );
		public override void WriteLine( string s ) => Try( () => to.WriteLine( s ) );
		public override void Flush() => Try( to.Flush );
	}

	public string this[string name, string otherwise] => args.FirstOrDefault( a => a.StartsWith( name + "=" ) )?[(name.Length + 1)..] ?? otherwise;
	public int Whole( string name, int otherwise ) => this[name, null] is { } said ? int.Parse( said ) : otherwise;
	public float Number( string name, float otherwise ) => this[name, null] is { } said ? float.Parse( said, System.Globalization.CultureInfo.InvariantCulture ) : otherwise;
	public bool Flag( string name ) => this[name, null] == "true";
	public int Count => Whole( "games", Math.Max( 1, Environment.ProcessorCount * 2 / 3 ) );

	/// <summary>Do something, and say so if it goes wrong. Returns what the program should.</summary>
	public int Try( Action what )
	{
		if ( Engine is null ) return 1;
		try { what(); }
		catch ( Exception e )
		{
			Console.WriteLine( e.Message );
			return 1;
		}
		return 0;
	}
}

/// <summary>
/// Runs a game without a window, several times over. The player's saves are put away first and brought
/// back afterwards, and nothing's left running, even if the last time was cut off.
/// </summary>
sealed class Games : IDisposable
{
	public static readonly string ServerName = OperatingSystem.IsWindows() ? "sbox-server.exe" : "sbox-server";

	/// <summary>Where the games and this program leave things for each other.</summary>
	public string Post { get; }

	/// <summary>What the games print goes here.</summary>
	public string Logs { get; }
	public string StartupScene { get; }

	/// <summary>Whether its code is compiled to run quickly, rather than to be debugged.</summary>
	public bool IsFast { get; }

	/// <summary>Give up if the games can't start, have all stopped, or aren't doing what they should.</summary>
	public void Check( bool fine, string otherwise )
	{
		if ( broken is not null ) throw new Exception( broken );
		Fit();
		if ( !fine || running.All( g => g.HasExited ) ) throw new Exception( $"{(fine ? "All the games have stopped." : otherwise.TrimEnd( '.' ) + (otherwise.EndsWith( '?' ) ? "" : "."))} The games' own words are in {Logs}" );
	}
	string broken;

	/// <summary>How many seconds it's been since the first of them had loaded and started to play. 0 if none has. On a busy computer it can take minutes.</summary>
	public double PlayingFor => playing == 0 ? 0 : Stopwatch.GetElapsedTime( playing ).TotalSeconds;
	long playing;

	DateTime fitted;

	/// <summary>Stop some of the games if together they're taking more than their share of the memory. How much each needs depends on the game.</summary>
	void Fit()
	{
		if ( DateTime.UtcNow - fitted < TimeSpan.FromSeconds( 5 ) ) return;
		fitted = DateTime.UtcNow;
		long Size( Process g )
		{
			g.Refresh();
			return g.HasExited ? 0 : g.WorkingSet64;
		}
		lock ( running )
		{
			var (total, most, stopped) = (running.Sum( Size ), GC.GetGCMemoryInfo().TotalAvailableMemoryBytes * 0.6, 0);
			for ( var i = running.Count - 1; i > 0 && total > most; i--, stopped++ )
			{
				total -= Size( running[i] );
				running[i].Kill( true );
				running.RemoveAt( i );
			}
			if ( stopped > 0 ) Console.WriteLine( $"These games are big, so there's only memory for {running.Count} of them. The rest have been stopped" );
		}
	}

	readonly string project, engine, data, kept, started;
	readonly FileStream only;
	readonly QuickFolder quick;
	readonly List<Process> running = new();
	readonly List<TextWriter> logs = new();
	bool ready;

	public Games( string project, Options options )
	{
		(this.project, engine) = (project, options.Engine);
		using var details = JsonDocument.Parse( File.ReadAllText( project ) );
		var (org, ident) = (details.RootElement.GetProperty( "Org" ).GetString(), details.RootElement.GetProperty( "Ident" ).GetString());
		IsFast = details.RootElement.GetProperty( "Metadata" ).TryGetProperty( "Compiler", out var compiler ) && compiler.ValueKind == JsonValueKind.Object && compiler.TryGetProperty( "ReleaseMode", out var mode ) && mode.GetString() == "Release";
		StartupScene = details.RootElement.GetProperty( "Metadata" ).TryGetProperty( "StartupScene", out var scene ) ? scene.GetString() : null;
		data = Path.Combine( Path.GetFullPath( engine ), "data", org, ident );
		Post = Path.Combine( data, Protocol.Folder );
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

		// The folder they pass things through has to go before anything around it can be moved
		QuickFolder.ClearUp( Post, Path.Combine( Logs, "quick.txt" ) );

		// Games save things as they play. Put the real saves away first, and bring them back afterwards
		if ( Directory.Exists( kept ) ) BringBackSaves();
		if ( Directory.Exists( data ) ) Directory.Move( data, kept );
		else Directory.CreateDirectory( kept );
		quick = new QuickFolder( Post, Path.Combine( Logs, "quick.txt" ) );
		ready = true;
		AppDomain.CurrentDomain.ProcessExit += Leaving;
	}

	void Leaving( object sender, EventArgs e ) => Dispose();

	/// <summary>Start this many games, and tell them all what they're for.</summary>
	public void Start( int count, PracticeSettings settings )
	{
		File.WriteAllText( Path.Combine( Post, Protocol.Settings ), JsonSerializer.Serialize( settings ) );
		for ( var i = 0; i < count; i++ )
			running.Add( StartOne( i ) );
		File.WriteAllLines( started, running.Select( g => g.Id.ToString() ) );
	}

	Process StartOne( int number )
	{
		var start = new ProcessStartInfo( Path.Combine( engine, ServerName ) ) { WorkingDirectory = engine, RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true };
		// Nobody's listening, so there's no need to work out how sounds echo round the rooms
		foreach ( var a in new[] { "-nooverlay", "+port", $"{27200 + number}", "+net_query_port", $"{27400 + number}", "+net_hide_address", "1", "+snd_reverb_enable", "0", "+snd_occlusion_enable", "0", "+game", project } ) start.ArgumentList.Add( a );
		var process = Process.Start( start );

		// There are a lot of them, and they'd otherwise get in the way of the trainer, and of whoever's using the computer
		try { process.PriorityClass = ProcessPriorityClass.BelowNormal; }
		catch ( Exception e ) when ( e is InvalidOperationException or System.ComponentModel.Win32Exception ) { }
		var log = TextWriter.Synchronized( new StreamWriter( Path.Combine( Logs, $"game{number}.txt" ) ) { AutoFlush = true } );
		logs.Add( log );
		void Heard( string line )
		{
			if ( line is null ) return;
			try { log.WriteLine( line ); }
			catch ( ObjectDisposedException ) { return; }
			if ( playing == 0 && line.Contains( Protocol.Practising ) ) playing = Stopwatch.GetTimestamp();
			if ( new[] { "Error | ", "Failed to load startup scene", "Missing Component" }.Any( line.Contains ) )
				broken ??= $"The game wouldn't start: {line}\nIt has to compile, and its scenes have to be compiled. Opening it once in the s&box editor does both.";
		}
		process.OutputDataReceived += ( _, e ) => Heard( e.Data );
		process.ErrorDataReceived += ( _, e ) => Heard( e.Data );
		process.BeginOutputReadLine();
		process.BeginErrorReadLine();
		return process;
	}

	/// <summary>
	/// Read a file that a game may still be writing, into some room that's used again and again. Returns how long it is, or 0 if it isn't
	/// all there yet.
	/// </summary>
	public static int Take( string file, ref byte[] room )
	{
		try
		{
			// Looking at one that's only just been made would get in the way of whoever's about to fill it
			if ( new FileInfo( file ).Length == 0 ) return 0;
			int length;
			using ( var stream = File.OpenRead( file ) )
			{
				length = (int)stream.Length;
				if ( room is null || room.Length < length ) room = new byte[length];
				if ( stream.ReadAtLeast( room.AsSpan( 0, length ), length, false ) < length || !Parcel.IsWhole( room, length ) ) return 0;
			}
			File.Delete( file );
			return length;
		}
		catch ( IOException ) { return 0; }
	}

	public void Dispose()
	{
		lock ( running )
		{
			if ( !ready ) return;
			ready = false;
			foreach ( var g in running.Where( g => !g.HasExited ) ) g.Kill( true );
			foreach ( var g in running ) g.WaitForExit( 5000 );
			foreach ( var log in logs ) log.Dispose();
			AppDomain.CurrentDomain.ProcessExit -= Leaving;
			quick.Dispose();
			if ( Directory.Exists( kept ) ) BringBackSaves();
			only.Dispose();
		}
	}

	void BringBackSaves()
	{
		if ( Directory.Exists( data ) ) Directory.Delete( data, true );
		Directory.Move( kept, data );
	}
}
