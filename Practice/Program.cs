using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading;
using Sandbrain;

// Teaches the LearnedPlayers in a game to play it, by playing the real thing. Nothing needs copying or
// simulating: this starts the game without a window, several times over, each running as fast as it can.
//   dotnet run -c Release --project Practice -- ../my_game minutes=10

string Option( string name, string otherwise ) => args.Where( a => a.StartsWith( name + "=" ) ).Select( a => a[(name.Length + 1)..] ).FirstOrDefault( otherwise );
int Whole( string name, int otherwise ) => int.Parse( Option( name, otherwise.ToString() ) );

var folder = args.FirstOrDefault( a => !a.Contains( '=' ) );
var project = folder is null ? null : File.Exists( folder ) ? Path.GetFullPath( folder ) : Directory.Exists( folder ) ? Directory.GetFiles( Path.GetFullPath( folder ), "*.sbproj" ).FirstOrDefault() : null;
if ( project is null )
{
	Console.WriteLine( """
		Teach a game's LearnedPlayers by playing the real game.

		  dotnet run -c Release --project Practice -- <game folder> [options]

		  minutes=10     how long to practise
		  games=4        games to run at once. Each needs a processor core and about 1 GB of memory
		  copies=8       copies of the scene in each game. Use 1 if it relies on static variables
		  scene=         the scene to practise in, if it isn't the one the game starts with
		  frame=0.02     seconds of game time in each frame
		  bodies=true    keep character models, for games that depend on them
		  engine=        the folder s&box is in, if it can't be found
		  only=          train just this kind of player
		""" );
	return 1;
}

var game = Path.GetDirectoryName( project );
using var details = JsonDocument.Parse( File.ReadAllText( project ) );
var (org, ident) = (details.RootElement.GetProperty( "Org" ).GetString(), details.RootElement.GetProperty( "Ident" ).GetString());
var serverName = OperatingSystem.IsWindows() ? "sbox-server.exe" : "sbox-server";
var nearby = new List<string>();
for ( var up = new DirectoryInfo( game ).Parent; up is not null; up = up.Parent ) nearby.Add( Path.Combine( up.FullName, "sbox-public", "game" ) );
var engine = new[]
{
	Option( "engine", null ), Environment.GetEnvironmentVariable( "FACEPUNCH_ENGINE" ),
	@"C:\Program Files (x86)\Steam\steamapps\common\sbox", @"C:\Program Files (x86)\Steam\steamapps\common\sbox-server",
}.Concat( nearby ).FirstOrDefault( f => f is not null && File.Exists( Path.Combine( f, serverName ) ) );
if ( engine is null )
{
	Console.WriteLine( $"Can't find {serverName}, which comes with s&box. Say where it is with engine=<folder>" );
	return 1;
}

var minutes = double.Parse( Option( "minutes", "10" ) );
var count = Whole( "games", Math.Max( 1, Environment.ProcessorCount * 2 / 3 ) );
var scene = Option( "scene", null ) ?? details.RootElement.GetProperty( "Metadata" ).GetProperty( "StartupScene" ).GetString();
var data = Path.Combine( Path.GetFullPath( engine ), "data", org, ident );
var post = Path.Combine( data, "sandbrain" );
var kept = data.TrimEnd( Path.DirectorySeparatorChar ) + ".before-practice";

var logs = Path.Combine( Path.GetTempPath(), "sandbrain-logs", $"{org}.{ident}" );
Directory.CreateDirectory( logs );
FileStream only1;
try { only1 = new FileStream( Path.Combine( logs, "practising" ), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None ); }
catch ( IOException ) { Console.WriteLine( $"{ident} is already being practised. Let that finish, or stop it, first." ); return 1; }
using var _ = only1;

// If the last practice was cut off, its games may still be going
var started = Path.Combine( logs, "games.txt" );
if ( File.Exists( started ) )
	foreach ( var line in File.ReadAllLines( started ) )
		try { using var old = Process.GetProcessById( int.Parse( line ) ); if ( old.ProcessName.Contains( "sbox-server" ) ) { old.Kill( true ); old.WaitForExit( 5000 ); } }
		catch ( Exception e ) when ( e is ArgumentException or InvalidOperationException ) { }

// Games save things as they play. Put the real saves away first, and bring them back afterwards
if ( Directory.Exists( kept ) ) BringBackSaves();
if ( Directory.Exists( data ) ) Directory.Move( data, kept );
else Directory.CreateDirectory( kept );
Directory.CreateDirectory( post );
File.WriteAllText( Path.Combine( post, "practice.json" ), JsonSerializer.Serialize( new { Scene = scene, Copies = Whole( "copies", 8 ), Frame = float.Parse( Option( "frame", "0.02" ) ), Bodies = Option( "bodies", "false" ) == "true" } ) );

var games = new List<Process>();
var stopping = false;
Console.CancelKeyPress += ( _, e ) => { e.Cancel = true; stopping = true; };
AppDomain.CurrentDomain.ProcessExit += ( _, _ ) => Clear();

var players = new Dictionary<string, Learner>();
var random = new Random();
var clock = Stopwatch.StartNew();
try
{
	Console.WriteLine( $"Starting {count} games of {ident}, with {Whole( "copies", 8 )} copies of {scene} in each" );
	for ( var i = 0; i < count; i++ )
		games.Add( Start( i ) );
	File.WriteAllLines( started, games.Select( g => g.Id.ToString() ) );

	var nextReport = 0.0;
	double? learningSince = null;
	while ( !stopping && (learningSince is null || clock.Elapsed.TotalMinutes - learningSince < minutes) )
	{
		var found = false;
		foreach ( var file in Directory.EnumerateFiles( post, "player_*.json" ).ToArray() )
			Meet( file );
		foreach ( var file in Directory.EnumerateFiles( post, "moves_*.bin" ).ToArray() )
			found |= Collect( file );

		var progress = learningSince is null ? 0f : (float)((clock.Elapsed.TotalMinutes - learningSince.Value) / minutes);
		foreach ( var p in players.Values )
			if ( p.Waiting >= 16384 )
			{
				learningSince ??= clock.Elapsed.TotalMinutes;
				p.Learn( progress );
				p.Publish( post );
			}

		if ( games.All( g => g.HasExited ) || (players.Count == 0 && clock.Elapsed.TotalSeconds > 90) )
			throw new Exception( $"{(players.Count == 0 ? "No LearnedPlayer made a decision" : "All the games have stopped")}. The games' own words are in {logs}" );
		if ( learningSince is not null && clock.Elapsed.TotalSeconds > nextReport )
		{
			nextReport = clock.Elapsed.TotalSeconds + 15;
			foreach ( var p in players.Values ) Console.WriteLine( p.Report( clock.Elapsed.TotalSeconds ) );
		}
		if ( !found ) Thread.Sleep( 10 );
	}

	foreach ( var p in players.Values )
		Console.WriteLine( $"Saved {p.Save( Path.Combine( game, "Code", "Sandbrain", "Brains" ) )}" );
	return 0;
}
catch ( Exception e )
{
	Console.WriteLine( e.Message );
	return 1;
}
finally { Clear(); }

Process Start( int number )
{
	var start = new ProcessStartInfo( Path.Combine( engine, serverName ) ) { WorkingDirectory = engine, RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true };
	foreach ( var a in new[] { "-nooverlay", "-port", (27200 + number).ToString(), "+net_hide_address", "1", "+game", project } ) start.ArgumentList.Add( a );
	var process = Process.Start( start );
	var log = TextWriter.Synchronized( new StreamWriter( Path.Combine( logs, $"game{number}.txt" ) ) { AutoFlush = true } );
	process.OutputDataReceived += ( _, e ) => log.WriteLine( e.Data );
	process.ErrorDataReceived += ( _, e ) => log.WriteLine( e.Data );
	process.BeginOutputReadLine();
	process.BeginErrorReadLine();
	return process;
}

void Clear()
{
	lock ( games )
	{
		foreach ( var g in games.Where( g => !g.HasExited ) ) g.Kill( true );
		foreach ( var g in games ) g.WaitForExit( 5000 );
		games.Clear();
		if ( Directory.Exists( kept ) ) BringBackSaves();
	}
}

void BringBackSaves()
{
	if ( Directory.Exists( data ) ) Directory.Delete( data, true );
	Directory.Move( kept, data );
}

void Meet( string file )
{
	try
	{
		using var about = JsonDocument.Parse( File.ReadAllText( file ) );
		var e = about.RootElement;
		var name = e.GetProperty( "Name" ).GetString();
		if ( players.ContainsKey( name ) || (Option( "only", null ) is { } only && only != name) )
			return;
		int[] List( string n ) => e.GetProperty( n ).EnumerateArray().Select( x => x.GetInt32() ).ToArray();
		var p = players[name] = new Learner( name, e.GetProperty( "Inputs" ).GetInt32(), List( "Choices" ), List( "Hidden" ), e.GetProperty( "Patience" ).GetSingle(), (ulong)random.Next() );
		p.Publish( post );
		Console.WriteLine( $"{name}: sees {p.Inputs} numbers, decides {string.Join( " and ", p.Choices.Select( c => $"one of {c}" ) )}" );
	}
	// Still being written. It will be there next time
	catch ( Exception e ) when ( e is JsonException or IOException ) { }
}

bool Collect( string file )
{
	try
	{
		byte[] bytes;
		using ( var stream = File.OpenRead( file ) )
		{
			var head = new byte[4];
			if ( stream.Length < 4 || stream.Read( head ) < 4 || BitConverter.ToInt32( head ) != stream.Length )
				return false;
			bytes = new byte[stream.Length];
			stream.Position = 0;
			stream.ReadExactly( bytes );
		}
		File.Delete( file );
		using var r = new BinaryReader( new MemoryStream( bytes ) );
		r.ReadInt32();
		if ( players.TryGetValue( r.ReadString(), out var player ) )
			player.Read( r );
		return true;
	}
	catch ( IOException ) { return false; }
}

/// <summary>One kind of player, learning from every game at once.</summary>
sealed class Learner
{
	public readonly string Name;
	public readonly int Inputs;
	public readonly int[] Choices;
	public readonly PpoSettings Settings;
	public int Waiting { get; private set; }

	readonly Ppo ppo;
	readonly List<Fragment> waiting = new();
	readonly Dictionary<string, (double Sum, int Count)> notes = new();
	int version, rounds, late;
	long total, reported;
	double reward, unsure, lastReport;

	public Learner( string name, int inputs, int[] choices, int[] hidden, float patience, ulong seed )
	{
		(Name, Inputs, Choices) = (name, inputs, choices);
		ppo = new Ppo( inputs, choices, hidden, seed );
		Settings = new PpoSettings { Workers = 4, Patience = patience, Rate = 0.001f, BatchSize = 1024, Epochs = 4, Exploration = 0.01f };
	}

	public void Read( BinaryReader r )
	{
		var (inputs, groups, count) = (r.ReadInt32(), r.ReadInt32(), r.ReadInt32());
		float[] Floats( int n ) { var x = new float[n]; for ( var i = 0; i < n; i++ ) x[i] = r.ReadSingle(); return x; }
		for ( var n = 0; n < count; n++ )
		{
			var f = new Fragment { Version = r.ReadInt32(), Steps = r.ReadInt32() };
			f.Seen = Floats( f.Steps * inputs );
			f.Choices = r.ReadBytes( f.Steps * groups );
			f.LogChances = Floats( f.Steps );
			f.Rewards = Floats( f.Steps );
			f.Ended = Enumerable.Range( 0, f.Steps ).Select( _ => r.ReadBoolean() ).ToArray();
			f.After = Floats( inputs );
			reward += f.Rewards.Sum();
			rounds += f.Ended.Count( e => e );

			// Something they'd hardly do any more isn't worth learning from
			if ( version - f.Version > 12 ) { late += f.Steps; continue; }
			waiting.Add( f );
			Waiting += f.Steps;
			total += f.Steps;
		}
		for ( var n = r.ReadInt32(); n > 0; n-- )
		{
			var (name, value) = (r.ReadString(), r.ReadSingle());
			var (sum, seen) = notes.GetValueOrDefault( name );
			notes[name] = (sum + value, seen + 1);
		}
	}

	public void Learn( float progress )
	{
		unsure = ppo.Study( waiting, Settings, progress );
		waiting.Clear();
		Waiting = 0;
	}

	/// <summary>Give the games the latest network.</summary>
	public void Publish( string folder )
	{
		version++;
		var weights = ppo.PolicyForGame().GetParameters();
		using var memory = new MemoryStream();
		using var w = new BinaryWriter( memory );
		w.Write( 0 );
		w.Write( version );
		w.Write( ppo.PolicySizes.Length );
		foreach ( var size in ppo.PolicySizes ) w.Write( size );
		w.Write( weights.Length );
		foreach ( var x in weights ) w.Write( x );
		w.Flush();
		var bytes = memory.ToArray();
		BitConverter.TryWriteBytes( bytes, bytes.Length );
		var path = Path.Combine( folder, $"net_{Name}.bin" );
		File.WriteAllBytes( path + ".new", bytes );
		File.Move( path + ".new", path, true );
	}

	public string Report( double seconds )
	{
		var speed = (total - reported) / Math.Max( seconds - lastReport, 0.1 );
		var line = $"{seconds / 60,5:0.0} min  {Name}: {total / 1e6:0.00} million decisions ({speed:N0} a second), reward {reward / Math.Max( rounds, 1 ):0.00} a round, {unsure:0.00} unsure"
			+ string.Concat( notes.OrderBy( n => n.Key ).Select( n => $", {n.Key} {n.Value.Sum / n.Value.Count:0.##}" ) ) + (late > 0 ? $", {late:N0} too late" : "");
		(reported, lastReport, reward, rounds, late) = (total, seconds, 0, 0, 0);
		notes.Clear();
		return line;
	}

	/// <summary>Write the network as code, so it's part of the game from then on.</summary>
	public string Save( string folder )
	{
		Directory.CreateDirectory( folder );
		string Number( float x ) => x.ToString( "R", System.Globalization.CultureInfo.InvariantCulture ) + "f";
		string List( float[] all ) => string.Join( ", ", all.Select( x => Number( (float)Math.Round( x, 5 ) ) ) );
		var text = new NeuralNet( ppo.PolicySizes, ppo.Policy ).Save( out var scale );
		var (middle, spread) = ppo.InputScale;
		var path = Path.Combine( folder, Name + "Brain.cs" );
		// A short practice can come out worse than the last one, so that one's kept beside it
		if ( File.Exists( path ) ) File.Copy( path, path + ".before", true );
		var type = new string( Name.Where( char.IsLetterOrDigit ).ToArray() );
		File.WriteAllText( path, $$"""
			// Trained by s&brain. Don't edit it: practise again instead.
			namespace Sandbrain;

			public sealed class {{type}}Brain : SavedBrain
			{
				public override string Name => "{{Name}}";
				public override int[] Sizes => [{{string.Join( ", ", ppo.PolicySizes )}}];
				public override float Scale => {{Number( scale )}};
				public override float[] Middle => [{{List( middle )}}];
				public override float[] Spread => [{{List( spread )}}];
				public override string Data => "{{text}}";
			}

			""" );
		return path;
	}
}
