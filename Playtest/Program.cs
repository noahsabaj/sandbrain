using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading;
using Sandbrain;

// Plays a game over and over, without a window, and reports what went wrong and what nobody ever found.
// It works on a copy, so there's nothing to add to the game first:
//   dotnet run -c Release --project Playtest -- ../my_game minutes=10

string Option( string name, string otherwise ) => args.Where( a => a.StartsWith( name + "=" ) ).Select( a => a[(name.Length + 1)..] ).FirstOrDefault( otherwise );
int Whole( string name, int otherwise ) => int.Parse( Option( name, otherwise.ToString() ) );

var project = Games.FindProject( args.FirstOrDefault( a => !a.Contains( '=' ) ) );
if ( project is null )
{
	Console.WriteLine( """
		Play a game over and over, and report what's wrong with it.

		  dotnet run -c Release --project Playtest -- <game folder> [options]

		  minutes=10     how long to play for
		  play=240       the longest one play can be, in seconds of game time
		  games=         games to run at once. Each needs a processor core and about 1 GB of memory
		  scene=         the scene to play, if it isn't the one the game starts with
		  player=        the name of the player's object or component, if it can't tell
		  report=        where to put the report
		  frame=0.02     seconds of game time in each frame
		  engine=        the folder s&box is in, if it can't be found
		  mode=guided    or learned, to have it learn what gets results as it plays; curious, to have it
		                 look for surprises as well; or random
		""" );
	return 1;
}

var engine = Games.FindEngine( Option( "engine", null ), project );
if ( engine is null )
{
	Console.WriteLine( Games.NoEngine );
	return 1;
}

var minutes = double.Parse( Option( "minutes", "10" ) );
var count = Whole( "games", Math.Max( 1, Environment.ProcessorCount * 2 / 3 ) );
var stopping = false;
Console.CancelKeyPress += ( _, e ) => { e.Cancel = true; stopping = true; };
try
{
	var copy = new Copy( project, Path.Combine( Path.GetTempPath(), "sandbrain-playtest", Path.GetFileNameWithoutExtension( project ) ) );
	using var games = new Games( copy.Project, engine );
	var scene = Option( "scene", games.StartupScene );
	var mode = Option( "mode", "guided" );
	var report = new Report( copy.Title, scene );
	Console.WriteLine( $"Playing {copy.Title} in {count} games at once. It uses these buttons: {string.Join( ", ", copy.Buttons.Select( b => b.Name ) )}" );
	File.WriteAllText( Path.Combine( games.Post, "playtest.json" ), JsonSerializer.Serialize( new
	{
		Player = Option( "player", null ), Seconds = float.Parse( Option( "play", "240" ) ), copy.Buttons, copy.Types, copy.Readers, Mode = mode
	} ) );
	games.Start( count, new Games.Practice { Scene = scene, Copies = 1, Frame = float.Parse( Option( "frame", "0.02" ) ), Playtest = true } );

	var school = mode is "learned" or "curious" ? new School( games.Post ) : null;
	var since = DateTime.UtcNow;
	var clock = Stopwatch.StartNew();
	double? began = null;
	var nextWord = 0.0;
	while ( !stopping && (began is null || clock.Elapsed.TotalMinutes - began < minutes) )
	{
		var found = school?.Attend( clock.Elapsed.TotalMinutes, minutes ) == true | report.Collect( games.Post );
		if ( report.Started ) began ??= clock.Elapsed.TotalMinutes;
		if ( games.AllStopped ) throw new Exception( $"All the games have stopped. Their own words are in {games.Logs}" );
		if ( games.Broken is not null ) throw new Exception( games.Broken );
		if ( began is null && clock.Elapsed.TotalSeconds > 180 ) throw new Exception( $"The game never got going. Its own words are in {games.Logs}" );
		if ( clock.Elapsed.TotalSeconds > nextWord && report.Plays > 0 )
		{
			nextWord = clock.Elapsed.TotalSeconds + 30;
			Console.WriteLine( $"{clock.Elapsed.TotalMinutes,5:0.0} min  {report.Progress}" );
			if ( Option( "details", "" ) == "true" ) school?.Report( clock.Elapsed.TotalSeconds );
		}
		if ( !found ) Thread.Sleep( 10 );
	}

	var file = Path.GetFullPath( Option( "report", Path.Combine( Path.GetTempPath(), "sandbrain-playtest", $"{Path.GetFileNameWithoutExtension( project )}.html" ) ) );
	report.ReadErrors( Path.Combine( engine, "logs" ), since );
	Console.WriteLine();
	Console.WriteLine( report.Write( file, clock.Elapsed.TotalMinutes - (began ?? 0) ) );
	Console.WriteLine( $"The whole report, with maps: {file}" );
	return 0;
}
catch ( Exception e )
{
	Console.WriteLine( e.Message );
	return 1;
}
