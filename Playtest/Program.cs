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

var options = new Options( args, """
	Play a game over and over, and report what's wrong with it.

	  dotnet run -c Release --project Playtest -- <game folder> [options]

	  minutes=10     how long to play for
	  play=240       the longest one play can be, in seconds of game time
	  games=         games to run at once. It's two thirds of the computer's cores if you don't say. Each
	                 needs a core and about 1 GB of memory
	  scene=         the scene to play, if it isn't the one the game starts with. It can be several with commas
	                 between them, or all, to go on to every scene that players find a way to. Each gets
	                 this many minutes, and a report of its own
	  player=        the name of the player's object or component, if it can't tell
	  report=        where to put the report
	  frame=0.02     seconds of game time in each frame
	  engine=        the folder s&box is in, if it can't be found
	  mode=guided    or learned, to have it learn what gets results as it plays; curious, to have it
	                 look for surprises as well; or random
	""" );
return options.Try( () =>
{
	var (name, minutes, mode) = (Path.GetFileNameWithoutExtension( options.Project ), options.Number( "minutes", 10 ), options["mode", "guided"]);
	var copy = new Copy( options.Project, Path.Combine( Path.GetTempPath(), "sandbrain-playtest", name ) );
	Console.WriteLine( $"Playing {copy.Title} in {options.Count} games at once. It uses these buttons: {string.Join( ", ", copy.Buttons.Select( b => b.Name ) )}" );

	// One scene after another, going on to any that players find their way to if they're all wanted
	var asked = options["scene", ""];
	var all = asked == "all";
	var scenes = (all ? "" : asked).Split( ',' ).ToList();
	for ( var i = 0; i < scenes.Count && !options.Stopping; i++ )
	{
		var (scene, led) = Play( scenes[i], scenes.Count > 1 || all );
		if ( !all ) continue;
		scenes[i] = scene;
		scenes.AddRange( led.Where( to => !scenes.Contains( to, StringComparer.OrdinalIgnoreCase ) ) );
	}

	(string Scene, string[] LedTo) Play( string scene, bool oneOfMany )
	{
		using var games = new Games( copy.Project, options );
		if ( scene == "" ) scene = games.StartupScene;
		if ( oneOfMany ) Console.WriteLine( $"\n=== {scene} ===" );
		var report = new Report( copy.Title, scene );
		File.WriteAllText( Path.Combine( games.Post, "playtest.json" ), JsonSerializer.Serialize( new TesterSettings
		{
			Player = options["player", null], Seconds = options.Number( "play", 240f ), Buttons = copy.Buttons.ToArray(), Types = copy.Types.ToArray(), Readers = copy.Readers.ToArray(), Mode = mode
		} ) );
		var since = DateTime.UtcNow;
		games.Start( options.Count, new PracticeSettings { Scene = scene, Copies = 1, Frame = options.Number( "frame", 0.02f ), Playtest = true } );

		var school = mode is "learned" or "curious" ? new School( games.Post, options ) : null;
		var clock = Stopwatch.StartNew();
		double? began = null;
		var nextWord = 0.0;
		string wrong = null;

		// In a big level the first play can take longer than that, and there's nothing to say without one
		while ( !options.Stopping && (began is null || clock.Elapsed.TotalMinutes - began < (report.Plays > 0 ? minutes : minutes + 5)) )
		{
			var found = school?.Attend( clock.Elapsed.TotalMinutes, minutes ) == true | report.Collect( games.Post );
			if ( report.Started ) began ??= clock.Elapsed.TotalMinutes;
			try { games.Check( began is not null || (games.PlayingFor < 180 && clock.Elapsed.TotalMinutes < 10), "The game never got going" ); }
			catch ( Exception e ) when ( report.Plays > 0 || oneOfMany )
			{
				// There may still be something to say about how far it got, and there may be other scenes
				Console.WriteLine( wrong = e.Message );
				if ( report.Plays == 0 ) return (scene, []);
				break;
			}
			if ( clock.Elapsed.TotalSeconds > nextWord && report.Plays > 0 )
			{
				nextWord = clock.Elapsed.TotalSeconds + 30;
				Console.WriteLine( $"{clock.Elapsed.TotalMinutes,5:0.0} min  {report.Progress}" );
				if ( options["details", ""] == "true" ) school?.Report( clock.Elapsed.TotalSeconds );
			}
			if ( !found ) Thread.Sleep( 10 );
		}

		var file = Path.GetFullPath( options["report", Path.Combine( Path.GetTempPath(), "sandbrain-playtest", $"{name}.html" )] );
		if ( oneOfMany ) file = Path.Combine( Path.GetDirectoryName( file ), $"{Path.GetFileNameWithoutExtension( file )}-{Path.ChangeExtension( scene, null ).Replace( '/', '-' )}.html" );
		report.ReadErrors( Path.Combine( options.Engine, "logs" ), since, games.Logs, copy.Files );
		Console.WriteLine();
		if ( wrong is not null ) Console.WriteLine( "It was cut short, so this is only what was found before that." );
		Console.WriteLine( report.Write( file, clock.Elapsed.TotalMinutes - (began ?? 0) ) );
		if ( report.LedTo.ToArray() is { Length: > 0 } led ) Console.WriteLine( $"There's a way from here to {string.Join( ", ", led )}" );
		Console.WriteLine( $"The whole report, with maps: {file}" );
		return (scene, report.LedTo.ToArray());
	}
} );
