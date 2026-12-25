using System;
using System.Diagnostics;
using System.IO;
using System.Threading;
using Sandbrain;

// Teaches the LearnedPlayers in a game to play it, by playing the real thing. Nothing needs copying or
// simulating: this starts the game without a window, several times over, each running as fast as it can.
//   dotnet run -c Release --project Practice -- ../my_game minutes=10

if ( args is [var file] && file.EndsWith( ".safetensors" ) )
{
	try { Console.WriteLine( Label.Read( File.OpenRead( file ) ) ); }
	catch ( Exception e ) when ( e is ArgumentException or IOException )
	{
		Console.WriteLine( e.Message );
		return 1;
	}
	return 0;
}
var options = new Options( args, """
	Teach a game's LearnedPlayers by playing the real game.

	  dotnet run -c Release --project Practice -- <game folder> [options]
	  dotnet run -c Release --project Practice -- <network file>          what it says about itself

	  minutes=10     how long to practise
	  decisions=     how many million decisions each kind of player practises for, instead of minutes. It's
	                 the same amount of practice however fast or busy the computer is, so it's fairer for
	                 comparing players
	  games=         games to run at once. It's two thirds of the computer's cores if you don't say. Each
	                 needs a core and about 1 GB of memory
	  copies=8       copies of the scene in each game. Use 1 if it relies on static variables
	  scene=         the scene to practise in, if it isn't the one the game starts with
	  frame=0.02     seconds of game time in each frame
	  bodies=true    keep character models, for games that depend on them
	  measure=true   have the games say where their time goes, in their logs
	  stretch=32     how many decisions in a row are learnt from together: 16, 32 or 64. More helps players
	                 who have to remember things for longer
	  engine=        the folder s&box is in, if it can't be found
	  only=          train just this kind of player
	  as=            add this to the names of what's saved, to keep several of the same player
	  resume=true    carry on from last time instead of starting afresh. What's been learned is
	                 kept every five minutes in .sandbrain in the game's folder
	""" );
return options.Try( () =>
{
	var (home, minutes, enough, clock) = (Path.GetDirectoryName( options.Project ), options.Number( "minutes", 10 ), options.Number( "decisions", 0 ) * 1e6, Stopwatch.StartNew());
	using var games = new Games( options.Project, options );
	var settings = new PracticeSettings { Scene = options["scene", games.StartupScene], Copies = options.Whole( "copies", 8 ), Frame = options.Number( "frame", 0.02f ), Bodies = options["bodies", ""] == "true", Measure = options["measure", ""] == "true" };
	var school = new School( games.Post, options, Path.Combine( home, ".sandbrain" ) );
	if ( !games.IsFast )
		Console.WriteLine( "This game's code is compiled for debugging, and networks run many times slower that way. To practise faster, set\nits compiler to Release in Project Settings, or add \"Compiler\": { \"ReleaseMode\": \"Release\" } to Metadata in its .sbproj." );
	Console.WriteLine( $"Starting {options.Count} games of {Path.GetFileNameWithoutExtension( options.Project )}, with {settings.Copies} copies of {settings.Scene} in each" );
	games.Start( options.Count, settings );
	try
	{
		while ( !options.Stopping && school.Progress < 1 )
		{
			var found = school.Attend( clock.Elapsed.TotalMinutes, minutes, enough );
			games.Check( games.PlayingFor > 0 || clock.Elapsed.TotalMinutes < 10, "The games never got going" );
			games.Check( school.Players.Count > 0 || games.PlayingFor < 90, "No LearnedPlayer made a decision" );
			games.Check( school.Players.Count == 0 || clock.Elapsed.TotalMinutes - school.HeardAt < 2, "The games have gone quiet. Can they start their next round by themselves?" );
			school.Report( clock.Elapsed.TotalSeconds );
			if ( !found ) Thread.Sleep( 10 );
		}
	}
	finally
	{
		// However it ended, what's been learned is worth keeping
		foreach ( var p in school.Players.Values )
			try
			{
				p.Finish();
				if ( !p.HasLearned )
				{
					Console.WriteLine( $"{p.Kind.Name} hadn't learned anything yet, so there's nothing to save" );
					continue;
				}

				// What's kept to carry on from says which network it had got to, so that comes second
				try { Console.WriteLine( $"Saved {p.Save( Path.Combine( home, "Code", "Sandbrain", "Brains" ) )}" ); }
				finally { p.Keep( Path.Combine( home, ".sandbrain" ) ); }
			}
			catch ( Exception e ) { Console.WriteLine( $"{p.Kind.Name} couldn't be saved: {e.Message}" ); }
	}
} );
