using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using Sandbrain;

// Teaches the LearnedPlayers in a game to play it, by playing the real thing. Nothing needs copying or
// simulating: this starts the game without a window, several times over, each running as fast as it can.
//   dotnet run -c Release --project Practice -- ../my_game minutes=10

string Option( string name, string otherwise ) => args.Where( a => a.StartsWith( name + "=" ) ).Select( a => a[(name.Length + 1)..] ).FirstOrDefault( otherwise );
int Whole( string name, int otherwise ) => int.Parse( Option( name, otherwise.ToString() ) );

var folder = args.FirstOrDefault( a => !a.Contains( '=' ) );
var project = Games.FindProject( folder );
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

var engine = Games.FindEngine( Option( "engine", null ), project );
if ( engine is null )
{
	Console.WriteLine( Games.NoEngine );
	return 1;
}

var minutes = double.Parse( Option( "minutes", "10" ) );
var count = Whole( "games", Math.Max( 1, Environment.ProcessorCount * 2 / 3 ) );
var copies = Whole( "copies", 8 );
var stopping = false;
Console.CancelKeyPress += ( _, e ) => { e.Cancel = true; stopping = true; };
try
{
	using var games = new Games( project, engine );
	var scene = Option( "scene", games.StartupScene );
	var school = new School( games.Post ) { Only = Option( "only", null ) };
	Console.WriteLine( $"Starting {count} games of {Path.GetFileNameWithoutExtension( project )}, with {copies} copies of {scene} in each" );
	games.Start( count, new Games.Practice { Scene = scene, Copies = copies, Frame = float.Parse( Option( "frame", "0.02" ) ), Bodies = Option( "bodies", "false" ) == "true" } );

	var clock = Stopwatch.StartNew();
	while ( !stopping && (school.LearningSince is null || clock.Elapsed.TotalMinutes - school.LearningSince < minutes) )
	{
		var found = school.Attend( clock.Elapsed.TotalMinutes, minutes );
		if ( games.Broken is not null ) throw new Exception( games.Broken );
		if ( games.AllStopped || (school.Players.Count == 0 && clock.Elapsed.TotalSeconds > 90) )
			throw new Exception( $"{(school.Players.Count == 0 ? "No LearnedPlayer made a decision" : "All the games have stopped")}. The games' own words are in {games.Logs}" );
		school.Report( clock.Elapsed.TotalSeconds );
		if ( !found ) Thread.Sleep( 10 );
	}

	foreach ( var p in school.Players.Values )
		Console.WriteLine( $"Saved {p.Save( Path.Combine( Path.GetDirectoryName( project ), "Code", "Sandbrain", "Brains" ) )}" );
	return 0;
}
catch ( Exception e )
{
	Console.WriteLine( e.Message );
	return 1;
}
