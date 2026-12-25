using System;
using System.IO;
using System.Linq;
using Sandbrain;

// A whole game learned from nothing in a few seconds: cross a room to a coin without a guard getting you.
//   dotnet run -c Release --project Example

var ppo = new Ppo( Room.Player, seed: 1 );
Console.WriteLine( $"Before training: {Test( ppo.ForGame() ):P0} of coins reached" );
ppo.Run( n => new Room( n ), new PpoSettings { Seconds = 10, ReportEvery = 2 }, p => Console.WriteLine( $"  {p.Seconds,4:0}s  {p.Decisions / 1e6,5:0.0} million decisions, {p.AverageReward:0.00} reward a round" ) );

// This file is all a game needs, and it says everything about itself
var file = Path.Combine( Path.GetTempPath(), "Collector.safetensors" );
var label = ppo.Save( file, "Collector", "Collects coins, as an example" );
Console.WriteLine( $"After training: {Test( NeuralNet.Load( File.ReadAllBytes( file ) ) ):P0} of coins reached. The network is {new FileInfo( file ).Length:N0} bytes, in {file}\n{label}" );

/// <summary>Play 2,000 rounds the way a game would, one decision at a time.</summary>
static double Test( NeuralNet net )
{
	var random = new Random( 1 );
	return Enumerable.Range( 0, 2000 ).Count( n => new Room( -n - 1 ).Play( net, random, temperature: 0f )[0] > 0.5f ) / 2000.0;
}

/// <summary>One round. Nine by nine squares, a coin, and a guard who takes two steps for every three of yours.</summary>
sealed class Room : IWorld
{
	/// <summary>What the player sees and decides. It's kept with the network, so it can't be used for anything else by mistake.</summary>
	public static readonly Kind Player = new() { Sees = [("me", 2), ("coin", 2), ("guard", 2), ("guard rests", 1)], Decides = [("move", 5)], Hidden = [32, 32] };

	const int Size = 9, LongestRound = 60;
	static readonly (int X, int Y)[] Directions = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)];

	readonly (int X, int Y) coin;
	(int X, int Y) player, guard;
	int turn;

	public Room( int seed )
	{
		var random = new Random( seed );
		(int, int) Anywhere() => (random.Next( Size ), random.Next( Size ));
		do (player, guard, coin) = (Anywhere(), Anywhere(), Anywhere());
		while ( Steps( player, guard ) < 4 || Steps( player, coin ) < 4 );
	}

	static int Steps( (int X, int Y) a, (int X, int Y) b ) => Math.Abs( a.X - b.X ) + Math.Abs( a.Y - b.Y );

	public void Step( ReadOnlySpan<Place> places )
	{
		// There's nothing to do the first time but show the player what they see
		var me = places[0];
		if ( me.Chose.Length > 0 ) (me.Reward, me.Ended) = Move( me.Chose[0] );
		if ( me.Ended ) return;

		// Numbers between -1 and 1 are easiest to learn from
		me.See( player.X / (Size - 1f) * 2f - 1f, player.Y / (Size - 1f) * 2f - 1f );
		me.See( (coin.X - player.X) / (float)Size, (coin.Y - player.Y) / (float)Size );
		me.See( (guard.X - player.X) / (float)Size, (guard.Y - player.Y) / (float)Size );
		me.See( turn % 3 == 2 ? 1f : 0f );
	}

	(float Reward, bool Ended) Move( int choice )
	{
		var (x, y) = Directions[choice];
		player = (Math.Clamp( player.X + x, 0, Size - 1 ), Math.Clamp( player.Y + y, 0, Size - 1 ));
		if ( player == coin ) return (1f, true);

		// The guard rests every third turn
		if ( player != guard && turn++ % 3 != 2 )
		{
			var (dx, dy) = (player.X - guard.X, player.Y - guard.Y);
			guard = Math.Abs( dx ) > Math.Abs( dy ) ? (guard.X + Math.Sign( dx ), guard.Y) : (guard.X, guard.Y + Math.Sign( dy ));
		}
		return player == guard ? (-1f, true) : (-0.01f, turn >= LongestRound);
	}
}
