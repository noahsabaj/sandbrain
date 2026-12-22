using System;
using System.Linq;
using Sandbrain;

// A whole game learned from nothing in a few seconds: cross a room to a coin without a guard getting you.
//   dotnet run -c Release --project Example

var worlds = Enumerable.Range( 0, 256 ).Select( i => (IWorld)new Room( i ) ).ToArray();
var ppo = new Ppo( Room.Inputs, [Room.Moves], [32, 32], seed: 1 );

Console.WriteLine( $"Before training: {Test( new NeuralNet( ppo.PolicySizes, ppo.Policy ) ):P0} of coins reached" );
ppo.Run( worlds, new PpoSettings { Seconds = 10, ReportEvery = 2 }, p => Console.WriteLine( $"  {p.Seconds,4:0}s  {p.Decisions / 1e6,5:0.0} million decisions, {p.AverageReward:0.00} reward a round" ) );

// This text is all a game needs. Paste it into the game's code, along with the sizes and the scale
var trained = new NeuralNet( ppo.PolicySizes, ppo.Policy );
var text = trained.Save( out var scale );
Console.WriteLine( $"After training: {Test( NeuralNet.Load( ppo.PolicySizes, scale, text ) ):P0} of coins reached. The network is {text.Length:N0} characters of text." );

/// <summary>Play 2,000 rounds the way a game would, one decision at a time.</summary>
static double Test( NeuralNet net )
{
	var room = new Room( 12345 );
	var (won, played) = (0, 0);
	while ( played < 2000 )
	{
		room.Look( 0, net.Input, 0 );
		room.Act( 0, [(byte)Scores.Choose( net.Think(), 0, Room.Moves, temperature: 0f, random: 0f )] );
		room.Step();
		if ( room.Ended( 0 ) )
		{
			played++;
			if ( room.Reward( 0 ) > 0.5f ) won++;
		}
		room.Continue();
	}
	return won / (double)played;
}

/// <summary>Nine by nine squares, a coin, and a guard who takes two steps for every three of yours.</summary>
sealed class Room : IWorld
{
	public const int Inputs = 7, Moves = 5;
	const int Size = 9, LongestRound = 60;
	static readonly (int X, int Y)[] Directions = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)];

	readonly Random random;
	(int X, int Y) player, guard, coin;
	int choice, turn;
	float reward;
	bool ended;

	public Room( int seed )
	{
		random = new Random( seed );
		NewRound();
	}

	void NewRound()
	{
		(int, int) Anywhere() => (random.Next( Size ), random.Next( Size ));
		do (player, guard, coin) = (Anywhere(), Anywhere(), Anywhere());
		while ( Steps( player, guard ) < 4 || Steps( player, coin ) < 4 );
		(turn, ended) = (0, false);
	}

	static int Steps( (int X, int Y) a, (int X, int Y) b ) => Math.Abs( a.X - b.X ) + Math.Abs( a.Y - b.Y );

	public int Places => 1;
	public bool Playing( int place ) => true;

	// What the player can see. Numbers between -1 and 1 are easiest to learn from
	public void Look( int place, float[] output, int start )
	{
		output[start] = player.X / (Size - 1f) * 2f - 1f;
		output[start + 1] = player.Y / (Size - 1f) * 2f - 1f;
		output[start + 2] = (coin.X - player.X) / (float)Size;
		output[start + 3] = (coin.Y - player.Y) / (float)Size;
		output[start + 4] = (guard.X - player.X) / (float)Size;
		output[start + 5] = (guard.Y - player.Y) / (float)Size;
		output[start + 6] = turn % 3 == 2 ? 1f : 0f;
	}

	public void Act( int place, ReadOnlySpan<byte> choices ) => choice = choices[0];

	public void Step()
	{
		reward = -0.01f;
		var (x, y) = Directions[choice];
		player = (Math.Clamp( player.X + x, 0, Size - 1 ), Math.Clamp( player.Y + y, 0, Size - 1 ));
		if ( player == coin )
		{
			(reward, ended) = (1f, true);
			return;
		}

		// The guard rests every third turn
		if ( player != guard && turn++ % 3 != 2 )
		{
			var (dx, dy) = (player.X - guard.X, player.Y - guard.Y);
			guard = Math.Abs( dx ) > Math.Abs( dy ) ? (guard.X + Math.Sign( dx ), guard.Y) : (guard.X, guard.Y + Math.Sign( dy ));
		}
		if ( player == guard ) (reward, ended) = (-1f, true);
		else if ( turn >= LongestRound ) ended = true;
	}

	public float Reward( int place ) => reward;
	public bool Ended( int place ) => ended;
	public void Continue() { if ( ended ) NewRound(); }
}
