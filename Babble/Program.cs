using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Sandbrain;

// Can two players with nothing but throats and ears invent something to say? One of them sees which of a few things is
// there, and the other has to say which it was. They're both rewarded if the answer's right. Nobody tells them that
// sounds can mean anything.
//   dotnet run -c Release --project Babble -- things=4 seconds=60

string Option( string name, string otherwise ) => args.Where( a => a.StartsWith( name + "=" ) ).Select( a => a[(name.Length + 1)..] ).FirstOrDefault( otherwise );
var (things, seconds, seed) = (int.Parse( Option( "things", "4" ) ), double.Parse( Option( "seconds", "60" ) ), int.Parse( Option( "seed", "1" ) ));
var player = new Kind
{
	Sees = [("thing", things), ("who", 1), ("asked", 1), ("heard", 2 * Acoustics.Bands)],
	Decides = [.. Enumerable.Repeat( new Part( "muscle", Throat.Levels ), Throat.Muscles ), ("answer", things)],
	Hidden = [96, 64], Memory = 32
};
var ppo = new Ppo( player, seed );
ppo.Run( n => new Pair( things, seed * 100000 + n ), new PpoSettings { Rate = 0.003f, Patience = 0.95f, BatchSize = 4096, Epochs = 2, Workers = 8, Worlds = 384, Horizon = 50, Exploration = 0.01f, Seconds = seconds, ReportEvery = 5, Rescale = true },
	p => Console.WriteLine( $"{p.Seconds,4:0} s  {p.Decisions / 1e6:0.0} million decisions: right {p.AverageReward:P0} of the time (guessing would be {1.0 / things:P0})" ) );

var (brain, dice) = (ppo.ForGame(), new Random( seed ));
Console.WriteLine();
foreach ( var way in Enum.GetValues<Way>() )
	Console.WriteLine( $"{way,-9} {Enumerable.Range( 0, 6000 ).Average( n => new Pair( things, -n - 1 ) { Way = way }.Play( brain, dice )[0] ):P0} right" );
Listen( Option( "out", "babble" ) );

// What it sounds like: three goes at saying each thing, as something to play
void Listen( string file )
{
	const int rate = 22050;
	var all = new List<float>();
	for ( var go = 0; go < things * 3; go++ )
	{
		var (throat, muscles) = (new Throat { Size = 0.72f }, "");
		new Pair( things, dice.Next() ) { Thing = go / 3 }.Play( brain, dice, watch: ( who, did ) =>
		{
			if ( who == 1 ) return;
			var sound = new float[rate / 5];
			throat.Move( did );
			throat.Speak( sound, rate, true );
			all.AddRange( sound );
			muscles += $" {string.Concat( did.Take( Throat.Muscles ) )}";
		} );
		all.AddRange( new float[go % 3 == 2 ? rate * 3 / 4 : rate / 4] );
		Console.WriteLine( $"thing {go / 3}: {muscles}" );
	}
	using var w = new BinaryWriter( File.Create( file + ".wav" ) );
	w.Write( "RIFF"u8 ); w.Write( 36 + all.Count * 2 ); w.Write( "WAVEfmt "u8 ); w.Write( 16 ); w.Write( (short)1 ); w.Write( (short)1 ); w.Write( rate ); w.Write( rate * 2 ); w.Write( (short)2 ); w.Write( (short)16 );
	w.Write( "data"u8 ); w.Write( all.Count * 2 ); foreach ( var x in all ) w.Write( (short)(x * 26000f) );
	Console.WriteLine( $"Hear them say it: {Path.GetFullPath( file )}.wav" );
}

/// <summary>What happens to sounds on the way: nothing, all the tune taken out but just as loud, or silence.</summary>
enum Way { Normal, Toneless, Silent }

/// <summary>One round for two players. The first can see something, and the second is asked what it was.</summary>
sealed class Pair : IWorld
{
	const int Length = 5;
	readonly int things;
	readonly Random dice;
	readonly Throat[] throats = [new Throat { Size = 0.72f }, new Throat { Size = 0.72f }];
	readonly float[][] heard = [new float[2 * Acoustics.Bands], new float[2 * Acoustics.Bands]];
	readonly float distance;
	int step = -1;
	public int Thing { get; init; }
	public Way Way { get; init; }

	public Pair( int things, int seed )
	{
		(this.things, dice) = (things, new Random( seed ));
		(Thing, distance) = (dice.Next( things ), 100f + 500f * dice.NextSingle());
	}

	public int Places => 2;

	public void Step( ReadOnlySpan<Place> places )
	{
		if ( ++step > 0 )
		{
			for ( var who = 0; who < 2; who++ ) throats[who].Move( places[who].Chose );
			if ( step == Length )
			{
				// They both get it right, or neither does
				foreach ( var p in places ) (p.Ended, p.Reward) = (true, places[1].Chose[^1] == Thing ? 1f : 0f);
				return;
			}
			Sound();
		}
		Span<float> thing = stackalloc float[things];
		for ( var who = 0; who < 2; who++ )
		{
			thing.Clear();
			if ( who == 0 ) thing[Thing] = 1f;
			places[who].See( thing );
			places[who].See( who, step == Length - 1 ? 1f : 0f );
			foreach ( var loud in heard[who] ) places[who].See( Acoustics.Loudness( loud + 0.4f * dice.NextSingle() ) );
		}
	}

	/// <summary>What they each hear of what they're both saying.</summary>
	void Sound()
	{
		foreach ( var h in heard ) Array.Clear( h );
		Span<float> sound = stackalloc float[Acoustics.Bands], unused = stackalloc float[Acoustics.Bands];
		for ( var who = 0; who < 2; who++ )
			for ( var moment = 0; moment < 2; moment++ )
			{
				Span<float> Ear( int whose ) => heard[whose].AsSpan( moment * Acoustics.Bands, Acoustics.Bands );
				throats[who].Step( 0.1f );
				throats[who].Sound( sound );
				Acoustics.Reach( sound, 120f, 0f, 0f, 0f, Ear( who ), unused );
				if ( Way == Way.Silent ) continue;
				var total = 0f;
				foreach ( var x in sound ) total += x;
				if ( Way == Way.Toneless ) sound.Fill( total / sound.Length );
				Acoustics.Reach( sound, distance, 0f, 0f, 0f, Ear( 1 - who ), unused );
			}
	}
}
