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
int[] choices = [.. Enumerable.Repeat( Throat.Levels, Throat.Muscles ), things];
var ppo = new Ppo( things + 2 + 2 * Acoustics.Bands, choices, [96, 64], (ulong)seed, memory: 32 );
ppo.Run( Enumerable.Range( 0, 384 ).Select( n => (IWorld)new Pair( things, seed * 1000 + n ) ).ToArray(), new PpoSettings { Rate = 0.003f, Patience = 0.95f, BatchSize = 4096, Epochs = 2, Workers = 8, Horizon = 50, Exploration = 0.01f, Seconds = seconds, ReportEvery = 5, Rescale = true },
	p => Console.WriteLine( $"{p.Seconds,4:0} s  {p.Decisions / 1e6:0.0} million decisions: right {p.AverageReward:P0} of the time (guessing would be {1.0 / things:P0})" ) );

var (brain, dice) = (ppo.PolicyForGame(), new Random( seed ));
Console.WriteLine();
foreach ( var way in Enum.GetValues<Way>() )
	Console.WriteLine( $"{way,-9} {Enumerable.Range( 0, 6000 ).Average( n => Talk( new Pair( things, 100000 + n ) { Way = way } ) ):P0} right" );
Listen( Option( "out", "babble" ) );

// One round, from seeing something to saying what it was. Returns 1 if they get it right
float Talk( Pair pair, Action<byte[]> said = null )
{
	var (minds, did) = (new[] { new float[32], new float[32] }, new byte[choices.Length]);
	while ( true )
	{
		for ( var who = 0; who < 2; who++ ) pair.Look( who, brain.InputOf( who ), 0 );
		brain.ThinkTogether( 2, minds );
		for ( var who = 0; who < 2; who++ )
		{
			Scores.Choose( brain.OutputOf( who ).AsSpan( 0, choices.Sum() ), choices, did, 1f, dice );
			pair.Act( who, did );
			if ( who == 0 ) said?.Invoke( did );
		}
		pair.Step();
		if ( pair.Ended( 0 ) ) return pair.Reward( 0 );
	}
}

// What it sounds like: three goes at saying each thing, as something to play
void Listen( string file )
{
	const int rate = 22050;
	var all = new List<float>();
	for ( var go = 0; go < things * 3; go++ )
	{
		var (throat, muscles) = (new Throat { Size = 0.72f }, "");
		Talk( new Pair( things, dice.Next() ) { Thing = go / 3 }, did =>
		{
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

/// <summary>Two players. The first can see something, and the second is asked what it was.</summary>
sealed class Pair : IWorld
{
	const int Length = 5;
	readonly int things;
	readonly Random dice;
	readonly Throat[] throats = [new Throat { Size = 0.72f }, new Throat { Size = 0.72f }];
	readonly float[][] heard = [new float[2 * Acoustics.Bands], new float[2 * Acoustics.Bands]];
	int step, answer;
	float distance;
	public int Thing;
	public Way Way;

	public Pair( int things, int seed ) { (this.things, dice) = (things, new Random( seed )); Begin(); }

	void Begin()
	{
		(Thing, step, distance) = (dice.Next( things ), 0, 100f + 500f * dice.NextSingle());
		foreach ( var t in throats ) t.Relax();
		foreach ( var h in heard ) Array.Clear( h );
	}

	public int Places => 2;
	public bool Playing( int place ) => true;
	public bool Ended( int place ) => step == Length;
	public float Reward( int place ) => step == Length && answer == Thing ? 1f : 0f;
	public void Continue() { if ( step == Length ) Begin(); }

	public void Look( int who, float[] o, int start )
	{
		var see = o.AsSpan( start, things + 2 + heard[who].Length );
		see.Clear();
		if ( who == 0 ) see[Thing] = 1f;
		(see[things], see[things + 1]) = (who, step == Length - 1 ? 1f : 0f);
		for ( var i = 0; i < heard[who].Length; i++ ) see[things + 2 + i] = Acoustics.Loudness( heard[who][i] + 0.4f * dice.NextSingle() );
	}

	public void Act( int who, ReadOnlySpan<byte> did )
	{
		throats[who].Move( did );
		answer = did[^1];
	}

	public void Step()
	{
		step++;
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
