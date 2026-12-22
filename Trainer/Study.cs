using System;
using System.Collections.Generic;
using System.Linq;

namespace Sandbrain;

/// <summary>One player's decisions in order, as sent by a real game.</summary>
public sealed class Fragment
{
	public int Version, Steps;
	public float[] Seen, LogChances, Rewards;
	public byte[] Choices;
	public bool[] Ended;

	/// <summary>What they saw after the last decision, to judge how things stood when it was cut off.</summary>
	public float[] After;

	/// <summary>What they remembered before the first decision, if they have a memory. Null for nothing.</summary>
	public float[] Remembered;

	/// <summary>
	/// The truth, at each decision, about things they couldn't see but should be trying to work out. It's only for
	/// learning from, so knowing it isn't cheating: they never get to see it, only how good their guess was.
	/// </summary>
	public float[] Wondered;
}

/// <summary>Works out the usual size of each number a player sees, so games don't have to.</summary>
sealed class Scaling
{
	const double Enough = 2_000_000;
	readonly double[] mean, square;
	double count, returnSquare, returnCount;

	public Scaling( int inputs ) { mean = new double[inputs]; square = new double[inputs]; }

	public float[] Middle => mean.Select( m => (float)m ).ToArray();
	public float[] Spread => square.Select( q => (float)Math.Max( Math.Sqrt( q / Math.Max( count, 1 ) ), 1e-2 ) ).ToArray();

	/// <summary>Settles down after a while, so what the network has learned keeps its meaning.</summary>
	public void Add( ReadOnlySpan<float> seen )
	{
		if ( count >= Enough )
			return;
		for ( var start = 0; start < seen.Length; start += mean.Length )
		{
			count++;
			for ( var i = 0; i < mean.Length; i++ )
			{
				var before = seen[start + i] - mean[i];
				mean[i] += before / count;
				square[i] += before * (seen[start + i] - mean[i]);
			}
		}
	}

	/// <summary>Rewards are judged by the usual size of what they add up to.</summary>
	public float RewardScale => returnCount < 1 ? 1f : (float)(1.0 / Math.Max( Math.Sqrt( returnSquare / returnCount ), 1e-3 ));

	public void AddReturns( Fragment f, float patience )
	{
		if ( returnCount >= Enough )
			return;
		var running = 0.0;
		for ( var i = f.Steps - 1; i >= 0; i-- )
		{
			running = f.Rewards[i] + (f.Ended[i] ? 0 : patience * running);
			returnSquare += running * running;
			returnCount++;
		}
	}
}

public sealed partial class Ppo
{
	Scaling scaling;
	Crew studyCrew;
	Team studyTeam;
	Experience studied;

	/// <summary>
	/// Learn from decisions made somewhere else, such as in a real game. Unlike <see cref="Run"/> it
	/// doesn't need a copy of the game, and it works out the scale of what players see by itself.
	/// </summary>
	/// <param name="progress">How far through training this is, from 0 to 1.</param>
	/// <returns>How uncertain the player is about its choices. 0 would be completely sure.</returns>
	public double Study( IReadOnlyList<Fragment> fragments, PpoSettings s, float progress )
	{
		scaling ??= new Scaling( inputs );
		studyCrew ??= new Crew( s.Workers, eager: false );
		studyTeam ??= new Team( this, s.Workers );

		var size = fragments.Sum( f => f.Steps );
		if ( studied is null || studied.Used.Length < size )
			studied = new Experience( size, inputs, groups.Length );
		var all = studied;
		Array.Clear( all.Used );
		if ( recalled.Length < size * Memory ) recalled = new float[size * Memory];

		foreach ( var f in fragments )
		{
			scaling.Add( f.Seen );
			scaling.AddReturns( f, s.Patience );
		}
		var (middle, spread, worth) = (scaling.Middle, scaling.Spread, scaling.RewardScale);
		var starts = new int[fragments.Count];
		for ( int n = 0, at = 0; n < starts.Length; at += fragments[n++].Steps ) starts[n] = at;

		studyCrew.Run( fragments.Count, ( w, n ) =>
		{
			var (f, start, tape) = (fragments[n], starts[n], studyTeam.Workers[w].Value);
			Array.Copy( f.Choices, 0, all.Choices, start * groups.Length, f.Choices.Length );
			for ( var i = 0; i < f.Steps * inputs; i++ )
				all.Seen[start * inputs + i] = (f.Seen[i] - middle[i % inputs]) / spread[i % inputs];
			for ( var i = 0; i < f.Steps; i++ )
			{
				all.Used[start + i] = true;
				all.Ended[start + i] = f.Ended[i];
				all.Rewards[start + i] = f.Rewards[i] * worth;
				all.LogChances[start + i] = f.LogChances[i];
			}

			if ( Memory > 0 )
			{
				Recall( studyTeam.Workers[w], f, start, all, middle, spread, s.Patience );
				return;
			}

			// How good each moment was, as far as we can tell
			for ( var i = 0; i < f.Steps; i += BlockSize )
			{
				var some = Math.Min( BlockSize, f.Steps - i );
				Array.Copy( all.Seen, (start + i) * inputs, tape.Input, 0, some * inputs );
				Array.Copy( value.Forward( tape, some ), 0, all.Values, start + i, some );
			}
			var next = 0f;
			if ( !f.Ended[^1] )
			{
				for ( var i = 0; i < inputs; i++ ) tape.Input[i] = (f.After[i] - middle[i]) / spread[i];
				next = value.Forward( tape, 1 )[0];
			}
			Estimate( all, start, f.Steps, next, s.Patience );
		} );

		foreach ( var k in studyTeam.Workers ) (k.Entropy, k.ValueLoss, k.Count, k.Missed, k.Changed, k.WonderMissed, k.WonderSpread) = (0, 0, 0, 0, 0, 0, 0);
		var fade = s.Fade ? progress : 0f;
		var (rate, exploration) = (s.Rate * MathF.Max( 0.05f, 1f - fade ), s.Exploration * MathF.Max( 0.1f, 1f - fade ));
		if ( Memory > 0 ) ImproveTogether( studyCrew, studyTeam, all, fragments, starts, middle, spread, size, s, rate, exploration );
		else Improve( studyCrew, studyTeam, all, size, s, rate, exploration );
		if ( foresight is not null )
		{
			Foresees = 1 - studyTeam.Workers.Sum( k => k.Missed ) / Math.Max( 1e-9, studyTeam.Workers.Sum( k => k.Changed ) );
			Guesses = 1 - studyTeam.Workers.Sum( k => k.WonderMissed ) / Math.Max( 1e-9, studyTeam.Workers.Sum( k => k.WonderSpread ) );
		}
		if ( !policy.Parameters.All( float.IsFinite ) )
			throw new Exception( "Training broke down: the network's weights are no longer numbers. Try a lower rate." );
		return studyTeam.Workers.Sum( k => k.Entropy ) / Math.Max( 1, studyTeam.Workers.Sum( k => (double)k.Count ) );
	}

	/// <summary>The usual middle and spread of each number players see, as worked out by <see cref="Study"/>.</summary>
	public (float[] Middle, float[] Spread) InputScale => scaling is null ? (new float[inputs], Enumerable.Repeat( 1f, inputs ).ToArray()) : (scaling.Middle, scaling.Spread);

	/// <summary>The network that plays, ready to be given what players see just as it is. Use this after <see cref="Study"/>.</summary>
	public NeuralNet PolicyForGame() => new NeuralNet( PolicySizes, Policy, Memory ).TakeUnscaled( InputScale.Middle, InputScale.Spread );
}
