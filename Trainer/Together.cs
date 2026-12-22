using System;
using System.Collections.Generic;
using System.Linq;

namespace Sandbrain;

/// <summary>
/// Learning for players with a memory. What they do now can depend on something they saw a while ago, so
/// their decisions have to be gone over in order, a stretch of time at once, instead of one by one.
/// </summary>
public sealed partial class Ppo
{
	/// <summary>How many decisions are gone over at once, and by how many players side by side.</summary>
	const int Stretch = 32, Abreast = 16, TogetherSize = Stretch * Abreast;

	/// <summary>A stretch of what somebody did: where it is in all the experience, and where in their own part of it.</summary>
	readonly record struct Piece( int From, int Steps, Fragment Of, int Within, float[] After );

	/// <summary>What each player remembered at the start of every stretch, by where in the experience it starts.</summary>
	float[] recalled = [];

	/// <summary>Go through what somebody did, to see what they'd have remembered and how good each moment was.</summary>
	void Recall( Worker k, Fragment f, int start, Experience all, float[] middle, float[] spread, float patience )
	{
		var remembers = f.Remembered is { } r ? r.ToArray() : new float[Memory];
		var fresh = new bool[Stretch];
		var next = 0f;
		for ( var from = 0; from <= f.Steps; from += Stretch )
		{
			// The last stretch has one more look in it, to see how things stood when it was cut off
			var steps = Math.Min( Stretch, f.Steps + 1 - from );
			if ( from < f.Steps ) remembers.CopyTo( recalled, (start + from) * Memory );
			for ( var t = 0; t < steps; t++ )
			{
				fresh[t] = from + t > 0 && f.Ended[from + t - 1];
				if ( from + t < f.Steps ) Array.Copy( all.Seen, (long)(start + from + t) * inputs, k.Policy.Input, t * inputs, inputs );
				else for ( var i = 0; i < inputs; i++ ) k.Policy.Input[t * inputs + i] = (f.After[i] - middle[i]) / spread[i];
			}
			policy.Forward( k.Policy, 1, steps, remembers, fresh );
			ShowJudge( k, steps );
			var worth = value.Forward( k.Value, steps );
			for ( var t = 0; t < steps; t++ )
				if ( from + t < f.Steps ) all.Values[start + from + t] = worth[t];
				else next = worth[t];
			Array.Copy( k.Policy.Remembered, (steps - 1) * Memory, remembers, 0, Memory );
		}
		Estimate( all, start, f.Steps, f.Ended[^1] ? 0f : next, patience );
	}

	/// <summary>Give the network that judges how good things are what the player sees, and what they remember of the rest.</summary>
	void ShowJudge( Worker k, int count )
	{
		for ( var n = 0; n < count; n++ )
		{
			Array.Copy( k.Policy.Input, n * inputs, k.Value.Input, n * (inputs + Memory), inputs );
			Array.Copy( k.Policy.Remembered, n * Memory, k.Value.Input, n * (inputs + Memory) + inputs, Memory );
		}
	}

	void ImproveTogether( Crew crew, Team team, Experience all, IReadOnlyList<Fragment> fragments, int[] starts, float[] middle, float[] spread, int size, PpoSettings s, float rate, float exploration )
	{
		double mean = 0, square = 0;
		for ( var i = 0; i < size; i++ ) { mean += all.Advantages[i]; square += all.Advantages[i] * (double)all.Advantages[i]; }
		mean /= size;
		var (average, deviation) = ((float)mean, (float)Math.Sqrt( Math.Max( 0, square / size - mean * mean ) ) + 1e-6f);

		var stretches = new List<Piece>();
		for ( var n = 0; n < fragments.Count; n++ )
		{
			// What came after the last decision, on the same scale as everything else
			var after = foresight is null ? null : fragments[n].After.Select( ( x, i ) => (x - middle[i]) / spread[i] ).ToArray();
			for ( var from = 0; from < fragments[n].Steps; from += Stretch )
				stretches.Add( new Piece( starts[n] + from, Math.Min( Stretch, fragments[n].Steps - from ), fragments[n], from, after ) );
		}
		if ( Wonders > 0 ) FindUsual( fragments );

		var blocks = Math.Max( 1, s.BatchSize / TogetherSize );
		for ( var epoch = 0; epoch < s.Epochs; epoch++ )
		{
			for ( var i = stretches.Count - 1; i > 0; i-- ) { var j = (int)(rng.Next() >> 33) % (i + 1); (stretches[i], stretches[j]) = (stretches[j], stretches[i]); }
			for ( var start = 0; start + blocks * Abreast <= stretches.Count; start += blocks * Abreast )
			{
				var from = start;
				var real = stretches.Skip( from ).Take( blocks * Abreast ).Sum( x => x.Steps );
				crew.Run( blocks, ( w, block ) => LearnTogether( team.Workers[w], all, stretches, from + block * Abreast, 1f / real, average, deviation, exploration ) );
				Step( crew, team, rate );
			}
		}
	}

	void LearnTogether( Worker k, Experience all, List<Piece> stretches, int first, float scale, float average, float deviation, float exploration )
	{
		Span<int> block = stackalloc int[TogetherSize];
		var fresh = new bool[TogetherSize];
		var start = new float[Abreast * Memory];
		Array.Clear( k.Policy.Input );
		for ( var p = 0; p < Abreast; p++ )
		{
			var (from, steps) = (stretches[first + p].From, stretches[first + p].Steps);
			Array.Copy( recalled, from * Memory, start, p * Memory, Memory );
			for ( var t = 0; t < Stretch; t++ )
			{
				var n = t * Abreast + p;
				block[n] = t < steps ? from + t : -1;
				if ( t >= steps ) continue;
				fresh[n] = t > 0 && all.Ended[from + t - 1];
				Array.Copy( all.Seen, (long)(from + t) * inputs, k.Policy.Input, n * inputs, inputs );
			}
		}
		policy.Forward( k.Policy, Abreast, Stretch, start, fresh );
		ShowJudge( k, TogetherSize );
		value.Forward( k.Value, TogetherSize );
		Correct( k, all, block, scale, average, deviation, exploration );
		if ( foresight is not null ) LookAhead( k, all, stretches, first, block, scale );
		policy.Backward( k.Policy, Abreast, Stretch, fresh );
		value.Backward( k.Value, TogetherSize );
	}
}
