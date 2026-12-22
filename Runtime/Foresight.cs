using System;
using System.Collections.Generic;

namespace Sandbrain;

/// <summary>
/// Predicts what a player is about to sense, from what's on their mind and what they've just decided to do. It's what
/// lets them be surprised, make a guess at what they can't see, and imagine what comes after that.
/// </summary>
public sealed class Foresight
{
	readonly NeuralNet net;
	readonly int senses, mind;
	readonly float[] spread;

	/// <param name="net">Sees the player's <see cref="NeuralNet.OnItsMind"/>, then a number for each option, 1 for the ones chosen.</param>
	/// <param name="senses">How many numbers the player senses. Any answers after that are guesses at what they can't.</param>
	/// <param name="choices">How many options they have altogether.</param>
	/// <param name="spread">How much each of those numbers usually varies.</param>
	public Foresight( NeuralNet net, int senses, int choices, float[] spread ) => (this.net, this.senses, mind, this.spread) = (net, senses, net.Sizes[0] - choices, spread);

	/// <summary>What comes next. The first part is what they'll sense, and the rest is their guesses. It's reused, so copy it to keep it.</summary>
	public ReadOnlySpan<float> Next( ReadOnlySpan<float> onTheirMind, ReadOnlySpan<int> choices, ReadOnlySpan<byte> chosen )
	{
		Array.Clear( net.Input );
		onTheirMind.CopyTo( net.Input );
		for ( int g = 0, start = mind; g < choices.Length; start += choices[g++] ) net.Input[start + chosen[g]] = 1f;
		return net.Think().AsSpan( 0, net.Sizes[^1] );
	}

	/// <summary>How many things they guess at.</summary>
	public int Guesses => net.Sizes[^1] - senses;

	/// <summary>How far what happened was from what was expected. About 0 is just as expected, and 1 is as wrong as knowing nothing.</summary>
	public float Surprise( ReadOnlySpan<float> expected, ReadOnlySpan<float> sensed )
	{
		var sum = 0f;
		for ( var i = 0; i < senses; i++ )
		{
			var off = Math.Clamp( (expected[i] - sensed[i]) / spread[i], -5f, 5f );
			sum += off * off;
		}
		return MathF.Sqrt( sum / senses );
	}

	/// <summary>
	/// Carry on in their head from here: what they'd expect to sense, what they'd do about it, and what would come
	/// of that. The further ahead it goes, the more of it is made up.
	/// </summary>
	/// <param name="brain">Their network, which decides what they'd do.</param>
	/// <param name="onTheirMind">What was on it at their last decision.</param>
	/// <param name="remembered">What they remembered after it.</param>
	/// <returns>What they imagine at each step: what they'd sense, then their guesses.</returns>
	public List<float[]> Imagine( NeuralNet brain, ReadOnlySpan<float> onTheirMind, ReadOnlySpan<float> remembered, int[] choices, ReadOnlySpan<byte> chosen, int steps, Random random )
	{
		var all = new List<float[]>();
		var (thoughts, memory) = (onTheirMind.ToArray(), remembered.ToArray());
		var did = chosen.ToArray();
		for ( var step = 0; step < steps; step++ )
		{
			var next = Next( thoughts, choices, did ).ToArray();
			all.Add( next );
			next.AsSpan( 0, senses ).CopyTo( brain.Input );
			var scores = brain.Think( memory );
			brain.OnItsMind.CopyTo( thoughts );
			for ( int g = 0, start = 0; g < choices.Length; start += choices[g++] )
				did[g] = (byte)Scores.Choose( scores, start, choices[g], 1f, random.NextSingle() );
		}
		return all;
	}
}
