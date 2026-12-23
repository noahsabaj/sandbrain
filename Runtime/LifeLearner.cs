using System;
using Float4 = System.Numerics.Vector4;

namespace Sandbrain;

/// <summary>
/// Lets one player go on learning from what happens to it, so that players who started out the same grow
/// apart. What worked becomes a little more likely, and what didn't a little less.
/// <para>
/// It only changes the last layer: what the player makes of what it sees and remembers, and not how it sees.
/// That's quick enough to do for everybody all the time, and it can't break skills that took hours to learn.
/// </para>
/// </summary>
public sealed class LifeLearner
{
	readonly NeuralNet net;
	readonly int[] groups;
	readonly int features, blocks;
	readonly Float4[] weights, biases, home, homeBiases, blame, blameBiases;
	readonly float[] worth, worthBlame, seen;
	readonly Float4[] push;
	float reward, expected, usual = 1f;
	bool open;

	/// <summary>The network it changes.</summary>
	public NeuralNet Net => net;

	/// <summary>How quickly it changes its ways. At 0.2 a new habit takes a few dozen rounds. Higher is quicker and more fickle.</summary>
	public float Rate { get; set; } = 0.2f;

	/// <summary>How far ahead it cares, per decision.</summary>
	public float Patience { get; set; } = 0.99f;

	/// <summary>How far back credit and blame go. 0.95 is about the last 20 decisions.</summary>
	public float Reach { get; set; } = 0.95f;

	/// <summary>How strongly it's drawn back to how it was at first, so that a bad day doesn't ruin it.</summary>
	public float HomePull { get; set; } = 0.0002f;

	/// <param name="net">The player's own network. Nobody else should be using it.</param>
	/// <param name="groups">How many options there are for each thing it decides.</param>
	public LifeLearner( NeuralNet net, int[] groups )
	{
		(this.net, this.groups) = (net, groups);
		(weights, biases) = (net.Layers[^1].Weights, net.Layers[^1].Biases);
		(home, homeBiases) = (weights.AsSpan().ToArray(), biases.AsSpan().ToArray());
		(blame, blameBiases) = (new Float4[weights.Length], new Float4[biases.Length]);
		features = net.OnItsMind.Length;
		blocks = biases.Length;
		(worth, worthBlame, seen) = (new float[features + 1], new float[features + 1], new float[features + 1]);
		push = new Float4[blocks];
	}

	/// <summary>Something good happened, or something bad if it's below zero.</summary>
	public void Reward( float amount ) => reward += amount;

	/// <summary>Call this after Think, with what the player went on to do.</summary>
	public void Did( ReadOnlySpan<byte> chosen )
	{
		net.OnItsMind.CopyTo( seen );
		seen[features] = 1f;
		var size = 0f;
		foreach ( var x in seen ) size += x * x;
		var now = 0f;
		for ( var i = 0; i <= features; i++ ) now += worth[i] * seen[i];

		if ( open ) Learn( reward + Patience * now - expected, size );
		(reward, expected, open) = (0f, now, true);

		// Remember what was done, in case it turns out to matter
		var fade = Patience * Reach;
		Span<float> chances = stackalloc float[blocks * 4];
		for ( int g = 0, start = 0; g < groups.Length; start += groups[g++] )
		{
			Scores.ToChances( net.Output.AsSpan( start, groups[g] ), chances.Slice( start, groups[g] ) );
			for ( var o = 0; o < groups[g]; o++ )
				push[(start + o) / 4][(start + o) % 4] = (o == chosen[g] ? 1f : 0f) - chances[start + o];
		}
		for ( var i = 0; i < features; i++ ) worthBlame[i] = worthBlame[i] * fade + seen[i];
		for ( var b = 0; b < blocks; b += 4 )
			for ( var i = 0; i < features; i++ )
				for ( var part = 0; part < 4; part++ )
				{
					ref var one = ref blame[b * features + i * 4 + part];
					one = one * fade + push[b + part] * seen[i];
				}
		worthBlame[features] = worthBlame[features] * fade + 1f;
		for ( var b = 0; b < blocks; b++ ) blameBiases[b] = blameBiases[b] * fade + push[b];
	}

	/// <summary>The round has ended, so nothing after this has to do with what came before.</summary>
	public void RoundOver()
	{
		if ( open ) Learn( reward - expected, 0f );
		(reward, open) = (0f, false);
		Array.Clear( blame );
		Array.Clear( blameBiases );
		Array.Clear( worthBlame );
	}

	float usualSize = 1f;

	/// <param name="surprise">How much better things turned out than expected.</param>
	void Learn( float surprise, float size )
	{
		// Steps are judged against how big surprises and what's seen usually are, so the same rate suits any game
		usual += (surprise * surprise - usual) * 0.002f;
		if ( size > 0f ) usualSize += (size - usualSize) * 0.05f;
		var step = Rate / usualSize;
		var judge = step * (1f - Patience * Reach) * surprise * 2f;
		for ( var i = 0; i <= features; i++ ) worth[i] += judge * worthBlame[i];

		var change = new Float4( step * Math.Clamp( surprise / MathF.Sqrt( usual + 1e-6f ), -5f, 5f ) );
		var pull = new Float4( HomePull );
		for ( var i = 0; i < weights.Length; i++ ) weights[i] += blame[i] * change + (home[i] - weights[i]) * pull;
		for ( var b = 0; b < blocks; b++ ) biases[b] += blameBiases[b] * change + (homeBiases[b] - biases[b]) * pull;
	}
}
