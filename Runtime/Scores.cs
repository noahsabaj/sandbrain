using System;

namespace Sandbrain;

/// <summary>Helpers for turning a network's scores into chances and choices.</summary>
public static class Scores
{
	/// <summary>Turn scores into chances that add up to 1.</summary>
	public static void ToChances( ReadOnlySpan<float> scores, Span<float> chances, float temperature = 1f )
	{
		var best = float.MinValue;
		foreach ( var s in scores )
			best = MathF.Max( best, s );

		var total = 0f;
		for ( var i = 0; i < scores.Length; i++ )
			total += chances[i] = MathF.Exp( (scores[i] - best) / temperature );

		for ( var i = 0; i < scores.Length; i++ )
			chances[i] /= total;
	}

	/// <summary>
	/// Pick from a group of scores. At temperature 0 it's always the best one, and higher
	/// temperatures make worse choices more likely.
	/// </summary>
	/// <param name="random">A random number from 0 to 1.</param>
	public static int Choose( float[] scores, int start, int count, float temperature, float random )
	{
		var best = start;
		for ( var i = start + 1; i < start + count; i++ )
		{
			if ( scores[i] > scores[best] )
				best = i;
		}

		if ( temperature <= 0.001f )
			return best - start;

		Span<float> chances = stackalloc float[count];
		ToChances( scores.AsSpan( start, count ), chances, temperature );
		for ( var i = 0; i < count; i++ )
		{
			random -= chances[i];
			if ( random <= 0f )
				return i;
		}

		return best - start;
	}
}
