using System;

namespace Sandbrain;

/// <summary>Helpers for turning a network's scores into chances and choices.</summary>
public static class Scores
{
	/// <summary>Chance of continuing when the other choice has a zero logit.</summary>
	public static float Probability(float score,float bound=float.PositiveInfinity)
		=> 1f/(1f+MathF.Exp(-Math.Clamp(score,-bound,bound)));

	/// <summary>Turn scores into chances that add up to 1.</summary>
	public static void ToChances( ReadOnlySpan<float> scores, Span<float> chances, float temperature = 1f )
	{
		var (best, total) = (float.MinValue, 0f);
		foreach ( var s in scores ) best = MathF.Max( best, s );
		for ( var i = 0; i < scores.Length; i++ ) total += chances[i] = MathF.Exp( (scores[i] - best) / temperature );
		for ( var i = 0; i < scores.Length; i++ ) chances[i] /= total;
	}

	/// <summary>
	/// Pick from a group of scores. At temperature 0 it's always the best one, and higher
	/// temperatures make worse choices more likely.
	/// </summary>
	/// <param name="random">A random number from 0 to 1.</param>
	public static int Choose( float[] scores, int start, int count, float temperature, float random ) => Choose( scores.AsSpan( start, count ), temperature, random, out _ );

	/// <summary>The same for everything somebody decides at one moment. The scores are one group after another. Returns the log of how likely they were to choose just that.</summary>
	public static float Choose( ReadOnlySpan<float> scores, ReadOnlySpan<int> groups, Span<byte> chosen, float temperature, Random random )
	{
		var log = 0f;
		for ( int g = 0, start = 0; g < groups.Length; start += groups[g++] )
		{
			chosen[g] = (byte)Choose( scores.Slice( start, groups[g] ), temperature, random.NextSingle(), out var chance );
			log += MathF.Log( chance + 1e-10f );
		}
		return log;
	}

	// At temperature one only the sampled category is used by the simulator.
	// Use the same reduction and subtraction order as ToChances and Choose.
	internal static int Sample(ReadOnlySpan<float> scores,float uniform)
	{
		if(scores.Length==1)return 0;
		if(scores.Length==2)
		{
			float best=MathF.Max(scores[0],scores[1]);
			float a=MathF.Exp(scores[0]-best),b=MathF.Exp(scores[1]-best);
			return uniform>a/(a+b)?1:0;
		}
		Span<float> numerators=stackalloc float[scores.Length];
		float top=float.MinValue,total=0;
		foreach(float v in scores)top=MathF.Max(top,v);
		for(int j=0;j<scores.Length;j++)total+=numerators[j]=MathF.Exp(scores[j]-top);
		int k=0;
		while(k+1<scores.Length && (uniform-=numerators[k]/total)>0)k++;
		return k;
	}

	internal static int Choose( ReadOnlySpan<float> scores, float temperature, float random, out float chance )
	{
		Span<float> chances = stackalloc float[scores.Length];
		ToChances( scores, chances, MathF.Max( temperature, 0.0001f ) );
		var pick = 0;
		if ( temperature <= 0.001f )
			for ( var i = 1; i < scores.Length; i++ ) { if ( scores[i] > scores[pick] ) pick = i; }
		else
			while ( pick < scores.Length - 1 && (random -= chances[pick]) > 0f ) pick++;
		chance = chances[pick];
		return pick;
	}
}
