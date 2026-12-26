using System;

namespace Sandbrain;

/// <summary>Try several inputs from one recurrent state, sharing the weights and keeping the live state untouched.</summary>
public sealed class Alternatives
{
	readonly Thinker[] copies;
	readonly byte[][] choices;
	readonly float[] draws;
	readonly int[] lengths;
	readonly NeuralNet policy;
	bool ready, sampled;

	public Alternatives( NeuralNet policy, int count )
	{
		ArgumentNullException.ThrowIfNull( policy );
		if ( count < 1 ) throw new ArgumentOutOfRangeException( nameof( count ) );
		this.policy = policy;
		lengths = policy.Decides.Lengths;
		copies = new Thinker[count];
		choices = new byte[count][];
		draws = new float[lengths.Length];
		for ( int i = 0; i < count; i++ )
		{
			copies[i] = new Thinker( policy );
			choices[i] = new byte[lengths.Length];
		}
	}

	/// <summary>Edit the proposed input after calling Begin.</summary>
	public float[] Input( int branch ) => copies[branch].Input;
	public ReadOnlySpan<byte> Choice( int branch ) => choices[branch];
	public ReadOnlySpan<float> ScoresOf( int branch ) => copies[branch].Output;

	public void Begin( Thinker current )
	{
		if ( policy != current.Net ) throw new ArgumentException( "The alternatives need the same network." );
		foreach ( var copy in copies )
		{
			current.Input.CopyTo( copy.Input, 0 );
			current.Remembered.CopyTo( copy.Remembered, 0 );
		}
		ready = true;
		sampled = false;
	}

	/// <summary>One random number per head across all branches. Uses exactly one ordinary turn's random draws.</summary>
	public void Sample( Random luck, float temperature )
	{
		if ( !ready ) throw new InvalidOperationException( "Begin first." );
		Explore( luck, temperature, 0, null );
	}

	/// <summary>Keep the original control draws on one specific branch. Other proposals can sample separately.</summary>
	public void Explore( Random luck, float temperature, int original, Random other )
	{
		if ( !ready || original < 0 || original >= copies.Length ) throw new InvalidOperationException( "Begin first and select a valid branch." );
		ready = false;
		Thinker.ThinkTogether( copies );
		for ( int g = 0; g < lengths.Length; g++ ) draws[g] = luck.NextSingle();
		for ( int i = 0; i < copies.Length; i++ )
			for ( int g = 0, start = 0; g < lengths.Length; start += lengths[g++] )
				choices[i][g] = (byte)Scores.Choose( copies[i].Output, start, lengths[g], temperature, other is null || i == original ? draws[g] : other.NextSingle() );
		sampled = true;
	}

	/// <summary>Continue from just the chosen alternative. The most recent scores are available via ScoresOf.</summary>
	public void Commit( int which, Thinker current, Span<byte> chosen )
	{
		if ( (uint)which >= copies.Length ) throw new ArgumentOutOfRangeException( nameof( which ) );
		if ( !sampled || current.Net != policy || chosen.Length != lengths.Length ) throw new InvalidOperationException( "Sample before committing." );
		var take = copies[which];
		sampled = false;
		current.Accept( take );
		choices[which].AsSpan().CopyTo( chosen );
	}
}
