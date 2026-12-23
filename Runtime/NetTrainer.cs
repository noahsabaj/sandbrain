using System;
using System.Linq;
using Float4 = System.Numerics.Vector4;

namespace Sandbrain;

/// <summary>
/// Teaches a <see cref="NeuralNet"/> while the game is running. For each example: set the net's
/// input, call Think, call one of the Learn methods. Then call Step to apply what was learned.
/// For big offline training runs, use a trainer outside the game instead.
/// </summary>
public sealed class NetTrainer
{
	/// <summary>Some of the network's weights, with everything that's kept about them.</summary>
	sealed class Part( Float4[] weights )
	{
		public readonly Float4[] Weights = weights, Home = weights.AsSpan().ToArray(), Gradient = new Float4[weights.Length], Mean = new Float4[weights.Length], Square = new Float4[weights.Length];
	}

	readonly NeuralNet net;
	readonly Part[] weights, biases;

	/// <summary>How wrong the numbers going into each layer were, and those coming out of the last, for each seat.</summary>
	readonly Float4[][][] errors;
	int samples, steps;

	/// <summary>How big a step to take. Higher learns faster but less steadily.</summary>
	public float Rate { get; set; } = 0.002f;

	/// <summary>
	/// How strongly weights are pulled back to where they started. This stops a network that was
	/// trained beforehand from forgetting everything it knew because of a few new examples.
	/// </summary>
	public float HomePull { get; set; }

	public NetTrainer( NeuralNet net )
	{
		if ( net.Remembers > 0 )
			throw new ArgumentException( "This can't teach a network with a memory. LifeLearner can" );
		this.net = net;
		(weights, biases) = (net.Layers.Select( l => new Part( l.Weights ) ).ToArray(), net.Layers.Select( l => new Part( l.Biases ) ).ToArray());
		errors = Enumerable.Range( 0, NeuralNet.Seats ).Select( _ => net.At( 0 ).Values.Select( v => new Float4[(v.Length + 3) / 4] ).ToArray() ).ToArray();
	}

	/// <summary>
	/// Teach it to choose <paramref name="correct"/> from a group of outputs. Returns how surprised
	/// it was: 0 if it was already sure, higher the less it expected this.
	/// </summary>
	public float LearnChoice( int start, int count, int correct, float weight = 1f )
	{
		Array.Clear( errors[0][^1] );
		var surprise = Judge( 0, start, count, correct, weight );
		Blame( 1 );
		return surprise;
	}

	/// <summary>
	/// Teach it several choices made at the same moment, such as how fast to walk and where to look.
	/// The outputs hold one group of scores for each. Returns how surprised it was in total.
	/// </summary>
	public float LearnChoices( ReadOnlySpan<int> groups, ReadOnlySpan<byte> correct, float weight = 1f )
	{
		var surprise = Judge( 0, groups, correct, weight );
		Blame( 1 );
		return surprise;
	}

	/// <summary>Teach it that one output should have been this number.</summary>
	public float LearnValue( int output, float correct, float weight = 1f )
	{
		var difference = net.Output[output] - correct;
		Array.Clear( errors[0][^1] );
		errors[0][^1][output / 4][output % 4] = difference * weight;
		Blame( 1 );
		return difference * difference;
	}

	/// <summary>Work out how wrong somebody's answer was, when several have been thinking together. Call <see cref="Blame"/> once they've all been judged.</summary>
	internal float Judge( int seat, ReadOnlySpan<int> groups, ReadOnlySpan<byte> correct, float weight = 1f )
	{
		Array.Clear( errors[seat][^1] );
		var (surprise, start) = (0f, 0);
		for ( var g = 0; g < groups.Length; start += groups[g++] ) surprise += Judge( seat, start, groups[g], correct[g], weight );
		return surprise;
	}

	float Judge( int seat, int start, int count, int correct, float weight )
	{
		Span<float> chances = stackalloc float[count];
		Scores.ToChances( net.OutputOf( seat ).AsSpan( start, count ), chances );
		for ( var i = 0; i < count; i++ )
			errors[seat][^1][(start + i) / 4][(start + i) % 4] = (chances[i] - (i == correct ? 1f : 0f)) * weight;
		return -MathF.Log( chances[correct] + 1e-9f );
	}

	/// <summary>
	/// Work out what should have been different about the weights, for everybody who's been judged. Four take about twice as long as one.
	/// </summary>
	internal void Blame( int count )
	{
		samples += count;
		for ( var seat = count; seat < NeuralNet.Seats; seat++ ) Array.Clear( errors[seat][^1] );
		for ( var l = net.Layers.Length - 1; l >= 0; l-- )
		{
			var inputs = net.Layers[l].From;
			ReadOnlySpan<float> x0 = net.At( 0 ).Values[l].AsSpan( 0, inputs ), x1 = net.At( 1 ).Values[l].AsSpan( 0, inputs ), x2 = net.At( 2 ).Values[l].AsSpan( 0, inputs ), x3 = net.At( 3 ).Values[l].AsSpan( 0, inputs );
			ReadOnlySpan<Float4> e0 = errors[0][l + 1], e1 = errors[1][l + 1], e2 = errors[2][l + 1], e3 = errors[3][l + 1];
			for ( var b = 0; b < e0.Length; b++ ) biases[l].Gradient[b] += e0[b] + e1[b] + e2[b] + e3[b];

			// How wrong each input was, for each of the four, side by side
			Span<Float4> wrong = stackalloc Float4[inputs];
			wrong.Clear();
			for ( var b = 0; b < e0.Length; b += 4 )
			{
				ReadOnlySpan<Float4> a0 = e0.Slice( b, 4 ), a1 = e1.Slice( b, 4 ), a2 = e2.Slice( b, 4 ), a3 = e3.Slice( b, 4 );
				for ( var i = 0; i < x0.Length; i++ )
				{
					// A lot of what's seen is often zero, and then there's nothing to change
					if ( l == 0 && x0[i] == 0f && (count == 1 || (x1[i] == 0f && x2[i] == 0f && x3[i] == 0f)) ) continue;
					var to = weights[l].Gradient.AsSpan( b * inputs + i * 4, 4 );
					var sum = new Sixteen( to );
					sum.Add( a0, new( x0[i] ) );
					if ( count > 1 )
					{
						sum.Add( a1, new( x1[i] ) );
						sum.Add( a2, new( x2[i] ) );
						sum.Add( a3, new( x3[i] ) );
					}
					sum.Store( to );
					if ( l == 0 ) continue;
					var w = weights[l].Weights.AsSpan( b * inputs + i * 4, 4 );
					float Along( ReadOnlySpan<Float4> a, ReadOnlySpan<Float4> w ) => Float4.Dot( a[0], w[0] ) + Float4.Dot( a[1], w[1] ) + Float4.Dot( a[2], w[2] ) + Float4.Dot( a[3], w[3] );
					wrong[i] += count > 1 ? new Float4( Along( a0, w ), Along( a1, w ), Along( a2, w ), Along( a3, w ) ) : new Float4( Along( a0, w ), 0f, 0f, 0f );
				}
			}

			// The slope of tanh is 1 - tanh squared
			for ( var i = 0; i < inputs && l > 0; i++ )
			{
				var x = new Float4( x0[i], x1[i], x2[i], x3[i] );
				var e = wrong[i] * (Float4.One - x * x);
				for ( var seat = 0; seat < NeuralNet.Seats; seat++ ) errors[seat][l][i / 4][i % 4] = e[seat];
			}
		}
	}

	/// <summary>Apply everything learned since the last step.</summary>
	public void Step()
	{
		if ( samples == 0 )
			return;

		// Limit the size of any one step, so a single strange example can't wreck the network
		var length = 0f;
		foreach ( var part in weights.Concat( biases ) )
			foreach ( var g in part.Gradient ) length += Float4.Dot( g, g );
		length = MathF.Sqrt( length ) / samples;
		var scale = float.IsFinite( length ) ? MathF.Min( 1f, 1f / (length + 1e-6f) ) / samples : 0f;
		samples = 0;
		if ( scale > 0f ) steps++;

		var rate = new Float4( Rate / (1f - MathF.Pow( 0.9f, steps )) );
		var spread = new Float4( 1f / (1f - MathF.Pow( 0.999f, steps )) );
		foreach ( var part in weights.Concat( biases ) )
		{
			var (now, home, gradient, mean, square) = (part.Weights, part.Home, part.Gradient, part.Mean, part.Square);
			for ( var i = 0; i < now.Length && scale > 0f; i++ )
			{
				var g = gradient[i] * scale;
				mean[i] = mean[i] * 0.9f + g * 0.1f;
				square[i] = square[i] * 0.999f + g * g * 0.001f;
				now[i] -= rate * mean[i] / (Float4.SquareRoot( square[i] * spread ) + new Float4( 1e-6f )) + (now[i] - home[i]) * (HomePull * Rate);
			}
			Array.Clear( gradient );
		}
	}
}
