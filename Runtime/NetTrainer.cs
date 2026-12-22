using System;
using Float4 = System.Numerics.Vector4;

namespace Sandbrain;

/// <summary>
/// Teaches a <see cref="NeuralNet"/> while the game is running. For each example: set the net's
/// input, call Think, call one of the Learn methods. Then call Step to apply what was learned.
/// For big offline training runs, use a trainer outside the game instead.
/// </summary>
public sealed class NetTrainer
{
	readonly NeuralNet net;
	readonly Float4[][] errors;
	readonly Float4[][] gradients, means, squares, home;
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
		if ( net.Memory > 0 )
			throw new ArgumentException( "This can't teach a network with a memory. LifeLearner can" );
		this.net = net;
		errors = new Float4[net.Layers + 1][];
		for ( var layer = 0; layer <= net.Layers; layer++ )
			errors[layer] = new Float4[NeuralNet.Blocks( net.Sizes[layer] )];

		// Weights in the even slots, biases in the odd ones
		gradients = Like();
		means = Like();
		squares = Like();
		home = Like();
		for ( var layer = 0; layer < net.Layers; layer++ )
		{
			net.Weights[layer].CopyTo( home[layer * 2], 0 );
			net.Biases[layer].CopyTo( home[layer * 2 + 1], 0 );
		}
	}

	Float4[][] Like()
	{
		var arrays = new Float4[net.Layers * 2][];
		for ( var layer = 0; layer < net.Layers; layer++ )
		{
			arrays[layer * 2] = new Float4[net.Weights[layer].Length];
			arrays[layer * 2 + 1] = new Float4[net.Biases[layer].Length];
		}
		return arrays;
	}

	/// <summary>
	/// Teach it to choose <paramref name="correct"/> from a group of outputs. Returns how surprised
	/// it was: 0 if it was already sure, higher the less it expected this.
	/// </summary>
	public float LearnChoice( int start, int count, int correct, float weight = 1f )
	{
		Span<float> chances = stackalloc float[count];
		Scores.ToChances( net.Output.AsSpan( start, count ), chances );

		ClearErrors();
		for ( var i = 0; i < count; i++ )
			SetError( start + i, (chances[i] - (i == correct ? 1f : 0f)) * weight );

		Backward();
		return -MathF.Log( chances[correct] + 1e-9f );
	}

	/// <summary>
	/// Teach it several choices made at the same moment, such as how fast to walk and where to look.
	/// The outputs hold one group of scores for each. Returns how surprised it was in total.
	/// </summary>
	public float LearnChoices( ReadOnlySpan<int> groups, ReadOnlySpan<byte> correct, float weight = 1f )
	{
		ClearErrors();
		var surprise = 0f;
		var start = 0;
		Span<float> chances = stackalloc float[net.Sizes[^1]];
		for ( var g = 0; g < groups.Length; g++ )
		{
			var mine = chances.Slice( start, groups[g] );
			Scores.ToChances( net.Output.AsSpan( start, groups[g] ), mine );
			for ( var i = 0; i < groups[g]; i++ )
				SetError( start + i, (mine[i] - (i == correct[g] ? 1f : 0f)) * weight );
			surprise -= MathF.Log( mine[correct[g]] + 1e-9f );
			start += groups[g];
		}
		Backward();
		return surprise;
	}

	/// <summary>Teach it that one output should have been this number.</summary>
	public float LearnValue( int output, float correct, float weight = 1f )
	{
		var difference = net.Output[output] - correct;
		ClearErrors();
		SetError( output, difference * weight );
		Backward();
		return difference * difference;
	}

	void ClearErrors() => Array.Clear( errors[^1] );
	void SetError( int output, float error ) => errors[^1][output / 4][output % 4] = error;

	void Backward()
	{
		samples++;
		for ( var layer = net.Layers - 1; layer >= 0; layer-- )
		{
			var inputs = net.Sizes[layer];
			var x = net.Values[layer];
			var error = errors[layer + 1].AsSpan();
			var weight = net.Weights[layer].AsSpan();
			var gradient = gradients[layer * 2].AsSpan();
			var biasGradient = gradients[layer * 2 + 1];
			var blocks = error.Length;

			for ( var b = 0; b < blocks; b++ )
				biasGradient[b] += error[b];

			for ( var i = 0; i < inputs; i++ )
			{
				if ( x[i] != 0f )
				{
					var row = gradient.Slice( i * blocks, blocks );
					var scale = new Float4( x[i] );
					for ( var b = 0; b < row.Length; b++ )
						row[b] = Float4.FusedMultiplyAdd( error[b], scale, row[b] );
				}

				if ( layer == 0 )
					continue;

				var total = Float4.Zero;
				var from = weight.Slice( i * blocks, blocks );
				for ( var b = 0; b < from.Length; b++ )
					total = Float4.FusedMultiplyAdd( from[b], error[b], total );

				// The slope of tanh is 1 - tanh squared
				errors[layer][i / 4][i % 4] = Float4.Sum( total ) * (1f - x[i] * x[i]);
			}
		}
	}

	/// <summary>Apply everything learned since the last step.</summary>
	public void Step()
	{
		if ( samples == 0 )
			return;

		steps++;
		var scale = 1f / samples;
		samples = 0;

		// Limit the size of any one step, so a single strange example can't wreck the network
		var length = 0f;
		foreach ( var array in gradients )
			foreach ( var g in array )
				length += Float4.Dot( g, g );
		length = MathF.Sqrt( length ) * scale;
		if ( !float.IsFinite( length ) )
		{
			foreach ( var array in gradients )
				Array.Clear( array );
			return;
		}
		scale *= MathF.Min( 1f, 1f / (length + 1e-6f) );

		var rate = new Float4( Rate / (1f - MathF.Pow( 0.9f, steps )) );
		var spread = new Float4( 1f / (1f - MathF.Pow( 0.999f, steps )) );
		var tiny = new Float4( 1e-6f );

		for ( var a = 0; a < gradients.Length; a++ )
		{
			var target = a % 2 == 0 ? net.Weights[a / 2] : net.Biases[a / 2];
			var (gradient, mean, square, start) = (gradients[a], means[a], squares[a], home[a]);
			for ( var i = 0; i < target.Length; i++ )
			{
				var g = gradient[i] * scale;
				mean[i] = mean[i] * 0.9f + g * 0.1f;
				square[i] = square[i] * 0.999f + g * g * 0.001f;
				target[i] -= rate * mean[i] / (Float4.SquareRoot( square[i] * spread ) + tiny) + (target[i] - start[i]) * (HomePull * Rate);
				gradient[i] = Float4.Zero;
			}
		}
	}
}
