using System;
using System.Linq;
using Float4 = System.Numerics.Vector4;

namespace Sandbrain;

/// <summary>
/// Teaches while the game is running. For each example: set the <see cref="Pupil"/>'s input, have it think, and call <see cref="LearnChoices"/>.
/// Then call Step, and what's been learned is in <see cref="Net"/>. That's a new network each time, so nobody who's thinking with
/// an old one is disturbed. For big offline training runs, use a trainer outside the game instead.
/// </summary>
public sealed class NetTrainer
{
	/// <summary>Some of the network's weights, with everything that's kept about them.</summary>
	sealed class Part( Float4[] weights )
	{
		public readonly Float4[] Home = weights;
		public Float4[] Weights = weights;
		public readonly Float4[] Gradient = new Float4[weights.Length], Mean = new Float4[weights.Length], Square = new Float4[weights.Length];
	}

	/// <summary>Everything it's learned so far.</summary>
	public NeuralNet Net { get; private set; }

	/// <summary>Whoever's being taught. It always knows the latest.</summary>
	public Thinker Pupil => Pupils[0];

	/// <summary>How many can be taught at once.</summary>
	internal const int Together = 4;
	internal readonly Thinker[] Pupils;
	readonly Part[] weights, biases;

	/// <summary>How wrong the numbers going into each layer were, and those coming out of the last, for each pupil.</summary>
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
		if ( net.Plan.Steps.Sum( x => x.Length ) != net.Layers.Length || net.Plan.Steps[0].Any( s => s.Then != (s.Number == net.Layers.Length - 1 ? Op.See : Op.Tanh) ) )
			throw new ArgumentException( "This can only teach a network that's just layers, and nothing else such as a memory" );
		Net = net;
		Pupils = Enumerable.Range( 0, Together ).Select( _ => new Thinker( net ) ).ToArray();
		(weights, biases) = (net.Layers.Select( l => new Part( l.Weights ) ).ToArray(), net.Layers.Select( l => new Part( l.Biases ) ).ToArray());
		errors = Pupils.Select( _ => (Float4[][])[new Float4[(net.Plan.Seen.Length + 3) / 4], .. net.Layers.Select( l => new Float4[l.Biases.Length] )] ).ToArray();
	}

	/// <summary>
	/// Teach it what it should have chosen, such as how fast to walk and where to look. The outputs hold one group of scores for each choice.
	/// Returns how surprised it was in total: 0 if it was already sure, higher the less it expected this.
	/// </summary>
	public float LearnChoices( ReadOnlySpan<int> groups, ReadOnlySpan<byte> correct )
	{
		var surprise = Judge( 0, groups, correct );
		Blame( 1 );
		return surprise;
	}

	/// <summary>Work out how wrong somebody's answer was, when several have been thinking together. Call <see cref="Blame"/> once they've all been judged.</summary>
	internal float Judge( int who, ReadOnlySpan<int> groups, ReadOnlySpan<byte> correct )
	{
		var (surprise, output, error) = (0f, Pupils[who].Output, errors[who][^1]);
		Span<float> chances = stackalloc float[output.Length];
		Array.Clear( error );
		for ( int g = 0, start = 0; g < groups.Length; start += groups[g++] )
		{
			Scores.ToChances( output.AsSpan( start, groups[g] ), chances );
			for ( var i = 0; i < groups[g]; i++ ) error[(start + i) / 4][(start + i) % 4] = chances[i] - (i == correct[g] ? 1f : 0f);
			surprise -= MathF.Log( chances[correct[g]] + 1e-9f );
		}
		return surprise;
	}

	/// <summary>
	/// Work out what should have been different about the weights, for everybody who's been judged. Four take about twice as long as one.
	/// </summary>
	internal void Blame( int count )
	{
		if ( Pupils.AsSpan( 0, count ).ToArray().Any( p => p.ThoughtWith != Net ) ) throw new InvalidOperationException( "It learns from what its own Pupil has just thought, so have that think first" );
		samples += count;
		for ( var who = count; who < Together; who++ ) Array.Clear( errors[who][^1] );
		Span<Float4> room = stackalloc Float4[Net.Layers.Max( l => l.From )];
		for ( var l = Net.Layers.Length - 1; l >= 0; l-- )
		{
			var inputs = Net.Layers[l].From;
			ReadOnlySpan<float> x0 = Pupils[0].Into( l ), x1 = Pupils[1].Into( l ), x2 = Pupils[2].Into( l ), x3 = Pupils[3].Into( l );
			ReadOnlySpan<Float4> e0 = errors[0][l + 1], e1 = errors[1][l + 1], e2 = errors[2][l + 1], e3 = errors[3][l + 1];
			for ( var b = 0; b < e0.Length; b++ ) biases[l].Gradient[b] += e0[b] + e1[b] + e2[b] + e3[b];

			// How wrong each input was, for each of the four, side by side
			var wrong = room[..inputs];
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
				for ( var who = 0; who < Together; who++ ) errors[who][l][i / 4][i % 4] = e[who];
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
			var (was, now, home, gradient, mean, square) = (part.Weights, new Float4[part.Home.Length], part.Home, part.Gradient, part.Mean, part.Square);
			for ( var i = 0; i < now.Length && scale > 0f; i++ )
			{
				var g = gradient[i] * scale;
				mean[i] = mean[i] * 0.9f + g * 0.1f;
				square[i] = square[i] * 0.999f + g * g * 0.001f;
				now[i] = was[i] - (rate * mean[i] / (Float4.SquareRoot( square[i] * spread ) + new Float4( 1e-6f )) + (was[i] - home[i]) * (HomePull * Rate));
			}
			if ( scale > 0f ) part.Weights = now;
			Array.Clear( gradient );
		}
		Net = Net.With( Net.Layers.Select( ( l, i ) => new NeuralNet.Layer( l.From, l.To, weights[i].Weights, biases[i].Weights ) ).ToArray() );
		foreach ( var p in Pupils ) p.Net = Net;
	}
}
