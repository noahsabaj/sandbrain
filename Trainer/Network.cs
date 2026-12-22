using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Sandbrain;

/// <summary>
/// A tanh network with hand-written gradients, run on blocks of samples at once.
/// All weights live in one array, laid out as NeuralNet expects: each layer's weights by output, then its biases.
/// </summary>
public sealed unsafe class Network
{
	public readonly int[] Sizes;
	public readonly float[] Parameters;

	/// <summary>How many numbers it remembers from one step to the next.</summary>
	public readonly int Memory;

	// The same weights by input instead of by output, which is the order the forward pass wants
	readonly float[] turned;
	readonly int[] weightStart, biasStart, from, to;
	readonly float[] m, v;
	int step;

	int Layers => from.Length;

	public Network( int[] sizes, ref Rng rng, float lastScale, int memory = 0 )
	{
		Sizes = sizes;
		Memory = memory;
		(from, to) = NeuralNet.Shape( sizes, memory );
		weightStart = new int[Layers];
		biasStart = new int[Layers];
		var count = 0;
		for ( var l = 0; l < Layers; l++ )
		{
			weightStart[l] = count; count += from[l] * to[l];
			biasStart[l] = count; count += to[l];
		}
		Parameters = new float[count];
		turned = new float[count];
		m = new float[count];
		v = new float[count];
		for ( var l = 0; l < Layers; l++ )
		{
			var scale = (l == Layers - 1 ? lastScale : 1f) / MathF.Sqrt( from[l] );
			for ( var i = 0; i < from[l] * to[l]; i++ )
				Parameters[weightStart[l] + i] = Gaussian( ref rng ) * scale;
		}

		// Some memories start out fleeting, and others last for up to about a hundred steps
		for ( var i = 0; i < memory; i++ )
			Parameters[biasStart[Layers - 2] + i] = -MathF.Log( MathF.Pow( 100f, rng.Float() ) );
		Changed();
	}

	static float Gaussian( ref Rng rng )
		=> MathF.Sqrt( -2f * MathF.Log( 1f - rng.Float() * 0.999999f ) ) * MathF.Cos( MathF.PI * 2f * rng.Float() );

	/// <summary>Call after changing Parameters.</summary>
	public void Changed()
	{
		if ( MatrixHardware.Available )
			return;

		for ( var l = 0; l < Layers; l++ )
		{
			int inputs = from[l], outputs = to[l], start = weightStart[l];
			for ( var o = 0; o < outputs; o++ )
				for ( var i = 0; i < inputs; i++ )
					turned[start + i * outputs + o] = Parameters[start + o * inputs + i];
		}
	}

	/// <summary>Per-thread working space for up to <c>Capacity</c> samples.</summary>
	public sealed class Tape
	{
		public readonly int Capacity;
		public readonly float[][] Values, Errors;
		public readonly float[] Gradient;

		// With a memory: what goes into the last two layers, what comes out of the first of them, and what's remembered after each step
		public readonly float[] Before, BeforeError, After, AfterError, Change, ChangeError, Remembered, RememberedError;

		/// <summary>
		/// How what the last layer works from, which is what they made of what they saw and then what they remember, should have
		/// been different for some other reason, such as to predict better. Added in by Backward, and then cleared.
		/// </summary>
		public readonly float[] AlsoWrong;
		public Tape( Network n, int capacity )
		{
			Capacity = capacity;
			Values = Array.ConvertAll( n.Sizes, s => new float[s * capacity] );
			Errors = Array.ConvertAll( n.Sizes, s => new float[s * capacity] );
			Gradient = new float[n.Parameters.Length];
			if ( n.Memory == 0 ) return;
			var both = (n.Sizes[^2] + n.Memory) * capacity;
			(Before, BeforeError, After, AfterError) = (new float[both], new float[both], new float[both], new float[both]);
			(Change, ChangeError) = (new float[n.Memory * 2 * capacity], new float[n.Memory * 2 * capacity]);
			(Remembered, RememberedError) = (new float[n.Memory * capacity], new float[n.Memory * capacity]);
			AlsoWrong = new float[both];
		}
		public float[] Input => Values[0];
		public float[] Output => Values[^1];
		public float[] OutputError => Errors[^1];
	}

	/// <summary>Run the first <paramref name="count"/> samples in the tape's Input.</summary>
	public float[] Forward( Tape t, int count )
	{
		for ( var l = 0; l < Sizes.Length - 1; l++ )
		{
			Across( l, t.Values[l], 0, t.Values[l + 1], 0, count );
			if ( l < Sizes.Length - 2 )
				Tanh( t.Values[l + 1].AsSpan( 0, count * to[l] ) );
		}
		return t.Output;
	}

	/// <summary>Add these samples' gradients, given the errors already written to OutputError.</summary>
	/// <param name="toInputs">Also work out how the inputs should have been different, in Errors[0].</param>
	public void Backward( Tape t, int count, bool toInputs = false )
	{
		Gather( Layers - 1, t.Values[^2], t.Errors[^1], t, count );
		if ( Layers > 1 ) Back( Layers - 1, t.Errors[^1], 0, t.Errors[^2], 0, count );
		BackwardHidden( t, count, Layers - 2 );
		if ( toInputs ) Back( 0, t.Errors[1], 0, t.Errors[0], 0, count );
	}

	void BackwardHidden( Tape t, int count, int last )
	{
		for ( var l = last; l >= 0; l-- )
		{
			fixed ( float* x = t.Values[l + 1], ex = t.Errors[l + 1] )
			{
				var i = 0;
				for ( ; i + 4 <= count * to[l]; i += 4 )
				{
					var a = Vector128.Load( x + i );
					(Vector128.Load( ex + i ) * (Vector128<float>.One - a * a)).Store( ex + i );
				}
				for ( ; i < count * to[l]; i++ ) ex[i] *= 1f - x[i] * x[i];
			}
			Gather( l, t.Values[l], t.Errors[l + 1], t, count );
			if ( l > 0 ) Back( l, t.Errors[l + 1], 0, t.Errors[l], 0, count );
		}
	}

	// --- With a memory. Samples are in order of time: every player's first step, then every player's second ---

	/// <summary>
	/// Run several players through a stretch of time. Input holds each step for all of them before the next.
	/// </summary>
	/// <param name="start">What each player remembers at the start.</param>
	/// <param name="fresh">For each sample, whether it's the start of a new round, with nothing remembered.</param>
	public float[] Forward( Tape t, int players, int steps, float[] start, bool[] fresh )
	{
		int count = players * steps, seen = Sizes[^2], both = seen + Memory, gate = Layers - 2;
		for ( var l = 0; l < gate; l++ )
		{
			Across( l, t.Values[l], 0, t.Values[l + 1], 0, count );
			Tanh( t.Values[l + 1].AsSpan( 0, count * to[l] ) );
		}

		var hidden = t.Values[gate];
		for ( var step = 0; step < steps; step++ )
		{
			for ( var p = 0; p < players; p++ )
			{
				var n = step * players + p;
				Array.Copy( hidden, n * seen, t.Before, n * both, seen );
				var remembered = t.Before.AsSpan( n * both + seen, Memory );
				if ( fresh[n] ) remembered.Clear();
				else (step == 0 ? start.AsSpan( p * Memory, Memory ) : t.Remembered.AsSpan( (n - players) * Memory, Memory )).CopyTo( remembered );
			}
			var first = step * players;
			Across( gate, t.Before, first * both, t.Change, first * Memory * 2, players );
			for ( var p = 0; p < players; p++ )
			{
				var n = first + p;
				var change = t.Change.AsSpan( n * Memory * 2, Memory * 2 );
				Tanh( change[Memory..] );
				var old = t.Before.AsSpan( n * both + seen, Memory );
				var now = t.Remembered.AsSpan( n * Memory, Memory );
				for ( var i = 0; i < Memory; i++ )
				{
					change[i] = 1f / (1f + MathF.Exp( -change[i] ));
					now[i] = old[i] + change[i] * (change[Memory + i] - old[i]);
				}
				Array.Copy( hidden, n * seen, t.After, n * both, seen );
				now.CopyTo( t.After.AsSpan( n * both + seen, Memory ) );
			}
		}
		Across( Layers - 1, t.After, 0, t.Output, 0, count );
		return t.Output;
	}

	/// <summary>Add the gradients for the same stretch of time, working back from the end of it to the start.</summary>
	public void Backward( Tape t, int players, int steps, bool[] fresh )
	{
		int count = players * steps, seen = Sizes[^2], both = seen + Memory, gate = Layers - 2;
		Gather( Layers - 1, t.After, t.OutputError, t, count );
		Back( Layers - 1, t.OutputError, 0, t.AfterError, 0, count );
		for ( var i = 0; i < count * both; i++ ) t.AfterError[i] += t.AlsoWrong[i];
		Array.Clear( t.AlsoWrong );
		for ( var n = 0; n < count; n++ )
			Array.Copy( t.AfterError, n * both + seen, t.RememberedError, n * Memory, Memory );

		for ( var step = steps - 1; step >= 0; step-- )
		{
			var first = step * players;
			for ( var n = first; n < first + players; n++ )
			{
				var error = t.RememberedError.AsSpan( n * Memory, Memory );
				var change = t.Change.AsSpan( n * Memory * 2, Memory * 2 );
				var wrong = t.ChangeError.AsSpan( n * Memory * 2, Memory * 2 );
				var old = t.Before.AsSpan( n * both + seen, Memory );
				for ( var i = 0; i < Memory; i++ )
				{
					float open = change[i], fresher = change[Memory + i];
					wrong[i] = error[i] * (fresher - old[i]) * open * (1f - open);
					wrong[Memory + i] = error[i] * open * (1f - fresher * fresher);
				}
			}
			Back( gate, t.ChangeError, first * Memory * 2, t.BeforeError, first * both, players );
			if ( step == 0 ) break;
			for ( var n = first; n < first + players; n++ )
			{
				if ( fresh[n] ) continue;
				for ( var i = 0; i < Memory; i++ )
					t.RememberedError[(n - players) * Memory + i] += t.BeforeError[n * both + seen + i] + t.RememberedError[n * Memory + i] * (1f - t.Change[n * Memory * 2 + i]);
			}
		}
		Gather( gate, t.Before, t.ChangeError, t, count );

		var hidden = t.Errors[gate];
		for ( var n = 0; n < count; n++ )
			for ( var i = 0; i < seen; i++ )
				hidden[n * seen + i] = t.BeforeError[n * both + i] + t.AfterError[n * both + i];
		BackwardHidden( t, count, gate - 1 );
	}

	/// <summary>Put some samples through a layer, without squashing the result.</summary>
	void Across( int l, float[] input, int inputStart, float[] output, int outputStart, int count )
	{
		int inputs = from[l], outputs = to[l];
		for ( var n = 0; n < count; n++ )
			Array.Copy( Parameters, biasStart[l], output, outputStart + n * outputs, outputs );
		fixed ( float* x = &input[inputStart], w = &Parameters[weightStart[l]], sideways = &turned[weightStart[l]], y = &output[outputStart] )
		{
			if ( MatrixHardware.Available )
				MatrixHardware.MultiplyAdd( count, outputs, inputs, x, inputs, false, w, inputs, true, y, outputs );
			else
				MultiplyAdd( count, outputs, inputs, x, inputs, 1, sideways, outputs, y, outputs );
		}
	}

	/// <summary>Add up the gradient of a layer's weights, given what went in and how wrong what came out was.</summary>
	void Gather( int l, float[] input, float[] error, Tape t, int count )
	{
		int inputs = from[l], outputs = to[l];
		fixed ( float* x = input, ey = error, g = &t.Gradient[weightStart[l]], gb = &t.Gradient[biasStart[l]] )
		{
			if ( MatrixHardware.Available )
				MatrixHardware.MultiplyAdd( outputs, inputs, count, ey, outputs, true, x, inputs, false, g, inputs );
			else
				MultiplyAdd( outputs, inputs, count, ey, 1, outputs, x, inputs, g, inputs );
			for ( var n = 0; n < count; n++ )
				AddScaled( gb, ey + n * outputs, 1f, outputs );
		}
	}

	/// <summary>Work out how wrong a layer's inputs were from how wrong its outputs were.</summary>
	void Back( int l, float[] error, int errorStart, float[] inputError, int inputStart, int count )
	{
		int inputs = from[l], outputs = to[l];
		Array.Clear( inputError, inputStart, count * inputs );
		fixed ( float* ey = &error[errorStart], ex = &inputError[inputStart], w = &Parameters[weightStart[l]] )
		{
			if ( MatrixHardware.Available )
				MatrixHardware.MultiplyAdd( count, inputs, outputs, ey, outputs, false, w, inputs, false, ex, inputs );
			else
				MultiplyAdd( count, inputs, outputs, ey, outputs, 1, w, inputs, ex, inputs );
		}
	}

	/// <summary>
	/// c += a * b, for a[rows, depth], b[depth, columns] and c[rows, columns]. The two strides let a be read sideways.
	/// Works on four rows by sixteen columns at a time, which keeps all the running totals in registers.
	/// </summary>
	[MethodImpl( MethodImplOptions.AggressiveOptimization )]
	static void MultiplyAdd( int rows, int columns, int depth, float* a, int rowStride, int depthStride, float* b, int bStride, float* c, int cStride )
	{
		var r = 0;
		for ( ; r + 4 <= rows; r += 4 )
		{
			float* a0 = a + r * rowStride, a1 = a0 + rowStride, a2 = a1 + rowStride, a3 = a2 + rowStride;
			float* c0 = c + r * cStride, c1 = c0 + cStride, c2 = c1 + cStride, c3 = c2 + cStride;
			var j = 0;
			for ( ; j + 16 <= columns; j += 16 )
			{
				Vector128<float> s00 = Vector128.Load( c0 + j ), s01 = Vector128.Load( c0 + j + 4 ), s02 = Vector128.Load( c0 + j + 8 ), s03 = Vector128.Load( c0 + j + 12 );
				Vector128<float> s10 = Vector128.Load( c1 + j ), s11 = Vector128.Load( c1 + j + 4 ), s12 = Vector128.Load( c1 + j + 8 ), s13 = Vector128.Load( c1 + j + 12 );
				Vector128<float> s20 = Vector128.Load( c2 + j ), s21 = Vector128.Load( c2 + j + 4 ), s22 = Vector128.Load( c2 + j + 8 ), s23 = Vector128.Load( c2 + j + 12 );
				Vector128<float> s30 = Vector128.Load( c3 + j ), s31 = Vector128.Load( c3 + j + 4 ), s32 = Vector128.Load( c3 + j + 8 ), s33 = Vector128.Load( c3 + j + 12 );
				var p = b + j;
				for ( int d = 0, at = 0; d < depth; d++, at += depthStride, p += bStride )
				{
					Vector128<float> b0 = Vector128.Load( p ), b1 = Vector128.Load( p + 4 ), b2 = Vector128.Load( p + 8 ), b3 = Vector128.Load( p + 12 );
					var x = Vector128.Create( a0[at] );
					s00 = Vector128.FusedMultiplyAdd( b0, x, s00 ); s01 = Vector128.FusedMultiplyAdd( b1, x, s01 ); s02 = Vector128.FusedMultiplyAdd( b2, x, s02 ); s03 = Vector128.FusedMultiplyAdd( b3, x, s03 );
					x = Vector128.Create( a1[at] );
					s10 = Vector128.FusedMultiplyAdd( b0, x, s10 ); s11 = Vector128.FusedMultiplyAdd( b1, x, s11 ); s12 = Vector128.FusedMultiplyAdd( b2, x, s12 ); s13 = Vector128.FusedMultiplyAdd( b3, x, s13 );
					x = Vector128.Create( a2[at] );
					s20 = Vector128.FusedMultiplyAdd( b0, x, s20 ); s21 = Vector128.FusedMultiplyAdd( b1, x, s21 ); s22 = Vector128.FusedMultiplyAdd( b2, x, s22 ); s23 = Vector128.FusedMultiplyAdd( b3, x, s23 );
					x = Vector128.Create( a3[at] );
					s30 = Vector128.FusedMultiplyAdd( b0, x, s30 ); s31 = Vector128.FusedMultiplyAdd( b1, x, s31 ); s32 = Vector128.FusedMultiplyAdd( b2, x, s32 ); s33 = Vector128.FusedMultiplyAdd( b3, x, s33 );
				}
				s00.Store( c0 + j ); s01.Store( c0 + j + 4 ); s02.Store( c0 + j + 8 ); s03.Store( c0 + j + 12 );
				s10.Store( c1 + j ); s11.Store( c1 + j + 4 ); s12.Store( c1 + j + 8 ); s13.Store( c1 + j + 12 );
				s20.Store( c2 + j ); s21.Store( c2 + j + 4 ); s22.Store( c2 + j + 8 ); s23.Store( c2 + j + 12 );
				s30.Store( c3 + j ); s31.Store( c3 + j + 4 ); s32.Store( c3 + j + 8 ); s33.Store( c3 + j + 12 );
			}
			for ( ; j + 4 <= columns; j += 4 )
			{
				Vector128<float> s0 = Vector128.Load( c0 + j ), s1 = Vector128.Load( c1 + j ), s2 = Vector128.Load( c2 + j ), s3 = Vector128.Load( c3 + j );
				var p = b + j;
				for ( int d = 0, at = 0; d < depth; d++, at += depthStride, p += bStride )
				{
					var b0 = Vector128.Load( p );
					s0 = Vector128.FusedMultiplyAdd( b0, Vector128.Create( a0[at] ), s0 );
					s1 = Vector128.FusedMultiplyAdd( b0, Vector128.Create( a1[at] ), s1 );
					s2 = Vector128.FusedMultiplyAdd( b0, Vector128.Create( a2[at] ), s2 );
					s3 = Vector128.FusedMultiplyAdd( b0, Vector128.Create( a3[at] ), s3 );
				}
				s0.Store( c0 + j ); s1.Store( c1 + j ); s2.Store( c2 + j ); s3.Store( c3 + j );
			}
			for ( ; j < columns; j++ )
			{
				float s0 = c0[j], s1 = c1[j], s2 = c2[j], s3 = c3[j];
				var p = b + j;
				for ( int d = 0, at = 0; d < depth; d++, at += depthStride, p += bStride )
				{
					var b0 = *p;
					s0 += a0[at] * b0; s1 += a1[at] * b0; s2 += a2[at] * b0; s3 += a3[at] * b0;
				}
				c0[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
			}
		}
		for ( ; r < rows; r++ )
			for ( var d = 0; d < depth; d++ )
				AddScaled( c + r * cStride, b + d * bStride, a[r * rowStride + d * depthStride], columns );
	}

	static void AddScaled( float* to, float* from, float scale, int count )
	{
		var s = Vector128.Create( scale );
		var i = 0;
		for ( ; i + 4 <= count; i += 4 )
			Vector128.FusedMultiplyAdd( Vector128.Load( from + i ), s, Vector128.Load( to + i ) ).Store( to + i );
		for ( ; i < count; i++ ) to[i] += from[i] * scale;
	}

	static void Tanh( Span<float> x )
	{
		fixed ( float* p = x )
		{
			var i = 0;
			for ( ; i + 4 <= x.Length; i += 4 )
			{
				// A ratio of two polynomials, good to a few parts in ten million. Past 7.9 the answer is 1
				var limited = Vector128.Clamp( Vector128.Load( p + i ), Vector128.Create( -7.9053111f ), Vector128.Create( 7.9053111f ) );
				var s = limited * limited;
				var top = Vector128.FusedMultiplyAdd( s, Vector128.Create( -2.76076847742355e-16f ), Vector128.Create( 2.00018790482477e-13f ) );
				top = Vector128.FusedMultiplyAdd( top, s, Vector128.Create( -8.60467152213735e-11f ) );
				top = Vector128.FusedMultiplyAdd( top, s, Vector128.Create( 5.12229709037114e-08f ) );
				top = Vector128.FusedMultiplyAdd( top, s, Vector128.Create( 1.48572235717979e-05f ) );
				top = Vector128.FusedMultiplyAdd( top, s, Vector128.Create( 6.37261928875436e-04f ) );
				top = Vector128.FusedMultiplyAdd( top, s, Vector128.Create( 4.89352455891786e-03f ) );
				var bottom = Vector128.FusedMultiplyAdd( s, Vector128.Create( 1.19825839466702e-06f ), Vector128.Create( 1.18534705686654e-04f ) );
				bottom = Vector128.FusedMultiplyAdd( bottom, s, Vector128.Create( 2.26843463243900e-03f ) );
				bottom = Vector128.FusedMultiplyAdd( bottom, s, Vector128.Create( 4.89352518554385e-03f ) );
				(limited * top / bottom).Store( p + i );
			}
			for ( ; i < x.Length; i++ ) p[i] = MathF.Tanh( p[i] );
		}
	}

	// --- Learning. Each worker handles one slice of the weights, so the slices can be done side by side ---

	const int SliceSize = 2048;
	public int Slices => (Parameters.Length + SliceSize - 1) / SliceSize;

	/// <summary>Total up every worker's gradient for one slice into the first tape, and return its squared length.</summary>
	public double SumSlice( Tape[] tapes, int slice )
	{
		int from = slice * SliceSize, to = Math.Min( from + SliceSize, Parameters.Length );
		var total = Vector128<float>.Zero;
		fixed ( float* sum = tapes[0].Gradient )
		{
			for ( var t = 1; t < tapes.Length; t++ )
				fixed ( float* g = tapes[t].Gradient )
				{
					AddScaled( sum + from, g + from, 1f, to - from );
					new Span<float>( g + from, to - from ).Clear();
				}

			var i = from;
			for ( ; i + 4 <= to; i += 4 ) { var g = Vector128.Load( sum + i ); total += g * g; }
			double rest = Vector128.Sum( total );
			for ( ; i < to; i++ ) rest += sum[i] * sum[i];
			return rest;
		}
	}

	public void BeginStep() => step++;

	/// <summary>Adam, on one slice. Leaves the gradients clear for the next step.</summary>
	public void StepSlice( Tape[] tapes, int slice, float rate, double squaredLength, float maxLength )
	{
		int from = slice * SliceSize, to = Math.Min( from + SliceSize, Parameters.Length );
		var clip = (float)Math.Min( 1.0, maxLength / (Math.Sqrt( squaredLength ) + 1e-8) );
		var c1 = rate / (1f - MathF.Pow( 0.9f, step ));
		var c2 = 1f / (1f - MathF.Pow( 0.999f, step ));
		fixed ( float* p = Parameters, pm = m, pv = v, pg = tapes[0].Gradient )
		{
			var i = from;
			for ( ; i + 4 <= to; i += 4 )
			{
				var g = Vector128.Load( pg + i ) * clip;
				var vm = Vector128.Load( pm + i ) * 0.9f + g * 0.1f;
				var vv = Vector128.Load( pv + i ) * 0.999f + g * g * 0.001f;
				vm.Store( pm + i ); vv.Store( pv + i );
				(Vector128.Load( p + i ) - vm * c1 / (Vector128.Sqrt( vv * c2 ) + Vector128.Create( 1e-5f ))).Store( p + i );
			}
			for ( ; i < to; i++ )
			{
				var g = pg[i] * clip;
				pm[i] = 0.9f * pm[i] + 0.1f * g;
				pv[i] = 0.999f * pv[i] + 0.001f * g * g;
				p[i] -= c1 * pm[i] / (MathF.Sqrt( pv[i] * c2 ) + 1e-5f);
			}
			new Span<float>( pg + from, to - from ).Clear();
		}
	}
}
