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

	// The same weights by input instead of by output, which is the order the forward pass wants
	readonly float[] turned;
	readonly int[] weightStart, biasStart;
	readonly float[] m, v;
	int step;

	public Network( int[] sizes, ref Rng rng, float lastScale )
	{
		Sizes = sizes;
		weightStart = new int[sizes.Length - 1];
		biasStart = new int[sizes.Length - 1];
		var count = 0;
		for ( var l = 0; l < sizes.Length - 1; l++ )
		{
			weightStart[l] = count; count += sizes[l] * sizes[l + 1];
			biasStart[l] = count; count += sizes[l + 1];
		}
		Parameters = new float[count];
		turned = new float[count];
		m = new float[count];
		v = new float[count];
		for ( var l = 0; l < sizes.Length - 1; l++ )
		{
			var scale = (l == sizes.Length - 2 ? lastScale : 1f) / MathF.Sqrt( sizes[l] );
			for ( var i = 0; i < sizes[l] * sizes[l + 1]; i++ )
				Parameters[weightStart[l] + i] = Gaussian( ref rng ) * scale;
		}
		Changed();
	}

	static float Gaussian( ref Rng rng )
		=> MathF.Sqrt( -2f * MathF.Log( 1f - rng.Float() * 0.999999f ) ) * MathF.Cos( MathF.PI * 2f * rng.Float() );

	/// <summary>Call after changing Parameters.</summary>
	public void Changed()
	{
		if ( MatrixHardware.Available )
			return;

		for ( var l = 0; l < Sizes.Length - 1; l++ )
		{
			int inputs = Sizes[l], outputs = Sizes[l + 1], start = weightStart[l];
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
		public Tape( Network n, int capacity )
		{
			Capacity = capacity;
			Values = Array.ConvertAll( n.Sizes, s => new float[s * capacity] );
			Errors = Array.ConvertAll( n.Sizes, s => new float[s * capacity] );
			Gradient = new float[n.Parameters.Length];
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
			int inputs = Sizes[l], outputs = Sizes[l + 1];
			var y = t.Values[l + 1];
			for ( var n = 0; n < count; n++ )
				Array.Copy( Parameters, biasStart[l], y, n * outputs, outputs );

			fixed ( float* x = t.Values[l], w = &Parameters[weightStart[l]], sideways = &turned[weightStart[l]], to = y )
			{
				if ( MatrixHardware.Available )
					MatrixHardware.MultiplyAdd( count, outputs, inputs, x, inputs, false, w, inputs, true, to, outputs );
				else
					MultiplyAdd( count, outputs, inputs, x, inputs, 1, sideways, outputs, to, outputs );
			}

			if ( l < Sizes.Length - 2 )
				Tanh( y.AsSpan( 0, count * outputs ) );
		}
		return t.Output;
	}

	/// <summary>Add these samples' gradients, given the errors already written to OutputError.</summary>
	public void Backward( Tape t, int count )
	{
		for ( var l = Sizes.Length - 2; l >= 0; l-- )
		{
			int inputs = Sizes[l], outputs = Sizes[l + 1];
			fixed ( float* x = t.Values[l], ex = t.Errors[l], ey = t.Errors[l + 1], g = &t.Gradient[weightStart[l]], gb = &t.Gradient[biasStart[l]], w = &Parameters[weightStart[l]] )
			{
				if ( MatrixHardware.Available )
					MatrixHardware.MultiplyAdd( outputs, inputs, count, ey, outputs, true, x, inputs, false, g, inputs );
				else
					MultiplyAdd( outputs, inputs, count, ey, 1, outputs, x, inputs, g, inputs );
				for ( var n = 0; n < count; n++ )
					AddScaled( gb, ey + n * outputs, 1f, outputs );

				if ( l == 0 ) return;
				new Span<float>( ex, count * inputs ).Clear();
				if ( MatrixHardware.Available )
					MatrixHardware.MultiplyAdd( count, inputs, outputs, ey, outputs, false, w, inputs, false, ex, inputs );
				else
					MultiplyAdd( count, inputs, outputs, ey, outputs, 1, w, inputs, ex, inputs );

				var i = 0;
				for ( ; i + 4 <= count * inputs; i += 4 )
				{
					var a = Vector128.Load( x + i );
					(Vector128.Load( ex + i ) * (Vector128<float>.One - a * a)).Store( ex + i );
				}
				for ( ; i < count * inputs; i++ ) ex[i] *= 1f - x[i] * x[i];
			}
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
