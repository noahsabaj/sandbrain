using System;
using System.Runtime.CompilerServices;
using Float4 = System.Numerics.Vector4;

namespace Sandbrain;

/// <summary>Sixteen numbers that stay in the processor's registers while they're being added to.</summary>
struct Sixteen
{
	Float4 a, b, c, d;

	[MethodImpl( MethodImplOptions.AggressiveInlining )]
	public Sixteen( ReadOnlySpan<Float4> from ) => (a, b, c, d) = (from[0], from[1], from[2], from[3]);

	[MethodImpl( MethodImplOptions.AggressiveInlining )]
	public void Store( Span<Float4> to ) => (to[0], to[1], to[2], to[3]) = (a, b, c, d);

	[MethodImpl( MethodImplOptions.AggressiveInlining )]
	public void Add( ReadOnlySpan<Float4> weights, Float4 x )
	{
		a = Float4.FusedMultiplyAdd( weights[0], x, a );
		b = Float4.FusedMultiplyAdd( weights[1], x, b );
		c = Float4.FusedMultiplyAdd( weights[2], x, c );
		d = Float4.FusedMultiplyAdd( weights[3], x, d );
	}

	[MethodImpl( MethodImplOptions.AggressiveInlining )]
	public void Add( Sixteen other ) => (a, b, c, d) = (a + other.a, b + other.b, c + other.c, d + other.d);
}

/// <summary>
/// The sums that thinking is made of. Weights are kept in the order they're used: sixteen outputs at a time, and for those, their
/// weights from every input in turn.
/// </summary>
static partial class Fast
{
	/// <summary>A number that's usually small, and now and then not, either way.</summary>
	public static float Unsteady( Random luck ) => MathF.Sqrt( -2f * MathF.Log( 1f - luck.NextSingle() * 0.99999f ) ) * MathF.Cos( MathF.Tau * luck.NextSingle() );

	/// <summary>How many groups of four a layer with this many outputs has room for, which is a multiple of sixteen.</summary>
	public static int Room( int outputs ) => (outputs + 15) / 16 * 4;

	/// <summary>Where to find the weights from an input to four of the outputs.</summary>
	public static int At( int input, int block, int inputs ) => (block & ~3) * inputs + input * 4 + (block & 3);

	/// <summary>Add input times weight to every output.</summary>
	/// <param name="first">Which of the layer's inputs these start at.</param>
	/// <param name="inputs">How many it has altogether.</param>
	public static void AddInputs( ReadOnlySpan<float> x, ReadOnlySpan<Float4> weight, int first, int inputs, Span<Float4> sum )
	{
		bool handled = false;
		TryWide( x, weight, first, inputs, sum, ref handled );
		if ( !handled ) AddFour( x, weight, first, inputs, sum );
	}

	// Calls disappear when only the portable runtime is compiled, as in s&box.
	static partial void TryWide( ReadOnlySpan<float> x, ReadOnlySpan<Float4> weight, int first, int inputs, Span<Float4> sum, ref bool handled );

	[MethodImpl(MethodImplOptions.AggressiveInlining)]
	static int DensePart(ReadOnlySpan<float> x, ReadOnlySpan<Float4> w,
		ref Sixteen s0,ref Sixteen s1,ref Sixteen s2,ref Sixteen s3)
	{
		var i = 0;
		for ( ; i + 4 <= x.Length; i += 4 )
		{
			var row = w.Slice( i * 4, 16 );
			var v = x.Slice( i, 4 );
			s0.Add( row.Slice( 0, 4 ), new( v[0] ) );
			s1.Add( row.Slice( 4, 4 ), new( v[1] ) );
			s2.Add( row.Slice( 8, 4 ), new( v[2] ) );
			s3.Add( row.Slice( 12, 4 ), new( v[3] ) );
		}
		return i;
	}

	internal static void AddFour( ReadOnlySpan<float> x, ReadOnlySpan<Float4> weight, int first, int inputs, Span<Float4> sum )
	{
		for ( var b = 0; b < sum.Length; b += 4 )
		{
			// Each addition has to wait for the one before. With four sums on the go, there's always one that's ready
			var w = weight.Slice( b * inputs + first * 4, x.Length * 4 );
			Sixteen s0 = new( sum.Slice( b, 4 ) ), s1 = default, s2 = default, s3 = default;
			int i = DensePart(x,w,ref s0,ref s1,ref s2,ref s3);
			for ( ; i < x.Length; i++ ) s0.Add( w.Slice( i * 4, 4 ), new( x[i] ) );
			s0.Add( s1 );
			s2.Add( s3 );
			s0.Add( s2 );
			s0.Store( sum.Slice( b, 4 ) );
		}
	}

	/// <summary>
	/// The same for four at once, in about half the time of one after another. Most of the wait in thinking is for the weights
	/// to arrive, and this way they only have to come once.
	/// </summary>
	public static void AddInputs( ReadOnlySpan<float> x0, ReadOnlySpan<float> x1, ReadOnlySpan<float> x2, ReadOnlySpan<float> x3, ReadOnlySpan<Float4> weight, int first, int inputs, Span<Float4> s0, Span<Float4> s1, Span<Float4> s2, Span<Float4> s3 )
	{
		x1 = x1[..x0.Length];
		x2 = x2[..x0.Length];
		x3 = x3[..x0.Length];
		for ( var b = 0; b < s0.Length; b += 4 )
		{
			var w = weight.Slice( b * inputs + first * 4, x0.Length * 4 );
			Sixteen t0 = new( s0.Slice( b, 4 ) ), t1 = new( s1.Slice( b, 4 ) ), t2 = new( s2.Slice( b, 4 ) ), t3 = new( s3.Slice( b, 4 ) );
			for ( var i = 0; i < x0.Length; i++ )
			{
				var row = w.Slice( i * 4, 4 );
				t0.Add( row, new( x0[i] ) );
				t1.Add( row, new( x1[i] ) );
				t2.Add( row, new( x2[i] ) );
				t3.Add( row, new( x3[i] ) );
			}
			t0.Store( s0.Slice( b, 4 ) );
			t1.Store( s1.Slice( b, 4 ) );
			t2.Store( s2.Slice( b, 4 ) );
			t3.Store( s3.Slice( b, 4 ) );
		}
	}

	/// <summary>Tanh of a few numbers at once, none of them past <see cref="Most"/>: a ratio of two polynomials, good to a few parts in ten million.</summary>
	/// <typeparam name="T">What they're kept in.</typeparam>
	/// <typeparam name="With">How to do sums with that.</typeparam>
	[MethodImpl( MethodImplOptions.AggressiveInlining )]
	public static T Curve<T, With>( T x ) where With : struct, ISome<T>
	{
		var s = With.Add( With.All( 0f ), x, x );
		var top = With.Add( With.All( 2.00018790482477e-13f ), s, With.All( -2.76076847742355e-16f ) );
		top = With.Add( With.All( -8.60467152213735e-11f ), top, s );
		top = With.Add( With.All( 5.12229709037114e-08f ), top, s );
		top = With.Add( With.All( 1.48572235717979e-05f ), top, s );
		top = With.Add( With.All( 6.37261928875436e-04f ), top, s );
		top = With.Add( With.All( 4.89352455891786e-03f ), top, s );
		var bottom = With.Add( With.All( 1.18534705686654e-04f ), s, With.All( 1.19825839466702e-06f ) );
		bottom = With.Add( With.All( 2.26843463243900e-03f ), bottom, s );
		bottom = With.Add( With.All( 4.89352518554385e-03f ), bottom, s );
		return With.Ratio( x, top, bottom );
	}

	internal static float Sum( ReadOnlySpan<float> x )
	{
		var sum = 0f;
		foreach ( var v in x ) sum += v;
		return sum;
	}

	/// <summary>From here on, tanh is 1.</summary>
	public const float Most = 7.9053111f;

	[MethodImpl( MethodImplOptions.AggressiveInlining )]
	public static Float4 Tanh( Float4 x ) => Curve<Float4, ByFour>( Float4.Clamp( x, new( -Most ), new( Most ) ) );

	/// <summary>1 / (1 + e^-x), which is the same curve as tanh with a different scale.</summary>
	[MethodImpl( MethodImplOptions.AggressiveInlining )]
	public static Float4 Sigmoid( Float4 x ) => (Tanh( x * 0.5f ) + Float4.One) * 0.5f;
}

/// <summary>The sums that a curve takes, for a few numbers at once. The game has four of them, and the trainer as many as its processor can manage.</summary>
interface ISome<T>
{
	static abstract T All( float x );

	/// <summary>to + a * b, and a * b / by.</summary>
	static abstract T Add( T to, T a, T b );
	static abstract T Ratio( T a, T b, T by );
}

struct ByFour : ISome<Float4>
{
	public static Float4 All( float x ) => new( x );
	public static Float4 Add( Float4 to, Float4 a, Float4 b ) => Float4.FusedMultiplyAdd( a, b, to );
	public static Float4 Ratio( Float4 a, Float4 b, Float4 by ) => a * b / by;
}
