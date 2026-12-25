using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using V = System.Numerics.Vector<float>;

namespace Sandbrain;

/// <summary>Something to do to every number in a row, given what's there and what's beside it in up to two other rows.</summary>
interface IChange { static abstract V To( V now, V a, V b, V by ); }

struct AddScaled : IChange { public static V To( V now, V a, V b, V by ) => Vector.FusedMultiplyAdd( a, by, now ); }
struct Squash : IChange { public static V To( V now, V a, V b, V by ) => ByMany.Tanh( now ); }
struct Gate : IChange { public static V To( V now, V a, V b, V by ) => (ByMany.Tanh( now * 0.5f ) + V.One) * 0.5f; }

/// <summary>The slope of tanh, from what it came to.</summary>
struct Slope : IChange { public static V To( V now, V a, V b, V by ) => now * (V.One - a * a); }

struct GateSlope : IChange { public static V To( V now, V a, V b, V by ) => now * a * (V.One - a); }

struct Plus : IChange { public static V To( V now, V a, V b, V by ) => Vector.FusedMultiplyAdd( b, by, a ); }
struct Product : IChange { public static V To( V now, V a, V b, V by ) => a * b; }
struct Scaled : IChange { public static V To( V now, V a, V b, V by ) => a * by; }
struct Shifted : IChange { public static V To( V now, V a, V b, V by ) => now + by; }
struct AddProduct : IChange { public static V To( V now, V a, V b, V by ) => Vector.FusedMultiplyAdd( a, b, now ); }

/// <summary>Taking an average away, and dividing by how much it varies.</summary>
struct Rescale : IChange { public static V To( V now, V middle, V over, V by ) => (now - middle) * over; }
struct AddOff : IChange { public static V To( V now, V x, V middle, V by ) => now + x - middle; }
struct AddOffSquared : IChange { public static V To( V now, V x, V middle, V by ) => Vector.FusedMultiplyAdd( x - middle, x - middle, now ); }

/// <summary>Running averages of the gradient and of its square, for Adam.</summary>
struct Fade9 : IChange { public static V To( V now, V g, V b, V clip ) => now * 0.9f + g * clip * 0.1f; }
struct Fade999 : IChange { public static V To( V now, V g, V b, V clip ) => now * 0.999f + g * clip * (g * clip) * 0.001f; }

/// <summary>e to some power up to 80, good to about a part in ten million. The one in .NET goes by way of 64-bit numbers, which takes several times as long.</summary>
struct Exp : IChange
{
	public static V To( V now, V a, V b, V by )
	{
		// A whole number of doublings, which only changes the exponent, and what's left over, which a short polynomial can manage
		now = Vector.Max( now, new V( -87f ) );
		var doublings = Vector.Round( now * 1.44269504f );
		var left = Vector.FusedMultiplyAdd( doublings, new V( -1.42860677e-6f ), Vector.FusedMultiplyAdd( doublings, new V( -0.693145752f ), now ) );
		var y = Vector.FusedMultiplyAdd( left, new V( 1.38888889e-3f ), new V( 8.33333333e-3f ) );
		y = Vector.FusedMultiplyAdd( y, left, new V( 4.16666667e-2f ) );
		y = Vector.FusedMultiplyAdd( y, left, new V( 1.66666667e-1f ) );
		y = Vector.FusedMultiplyAdd( y, left, new V( 0.5f ) );
		y = Vector.FusedMultiplyAdd( y, left, V.One );
		y = Vector.FusedMultiplyAdd( y, left, V.One );
		return Vector.AsVectorSingle( Vector.AsVectorInt32( y ) + Vector.ShiftLeft( Vector.ConvertToInt32( doublings ), 23 ) );
	}
}

/// <summary>As many numbers as the processor can manage at once.</summary>
struct ByMany : ISome<V>
{
	public static V All( float x ) => new( x );
	public static V Add( V to, V a, V b ) => Vector.FusedMultiplyAdd( a, b, to );
	public static V Ratio( V a, V b, V by ) => a * b / by;
	public static V Tanh( V x ) => Fast.Curve<V, ByMany>( Vector.Clamp( x, new( -Fast.Most ), new( Fast.Most ) ) );
}

/// <summary>Sums on long rows of numbers.</summary>
static class Rows
{
	public static void Change<T>( Span<float> row, ReadOnlySpan<float> a = default, ReadOnlySpan<float> b = default, float by = 1f ) where T : struct, IChange
	{
		// Anything that's left out isn't looked at, so it can be anything
		if ( a.IsEmpty ) a = row;
		if ( b.IsEmpty ) b = row;
		ref float x = ref MemoryMarshal.GetReference( row ), p = ref MemoryMarshal.GetReference( a ), q = ref MemoryMarshal.GetReference( b );
		var (scale, i, length) = (new V( by ), (nuint)0, (nuint)row.Length);
		V At( nuint i, ref float x, ref float p, ref float q ) => T.To( Vector.LoadUnsafe( ref x, i ), Vector.LoadUnsafe( ref p, i ), Vector.LoadUnsafe( ref q, i ), scale );

		// Four registers at a time, so that there's always something to get on with
		var n = (nuint)V.Count;
		for ( ; i + n * 4 <= length; i += n * 4 )
		{
			V s = At( i, ref x, ref p, ref q ), t = At( i + n, ref x, ref p, ref q ), u = At( i + n * 2, ref x, ref p, ref q ), v = At( i + n * 3, ref x, ref p, ref q );
			s.StoreUnsafe( ref x, i );
			t.StoreUnsafe( ref x, i + n );
			u.StoreUnsafe( ref x, i + n * 2 );
			v.StoreUnsafe( ref x, i + n * 3 );
		}
		for ( ; i + n <= length; i += n ) At( i, ref x, ref p, ref q ).StoreUnsafe( ref x, i );
		for ( ; i < length; i++ )
			Unsafe.Add( ref x, i ) = T.To( new V( Unsafe.Add( ref x, i ) ), new V( Unsafe.Add( ref p, i ) ), new V( Unsafe.Add( ref q, i ) ), scale )[0];
	}

	public static float Sum( ReadOnlySpan<float> a )
	{
		var total = 0f;
		foreach ( var x in a ) total += x;
		return total;
	}

	/// <summary>What a times b adds up to.</summary>
	public static float Dot( ReadOnlySpan<float> a, ReadOnlySpan<float> b )
	{
		var (sum, i, n) = (V.Zero, 0, V.Count);
		for ( ; i + n <= a.Length; i += n ) sum = Vector.FusedMultiplyAdd( new V( a.Slice( i, n ) ), new V( b.Slice( i, n ) ), sum );
		var total = Vector.Sum( sum );
		for ( ; i < a.Length; i++ ) total += a[i] * b[i];
		return total;
	}
}
