using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using V = System.Runtime.Intrinsics.Vector128<float>;

namespace Sandbrain;

/// <summary>Something to do to every number in a row, given what's there and what's beside it in up to three other rows.</summary>
interface IChange { static abstract V To( V now, V a, V b, V c, V by ); }

struct AddScaled : IChange { public static V To( V now, V a, V b, V c, V by ) => Vector128.FusedMultiplyAdd( a, by, now ); }
struct Squash : IChange { public static V To( V now, V a, V b, V c, V by ) => Fast.Tanh( now.AsVector4() ).AsVector128(); }
struct Gate : IChange { public static V To( V now, V a, V b, V c, V by ) => Fast.Sigmoid( now.AsVector4() ).AsVector128(); }

/// <summary>From a to b, as far as now says.</summary>
struct Between : IChange { public static V To( V now, V a, V b, V c, V by ) => Vector128.FusedMultiplyAdd( now, b - a, a ); }

/// <summary>The slope of tanh, from what it came to.</summary>
struct Slope : IChange { public static V To( V now, V a, V b, V c, V by ) => now * (V.One - a * a); }

/// <summary>Working back through a gate: how it, what it let in, and what was there before should have been different.</summary>
struct GateSlope : IChange { public static V To( V now, V open, V fresh, V old, V by ) => now * open * (V.One - open) * (fresh - old); }
struct FreshSlope : IChange { public static V To( V now, V open, V fresh, V c, V by ) => now * open * (V.One - fresh * fresh); }
struct AddKept : IChange { public static V To( V now, V through, V error, V open, V by ) => now + through + error * (V.One - open); }

/// <summary>Taking an average away, and dividing by how much it varies.</summary>
struct Rescale : IChange { public static V To( V now, V middle, V over, V c, V by ) => (now - middle) * over; }
struct AddOff : IChange { public static V To( V now, V x, V middle, V c, V by ) => now + x - middle; }
struct AddOffSquared : IChange { public static V To( V now, V x, V middle, V c, V by ) => Vector128.FusedMultiplyAdd( x - middle, x - middle, now ); }
struct OffBy : IChange { public static V To( V now, V said, V came, V c, V by ) => Vector128.Clamp( said - came, Vector128.Create( -3f ), Vector128.Create( 3f ) ) * by; }

/// <summary>Running averages of the gradient and of its square, for Adam.</summary>
struct Fade9 : IChange { public static V To( V now, V g, V b, V c, V clip ) => now * 0.9f + g * clip * 0.1f; }
struct Fade999 : IChange { public static V To( V now, V g, V b, V c, V clip ) => now * 0.999f + g * clip * (g * clip) * 0.001f; }

/// <summary>e to some power up to 80, good to about a part in ten million. The one in .NET goes by way of 64-bit numbers, which takes several times as long.</summary>
struct Exp : IChange
{
	public static V To( V now, V a, V b, V c, V by )
	{
		// A whole number of doublings, which only changes the exponent, and what's left over, which a short polynomial can manage
		now = Vector128.Max( now, Vector128.Create( -87f ) );
		var doublings = Vector128.Round( now * 1.44269504f );
		var left = Vector128.FusedMultiplyAdd( doublings, Vector128.Create( -1.42860677e-6f ), Vector128.FusedMultiplyAdd( doublings, Vector128.Create( -0.693145752f ), now ) );
		var y = Vector128.FusedMultiplyAdd( left, Vector128.Create( 1.38888889e-3f ), Vector128.Create( 8.33333333e-3f ) );
		y = Vector128.FusedMultiplyAdd( y, left, Vector128.Create( 4.16666667e-2f ) );
		y = Vector128.FusedMultiplyAdd( y, left, Vector128.Create( 1.66666667e-1f ) );
		y = Vector128.FusedMultiplyAdd( y, left, Vector128.Create( 0.5f ) );
		y = Vector128.FusedMultiplyAdd( y, left, V.One );
		y = Vector128.FusedMultiplyAdd( y, left, V.One );
		return (y.AsInt32() + Vector128.ShiftLeft( Vector128.ConvertToInt32( doublings ), 23 )).AsSingle();
	}
}

/// <summary>Sums on long rows of numbers.</summary>
static class Rows
{
	public static void Change<T>( Span<float> row, ReadOnlySpan<float> a = default, ReadOnlySpan<float> b = default, ReadOnlySpan<float> c = default, float by = 1f ) where T : struct, IChange
	{
		// Anything that's left out isn't looked at, so it can be anything
		if ( a.IsEmpty ) a = row;
		if ( b.IsEmpty ) b = row;
		if ( c.IsEmpty ) c = row;
		ref float x = ref MemoryMarshal.GetReference( row ), p = ref MemoryMarshal.GetReference( a ), q = ref MemoryMarshal.GetReference( b ), r = ref MemoryMarshal.GetReference( c );
		var (scale, i, length) = (Vector128.Create( by ), (nuint)0, (nuint)row.Length);
		V At( nuint i, ref float x, ref float p, ref float q, ref float r ) => T.To( Vector128.LoadUnsafe( ref x, i ), Vector128.LoadUnsafe( ref p, i ), Vector128.LoadUnsafe( ref q, i ), Vector128.LoadUnsafe( ref r, i ), scale );

		// Sixteen at a time, so that there's always something to get on with
		for ( ; i + 16 <= length; i += 16 )
		{
			V s = At( i, ref x, ref p, ref q, ref r ), t = At( i + 4, ref x, ref p, ref q, ref r ), u = At( i + 8, ref x, ref p, ref q, ref r ), v = At( i + 12, ref x, ref p, ref q, ref r );
			s.StoreUnsafe( ref x, i );
			t.StoreUnsafe( ref x, i + 4 );
			u.StoreUnsafe( ref x, i + 8 );
			v.StoreUnsafe( ref x, i + 12 );
		}
		for ( ; i + 4 <= length; i += 4 ) At( i, ref x, ref p, ref q, ref r ).StoreUnsafe( ref x, i );
		for ( ; i < length; i++ )
			Unsafe.Add( ref x, i ) = T.To( Vector128.Create( Unsafe.Add( ref x, i ) ), Vector128.Create( Unsafe.Add( ref p, i ) ), Vector128.Create( Unsafe.Add( ref q, i ) ), Vector128.Create( Unsafe.Add( ref r, i ) ), scale )[0];
	}

	/// <summary>What a times b adds up to.</summary>
	public static float Dot( ReadOnlySpan<float> a, ReadOnlySpan<float> b )
	{
		var (sum, i) = (V.Zero, 0);
		for ( ; i + 4 <= a.Length; i += 4 ) sum = Vector128.FusedMultiplyAdd( Vector128.Create( a.Slice( i, 4 ) ), Vector128.Create( b.Slice( i, 4 ) ), sum );
		var total = Vector128.Sum( sum );
		for ( ; i < a.Length; i++ ) total += a[i] * b[i];
		return total;
	}

	/// <summary>Turn finite 16-bit numbers into 32-bit ones.</summary>
	public static void Widen( ReadOnlySpan<short> from, Span<float> to )
	{
		// The digits go in the same place, and multiplying puts the exponent right
		var (larger, digits, sign) = (Vector128.Create( BitConverter.UInt32BitsToSingle( 0x77800000 ) ), Vector128.Create( 0x7fffu ), Vector128.Create( 0x8000u ));
		V One( Vector128<uint> bits ) => Vector128.ShiftLeft( bits & digits, 13 ).AsSingle() * larger | Vector128.ShiftLeft( bits & sign, 16 ).AsSingle();
		var i = 0;
		for ( ; i + 8 <= from.Length; i += 8 )
		{
			var (low, high) = Vector128.Widen( Vector128.Create( from.Slice( i, 8 ) ).AsUInt16() );
			One( low ).CopyTo( to.Slice( i, 4 ) );
			One( high ).CopyTo( to.Slice( i + 4, 4 ) );
		}
		for ( ; i < from.Length; i++ ) to[i] = (float)BitConverter.Int16BitsToHalf( from[i] );
	}
}
