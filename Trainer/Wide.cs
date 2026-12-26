using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Float4 = System.Numerics.Vector4;

namespace Sandbrain;

// The standalone evaluator can use wider native instructions than the game.
// Split each 16-output row in two and keep exactly the game's reduction order.
static partial class Fast
{
	static partial void TryWide( ReadOnlySpan<float> x, ReadOnlySpan<Float4> weight, int first, int inputs, Span<Float4> sum, ref bool handled )
	{
		if ( !Vector256.IsHardwareAccelerated || !Fma.IsSupported ) return;
		AddEight( x, weight, first, inputs, sum );
		handled = true;
	}

	[MethodImpl( MethodImplOptions.AggressiveOptimization )]
	static void AddEight( ReadOnlySpan<float> x, ReadOnlySpan<Float4> weight, int first, int inputs, Span<Float4> sum )
	{
		var weights = MemoryMarshal.Cast<Float4, Vector256<float>>( weight );
		var output = MemoryMarshal.Cast<Float4, Vector256<float>>( sum );
		for ( int block = 0; block < output.Length; block += 2 )
		{
			var w = weights.Slice( block * inputs + first * 2, x.Length * 2 );
			var a = output[block]; var b = output[block + 1];
			var c = Vector256<float>.Zero; var d = c; var e = c; var f = c; var g = c; var h = c;
			int i = 0;
			for ( ; i + 4 <= x.Length; i += 4 )
			{
				var row = w.Slice( i * 2, 8 ); var v = x.Slice( i, 4 );
				var t = Vector256.Create( v[0] );
				a = Fma.MultiplyAdd( row[0], t, a ); b = Fma.MultiplyAdd( row[1], t, b );
				t = Vector256.Create( v[1] );
				c = Fma.MultiplyAdd( row[2], t, c ); d = Fma.MultiplyAdd( row[3], t, d );
				t = Vector256.Create( v[2] );
				e = Fma.MultiplyAdd( row[4], t, e ); f = Fma.MultiplyAdd( row[5], t, f );
				t = Vector256.Create( v[3] );
				g = Fma.MultiplyAdd( row[6], t, g ); h = Fma.MultiplyAdd( row[7], t, h );
			}
			for ( ; i < x.Length; i++ )
			{
				var t = Vector256.Create( x[i] );
				a = Fma.MultiplyAdd( w[i * 2], t, a );
				b = Fma.MultiplyAdd( w[i * 2 + 1], t, b );
			}
			output[block] = (a + c) + (e + g);
			output[block + 1] = (b + d) + (f + h);
		}
	}
}
