using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using V = System.Numerics.Vector<float>;

namespace Sandbrain;

/// <summary>
/// Matrix multiplication. On a Mac it's done by the matrix hardware in Apple's chips, by way of the Accelerate library that comes
/// with macOS, which is about nine times faster than one core can manage otherwise.
/// </summary>
static unsafe class Matrix
{
	const string Library = "/System/Library/Frameworks/Accelerate.framework/Accelerate";
	const int RowMajor = 101, AsIs = 111, Sideways = 112, SingleThreaded = 1;

	[DllImport( Library )]
	static extern void cblas_sgemm( int order, int turnA, int turnB, int rows, int columns, int depth, float alpha, float* a, int aStride, float* b, int bStride, float beta, float* c, int cStride );

	[DllImport( Library )]
	static extern int BLASSetThreading( int threading );

	/// <summary>Whether it's been asked to do without any special hardware, here and on the card.</summary>
	public static bool Plain => Environment.GetEnvironmentVariable( "SANDBRAIN_PLAIN" ) == "1";

	// The setting belongs to each thread. Training already runs one job per core
	[ThreadStatic] static bool ready;

	/// <summary>Whether there's special hardware for it.</summary>
	public static bool HasHardware { get; } = Find();

	static bool Find()
	{
		if ( !OperatingSystem.IsMacOS() || Plain )
			return false;
		try { return BLASSetThreading( SingleThreaded ) == 0; }
		catch ( Exception e ) when ( e is DllNotFoundException or EntryPointNotFoundException ) { return false; }
	}

	/// <summary>c += a * b, for a[rows, depth], b[depth, columns] and c[rows, columns], on the special hardware. Either input can be stored sideways.</summary>
	public static void MultiplyAdd( int rows, int columns, int depth, float* a, int aStride, bool aSideways, float* b, int bStride, bool bSideways, float* c, int cStride )
	{
		if ( !ready ) BLASSetThreading( SingleThreaded );
		ready = true;
		cblas_sgemm( RowMajor, aSideways ? Sideways : AsIs, bSideways ? Sideways : AsIs, rows, columns, depth, 1f, a, aStride, b, bStride, 1f, c, cStride );
	}

	// --- Without it, b has to be packed first: a strip of columns two registers wide, all the way down, and then the next strip ---

	static readonly int Wide = V.Count * 2;

	/// <summary>How much room a packed matrix takes.</summary>
	public static int Room( int depth, int columns ) => (columns + Wide - 1) / Wide * Wide * depth;

	/// <summary>Numbers that start where the processor likes them to.</summary>
	public sealed class Aligned
	{
		readonly float[] all;
		public readonly float* Start;
		public Aligned( int count )
		{
			all = GC.AllocateArray<float>( count + 16, pinned: true );
			Start = (float*)(((nint)Unsafe.AsPointer( ref all[0] ) + 63) & ~63);
		}
	}

	/// <param name="alongDepth">How far it is from one row to the next, and from one column to the next.</param>
	public static void Pack( float* from, int depth, int columns, int alongDepth, int alongColumn, float* to )
	{
		for ( var j = 0; j < columns; j += Wide )
		{
			var some = Math.Min( Wide, columns - j );
			for ( var d = 0; d < depth; d++, to += Wide )
			{
				var row = from + d * (nint)alongDepth + j * (nint)alongColumn;
				if ( some == Wide && alongColumn == 1 )
				{
					Vector.Load( row ).Store( to );
					Vector.Load( row + V.Count ).Store( to + V.Count );
					continue;
				}
				for ( var k = 0; k < Wide; k++ ) to[k] = k < some ? row[k * (nint)alongColumn] : 0f;
			}
		}
	}

	/// <summary>c += a * b, where b is packed. Six rows at a time by two registers is as many running totals as an ordinary PC's processor has registers for.</summary>
	/// <param name="alongRow">How far it is in a from one row to the next, and from one step of depth to the next.</param>
	public static void MultiplyAdd( int rows, int columns, int depth, float* a, int alongRow, int alongDepth, float* packed, float* c, int cStride )
	{
		var spare = stackalloc float[Wide * 6];
		var (strip, sixes) = (depth * (nint)Wide, rows / 6 * 6);
		for ( var j = 0; j < columns && sixes > 0; j += Wide )
		{
			var b = packed + j / Wide * strip;
			var some = Math.Min( Wide, columns - j );
			for ( var r = 0; r < sixes; r += 6 )
			{
				float* from = a + r * (nint)alongRow, to = c + r * (nint)cStride + j;
				if ( some == Wide ) Six( depth, from, alongRow, alongDepth, b, to, cStride );
				else
				{
					new Span<float>( spare, Wide * 6 ).Clear();
					Six( depth, from, alongRow, alongDepth, b, spare, Wide );
					for ( var n = 0; n < 6; n++ ) for ( var k = 0; k < some; k++ ) to[n * (nint)cStride + k] += spare[n * Wide + k];
				}
			}
		}
		for ( var r = sixes; r < rows; r++ )
		{
			// Whoever's left over goes one at a time, but by four strips at once
			float* from = a + r * (nint)alongRow, to = c + r * (nint)cStride;
			var j = 0;
			for ( ; j + Wide * 4 <= columns; j += Wide * 4 ) Four( depth, from, alongDepth, packed + j / Wide * strip, strip, to + j );
			for ( ; j < columns; j += Wide )
			{
				new Span<float>( spare, Wide ).Clear();
				One( depth, from, alongDepth, packed + j / Wide * strip, spare );
				for ( var k = 0; k < Math.Min( Wide, columns - j ); k++ ) to[j + k] += spare[k];
			}
		}
	}

	static void Six( int depth, float* a, nint row, nint next, float* b, float* c, nint cRow )
	{
		float* a3 = a + row * 3, c3 = c + cRow * 3;
		int n = V.Count;
		V s0 = Vector.Load( c ), s1 = Vector.Load( c + cRow ), s2 = Vector.Load( c + cRow * 2 ), s3 = Vector.Load( c3 ), s4 = Vector.Load( c3 + cRow ), s5 = Vector.Load( c3 + cRow * 2 );
		V t0 = Vector.Load( c + n ), t1 = Vector.Load( c + cRow + n ), t2 = Vector.Load( c + cRow * 2 + n ), t3 = Vector.Load( c3 + n ), t4 = Vector.Load( c3 + cRow + n ), t5 = Vector.Load( c3 + cRow * 2 + n );
		for ( ; depth > 0; depth--, a += next, a3 += next, b += n * 2 )
		{
			V p = Vector.Load( b ), q = Vector.Load( b + n ), x = new( a[0] );
			s0 = Vector.FusedMultiplyAdd( p, x, s0 );
			t0 = Vector.FusedMultiplyAdd( q, x, t0 );
			x = new( a[row] );
			s1 = Vector.FusedMultiplyAdd( p, x, s1 );
			t1 = Vector.FusedMultiplyAdd( q, x, t1 );
			x = new( a[row * 2] );
			s2 = Vector.FusedMultiplyAdd( p, x, s2 );
			t2 = Vector.FusedMultiplyAdd( q, x, t2 );
			x = new( a3[0] );
			s3 = Vector.FusedMultiplyAdd( p, x, s3 );
			t3 = Vector.FusedMultiplyAdd( q, x, t3 );
			x = new( a3[row] );
			s4 = Vector.FusedMultiplyAdd( p, x, s4 );
			t4 = Vector.FusedMultiplyAdd( q, x, t4 );
			x = new( a3[row * 2] );
			s5 = Vector.FusedMultiplyAdd( p, x, s5 );
			t5 = Vector.FusedMultiplyAdd( q, x, t5 );
		}
		s0.Store( c ); s1.Store( c + cRow ); s2.Store( c + cRow * 2 ); s3.Store( c3 ); s4.Store( c3 + cRow ); s5.Store( c3 + cRow * 2 );
		t0.Store( c + n ); t1.Store( c + cRow + n ); t2.Store( c + cRow * 2 + n ); t3.Store( c3 + n ); t4.Store( c3 + cRow + n ); t5.Store( c3 + cRow * 2 + n );
	}

	static void Four( int depth, float* a, nint next, float* b, nint strip, float* c )
	{
		var b3 = b + strip * 3;
		int n = V.Count;
		V s0 = Vector.Load( c ), s1 = Vector.Load( c + n * 2 ), s2 = Vector.Load( c + n * 4 ), s3 = Vector.Load( c + n * 6 );
		V t0 = Vector.Load( c + n ), t1 = Vector.Load( c + n * 3 ), t2 = Vector.Load( c + n * 5 ), t3 = Vector.Load( c + n * 7 );
		for ( ; depth > 0; depth--, a += next, b += n * 2, b3 += n * 2 )
		{
			V x = new( *a );
			s0 = Vector.FusedMultiplyAdd( Vector.Load( b ), x, s0 );
			t0 = Vector.FusedMultiplyAdd( Vector.Load( b + n ), x, t0 );
			s1 = Vector.FusedMultiplyAdd( Vector.Load( b + strip ), x, s1 );
			t1 = Vector.FusedMultiplyAdd( Vector.Load( b + strip + n ), x, t1 );
			s2 = Vector.FusedMultiplyAdd( Vector.Load( b + strip * 2 ), x, s2 );
			t2 = Vector.FusedMultiplyAdd( Vector.Load( b + strip * 2 + n ), x, t2 );
			s3 = Vector.FusedMultiplyAdd( Vector.Load( b3 ), x, s3 );
			t3 = Vector.FusedMultiplyAdd( Vector.Load( b3 + n ), x, t3 );
		}
		s0.Store( c ); s1.Store( c + n * 2 ); s2.Store( c + n * 4 ); s3.Store( c + n * 6 );
		t0.Store( c + n ); t1.Store( c + n * 3 ); t2.Store( c + n * 5 ); t3.Store( c + n * 7 );
	}

	static void One( int depth, float* a, nint next, float* b, float* c )
	{
		V s = Vector.Load( c ), t = Vector.Load( c + V.Count );
		for ( ; depth > 0; depth--, a += next, b += V.Count * 2 )
		{
			V x = new( *a );
			s = Vector.FusedMultiplyAdd( Vector.Load( b ), x, s );
			t = Vector.FusedMultiplyAdd( Vector.Load( b + V.Count ), x, t );
		}
		s.Store( c );
		t.Store( c + V.Count );
	}
}
