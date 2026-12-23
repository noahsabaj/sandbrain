using System;
using System.Numerics;
using System.Runtime.InteropServices;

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

	// The setting belongs to each thread. Training already runs one job per core
	[ThreadStatic] static bool ready;

	/// <summary>Whether there's special hardware for it. Without that, b can't be sideways.</summary>
	public static bool HasHardware { get; } = Find();

	static bool Find()
	{
		if ( !OperatingSystem.IsMacOS() || Environment.GetEnvironmentVariable( "SANDBRAIN_PLAIN" ) == "1" )
			return false;
		try { return BLASSetThreading( SingleThreaded ) == 0; }
		catch ( Exception e ) when ( e is DllNotFoundException or EntryPointNotFoundException ) { return false; }
	}

	/// <summary>c += a * b, for a[rows, depth], b[depth, columns] and c[rows, columns]. Either input can be stored sideways.</summary>
	public static void MultiplyAdd( int rows, int columns, int depth, float* a, int aStride, bool aSideways, float* b, int bStride, bool bSideways, float* c, int cStride )
	{
		if ( HasHardware )
		{
			if ( !ready ) BLASSetThreading( SingleThreaded );
			ready = true;
			cblas_sgemm( RowMajor, aSideways ? Sideways : AsIs, bSideways ? Sideways : AsIs, rows, columns, depth, 1f, a, aStride, b, bStride, 1f, c, cStride );
			return;
		}

		// Four rows at a time, by as many columns as fit in four registers, so that all the running totals stay in registers
		var (alongRow, alongDepth, wide) = (aSideways ? 1 : aStride, aSideways ? aStride : 1, Lanes.Width);
		for ( int r = 0, some; r < rows; r += some )
		{
			some = rows - r >= 4 ? 4 : 1;
			float* from = a + r * alongRow, to = c + r * cStride;
			var j = 0;
			for ( ; some == 4 && j + wide <= columns; j += wide )
			{
				Lanes s0 = new( to + j ), s1 = new( to + cStride + j ), s2 = new( to + cStride * 2 + j ), s3 = new( to + cStride * 3 + j );
				for ( var d = 0; d < depth; d++ )
				{
					var x = from + d * alongDepth;
					var row = new Lanes( b + d * bStride + j );
					s0.Add( row, *x );
					s1.Add( row, x[alongRow] );
					s2.Add( row, x[alongRow * 2] );
					s3.Add( row, x[alongRow * 3] );
				}
				s0.Store( to + j );
				s1.Store( to + cStride + j );
				s2.Store( to + cStride * 2 + j );
				s3.Store( to + cStride * 3 + j );
			}
			for ( var n = 0; n < some && j < columns; n++ )
				for ( var d = 0; d < depth; d++ )
					Rows.Change<AddScaled>( new( to + n * cStride + j, columns - j ), new( b + d * bStride + j, columns - j ), by: from[n * alongRow + d * alongDepth] );
		}
	}

	/// <summary>Four registers' worth of a row.</summary>
	struct Lanes( float* from )
	{
		public static readonly int Width = Vector<float>.Count * 4;
		Vector<float> a = Vector.Load( from ), b = Vector.Load( from + Vector<float>.Count ), c = Vector.Load( from + Vector<float>.Count * 2 ), d = Vector.Load( from + Vector<float>.Count * 3 );

		public void Add( in Lanes row, float x )
		{
			var by = new Vector<float>( x );
			(a, b, c, d) = (Vector.FusedMultiplyAdd( row.a, by, a ), Vector.FusedMultiplyAdd( row.b, by, b ), Vector.FusedMultiplyAdd( row.c, by, c ), Vector.FusedMultiplyAdd( row.d, by, d ));
		}

		public readonly void Store( float* to )
		{
			a.Store( to );
			b.Store( to + Vector<float>.Count );
			c.Store( to + Vector<float>.Count * 2 );
			d.Store( to + Vector<float>.Count * 3 );
		}
	}
}
