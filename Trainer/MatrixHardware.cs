using System;
using System.Runtime.InteropServices;

namespace Sandbrain;

/// <summary>
/// The matrix hardware in Apple's chips, by way of the Accelerate library that comes with macOS. One
/// core using it is about nine times faster than one using the ordinary vector code in Network.
/// </summary>
static unsafe class MatrixHardware
{
	const string Library = "/System/Library/Frameworks/Accelerate.framework/Accelerate";
	const int RowMajor = 101, AsIs = 111, Sideways = 112, SingleThreaded = 1;

	[DllImport( Library )]
	static extern void cblas_sgemm( int order, int turnA, int turnB, int rows, int columns, int depth, float alpha, float* a, int aStride, float* b, int bStride, float beta, float* c, int cStride );

	[DllImport( Library )]
	static extern int BLASSetThreading( int threading );

	// The setting belongs to each thread. Training already runs one job per core
	[ThreadStatic] static bool ready;

	public static bool Available { get; } = Find();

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
		if ( !ready )
		{
			BLASSetThreading( SingleThreaded );
			ready = true;
		}
		cblas_sgemm( RowMajor, aSideways ? Sideways : AsIs, bSideways ? Sideways : AsIs, rows, columns, depth, 1f, a, aStride, b, bStride, 1f, c, cStride );
	}
}
