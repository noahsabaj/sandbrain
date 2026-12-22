using System;
using System.Threading;

namespace Sandbrain;

/// <summary>Fast random numbers, one per thread or arena.</summary>
public struct Rng
{
	ulong s;
	public Rng( ulong seed ) { s = seed * 0x9E3779B97F4A7C15UL + 0x1234567; Next(); Next(); }
	public ulong Next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
	public float Float() => (Next() >> 40) * (1f / (1 << 24));
	public float Range( float a, float b ) => a + (b - a) * Float();
	public int Int( int n ) => (int)(Next() >> 33) % n;
}

/// <summary>
/// A fixed team of threads. Handing out each job costs about a microsecond, where Parallel.For's cost
/// would add up over the many tiny steps in training. Work is shared out by a counter, because the
/// Mac's cores aren't all equally fast.
/// </summary>
public sealed class Crew : IDisposable
{
	public readonly int Size;
	readonly Thread[] threads;
	Action<int, int> job;
	int items, next, busy, round;
	volatile bool finished;
	readonly bool eager;

	/// <param name="eager">Keep the threads awake between jobs. Quicker, but it uses all of their cores the whole time.</param>
	public Crew( int size, bool eager = true )
	{
		Size = size;
		this.eager = eager;
		threads = new Thread[size - 1];
		for ( var i = 0; i < threads.Length; i++ )
		{
			var worker = i + 1;
			threads[i] = new Thread( () => Work( worker ) ) { IsBackground = true };
			threads[i].Start();
		}
	}

	/// <summary>Call job( worker, item ) for every item, and wait for them all.</summary>
	public void Run( int count, Action<int, int> work )
	{
		job = work;
		items = count;
		next = 0;
		Volatile.Write( ref busy, threads.Length );
		Interlocked.Increment( ref round );
		Take( 0 );
		var spin = new SpinWait();
		while ( Volatile.Read( ref busy ) > 0 ) spin.SpinOnce( -1 );
	}

	public void Dispose() => finished = true;

	void Take( int worker )
	{
		for ( int i; (i = Interlocked.Increment( ref next ) - 1) < items; ) job( worker, i );
	}

	void Work( int worker )
	{
		var seen = 0;
		while ( true )
		{
			var spin = new SpinWait();
			while ( Volatile.Read( ref round ) == seen )
			{
				if ( finished ) return;
				spin.SpinOnce( eager ? -1 : 200 );
			}
			seen++;
			Take( worker );
			Interlocked.Decrement( ref busy );
		}
	}
}
